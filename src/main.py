import json
import time
from typing import Any, cast

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from dataset import TranslationDataset, collate_fn
from tokenizer import Tokenizer
from model import Transformer, create_padding_mask, create_causal_mask

torch.backends.cuda.matmul.allow_tf32 = Config.tf32
torch.backends.cudnn.allow_tf32 = Config.tf32
torch.set_float32_matmul_precision("high")

DEVICE = torch.device(Config.device)
AUTOCAST_DEVICE = "cuda" if DEVICE.type == "cuda" else "cpu"
AUTOCAST_DTYPE = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32


def build_model(vocab_size: int) -> tuple[nn.Module, dict[str, Any]]:
    config: dict[str, Any] = {
        "src_vocab_size": vocab_size,
        "tgt_vocab_size": vocab_size,
        "d_model": Config.d_model,
        "num_heads": Config.n_heads,
        "d_ff": Config.d_ff,
        "num_layers": Config.n_layers,
        "dropout": Config.dropout,
        "share_embeddings": Config.share_embeddings,
    }
    model = Transformer(**config).to(DEVICE)

    if Config.compile_model and hasattr(torch, "compile"):
        model = cast(nn.Module, torch.compile(model))

    return model, config


def build_scheduler(optimizer):
    def lr_lambda(step):
        current_step = max(step, 1)

        return (
            (Config.d_model ** -0.5)
            * min(current_step ** -0.5, current_step * (Config.warmup_steps ** -1.5))
            / Config.learning_rate
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def save_training_history(
    train_losses,
    valid_losses,
    train_accuracies,
    valid_accuracies,
    learning_rates,
):
    # Visualization support: write real training metrics for src/visualize.py.
    Config.outputs_dir.mkdir(parents=True, exist_ok=True)
    history = {
        "train_losses": train_losses,
        "valid_losses": valid_losses,
        "train_accuracies": train_accuracies,
        "valid_accuracies": valid_accuracies,
        "learning_rates": learning_rates,
        "config": {
            "d_model": Config.d_model,
            "n_heads": Config.n_heads,
            "n_layers": Config.n_layers,
            "d_ff": Config.d_ff,
            "max_seq_len": Config.max_seq_len,
            "batch_size": Config.batch_size,
            "num_epochs": Config.num_epochs,
            "learning_rate": Config.learning_rate,
            "warmup_steps": Config.warmup_steps,
        },
    }

    with open(Config.history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


@torch.no_grad()
def evaluate(model, loader, criterion, tokenizer):
    model.eval()
    total_loss = 0.0
    correct_tokens = 0
    total_tokens = 0
    step_count = 0

    for batch in loader:
        src = batch["src"].to(DEVICE, non_blocking=True)
        tgt_input = batch["tgt_input"].to(DEVICE, non_blocking=True)
        tgt_output = batch["tgt_output"].to(DEVICE, non_blocking=True)

        src_mask = create_padding_mask(src, tokenizer.pad_id()).to(DEVICE)
        tgt_pad_mask = create_padding_mask(tgt_input, tokenizer.pad_id()).to(DEVICE)
        causal_mask = create_causal_mask(tgt_input.size(1)).to(DEVICE)
        tgt_mask = tgt_pad_mask & causal_mask

        with torch.autocast(
            device_type=AUTOCAST_DEVICE,
            dtype=AUTOCAST_DTYPE,
            enabled=Config.mixed_precision,
        ):
            logits = model(src, tgt_input, src_mask, tgt_mask)
            loss = criterion(
                logits.reshape(-1, tokenizer.vocab_size()),
                tgt_output.reshape(-1)
            )

        pred = torch.argmax(logits, dim=-1)
        valid_tokens = tgt_output != tokenizer.pad_id()
        correct_tokens += ((pred == tgt_output) & valid_tokens).sum().item()
        total_tokens += valid_tokens.sum().item()
        total_loss += loss.item()
        step_count += 1

    avg_loss = total_loss / max(step_count, 1)
    accuracy = correct_tokens / max(total_tokens, 1)
    return avg_loss, accuracy


if __name__ == "__main__":
    # ===== tokenizer =====
    tok = Tokenizer(str(Config.bpe_model_path))

    # ===== dataset =====
    dataset = TranslationDataset(
        str(Config.train_en_path),
        str(Config.train_zh_path),
        tok,
        max_len=Config.max_seq_len,
    )
    loader = DataLoader(
        dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=Config.num_workers,
        pin_memory=Config.pin_memory,
        persistent_workers=Config.num_workers > 0,
        collate_fn=lambda x: collate_fn(x, tok.pad_id())
    )
    valid_dataset = TranslationDataset(
        str(Config.valid_en_path),
        str(Config.valid_zh_path),
        tok,
        max_len=Config.max_seq_len,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=Config.batch_size,
        shuffle=False,
        num_workers=Config.num_workers,
        pin_memory=Config.pin_memory,
        persistent_workers=Config.num_workers > 0,
        collate_fn=lambda x: collate_fn(x, tok.pad_id())
    )

    # ===== model =====
    model, config = build_model(tok.vocab_size())

    # ===== loss =====
    criterion = nn.CrossEntropyLoss(
        ignore_index=tok.pad_id(),
        label_smoothing=Config.label_smoothing,
    )

    # ===== optimizer =====
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.learning_rate,
        betas=Config.betas,
        eps=Config.eps,
        weight_decay=Config.weight_decay,
    )
    scheduler = build_scheduler(optimizer)
    scaler = torch.amp.GradScaler(AUTOCAST_DEVICE, enabled=Config.mixed_precision)

    best_loss = float("inf")
    global_step = 0
    # Visualization support: history is stored in checkpoint for src/visualize.py.
    train_losses = []
    valid_losses = []
    train_accuracies = []
    valid_accuracies = []
    learning_rates = []
    optimizer.zero_grad(set_to_none=True)

    # ===== training =====
    for epoch in range(Config.num_epochs):
        model.train()
        epoch_loss = 0.0
        correct_tokens = 0
        total_tokens = 0
        step_count = 0

        for batch in loader:
            src = batch["src"].to(DEVICE, non_blocking=True)
            tgt_input = batch["tgt_input"].to(DEVICE, non_blocking=True)
            tgt_output = batch["tgt_output"].to(DEVICE, non_blocking=True)

            # mask
            src_mask = create_padding_mask(src, tok.pad_id()).to(DEVICE)
            tgt_pad_mask = create_padding_mask(tgt_input, tok.pad_id()).to(DEVICE)
            causal_mask = create_causal_mask(tgt_input.size(1)).to(DEVICE)
            tgt_mask = tgt_pad_mask & causal_mask

            # forward
            with torch.autocast(
                device_type=AUTOCAST_DEVICE,
                dtype=AUTOCAST_DTYPE,
                enabled=Config.mixed_precision,
            ):
                logits = model(src, tgt_input, src_mask, tgt_mask)

                # loss
                loss = criterion(
                    logits.reshape(-1, tok.vocab_size()),
                    tgt_output.reshape(-1)
                )
                loss = loss / Config.grad_accum_steps

            # Visualization support: token accuracy is only used for training plots.
            with torch.no_grad():
                pred = torch.argmax(logits, dim=-1)
                valid_tokens = tgt_output != tok.pad_id()
                correct_tokens += ((pred == tgt_output) & valid_tokens).sum().item()
                total_tokens += valid_tokens.sum().item()

            scaler.scale(loss).backward()

            if (step_count + 1) % Config.grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), Config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            epoch_loss += loss.item() * Config.grad_accum_steps
            step_count += 1

            if Config.max_steps is not None and step_count >= Config.max_steps:
                break

        if step_count % Config.grad_accum_steps != 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), Config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

        avg_loss = epoch_loss / step_count
        train_acc = correct_tokens / max(total_tokens, 1)
        valid_loss, valid_acc = evaluate(model, valid_loader, criterion, tok)
        train_losses.append(avg_loss)
        valid_losses.append(valid_loss)
        train_accuracies.append(train_acc)
        valid_accuracies.append(valid_acc)
        learning_rates.append(optimizer.param_groups[0]["lr"])
        save_training_history(
            train_losses,
            valid_losses,
            train_accuracies,
            valid_accuracies,
            learning_rates,
        )
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}]", end="")
        print(
            f"Epoch {epoch + 1}, TrainLoss: {avg_loss:.4f}, ValidLoss: {valid_loss:.4f}, "
            f"TrainAcc: {train_acc:.4f}, ValidAcc: {valid_acc:.4f}, Steps: {step_count}, "
            f"LR: {optimizer.param_groups[0]['lr']:.8f}, GlobalStep: {global_step}"
        )

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
            "train_losses": train_losses,
            "valid_losses": valid_losses,
            "train_accuracies": train_accuracies,
            "valid_accuracies": valid_accuracies,
            "learning_rates": learning_rates,
        }

        if Config.save_every_epoch:
            torch.save(checkpoint, Config.checkpoint_path)

        if valid_loss < best_loss:
            best_loss = valid_loss
            torch.save(checkpoint, Config.best_checkpoint_path)

    # ===== save checkpoint =====
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
            "train_losses": train_losses,
            "valid_losses": valid_losses,
            "train_accuracies": train_accuracies,
            "valid_accuracies": valid_accuracies,
            "learning_rates": learning_rates,
        },
        Config.checkpoint_path,
    )
    print(f"Saved checkpoint to {Config.checkpoint_path}")
