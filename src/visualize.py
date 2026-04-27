import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from config import Config
from model import Transformer, create_causal_mask, create_padding_mask
from tokenizer import Tokenizer


# Visualization support: this whole module is only for README/output figures.
def _configure_fonts():
    preferred_fonts = [
        "PingFang SC",
        "Heiti SC",
        "Songti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in preferred_fonts:
        if font_name in available_fonts:
            plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


_configure_fonts()

plt.rcParams.update({
    "axes.edgecolor": "#2f3a4a",
    "axes.labelcolor": "#1f2937",
    "axes.titleweight": "bold",
    "figure.facecolor": "#f7f8fb",
    "font.size": 10,
    "grid.color": "#c8ced8",
    "savefig.facecolor": "#f7f8fb",
    "xtick.color": "#374151",
    "ytick.color": "#374151",
})


def _ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _save(fig, path):
    _ensure_parent(path)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _remove_stale(path):
    path = Path(path)
    if path.exists():
        path.unlink()


def _display_piece(piece):
    if piece.startswith("<") and piece.endswith(">"):
        return piece
    return piece.replace("\u2581", "") or " "


def _display_pieces(pieces):
    return [_display_piece(piece) for piece in pieces]


def _resolve_checkpoint_path(checkpoint_path=Config.model_path):
    candidates = [
        Path(checkpoint_path),
        Path(Config.best_checkpoint_path),
        Path(Config.checkpoint_path),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _load_history(checkpoint_path):
    history_path = Path(Config.history_path)
    if history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        return {
            "train_losses": history.get("train_losses", []),
            "valid_losses": history.get("valid_losses", []),
            "train_accuracies": history.get("train_accuracies", []),
            "valid_accuracies": history.get("valid_accuracies", []),
            "learning_rates": history.get("learning_rates", []),
        }, True

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists() and Path(Config.best_checkpoint_path).exists():
        checkpoint_path = Path(Config.best_checkpoint_path)

    if not checkpoint_path.exists():
        return {}, False

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return {
        "train_losses": checkpoint.get("train_losses", []),
        "valid_losses": checkpoint.get("valid_losses", []),
        "train_accuracies": checkpoint.get("train_accuracies", []),
        "valid_accuracies": checkpoint.get("valid_accuracies", []),
        "learning_rates": checkpoint.get("learning_rates", []),
    }, True


def plot_training_history(
    checkpoint_path=Config.checkpoint_path,
    save_path=Config.outputs_dir / "training_history.png",
):
    history, has_checkpoint = _load_history(checkpoint_path)
    train_losses = history.get("train_losses", [])
    valid_losses = history.get("valid_losses", [])
    train_acc = history.get("train_accuracies", [])
    valid_acc = history.get("valid_accuracies", [])
    learning_rates = history.get("learning_rates", [])

    if not train_losses:
        _remove_stale(save_path)
        print(f"Skipped training history: no real history found at {Config.history_path}")
        return None

    epochs = list(range(1, len(train_losses) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle(
        "Transformer Training History",
        fontsize=18,
        fontweight="bold",
        color="#111827",
    )

    axes[0].plot(epochs, train_losses, marker="o", linewidth=2.4, label="Train Loss", color="#2563eb")
    if valid_losses:
        axes[0].plot(epochs, valid_losses, marker="s", linewidth=2.0, label="Valid Loss", color="#dc2626")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross Entropy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.45)

    axes[1].plot(epochs, train_acc, marker="o", linewidth=2.4, label="Train Token Acc", color="#059669")
    if valid_acc:
        axes[1].plot(epochs, valid_acc, marker="s", linewidth=2.0, label="Valid Token Acc", color="#d97706")
    axes[1].set_title("Token Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.45)

    fig.text(
        0.5,
        0.01,
        (
            f"Config: epochs={Config.num_epochs}, batch={Config.batch_size}, d_model={Config.d_model}, "
            f"heads={Config.n_heads}, layers={Config.n_layers}, max_seq_len={Config.max_seq_len}"
        ),
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    _save(fig, save_path)
    return Path(save_path)


def plot_positional_encoding(
    d_model=None,
    max_len=None,
    save_path=Config.outputs_dir / "positional_encoding.png",
):
    d_model = min(d_model or Config.d_model, 128)
    max_len = min(max_len or Config.max_seq_len * 2, 128)
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)

    pe_cmap = LinearSegmentedColormap.from_list(
        "pe_cmap",
        ["#0f172a", "#1d4ed8", "#f8fafc", "#14b8a6", "#064e3b"],
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.5, 5.8),
        gridspec_kw={"width_ratios": [1.55, 1]},
    )
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle(
        f"Positional Encoding | max_len={max_len}, d_model={d_model}",
        fontsize=18,
        fontweight="bold",
        color="#0f172a",
    )

    axes[0].set_facecolor("#f8fafc")
    image = axes[0].imshow(pe.numpy(), aspect="auto", cmap=pe_cmap, vmin=-1, vmax=1)
    axes[0].set_title("Encoding Matrix")
    axes[0].set_xlabel("Embedding Dimension")
    axes[0].set_ylabel("Token Position")
    axes[0].tick_params(length=0, colors="#334155")
    for spine in axes[0].spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=axes[0], fraction=0.038, pad=0.03)
    cbar.set_label("Encoding Value")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, labelsize=8, colors="#334155")

    axes[1].set_facecolor("#f8fafc")
    dims = [0, 1, min(8, d_model - 1), min(16, d_model - 1), min(32, d_model - 1)]
    colors = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#475569"]
    for dim, color in zip(dict.fromkeys(dims), colors):
        axes[1].plot(pe[:, dim].numpy(), linewidth=2.2, color=color, label=f"dim {dim}")
    axes[1].axhline(0, color="#94a3b8", linewidth=1.1)
    axes[1].set_title("Selected Dimensions")
    axes[1].set_xlabel("Token Position")
    axes[1].set_ylabel("Encoding Value")
    axes[1].grid(True, color="#cbd5e1", alpha=0.7, linewidth=0.8)
    axes[1].legend(frameon=False)
    axes[1].tick_params(colors="#334155")
    for spine in axes[1].spines.values():
        spine.set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, save_path)
    return Path(save_path)


def plot_attention_heatmap(
    attn,
    src_tokens,
    tgt_tokens,
    head=None,
    save_path=Config.outputs_dir / "attention.png",
):
    if head is None:
        weights = attn[0, :, :len(tgt_tokens), :len(src_tokens)].mean(dim=0).detach().cpu()
        title_head = "Mean Heads"
    else:
        weights = attn[0, head, :len(tgt_tokens), :len(src_tokens)].detach().cpu()
        title_head = f"Head {head}"

    attention_cmap = LinearSegmentedColormap.from_list(
        "attention_cmap",
        ["#f8fafc", "#dbeafe", "#93c5fd", "#2563eb", "#0f172a"],
    )

    fig, ax = plt.subplots(figsize=(12.8, 7.4))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    image = ax.imshow(
        weights.numpy(),
        aspect="auto",
        cmap=attention_cmap,
        vmin=0,
        vmax=float(weights.max()),
    )
    ax.set_title(
        f"Cross-Attention Heatmap, {title_head} | layers={Config.n_layers}, heads={Config.n_heads}",
        fontsize=16,
        fontweight="bold",
        color="#0f172a",
        pad=18,
    )
    ax.set_xlabel("Key Position / English Source Token")
    ax.set_ylabel("Predicted Chinese Target Token")
    ax.set_xticks(range(len(src_tokens)))
    ax.set_yticks(range(len(tgt_tokens)))
    ax.set_xticklabels(src_tokens, rotation=35, ha="right")
    ax.set_yticklabels(tgt_tokens)
    ax.set_xticks(torch.arange(-0.5, len(src_tokens), 1), minor=True)
    ax.set_yticks(torch.arange(-0.5, len(tgt_tokens), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", length=0, labelsize=9)

    for spine in ax.spines.values():
        spine.set_visible(False)

    max_weight = float(weights.max())
    text_threshold = max_weight * 0.52 if max_weight > 0 else 0
    annotation_fontsize = max(4.5, min(7.0, 118 / max(weights.shape)))
    for y in range(weights.shape[0]):
        for x in range(weights.shape[1]):
            value = float(weights[y, x])
            is_dark_cell = value > text_threshold
            ax.text(
                x,
                y,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="#f8fafc" if is_dark_cell else "#64748b",
                fontsize=annotation_fontsize,
                fontweight="semibold" if is_dark_cell else "normal",
            )

    cbar = fig.colorbar(image, ax=ax, fraction=0.034, pad=0.035)
    cbar.set_label("Attention Weight", color="#0f172a")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, colors="#334155", labelsize=8)
    fig.tight_layout()
    _save(fig, save_path)
    return Path(save_path)


def plot_model_attention(
    checkpoint_path=Config.model_path,
    save_path=Config.outputs_dir / "attention.png",
    head=None,
    src_text="I will take a train from Beijing to Shanghai to attend an important business meeting at next weekend.",
    tgt_text="下个周末,我将乘坐北京到上海的火车参加一个重要的商务会议。",
):
    checkpoint_path = _resolve_checkpoint_path(checkpoint_path)
    if checkpoint_path is None:
        _remove_stale(save_path)
        print("Skipped attention heatmap: no checkpoint found.")
        return None

    if not Path(Config.bpe_model_path).exists():
        _remove_stale(save_path)
        print(f"Skipped attention heatmap: tokenizer not found at {Config.bpe_model_path}")
        return None

    tokenizer = Tokenizer(str(Config.bpe_model_path))
    checkpoint = torch.load(checkpoint_path, map_location=Config.device)
    model_config = checkpoint.get("config", {})
    vocab_size = model_config.get("src_vocab_size", tokenizer.vocab_size())

    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=model_config.get("tgt_vocab_size", vocab_size),
        d_model=model_config.get("d_model", Config.d_model),
        num_heads=model_config.get("num_heads", Config.n_heads),
        d_ff=model_config.get("d_ff", Config.d_ff),
        num_layers=model_config.get("num_layers", Config.n_layers),
        dropout=model_config.get("dropout", Config.dropout),
        share_embeddings=model_config.get("share_embeddings", Config.share_embeddings),
    ).to(Config.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    max_src_len = Config.max_seq_len - 1
    max_tgt_len = Config.max_seq_len - 1
    src_ids = tokenizer.encode(src_text)[:max_src_len] + [tokenizer.eos_id()]
    tgt_piece_ids = tokenizer.encode(tgt_text)[:max_tgt_len]
    tgt_ids = [tokenizer.bos_id()] + tgt_piece_ids
    src_tokens = _display_pieces(tokenizer.encode_pieces(src_text)[:max_src_len]) + ["<eos>"]
    tgt_tokens = _display_pieces(tokenizer.encode_pieces(tgt_text)[:max_tgt_len]) + ["<eos>"]

    src = torch.tensor([src_ids], dtype=torch.long, device=Config.device)
    tgt = torch.tensor([tgt_ids], dtype=torch.long, device=Config.device)
    src_mask = create_padding_mask(src, tokenizer.pad_id()).to(Config.device)
    tgt_mask = (
        create_padding_mask(tgt, tokenizer.pad_id()).to(Config.device)
        & create_causal_mask(tgt.size(1)).to(Config.device)
    )

    with torch.no_grad():
        _, attn = model(src, tgt, src_mask, tgt_mask, return_attn=True)

    return plot_attention_heatmap(attn, src_tokens, tgt_tokens, head=head, save_path=save_path)


def plot_masks(save_path=Config.outputs_dir / "mask.png", seq_len=12, pad_start=8):
    padding_mask = torch.ones(seq_len, seq_len)
    padding_mask[:, pad_start:] = 0
    causal_mask = torch.tril(torch.ones(seq_len, seq_len))
    combined_mask = padding_mask * causal_mask

    mask_cmap = LinearSegmentedColormap.from_list(
        "mask_cmap",
        ["#f8fafc", "#2563eb"],
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8))
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle(
        "Transformer Masks",
        fontsize=18,
        fontweight="bold",
        color="#0f172a",
    )

    masks = [
        ("Padding Mask", padding_mask, "hide <pad> positions"),
        ("Causal Mask", causal_mask, "prevent looking ahead"),
        ("Decoder Mask", combined_mask, "padding + causal"),
    ]

    for ax, (title, mask, subtitle) in zip(axes, masks):
        ax.set_facecolor("#f8fafc")
        ax.imshow(mask.numpy(), cmap=mask_cmap, vmin=0, vmax=1)
        ax.set_aspect("equal")
        ax.set_title(title, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Key Position")
        ax.set_ylabel("Query Position")
        ax.set_xticks(range(seq_len))
        ax.set_yticks(range(seq_len))
        ax.set_xticklabels(range(seq_len), fontsize=8)
        ax.set_yticklabels(range(seq_len), fontsize=8)
        ax.set_xticks(torch.arange(-0.5, seq_len, 1), minor=True)
        ax.set_yticks(torch.arange(-0.5, seq_len, 1), minor=True)
        ax.grid(which="minor", color="#e2e8f0", linewidth=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(axis="both", length=0)

        if title in {"Padding Mask", "Decoder Mask"}:
            ax.axvspan(
                pad_start - 0.5,
                seq_len - 0.5,
                facecolor="#f97316",
                alpha=0.12,
                linewidth=0,
            )
            ax.axvline(pad_start - 0.5, color="#f97316", linewidth=1.6, alpha=0.9)

        if title in {"Causal Mask", "Decoder Mask"}:
            ax.plot(
                [-0.5, seq_len - 0.5],
                [-0.5, seq_len - 0.5],
                color="#0f172a",
                linewidth=1.1,
                alpha=0.55,
            )

        ax.text(
            0.5,
            -0.17,
            subtitle,
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=9,
            color="#475569",
        )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.0)
            spine.set_color("#cbd5e1")

    fig.text(
        0.5,
        0.035,
        "Blue cells are visible positions; light cells are masked. Orange shading marks padding columns.",
        ha="center",
        fontsize=9,
        color="#64748b",
    )

    fig.tight_layout(rect=[0, 0.07, 1, 0.91])
    _save(fig, save_path)
    return Path(save_path)


def generate_all():
    paths = [
        plot_training_history(),
        plot_positional_encoding(),
        plot_model_attention(),
        plot_masks(),
    ]
    for path in paths:
        if path is not None:
            print(f"Saved {path}")


if __name__ == "__main__":
    generate_all()
