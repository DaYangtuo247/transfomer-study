import torch
import torch.nn.functional as F

from config import Config
from tokenizer import Tokenizer
from model import Transformer, create_padding_mask, create_causal_mask

# ===== 加载模型 =====
def load_model(model_path):
    checkpoint = torch.load(model_path, map_location=Config.device)
    # 训练时保存了模型结构参数，这里按相同 config 恢复
    config = checkpoint["config"]
    model = Transformer(**config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(Config.device)
    model.eval()
    return model


def sample_next_token(logits, temperature=Config.temperature, top_k=Config.top_k):
    """
    logits: [vocab_size]
    """
    if temperature == 0:
        return int(torch.argmax(logits).item())

    logits = logits / temperature

    if top_k is not None and top_k > 0:
        values, indices = torch.topk(logits, top_k)
        probs = F.softmax(values, dim=-1)
        idx = int(torch.multinomial(probs, 1).item())
        return int(indices[idx].item())

    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1).item())


def translate(
    model,
    tokenizer,
    sentence,
    max_len=Config.decode_max_len,
    temperature=Config.temperature,
    top_k=Config.top_k,
):
    # encode 输入
    src_ids = tokenizer.encode(sentence)[:Config.max_seq_len - 1] + [tokenizer.eos_id()]
    src = torch.tensor(src_ids).unsqueeze(0).to(Config.device)  # [1, T]

    src_mask = create_padding_mask(src, tokenizer.pad_id()).to(Config.device)

    tgt_ids = [tokenizer.bos_id()]

    for _ in range(max_len):
        tgt = torch.tensor(tgt_ids).unsqueeze(0).to(Config.device)

        tgt_pad_mask = create_padding_mask(tgt, tokenizer.pad_id()).to(Config.device)
        causal_mask = create_causal_mask(tgt.size(1)).to(Config.device)
        tgt_mask = tgt_pad_mask & causal_mask

        # forward
        with torch.no_grad():
            logits = model(src, tgt, src_mask, tgt_mask)

        # 取最后一个 token 的预测
        last_logits = logits[0, -1]
        next_token = sample_next_token(
            last_logits,
            temperature=temperature,
            top_k=top_k,
        )

        # 结束条件
        if next_token == tokenizer.eos_id():
            break

        tgt_ids.append(next_token)

    # decode
    result = tokenizer.decode(tgt_ids[1:])  # 去掉 bos
    return result


def source_token_usage(tokenizer, sentence):
    token_count = len(tokenizer.encode(sentence)) + 1  # +1 表示推理时追加的 <eos>
    return token_count, Config.max_seq_len


# ===== main =====
if __name__ == "__main__":
    tok = Tokenizer(str(Config.bpe_model_path))

    # 如果还没训练出 checkpoint，直接提示
    if not Config.model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {Config.model_path}. Run src/main.py first."
        )

    model = load_model(Config.model_path)

    while True:
        text = input("Input English: ")
        if text.strip() == "":
            break

        current_tokens, max_tokens = source_token_usage(tok, text)
        print(f"Token window: [{current_tokens}/{max_tokens}]")
        if current_tokens > max_tokens:
            print(f"Warning: input exceeds max_seq_len and will be truncated to {max_tokens} tokens.")

        result = translate(model, tok, text)
        print("Translation:", result)
