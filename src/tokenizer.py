from pathlib import Path
from typing import Any, cast

import sentencepiece as spm


class Tokenizer:
    def __init__(self, model_path):
        self.sp: Any = spm.SentencePieceProcessor()
        self.sp.load(model_path)

    def encode(self, text):
        return self.sp.encode(text, out_type=int)

    def encode_pieces(self, text):
        return self.sp.encode(text, out_type=str)

    def decode(self, ids):
        return self.sp.decode(ids)

    def pad_id(self):
        return self.sp.pad_id()

    def bos_id(self):
        return self.sp.bos_id()

    def eos_id(self):
        return self.sp.eos_id()

    def vocab_size(self):
        return self.sp.get_piece_size()

def build_corpus_file(train_en_path, train_zh_path, output_path):
    """
    合并中英文语料，用于训练 tokenizer
    """
    with open(output_path, "w", encoding="utf-8") as fout:
        with open(train_en_path, "r", encoding="utf-8") as f:
            for line in f:
                fout.write(line.strip() + "\n")

        with open(train_zh_path, "r", encoding="utf-8") as f:
            for line in f:
                fout.write(line.strip() + "\n")


def train_tokenizer(
    train_en_path,
    train_zh_path,
    model_prefix,
    vocab_size=16000,
    character_coverage=0.9995,
    model_type="bpe",
):
    """
    训练 SentencePiece tokenizer
    """

    model_prefix = Path(model_prefix)
    model_dir = model_prefix.parent
    model_dir.mkdir(parents=True, exist_ok=True)

    corpus_file = model_dir / "train.txt"

    print("📦 Building corpus file...")
    build_corpus_file(train_en_path, train_zh_path, corpus_file)

    print("🚀 Training tokenizer...")
    trainer = cast(Any, spm.SentencePieceTrainer)
    trainer.train(
        input=str(corpus_file),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        character_coverage=character_coverage,
        model_type=model_type,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<bos>",
        eos_piece="<eos>",
    )

    print(f"✅ Tokenizer saved: {model_prefix}.model")


# 兼容脚本执行
if __name__ == "__main__":
    train_tokenizer(
        train_en_path="data/raw/small_train.en",
        train_zh_path="data/raw/small_train.zh",
        model_prefix="data/spm/bpe",
    )
