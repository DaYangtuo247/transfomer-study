# test_tokenizer.py
from typing import Any

import sentencepiece as spm

sp: Any = spm.SentencePieceProcessor()
sp.load("data/spm/bpe.model")

# 打印词表
vocab_size = sp.get_piece_size()

for i in range(vocab_size):
    piece = sp.id_to_piece(i)
    print(f"{{{i}: {piece}}}", end=' ')

print(f"\n词表大小: {vocab_size} 个单词")
# 测试编码和解码
text = "I love machine learning."
print(f"原始文本: {text}")
ids = sp.encode(text, out_type=int)
pieces = sp.encode(text, out_type=str)

print(f"编码结果 (IDs): {ids}")
print(f"编码结果 (Pieces): {pieces}")
print(f"解码结果: {sp.decode(ids)}")
