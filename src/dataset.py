# src/dataset.py
import torch
from torch.utils.data import Dataset


class TranslationDataset(Dataset):
    def __init__(self, en_path, zh_path, tokenizer, max_len=50):
        self.en_path = en_path
        self.zh_path = zh_path
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.en_file = None
        self.zh_file = None
        self.en_offsets = self._build_offsets(en_path)
        self.zh_offsets = self._build_offsets(zh_path)

        assert len(self.en_offsets) == len(self.zh_offsets)

    def _build_offsets(self, file_path):
        offsets = []

        with open(file_path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                offsets.append(offset)

        return offsets

    def _get_file(self, attr_name, file_path):
        file_obj = getattr(self, attr_name)
        if file_obj is None:
            file_obj = open(file_path, "rb")
            setattr(self, attr_name, file_obj)
        return file_obj

    def _read_line(self, file_path, offsets, idx, attr_name):
        file_obj = self._get_file(attr_name, file_path)
        file_obj.seek(offsets[idx])
        return file_obj.readline().decode("utf-8").rstrip("\n")

    def __len__(self):
        return len(self.en_offsets)

    def __getitem__(self, idx):
        en = self._read_line(self.en_path, self.en_offsets, idx, "en_file")
        zh = self._read_line(self.zh_path, self.zh_offsets, idx, "zh_file")

        # 编码
        src_ids = self.tokenizer.encode(en)
        tgt_ids = self.tokenizer.encode(zh)

        # 加 <eos>
        src_ids = src_ids[:self.max_len-1] + [self.tokenizer.eos_id()]

        # decoder 输入输出
        # decoder 输入：<bos> + tgt_ids
        tgt_input = [self.tokenizer.bos_id()] + tgt_ids[:self.max_len-1]
        # decoder 输出：tgt_ids + <eos>
        tgt_output = tgt_ids[:self.max_len-1] + [self.tokenizer.eos_id()]

        return {
            "src": torch.tensor(src_ids, dtype=torch.long),
            "tgt_input": torch.tensor(tgt_input, dtype=torch.long),
            "tgt_output": torch.tensor(tgt_output, dtype=torch.long),
        }

    def __del__(self):
        for attr_name in ("en_file", "zh_file"):
            file_obj = getattr(self, attr_name, None)
            if file_obj is not None:
                file_obj.close()
    

def collate_fn(batch, pad_id):
    srcs = [item["src"] for item in batch]
    tgt_inputs = [item["tgt_input"] for item in batch]
    tgt_outputs = [item["tgt_output"] for item in batch]

    # 使用 pad_id 进行 padding
    srcs = torch.nn.utils.rnn.pad_sequence(srcs, batch_first=True, padding_value=pad_id)
    tgt_inputs = torch.nn.utils.rnn.pad_sequence(tgt_inputs, batch_first=True, padding_value=pad_id)
    tgt_outputs = torch.nn.utils.rnn.pad_sequence(tgt_outputs, batch_first=True, padding_value=pad_id)

    return {
        "src": srcs,
        "tgt_input": tgt_inputs,
        "tgt_output": tgt_outputs,
    }

if __name__ == "__main__":
    from torch.utils.data import Dataset, DataLoader
    from tokenizer import Tokenizer
    tok = Tokenizer("data/spm/bpe.model")

    dataset = TranslationDataset(
        "data/raw/small_train.en",
        "data/raw/small_train.zh",
        tok
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        collate_fn=lambda x: collate_fn(x, tok.pad_id())
    )

    batch = next(iter(loader))

    print("src:", batch["src"].shape)
    print("tgt_input:", batch["tgt_input"].shape)
    print("tgt_output:", batch["tgt_output"].shape)
