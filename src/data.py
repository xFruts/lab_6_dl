import json
import re
from collections import Counter
from typing import List, Tuple
import torch
from torch.utils.data import Dataset

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

def tokenize(text: str) -> List[str]:
    return re.findall(r"[\w']+|[.,!?;\-]", text.lower())

class Vocab:
    def __init__(self, tokens: List[str]):
        self.id_to_token = list(tokens)
        self.token_to_id = {t: i for i, t in enumerate(self.id_to_token)}
        self.pad_id = self.token_to_id["<pad>"]
        self.bos_id = self.token_to_id["<bos>"]
        self.eos_id = self.token_to_id["<eos>"]
        self.unk_id = self.token_to_id["<unk>"]

    @classmethod
    def build(cls, texts: List[str], min_freq: int = 1) -> "Vocab":
        counter = Counter()
        for text in texts:
            counter.update(tokenize(text))
        tokens = SPECIAL_TOKENS + [t for t, c in counter.items() if c >= min_freq and t not in SPECIAL_TOKENS]
        return cls(tokens)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokenize(text)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        tokens = []
        for idx in ids:
            if idx >= len(self.id_to_token):
                continue
            token = self.id_to_token[idx]
            if skip_special and token in SPECIAL_TOKENS:
                continue
            tokens.append(token)
        out = " ".join(tokens)
        out = re.sub(r' ([.,!?;])', r'\1', out)
        return out

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"tokens": self.id_to_token}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["tokens"])


def read_tsv(path: str) -> List[Tuple[str, str]]:
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            pairs.append((parts[0], parts[1]))
    return pairs


class TranslationDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], src_vocab: Vocab, tgt_vocab: Vocab):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        src, tgt = self.pairs[idx]
        src_ids = torch.tensor(self.src_vocab.encode(src), dtype=torch.long)
        tgt_ids = torch.tensor(self.tgt_vocab.encode(tgt), dtype=torch.long)
        return src_ids, tgt_ids


def collate_batch(batch, pad_id: int):
    src_batch, tgt_batch = zip(*batch)
    src_len = max(x.size(0) for x in src_batch)
    tgt_len = max(x.size(0) for x in tgt_batch)
    batch_size = len(batch)
    src = torch.full((src_len, batch_size), pad_id, dtype=torch.long)
    tgt = torch.full((tgt_len, batch_size), pad_id, dtype=torch.long)
    for i, seq in enumerate(src_batch):
        src[: seq.size(0), i] = seq
    for i, seq in enumerate(tgt_batch):
        tgt[: seq.size(0), i] = seq
    return src, tgt
