import json
import os
import random
from typing import Tuple
import torch

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def generate_square_subsequent_mask(sz: int) -> torch.Tensor:
    return torch.triu(torch.ones((sz, sz), dtype=torch.bool), diagonal=1)

def create_mask(
    src: torch.Tensor, tgt: torch.Tensor, pad_id: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    src_seq_len = src.size(0)
    tgt_seq_len = tgt.size(0)
    src_mask = torch.zeros((src_seq_len, src_seq_len), dtype=torch.bool)
    tgt_mask = generate_square_subsequent_mask(tgt_seq_len)
    src_padding_mask = (src == pad_id).transpose(0, 1)
    tgt_padding_mask = (tgt == pad_id).transpose(0, 1)
    return src_mask, tgt_mask, src_padding_mask, tgt_padding_mask

def save_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
