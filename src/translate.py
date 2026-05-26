import argparse
import os

import torch

from .data import Vocab
from .model import Seq2SeqTransformer
from .utils import generate_square_subsequent_mask, get_device, load_json


def greedy_decode(model, src, src_mask, max_len, start_symbol, eos_id, src_padding_mask):
    memory = model.encode(src, src_mask, src_padding_mask)
    ys = torch.ones(1, 1, dtype=torch.long, device=src.device).fill_(start_symbol)
    for _ in range(max_len - 1):
        tgt_mask = generate_square_subsequent_mask(ys.size(0)).to(src.device)
        out = model.decode(ys, memory, tgt_mask, None, src_padding_mask)
        out = out.transpose(0, 1)
        prob = model.generator(out[:, -1])
        next_word = prob.argmax(dim=1).item()
        ys = torch.cat([ys, torch.ones(1, 1, dtype=torch.long, device=src.device).fill_(next_word)], dim=0)
        if next_word == eos_id:
            break
    return ys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="artifacts/model.pt")
    parser.add_argument("--vocab_dir", type=str, default="artifacts")
    parser.add_argument("--max_len", type=int, default=64)
    args = parser.parse_args()

    device = get_device()

    src_vocab = Vocab.load(os.path.join(args.vocab_dir, "vocab_src.json"))
    tgt_vocab = Vocab.load(os.path.join(args.vocab_dir, "vocab_tgt.json"))
    config = load_json(os.path.join(args.vocab_dir, "config.json"))

    model = Seq2SeqTransformer(
        num_encoder_layers=config["num_layers"],
        num_decoder_layers=config["num_layers"],
        emb_size=config["emb_size"],
        nhead=config["nhead"],
        src_vocab_size=len(src_vocab.id_to_token),
        tgt_vocab_size=len(tgt_vocab.id_to_token),
        dim_feedforward=config["ff_dim"],
        dropout=config["dropout"],
        pad_id=config["pad_id"],
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    src = torch.tensor(src_vocab.encode(args.text), dtype=torch.long).unsqueeze(1).to(device)
    src_mask = torch.zeros((src.size(0), src.size(0)), dtype=torch.bool).to(device)
    src_padding_mask = (src == src_vocab.pad_id).transpose(0, 1)

    tgt_tokens = greedy_decode(
        model,
        src,
        src_mask,
        max_len=args.max_len,
        start_symbol=tgt_vocab.bos_id,
        eos_id=tgt_vocab.eos_id,
        src_padding_mask=src_padding_mask,
    ).flatten().cpu().tolist()

    print(tgt_vocab.decode(tgt_tokens))


if __name__ == "__main__":
    main()
