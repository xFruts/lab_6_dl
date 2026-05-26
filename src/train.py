import argparse
import os
from typing import List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import Vocab, read_tsv, TranslationDataset, collate_batch
from .model import Seq2SeqTransformer
from .utils import create_mask, get_device, save_json, set_seed


def load_pairs(data_dir: str) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    train_path = os.path.join(data_dir, "ru_mdf_train.tsv")
    valid_path = os.path.join(data_dir, "ru_mdf_valid.tsv")
    train_pairs = read_tsv(train_path)
    valid_pairs = read_tsv(valid_path)
    return train_pairs, valid_pairs


def build_vocabs(train_pairs: List[Tuple[str, str]]) -> Tuple[Vocab, Vocab]:
    src_texts = [p[0] for p in train_pairs]
    tgt_texts = [p[1] for p in train_pairs]
    src_vocab = Vocab.build(src_texts)
    tgt_vocab = Vocab.build(tgt_texts)
    return src_vocab, tgt_vocab


def evaluate(model, data_loader, criterion, pad_id, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for src, tgt in data_loader:
            src = src.to(device)
            tgt = tgt.to(device)
            tgt_input = tgt[:-1, :]
            src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_mask(src, tgt_input, pad_id)
            logits = model(
                src,
                tgt_input,
                src_mask.to(device),
                tgt_mask.to(device),
                src_padding_mask.to(device),
                tgt_padding_mask.to(device),
                src_padding_mask.to(device),
            )
            tgt_out = tgt[1:, :]
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            total_loss += loss.item()
    return total_loss / max(len(data_loader), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="artifacts")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--emb_size", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--ff_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()

    train_pairs, valid_pairs = load_pairs(args.data_dir)
    src_vocab, tgt_vocab = build_vocabs(train_pairs)

    train_dataset = TranslationDataset(train_pairs, src_vocab, tgt_vocab)
    valid_dataset = TranslationDataset(valid_pairs, src_vocab, tgt_vocab)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, src_vocab.pad_id),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, src_vocab.pad_id),
    )

    model = Seq2SeqTransformer(
        num_encoder_layers=args.num_layers,
        num_decoder_layers=args.num_layers,
        emb_size=args.emb_size,
        nhead=args.nhead,
        src_vocab_size=len(src_vocab.id_to_token),
        tgt_vocab_size=len(tgt_vocab.id_to_token),
        dim_feedforward=args.ff_dim,
        dropout=args.dropout,
        pad_id=src_vocab.pad_id,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=src_vocab.pad_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    os.makedirs(args.out_dir, exist_ok=True)
    src_vocab.save(os.path.join(args.out_dir, "vocab_src.json"))
    tgt_vocab.save(os.path.join(args.out_dir, "vocab_tgt.json"))
    save_json(
        os.path.join(args.out_dir, "config.json"),
        {
            "emb_size": args.emb_size,
            "nhead": args.nhead,
            "ff_dim": args.ff_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "pad_id": src_vocab.pad_id,
        },
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for src, tgt in train_loader:
            src = src.to(device)
            tgt = tgt.to(device)
            tgt_input = tgt[:-1, :]
            src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_mask(src, tgt_input, src_vocab.pad_id)
            logits = model(
                src,
                tgt_input,
                src_mask.to(device),
                tgt_mask.to(device),
                src_padding_mask.to(device),
                tgt_padding_mask.to(device),
                src_padding_mask.to(device),
            )
            tgt_out = tgt[1:, :]
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_loss = total_loss / max(len(train_loader), 1)
        valid_loss = evaluate(model, valid_loader, criterion, src_vocab.pad_id, device)
        print(f"epoch {epoch}: train_loss={train_loss:.4f} valid_loss={valid_loss:.4f}")

    model_path = os.path.join(args.out_dir, "model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"saved: {model_path}")


if __name__ == "__main__":
    main()

