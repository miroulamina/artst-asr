"""
Member 2: PyTorch Training & Validation Loop (Requirement C.3).

Usage:
    python -m src.model.train --train_csv data/train.csv --val_csv data/val.csv
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from config import CONFIG
from src.data.dataset import ASRDataCollator, ArabicASRDataset
from src.model.artst_asr import ArTSTASRModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ArTST for Arabic ASR")
    parser.add_argument("--train_csv", type=Path, required=True)
    parser.add_argument("--val_csv", type=Path, required=True)
    parser.add_argument("--model_id", type=str, default=CONFIG.model.model_id)
    parser.add_argument("--save_dir", type=Path, default=CONFIG.train.save_dir)
    parser.add_argument("--epochs", type=int, default=CONFIG.train.num_epochs)
    parser.add_argument("--batch_size", type=int, default=CONFIG.train.batch_size)
    parser.add_argument("--lr", type=float, default=CONFIG.train.learning_rate)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    artst = ArTSTASRModel(args.model_id).to(device)
    collator = ASRDataCollator(tokenizer=artst.tokenizer)

    train_loader = DataLoader(
        ArabicASRDataset(args.train_csv, is_train=True),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        ArabicASRDataset(args.val_csv, is_train=False),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    optimizer = torch.optim.AdamW(
        artst.parameters(),
        lr=args.lr,
        betas=CONFIG.train.adam_betas,
        weight_decay=CONFIG.train.weight_decay,
    )
    total_steps = max(1, len(train_loader) * args.epochs // CONFIG.train.grad_accum_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * CONFIG.train.warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=CONFIG.train.fp16 and device.type == "cuda")

    best_val_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        artst.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            batch_gpu = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
            }
            with torch.cuda.amp.autocast(enabled=CONFIG.train.fp16 and device.type == "cuda"):
                out = artst(batch_gpu)
                loss = out["loss"] / CONFIG.train.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += out["loss"].item()

            if step % CONFIG.train.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(artst.parameters(), CONFIG.train.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        # Validation pass (Member 2 TODO: add validation WER logging & curve plotting)
        artst.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch_gpu = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
                }
                val_loss += artst(batch_gpu)["loss"].item()
        val_loss /= max(1, len(val_loader))
        train_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            artst.save_pretrained(args.save_dir)
            print(f"Saved new best checkpoint to {args.save_dir}")


if __name__ == "__main__":
    main()
