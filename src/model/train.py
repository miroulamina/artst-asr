"""
Member 2: PyTorch Training & Validation Loop (Requirement C.3).

Supports two modes:
1. Full fine-tuning on Member 1's CSV manifests (`--train_csv`, `--val_csv`).
2. Day-1 dummy smoke test (`--dummy_smoke_test`) using `make_dummy_batch()` from
   `src/contracts.py` so training can be verified before Member 1's CSVs arrive.

Example (Colab/Kaggle T4 defaults):
    python -m src.model.train --train_csv data/train.csv --val_csv data/val.csv

Example (local 4 GB GPU smoke test):
    python -m src.model.train --dummy_smoke_test --epochs 5 --batch_size 2
"""

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jiwer
import matplotlib
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from config import CONFIG
from src.contracts import (
    ASRBatch,
    make_dummy_batch,
    validate_batch,
    validate_model_output,
)
from src.data.dataset import ASRDataCollator, ArabicASRDataset
from src.data.text import orthographic_normalize_for_wer
from src.model.artst_asr import ArTSTASRModel

# Use non-interactive backend so plotting works on headless machines and Colab.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def make_grad_scaler(use_fp16: bool) -> Any:
    """Create a CUDA GradScaler compatible with PyTorch 2.1+."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_fp16)
    return torch.cuda.amp.GradScaler(enabled=use_fp16)


def autocast_context(use_fp16: bool) -> Any:
    """Return a CUDA autocast context manager compatible with PyTorch 2.1+."""
    if hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=use_fp16)
    return torch.cuda.amp.autocast(enabled=use_fp16)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments with defaults taken from shared `CONFIG`."""
    parser = argparse.ArgumentParser(description="Fine-tune ArTST ASR (Member 2)")
    parser.add_argument("--train_csv", type=Path, default=None, help="Path to training manifest CSV")
    parser.add_argument("--val_csv", type=Path, default=None, help="Path to validation manifest CSV")
    parser.add_argument("--model_id", type=str, default=CONFIG.model.model_id, help="HF model ID or local path")
    parser.add_argument(
        "--save_dir",
        type=Path,
        default=None,
        help="Checkpoint output dir (defaults to checkpoints/best for training, checkpoints/smoke for smoke tests)",
    )
    parser.add_argument("--results_dir", type=Path, default=CONFIG.results_dir, help="Dir for logs & curves")
    parser.add_argument("--epochs", type=int, default=CONFIG.train.num_epochs, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=CONFIG.train.batch_size, help="Micro-batch size per step")
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=CONFIG.train.grad_accum_steps,
        help="Gradient accumulation steps (effective batch = batch_size * grad_accum_steps)",
    )
    parser.add_argument("--lr", type=float, default=CONFIG.train.learning_rate, help="AdamW learning rate")
    parser.add_argument(
        "--freeze_encoder_epochs",
        type=int,
        default=0,
        help="Optional number of initial epochs to freeze the 7-layer CNN speech pre-net",
    )
    parser.add_argument("--seed", type=int, default=CONFIG.train.seed, help="Random seed")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader worker count")
    parser.add_argument("--no_fp16", action="store_true", help="Disable FP16 mixed precision")
    parser.add_argument(
        "--dummy_smoke_test",
        action="store_true",
        help="Run a 4-sample overfit smoke test on synthetic batches (Decision #11)",
    )
    args = parser.parse_args(argv)

    # Prevent accidental runs with no arguments from overwriting a real checkpoint.
    if not args.dummy_smoke_test and args.train_csv is None:
        parser.error("Provide --train_csv for training, or pass --dummy_smoke_test for synthetic testing.")

    # Separate default output directories so smoke tests never overwrite `checkpoints/best`.
    if args.save_dir is None:
        args.save_dir = Path("checkpoints/smoke") if args.dummy_smoke_test else CONFIG.train.save_dir

    return args


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch_to_device(batch: ASRBatch, device: torch.device) -> ASRBatch:
    """Move tensor fields in an `ASRBatch` to `device`, leaving text lists untouched."""
    return {
        "wav": batch["wav"].to(device),
        "wav_mask": batch["wav_mask"].to(device),
        "wav_lengths": batch["wav_lengths"].to(device),
        "tgt_tokens": batch["tgt_tokens"].to(device),
        "tgt_lengths": batch["tgt_lengths"].to(device),
        "raw_texts": batch["raw_texts"],
        "dialects": batch["dialects"],
    }


def _normalize_for_wer(texts: List[str]) -> List[str]:
    """Use Member 1's orthographic normalizer if implemented, otherwise strip whitespace."""
    try:
        return [orthographic_normalize_for_wer(t).strip() for t in texts]
    except NotImplementedError:
        return [t.strip() for t in texts]


def train_one_epoch(
    artst: ArTSTASRModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    scaler: Any,
    device: torch.device,
    grad_accum_steps: int = CONFIG.train.grad_accum_steps,
    max_grad_norm: float = CONFIG.train.max_grad_norm,
    use_fp16: bool = True,
) -> float:
    """Run one training epoch with FP16 mixed precision, gradient accumulation, and clipping."""
    artst.train()
    optimizer.zero_grad()

    total_loss = 0.0
    num_batches = len(dataloader)
    if num_batches == 0:
        return 0.0

    for step, batch in enumerate(tqdm(dataloader, desc="Train", leave=False), start=1):
        # Compute the actual number of batches in the current accumulation window
        # so an incomplete final group at the end of an epoch is scaled accurately.
        window_start = ((step - 1) // grad_accum_steps) * grad_accum_steps
        window_size = min(grad_accum_steps, num_batches - window_start)

        batch = move_batch_to_device(batch, device)

        # Forward pass (uses 16-bit floats on CUDA when use_fp16=True)
        with autocast_context(use_fp16):
            output = artst(batch)
            loss = output["loss"]
            scaled_loss = loss / window_size

        # Accumulate gradients
        scaler.scale(scaled_loss).backward()
        total_loss += float(loss.item())

        # Update weights every `grad_accum_steps` batches (and on the last batch of the epoch)
        should_step = (step % grad_accum_steps == 0) or (step == num_batches)
        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(artst.parameters(), max_grad_norm)

            scale_before = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            # Under FP16, if inf/nan gradients occurred, GradScaler skips the optimizer
            # update and lowers the scale factor — only advance LR when we actually stepped.
            optimizer_stepped = (not scaler.is_enabled()) or (scaler.get_scale() >= scale_before)
            if scheduler is not None and optimizer_stepped:
                scheduler.step()

    return total_loss / num_batches


@torch.no_grad()
def evaluate_epoch(
    artst: ArTSTASRModel,
    dataloader: DataLoader,
    device: torch.device,
    use_fp16: bool = True,
    compute_wer: bool = True,
) -> Tuple[float, Optional[float]]:
    """Compute validation loss and (optionally) greedy-decoded validation WER."""
    artst.eval()

    total_loss = 0.0
    num_batches = len(dataloader)
    if num_batches == 0:
        raise ValueError("Validation loader contains no batches.")

    references: List[str] = []
    hypotheses: List[str] = []

    for batch in tqdm(dataloader, desc="Val", leave=False):
        batch = move_batch_to_device(batch, device)

        with autocast_context(use_fp16):
            output = artst(batch)
            total_loss += float(output["loss"].item())

        if compute_wer:
            # Greedy decoding (num_beams=1) keeps validation fast during training.
            generated_ids = artst.model.generate(
                input_values=batch["wav"],
                attention_mask=batch["wav_mask"],
                num_beams=1,
                max_new_tokens=CONFIG.decode.max_new_tokens,
            )
            preds = artst.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            references.extend(batch["raw_texts"])
            hypotheses.extend(preds)

    avg_loss = total_loss / num_batches

    val_wer: Optional[float] = None
    if compute_wer and references:
        norm_refs = _normalize_for_wer(references)
        norm_hyps = _normalize_for_wer(hypotheses)
        # Filter out any empty reference strings so jiwer.wer cannot divide by zero.
        paired = [(r, h) for r, h in zip(norm_refs, norm_hyps) if r]
        if paired:
            clean_refs, clean_hyps = zip(*paired)
            val_wer = float(jiwer.wer(list(clean_refs), list(clean_hyps)))

    return avg_loss, val_wer


def save_training_curves(history: Dict[str, List[Optional[float]]], results_dir: Path) -> None:
    """Save training metrics JSON and a 2-panel loss + WER curve plot."""
    results_dir.mkdir(parents=True, exist_ok=True)

    history_path = results_dir / "train_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Panel 1: Train & Validation Loss
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    val_points = [
        (e, v) for e, v in zip(epochs, history["val_loss"])
        if v is not None and math.isfinite(v)
    ]
    if val_points:
        val_epochs, val_losses = zip(*val_points)
        axes[0].plot(val_epochs, val_losses, marker="s", label="Val Loss")
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Validation WER
    val_wers = [w for w in history["val_wer"] if w is not None]
    if val_wers:
        wer_epochs = [e for e, w in zip(epochs, history["val_wer"]) if w is not None]
        axes[1].plot(wer_epochs, [w * 100.0 for w in val_wers], marker="o", color="tab:green", label="Val WER (%)")
        axes[1].legend()
    axes[1].set_title("Validation WER per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("WER (%)")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(results_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def run_dummy_smoke_test(args: argparse.Namespace, device: torch.device) -> None:
    """
    Day-1 smoke test (Decision #11): overfit a fixed synthetic batch to verify
    contracts, gradient flow, loss decrease, and `save_pretrained()` handoff.
    """
    print(f"[Smoke Test] Loading model '{args.model_id}' on {device}...")
    artst = ArTSTASRModel(args.model_id).to(device)
    vocab_size = artst.model.config.vocab_size

    batch = make_dummy_batch(
        batch_size=min(args.batch_size, 4),
        t_wav=CONFIG.data.sample_rate * 2,
        tgt_len=16,
        vocab_size=vocab_size,
    )
    validate_batch(batch)
    batch = move_batch_to_device(batch, device)

    use_fp16 = (not args.no_fp16) and CONFIG.train.fp16 and device.type == "cuda"
    optimizer = AdamW(
        artst.parameters(),
        lr=args.lr,
        betas=CONFIG.train.adam_betas,
        weight_decay=CONFIG.train.weight_decay,
    )
    scaler = make_grad_scaler(use_fp16)

    losses: List[float] = []
    artst.train()
    for step in range(1, args.epochs + 1):
        optimizer.zero_grad()
        with autocast_context(use_fp16):
            output = artst(batch)
            loss = output["loss"]

        if step == 1:
            validate_model_output(
                output,
                batch_size=batch["wav"].shape[0],
                tgt_len=batch["tgt_tokens"].shape[1],
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(artst.parameters(), CONFIG.train.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        loss_val = float(loss.item())
        losses.append(loss_val)
        print(f"[Smoke Test] Step {step}/{args.epochs} — loss: {loss_val:.4f}")

    artst.save_pretrained(args.save_dir)
    print(f"[Smoke Test] Saved checkpoint to {args.save_dir}")
    print(f"[Smoke Test] Loss went from {losses[0]:.4f} -> {losses[-1]:.4f}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (not args.no_fp16) and CONFIG.train.fp16 and device.type == "cuda"

    if args.dummy_smoke_test:
        run_dummy_smoke_test(args, device)
        return

    # Check the manifests before downloading weights or allocating model memory.
    train_dataset = ArabicASRDataset(args.train_csv, is_train=True, apply_augmentation=True)
    val_dataset = None
    if args.val_csv is not None:
        val_dataset = ArabicASRDataset(args.val_csv, is_train=False, apply_augmentation=False)
        if len(val_dataset) == 0:
            raise ValueError(f"Validation dataset is empty. Check the validation CSV at {args.val_csv}")

    print(f"Loading model '{args.model_id}' on {device} (fp16={use_fp16})...")
    artst = ArTSTASRModel(args.model_id).to(device)

    collator = ASRDataCollator(tokenizer=artst.tokenizer, validate=False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
    )

    val_loader: Optional[DataLoader] = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collator,
        )

    # Configure AdamW and linear warmup + decay LR schedule
    optimizer = AdamW(
        artst.parameters(),
        lr=args.lr,
        betas=CONFIG.train.adam_betas,
        weight_decay=CONFIG.train.weight_decay,
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum_steps))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * CONFIG.train.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = make_grad_scaler(use_fp16)

    history: Dict[str, List[Optional[float]]] = {
        "train_loss": [],
        "val_loss": [],
        "val_wer": [],
    }
    best_metric = float("inf")

    for epoch in range(1, args.epochs + 1):
        # Optional CNN encoder freeze during early warmup epochs
        if args.freeze_encoder_epochs > 0:
            if epoch == 1:
                artst.freeze_feature_encoder()
                print(f"Epoch {epoch}: Froze 7-layer CNN feature encoder.")
            elif epoch == args.freeze_encoder_epochs + 1:
                artst.unfreeze_all()
                print(f"Epoch {epoch}: Unfroze all model parameters.")

        train_loss = train_one_epoch(
            artst=artst,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            grad_accum_steps=args.grad_accum_steps,
            max_grad_norm=CONFIG.train.max_grad_norm,
            use_fp16=use_fp16,
        )

        val_loss: Optional[float] = None
        val_wer: Optional[float] = None
        if val_loader is not None:
            val_loss, val_wer = evaluate_epoch(
                artst=artst,
                dataloader=val_loader,
                device=device,
                use_fp16=use_fp16,
                compute_wer=True,
            )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_wer"].append(val_wer)

        # Print epoch summary
        msg = f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f}"
        if val_loss is not None:
            msg += f" | val_loss={val_loss:.4f}"
        if val_wer is not None:
            msg += f" | val_wer={val_wer * 100:.2f}%"
        print(msg)

        # Save best checkpoint (prefer validation WER, else finite validation loss, else train loss)
        if val_wer is not None and math.isfinite(val_wer):
            current_metric = val_wer
        elif val_loss is not None:
            current_metric = val_loss
        else:
            current_metric = train_loss

        if math.isfinite(current_metric) and current_metric < best_metric:
            best_metric = current_metric
            artst.save_pretrained(args.save_dir)
            print(f"  -> New best checkpoint saved to {args.save_dir} (metric={best_metric:.4f})")

    save_training_curves(history, args.results_dir)
    print(f"Training complete. Curves saved to {args.results_dir / 'training_curves.png'}")


if __name__ == "__main__":
    main()
