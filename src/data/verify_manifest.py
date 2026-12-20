"""Validate a real manifest batch against the shared Member 1 batch contract.

Run from the repository root:
    python -m src.data.verify_manifest --manifest data/train.csv --batch-size 4
"""

import argparse
from pathlib import Path

from torch.utils.data import DataLoader
from transformers import SpeechT5Tokenizer

from config import CONFIG
from src.data.dataset import ASRDataCollator, ArabicASRDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=CONFIG.data_dir / "train.csv")
    parser.add_argument("--model-id", default=CONFIG.model.model_id)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")

    tokenizer = SpeechT5Tokenizer.from_pretrained(args.model_id)
    dataset = ArabicASRDataset(args.manifest, is_train=False, apply_augmentation=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=ASRDataCollator(tokenizer=tokenizer, validate=True),
    )
    batch = next(iter(loader))

    durations = batch["wav_lengths"].tolist()
    print("Real manifest batch passed validate_batch().")
    print(f"manifest: {args.manifest}")
    print(f"batch_size: {len(batch['raw_texts'])}")
    print(f"wav_shape: {tuple(batch['wav'].shape)}")
    print(f"tgt_tokens_shape: {tuple(batch['tgt_tokens'].shape)}")
    print(f"audio_durations_seconds: {[round(n / CONFIG.data.sample_rate, 2) for n in durations]}")
    print(f"dialects: {sorted(set(batch['dialects']))}")


if __name__ == "__main__":
    main()
