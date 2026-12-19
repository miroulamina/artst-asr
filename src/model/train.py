"""
Member 2: PyTorch Training & Validation Loop (Requirement C.3).

TODO (Member 2):
1. Parse CLI arguments (`--train_csv`, `--val_csv`, `--model_id`, `--save_dir`, `--epochs`, `--batch_size`, `--lr`).
2. Build `ArTSTASRModel`, `ArabicASRDataset`, `ASRDataCollator`, and PyTorch `DataLoader`s.
   (Start by testing on `make_dummy_batch()` from `src/contracts.py` before Member 1's CSVs arrive.)
3. Configure AdamW (`lr=6e-5`, `betas=(0.9, 0.98)`, `weight_decay=0.01`), linear warmup LR scheduler,
   FP16 mixed precision (`torch.cuda.amp`), gradient accumulation, and gradient clipping.
4. Track train loss, validation loss, and validation WER per epoch; plot loss/WER curves.
5. Save the best checkpoint via `artst.save_pretrained("checkpoints/best")`.
"""


def main() -> None:
    raise NotImplementedError("TODO (Member 2): Implement training and validation loop")


if __name__ == "__main__":
    main()
