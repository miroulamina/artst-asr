"""
Member 1: PyTorch Dataset & DataCollator implementing Decision #8A (`ASRBatch`).

Expected CSV manifest columns:
    audio_path,text,dialect

TODO (Member 1):
1. `ArabicASRDataset`:
   - Read manifest CSV (default `dialect` to "MSA" if missing).
   - Load 16 kHz audio via `load_audio_16k`, clip/filter > 40s (`CONFIG.data.max_audio_samples`).
   - Apply `augment_waveform` when `is_train=True` and normalize.
   - Clean text using `normalize_arabic_text`.
2. `ASRDataCollator`:
   - Right-pad waveforms to max batch length (`wav`: float32 [B, T_wav]).
   - Build `wav_mask` using Decision #7B (LongTensor: 1 = valid, 0 = padded).
   - Tokenize `raw_texts` with `SpeechT5Tokenizer` (`tgt_tokens`, `tgt_lengths`).
   - Return exact `ASRBatch` dict and verify with `validate_batch(batch)`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from torch.utils.data import Dataset

from src.contracts import ASRBatch


class ArabicASRDataset(Dataset):
    """Loads 16 kHz audio and cleaned Arabic transcripts from a CSV manifest."""

    def __init__(
        self,
        manifest_csv: Path,
        is_train: bool = True,
        apply_augmentation: bool = True,
    ):
        raise NotImplementedError("TODO (Member 1): Implement ArabicASRDataset.__init__")

    def __len__(self) -> int:
        raise NotImplementedError("TODO (Member 1): Implement ArabicASRDataset.__len__")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raise NotImplementedError("TODO (Member 1): Implement ArabicASRDataset.__getitem__")


@dataclass
class ASRDataCollator:
    """Collates samples into the frozen Decision #8A `ASRBatch` schema."""

    tokenizer: Any  # SpeechT5Tokenizer from MBZUAI/artst_asr
    validate: bool = False

    def __call__(self, features: List[Dict[str, Any]]) -> ASRBatch:
        raise NotImplementedError("TODO (Member 1): Implement ASRDataCollator.__call__")
