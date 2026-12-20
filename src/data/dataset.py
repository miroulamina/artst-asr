"""
Member 1: PyTorch Dataset & DataCollator implementing Decision #8A (Core ASR Batch Schema).

Manifest CSV columns expected:
    audio_path,text,dialect
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset

from config import CONFIG
from src.contracts import ASRBatch, validate_batch
from src.data.audio import augment_waveform, load_audio_16k, normalize_waveform
from src.data.text import normalize_arabic_text


class ArabicASRDataset(Dataset):
    """Loads audio + cleaned Arabic transcripts from a CSV manifest."""

    def __init__(
        self,
        manifest_csv: Path,
        is_train: bool = True,
        apply_augmentation: bool = True,
    ):
        self.manifest_path = Path(manifest_csv).expanduser().resolve()
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest CSV does not exist: {self.manifest_path}")
        self.df = pd.read_csv(self.manifest_path)
        required_cols = {"audio_path", "text"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Manifest {self.manifest_path} missing columns: {sorted(missing)}")
        if self.df.empty:
            raise ValueError(f"Manifest {self.manifest_path} contains no examples")
        if "dialect" not in self.df.columns:
            self.df["dialect"] = "MSA"

        self.is_train = is_train
        self.apply_augmentation = apply_augmentation and is_train

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_audio_path(self, value: Any) -> Path:
        if pd.isna(value) or not str(value).strip():
            raise ValueError(f"Empty audio_path in {self.manifest_path}")
        path = Path(str(value)).expanduser()
        if path.is_absolute():
            return path

        # Manifests in this project usually store paths relative to the repo
        # root. Also accept paths relative to the manifest for portability.
        candidates = (
            path.resolve(),
            (self.manifest_path.parent / path).resolve(),
            (self.manifest_path.parent.parent / path).resolve(),
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        audio_path = self._resolve_audio_path(row["audio_path"])
        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file for manifest row {idx} was not found: {audio_path}"
            )
        wav = load_audio_16k(audio_path)
        duration = wav.numel() / CONFIG.data.sample_rate
        if duration < CONFIG.data.min_audio_duration_sec:
            raise ValueError(
                f"Audio row {idx} is too short ({duration:.3f}s); minimum is "
                f"{CONFIG.data.min_audio_duration_sec:.3f}s"
            )
        # The preparation command filters these; retain a defensive cap for
        # manually authored manifests and stale data.
        if wav.numel() > CONFIG.data.max_audio_samples:
            wav = wav[: CONFIG.data.max_audio_samples]
        wav = normalize_waveform(wav)
        if self.apply_augmentation:
            wav = augment_waveform(wav)
            if wav.numel() > CONFIG.data.max_audio_samples:
                wav = wav[: CONFIG.data.max_audio_samples]

        if pd.isna(row["text"]):
            raise ValueError(f"Transcript for manifest row {idx} is missing")
        clean_text = normalize_arabic_text(str(row["text"]))
        if not clean_text:
            raise ValueError(f"Transcript for manifest row {idx} is empty after normalization")
        dialect = row["dialect"]
        if pd.isna(dialect) or not str(dialect).strip():
            dialect = "MSA"
        return {
            "wav": wav,
            "raw_text": clean_text,
            "dialect": str(dialect).strip(),
        }


@dataclass
class ASRDataCollator:
    """
    Pads waveforms & tokenizes Arabic text into the exact Decision #8A ASRBatch schema.
    Uses Decision #7B mask convention: LongTensor, 1 = valid, 0 = padded.
    """

    tokenizer: Any  # SpeechT5Tokenizer from MBZUAI/artst_asr
    validate: bool = False

    def __call__(self, features: List[Dict[str, Any]]) -> ASRBatch:
        if not features:
            raise ValueError("ASRDataCollator cannot collate an empty feature list")
        wavs = [f["wav"] for f in features]
        raw_texts = [f["raw_text"] for f in features]
        dialects = [f["dialect"] for f in features]

        for index, wav in enumerate(wavs):
            if not isinstance(wav, torch.Tensor) or wav.ndim != 1 or wav.numel() == 0:
                raise ValueError(
                    f"Feature {index} wav must be a non-empty 1-D tensor; "
                    f"got {type(wav).__name__} with shape {getattr(wav, 'shape', None)}"
                )
            if not torch.isfinite(wav).all():
                raise ValueError(f"Feature {index} wav contains NaN or infinite values")
        if any(not isinstance(text, str) or not text.strip() for text in raw_texts):
            raise ValueError("Every feature must have a non-empty cleaned raw_text")
        if any(not isinstance(dialect, str) or not dialect.strip() for dialect in dialects):
            raise ValueError("Every feature must have a non-empty dialect label")

        wav_lengths = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
        max_wav_len = int(wav_lengths.max().item())

        bsz = len(wavs)
        wav_padded = torch.zeros(bsz, max_wav_len, dtype=torch.float32)
        wav_mask = torch.full((bsz, max_wav_len), CONFIG.model.mask_pad_value, dtype=torch.long)
        for i, w in enumerate(wavs):
            wav_padded[i, : w.numel()] = w
            wav_mask[i, : w.numel()] = CONFIG.model.mask_valid_value

        tokenized = self.tokenizer(
            text_target=raw_texts,
            padding=True,
            truncation=True,
            max_length=CONFIG.data.max_text_length,
            return_tensors="pt",
        )
        tgt_tokens = tokenized["input_ids"].to(torch.long)
        pad_id = getattr(self.tokenizer, "pad_token_id", CONFIG.model.pad_token_id)
        if pad_id is None:
            raise ValueError("Tokenizer must define pad_token_id for padded target batches")
        tgt_lengths = (tgt_tokens != pad_id).sum(dim=1).to(torch.long)
        if torch.any(tgt_lengths == 0):
            raise ValueError("Tokenizer produced an empty target sequence")

        batch: ASRBatch = {
            "wav": wav_padded,
            "wav_mask": wav_mask,
            "wav_lengths": wav_lengths,
            "tgt_tokens": tgt_tokens,
            "tgt_lengths": tgt_lengths,
            "raw_texts": raw_texts,
            "dialects": dialects,
        }
        if self.validate:
            validate_batch(batch)
        return batch
