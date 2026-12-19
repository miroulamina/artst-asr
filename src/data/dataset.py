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
        self.df = pd.read_csv(manifest_csv)
        required_cols = {"audio_path", "text"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Manifest {manifest_csv} missing columns: {missing}")
        if "dialect" not in self.df.columns:
            self.df["dialect"] = "MSA"

        self.is_train = is_train
        self.apply_augmentation = apply_augmentation and is_train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        wav = load_audio_16k(row["audio_path"])
        # Clip extreme audio to CONFIG.data.max_audio_samples (40s)
        if wav.numel() > CONFIG.data.max_audio_samples:
            wav = wav[: CONFIG.data.max_audio_samples]
        if self.apply_augmentation:
            wav = augment_waveform(wav)
        wav = normalize_waveform(wav)

        clean_text = normalize_arabic_text(str(row["text"]))
        return {
            "wav": wav,
            "raw_text": clean_text,
            "dialect": str(row["dialect"]),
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
        wavs = [f["wav"] for f in features]
        raw_texts = [f["raw_text"] for f in features]
        dialects = [f["dialect"] for f in features]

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
        tgt_lengths = (tgt_tokens != pad_id).sum(dim=1).to(torch.long)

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
