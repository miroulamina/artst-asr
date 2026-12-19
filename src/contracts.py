"""
Shared interface contracts & mock helpers for parallel development.

Member 1 produces batches validated by `validate_batch`.
Member 2 consumes those batches and returns dicts validated by `validate_model_output`.
Member 3 consumes checkpoints (`save_pretrained`) + batches for decoding/evaluation.
"""

from typing import Any, Dict, List, Optional, TypedDict

import torch

from config import CONFIG


class ASRBatch(TypedDict):
    """Decision #8A: Core ASR Batch Dictionary Schema (Member 1 -> Members 2 & 3)."""

    wav: torch.Tensor          # FloatTensor [B, T_wav], 16 kHz mono
    wav_mask: torch.Tensor     # LongTensor  [B, T_wav], 1 = valid, 0 = padded (Decision #7B)
    wav_lengths: torch.Tensor  # LongTensor  [B], unpadded sample counts
    tgt_tokens: torch.Tensor   # LongTensor  [B, L_tgt], token IDs padded with pad_token_id (or -100 for labels)
    tgt_lengths: torch.Tensor  # LongTensor  [B], unpadded target token counts
    raw_texts: List[str]       # Length B, cleaned Arabic strings for WER/CER
    dialects: List[str]        # Length B, dialect label per utterance (e.g., "MSA", "CA", "EGY")


class ASRModelOutput(TypedDict, total=False):
    """Decision #9A: Core ASR Model Output Schema (Member 2 -> Member 3)."""

    decoder_logits: torch.Tensor           # FloatTensor [B, L_tgt, vocab_size]
    enc_lengths: torch.Tensor              # LongTensor  [B], downsampled encoder lengths
    loss: Optional[torch.Tensor]           # Scalar FloatTensor (when tgt_tokens provided)
    ctc_logits: Optional[torch.Tensor]     # Optional [B, T_enc, vocab_size]; None under Decision #6B


REQUIRED_BATCH_KEYS = (
    "wav",
    "wav_mask",
    "wav_lengths",
    "tgt_tokens",
    "tgt_lengths",
    "raw_texts",
    "dialects",
)

REQUIRED_OUTPUT_KEYS = (
    "decoder_logits",
    "enc_lengths",
)


def validate_batch(batch: Dict[str, Any]) -> None:
    """Assert that a batch produced by Member 1 strictly matches the team contract."""
    missing = [k for k in REQUIRED_BATCH_KEYS if k not in batch]
    if missing:
        raise KeyError(f"Batch missing required keys: {missing}")

    wav = batch["wav"]
    wav_mask = batch["wav_mask"]
    wav_lengths = batch["wav_lengths"]
    tgt_tokens = batch["tgt_tokens"]
    tgt_lengths = batch["tgt_lengths"]
    raw_texts = batch["raw_texts"]
    dialects = batch["dialects"]

    assert isinstance(wav, torch.Tensor) and wav.dtype == torch.float32, (
        f"wav must be float32 Tensor, got {type(wav)} / {getattr(wav, 'dtype', None)}"
    )
    assert wav.ndim == 2, f"wav must have shape [B, T_wav], got {tuple(wav.shape)}"
    bsz, t_wav = wav.shape

    # Decision #7B: HF mask style (LongTensor, 1=valid, 0=pad)
    assert isinstance(wav_mask, torch.Tensor) and wav_mask.dtype == torch.long, (
        f"wav_mask must be LongTensor (Decision #7B), got {getattr(wav_mask, 'dtype', None)}"
    )
    assert wav_mask.shape == (bsz, t_wav), f"wav_mask shape {tuple(wav_mask.shape)} != {(bsz, t_wav)}"
    unique_vals = set(wav_mask.unique().tolist())
    assert unique_vals.issubset({0, 1}), f"wav_mask must contain only 0 and 1, got {unique_vals}"

    assert isinstance(wav_lengths, torch.Tensor) and wav_lengths.dtype == torch.long
    assert wav_lengths.shape == (bsz,), f"wav_lengths shape {tuple(wav_lengths.shape)} != {(bsz,)}"
    assert int(wav_lengths.max()) <= t_wav and int(wav_lengths.min()) > 0

    assert isinstance(tgt_tokens, torch.Tensor) and tgt_tokens.dtype == torch.long
    assert tgt_tokens.ndim == 2 and tgt_tokens.shape[0] == bsz
    assert isinstance(tgt_lengths, torch.Tensor) and tgt_lengths.dtype == torch.long
    assert tgt_lengths.shape == (bsz,)

    assert isinstance(raw_texts, list) and len(raw_texts) == bsz and all(isinstance(s, str) for s in raw_texts)
    assert isinstance(dialects, list) and len(dialects) == bsz and all(isinstance(s, str) for s in dialects)


def validate_model_output(output: Dict[str, Any], batch_size: int, tgt_len: Optional[int] = None) -> None:
    """Assert that a model forward() output from Member 2 strictly matches the team contract."""
    missing = [k for k in REQUIRED_OUTPUT_KEYS if k not in output]
    if missing:
        raise KeyError(f"Model output missing required keys: {missing}")

    logits = output["decoder_logits"]
    enc_lengths = output["enc_lengths"]

    assert isinstance(logits, torch.Tensor) and logits.ndim == 3, (
        f"decoder_logits must be [B, L, V], got {getattr(logits, 'shape', None)}"
    )
    assert logits.shape[0] == batch_size, f"Expected batch size {batch_size}, got {logits.shape[0]}"
    if tgt_len is not None:
        assert logits.shape[1] == tgt_len, f"Expected tgt_len {tgt_len}, got {logits.shape[1]}"

    assert isinstance(enc_lengths, torch.Tensor) and enc_lengths.dtype == torch.long
    assert enc_lengths.shape == (batch_size,)

    if "loss" in output and output["loss"] is not None:
        assert isinstance(output["loss"], torch.Tensor) and output["loss"].ndim == 0


def make_dummy_batch(
    batch_size: int = 2,
    t_wav: int = 16000 * 2,
    tgt_len: int = 20,
    vocab_size: int = 130,
) -> ASRBatch:
    """Generate a synthetic contract-compliant batch so Members 2 & 3 can test on Hour 1."""
    wav = torch.randn(batch_size, t_wav, dtype=torch.float32)
    wav_lengths = torch.tensor([t_wav, max(1600, t_wav - 3200)][:batch_size], dtype=torch.long)
    if batch_size > 2:
        wav_lengths = torch.randint(t_wav // 2, t_wav + 1, (batch_size,), dtype=torch.long)

    wav_mask = torch.zeros(batch_size, t_wav, dtype=torch.long)
    for i, length in enumerate(wav_lengths.tolist()):
        wav_mask[i, :length] = CONFIG.model.mask_valid_value

    tgt_tokens = torch.full((batch_size, tgt_len), CONFIG.model.pad_token_id, dtype=torch.long)
    tgt_lengths = torch.randint(max(3, tgt_len // 2), tgt_len + 1, (batch_size,), dtype=torch.long)
    for i, length in enumerate(tgt_lengths.tolist()):
        tgt_tokens[i, 0] = CONFIG.model.bos_token_id
        if length > 2:
            tgt_tokens[i, 1 : length - 1] = torch.randint(4, vocab_size, (length - 2,))
        tgt_tokens[i, length - 1] = CONFIG.model.eos_token_id

    return {
        "wav": wav,
        "wav_mask": wav_mask,
        "wav_lengths": wav_lengths,
        "tgt_tokens": tgt_tokens,
        "tgt_lengths": tgt_lengths,
        "raw_texts": ["مرحبا بكم في اختبار النظام" for _ in range(batch_size)],
        "dialects": ["MSA" for _ in range(batch_size)],
    }


class DummyArTSTModel(torch.nn.Module):
    """Tiny mock model matching Member 2's forward() contract for fast unit tests."""

    def __init__(self, vocab_size: int = 130):
        super().__init__()
        self.vocab_size = vocab_size
        self.proj = torch.nn.Linear(1, vocab_size)

    def forward(self, batch: ASRBatch) -> ASRModelOutput:
        bsz, tgt_len = batch["tgt_tokens"].shape
        wav_mean = batch["wav"].mean(dim=1, keepdim=True)  # [B, 1]
        base = self.proj(wav_mean).unsqueeze(1).expand(bsz, tgt_len, self.vocab_size)
        enc_lengths = torch.clamp(batch["wav_lengths"] // CONFIG.model.downsample_factor, min=1)
        labels = batch["tgt_tokens"].masked_fill(
            batch["tgt_tokens"] == CONFIG.model.pad_token_id,
            CONFIG.model.label_ignore_index,
        )
        loss = torch.nn.functional.cross_entropy(
            base.reshape(-1, self.vocab_size),
            labels.reshape(-1),
            ignore_index=CONFIG.model.label_ignore_index,
        )
        return {
            "decoder_logits": base,
            "enc_lengths": enc_lengths,
            "loss": loss,
            "ctc_logits": None,
        }
