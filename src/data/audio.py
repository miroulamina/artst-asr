"""
Member 1: Audio loading, 16 kHz resampling, normalization, and augmentation.

TODO (Member 1):
1. `load_audio_16k`: Load any audio file (.wav, .mp3, .flac, .webm) as a 1D float32
   mono waveform at 16,000 Hz (tip: use `soundfile` + `ffmpeg` fallback for .webm/.mp3).
2. `normalize_waveform`: Zero-mean, unit-variance normalization (or DC removal + scaling).
3. `augment_waveform`: Training-only ASR augmentations (random gain, Gaussian noise,
   optional speed perturbation / time masking).
4. `compute_log_mel`: Optional 80-dim log-mel spectrogram (n_fft=1024, hop=256, 80-7600 Hz).
"""

from pathlib import Path
from typing import Union

import torch

from config import CONFIG


def load_audio_16k(
    path: Union[str, Path],
    target_sr: int = CONFIG.data.sample_rate,
) -> torch.Tensor:
    """Load an audio file as a 1D mono FloatTensor [T_wav] at 16 kHz."""
    raise NotImplementedError("TODO (Member 1): Implement load_audio_16k")


def normalize_waveform(wav: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize a 1D waveform tensor."""
    raise NotImplementedError("TODO (Member 1): Implement normalize_waveform")


def augment_waveform(
    wav: torch.Tensor,
    sample_rate: int = CONFIG.data.sample_rate,
) -> torch.Tensor:
    """Apply training-time audio augmentations to a 1D waveform tensor."""
    raise NotImplementedError("TODO (Member 1): Implement augment_waveform")


def compute_log_mel(
    wav: torch.Tensor,
    sample_rate: int = CONFIG.data.sample_rate,
) -> torch.Tensor:
    """Compute an 80-dim log-mel spectrogram [T_mel, 80]."""
    raise NotImplementedError("TODO (Member 1): Implement compute_log_mel")
