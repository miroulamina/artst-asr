"""
Member 1: Audio loading, 16 kHz resampling, normalization, and augmentation.
"""

from pathlib import Path
from typing import Tuple, Union

import torch

from config import CONFIG


def load_audio_16k(path: Union[str, Path], target_sr: int = CONFIG.data.sample_rate) -> torch.Tensor:
    """
    Load any audio file (.wav, .mp3, .flac, .webm) as mono float32 waveform at 16 kHz.

    Returns:
        1D FloatTensor [T_wav]
    """
    import librosa

    wav, _ = librosa.load(str(path), sr=target_sr, mono=True)
    return torch.tensor(wav, dtype=torch.float32)


def normalize_waveform(wav: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-mean unit-variance waveform normalization (matches SpeechT5FeatureExtractor)."""
    mean = wav.mean()
    std = wav.std().clamp(min=eps)
    return (wav - mean) / std


def augment_waveform(
    wav: torch.Tensor,
    sample_rate: int = CONFIG.data.sample_rate,
    noise_prob: float = 0.3,
    gain_prob: float = 0.3,
) -> torch.Tensor:
    """
    Member 1 TODO: Add lightweight ASR data augmentation (random gain, additive Gaussian
    noise, optional speed perturbation / time masking).
    """
    out = wav.clone()
    if torch.rand(1).item() < gain_prob:
        gain = 0.8 + 0.4 * torch.rand(1).item()
        out = out * gain
    if torch.rand(1).item() < noise_prob:
        noise_level = 0.002 + 0.008 * torch.rand(1).item()
        out = out + noise_level * torch.randn_like(out)
    return out


def compute_log_mel(wav: torch.Tensor, sample_rate: int = CONFIG.data.sample_rate) -> torch.Tensor:
    """Optional 80-dim log-mel spectrogram for feature inspection / UI visualization."""
    import librosa
    import numpy as np

    mel = librosa.feature.melspectrogram(
        y=wav.cpu().numpy(),
        sr=sample_rate,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mels=CONFIG.data.mel_dim,
        fmin=80,
        fmax=7600,
    )
    return torch.tensor(np.log(np.clip(mel, a_min=1e-5, a_max=None)).T, dtype=torch.float32)
