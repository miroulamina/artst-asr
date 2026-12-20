"""
Member 1: Audio loading, 16 kHz resampling, normalization, and augmentation.
"""

from pathlib import Path
from typing import Union

import torch

from config import CONFIG


def load_audio_16k(path: Union[str, Path], target_sr: int = CONFIG.data.sample_rate) -> torch.Tensor:
    """
    Load any audio file (.wav, .mp3, .flac, .webm) as mono float32 waveform at 16 kHz.

    Returns:
        1D FloatTensor [T_wav]
    """
    if target_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {target_sr}")

    import librosa

    try:
        wav, sample_rate = librosa.load(str(path), sr=target_sr, mono=True, dtype="float32")
    except Exception as exc:
        raise RuntimeError(f"Could not decode audio file {path!s}: {exc}") from exc

    if sample_rate != target_sr:  # librosa resamples when sr is provided; keep the invariant explicit.
        raise RuntimeError(
            f"Audio loader returned {sample_rate} Hz for {path!s}; expected {target_sr} Hz"
        )
    if wav.ndim != 1 or wav.size == 0:
        raise ValueError(f"Audio file {path!s} contains no mono samples")
    return torch.from_numpy(wav).to(dtype=torch.float32)


def normalize_waveform(wav: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Return a finite, zero-mean, unit-variance 1-D waveform.

    Constant or near-silent audio is centered and divided by ``eps`` rather than
    producing NaNs. Population standard deviation is used so even a one-sample
    input has defined behavior.
    """
    if not isinstance(wav, torch.Tensor):
        raise TypeError(f"wav must be a torch.Tensor, got {type(wav).__name__}")
    if wav.ndim != 1:
        raise ValueError(f"wav must be 1-D mono audio, got shape {tuple(wav.shape)}")
    if wav.numel() == 0:
        raise ValueError("wav must contain at least one sample")
    wav = wav.to(dtype=torch.float32)
    if not torch.isfinite(wav).all():
        raise ValueError("wav contains NaN or infinite samples")

    centered = wav - wav.mean()
    std = centered.std(unbiased=False).clamp(min=eps)
    return centered / std


def augment_waveform(
    wav: torch.Tensor,
    sample_rate: int = CONFIG.data.sample_rate,
    noise_prob: float = 0.3,
    gain_prob: float = 0.3,
    speed_prob: float = 0.1,
) -> torch.Tensor:
    """Apply light, label-preserving waveform augmentation for training only.

    The caller should normalize the clean waveform before augmentation. Gain is
    therefore applied after normalization (and is not canceled by a subsequent
    per-clip standardization). Speed perturbation uses linear interpolation and
    changes the sample count while keeping the declared sample rate unchanged.
    """
    if wav.ndim != 1 or wav.numel() == 0:
        raise ValueError("augmentation expects a non-empty 1-D mono waveform")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    for name, probability in (
        ("noise_prob", noise_prob),
        ("gain_prob", gain_prob),
        ("speed_prob", speed_prob),
    ):
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {probability}")

    out = wav.clone()
    if out.numel() > 1 and torch.rand(1).item() < speed_prob:
        speed = 0.9 + 0.2 * torch.rand(1).item()
        new_length = max(1, round(out.numel() / speed))
        out = torch.nn.functional.interpolate(
            out.reshape(1, 1, -1), size=new_length, mode="linear", align_corners=False
        ).reshape(-1)
    if torch.rand(1).item() < gain_prob:
        gain = 0.8 + 0.4 * torch.rand(1).item()
        out = out * gain
    if torch.rand(1).item() < noise_prob:
        # Sample a moderate SNR so the noise remains useful across normalized
        # and naturally quiet recordings.
        snr_db = 15.0 + 15.0 * torch.rand(1).item()
        signal_rms = out.square().mean().sqrt()
        noise_std = signal_rms * (10.0 ** (-snr_db / 20.0))
        out = out + noise_std * torch.randn_like(out)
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
