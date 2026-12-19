"""
Shared configuration for ArTST Arabic ASR (Phase 2).

FROZEN ON DAY 1 — Do not change keys/conventions without agreement from all 3 members.
Matches Decisions #1-#11 and Tabs 2 & 3 of the Team Interface Contract.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class ModelConfig:
    # Decision #2A & #5A: Official ArTST v1 ASR checkpoint & SentencePiece tokenizer
    model_id: str = "MBZUAI/artst_asr"

    # Decision #4A: SpeechT5 / ArTST Base dimensions
    d_model: int = 768
    encoder_layers: int = 12
    decoder_layers: int = 6
    attention_heads: int = 12
    ffn_dim: int = 3072
    cnn_channels: int = 512
    cnn_kernels: Tuple[int, ...] = (10, 3, 3, 3, 3, 3, 3)
    cnn_strides: Tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)  # 320x total downsample
    downsample_factor: int = 320

    # Special token IDs (SpeechT5 / Fairseq defaults; verify at runtime from tokenizer)
    bos_token_id: int = 0
    pad_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3
    label_ignore_index: int = -100  # PyTorch CrossEntropyLoss ignore_index

    # Decision #7B: Hugging Face padding mask convention
    mask_valid_value: int = 1
    mask_pad_value: int = 0


@dataclass(frozen=True)
class DataConfig:
    # Decision #3B: ClArTTS (~11.16h train / 0.24h test)
    dataset_name: str = "ClArTTS"
    sample_rate: int = 16000
    max_audio_duration_sec: float = 40.0
    max_audio_samples: int = 16000 * 40
    min_audio_duration_sec: float = 0.5
    max_text_length: int = 600
    mel_dim: int = 80
    keep_punctuation: str = "@%"  # ArTST Paper 1 Section 4.2


@dataclass(frozen=True)
class TrainConfig:
    # Decision #6B: Seq2Seq CE fine-tuning (no CTC, no Char-LM)
    learning_rate: float = 6e-5
    weight_decay: float = 0.01
    adam_betas: Tuple[float, float] = (0.9, 0.98)
    warmup_ratio: float = 0.1
    num_epochs: int = 10
    batch_size: int = 8
    grad_accum_steps: int = 2
    max_grad_norm: float = 1.0
    fp16: bool = True
    seed: int = 42
    eval_every_steps: int = 200
    save_dir: Path = Path("checkpoints/best")


@dataclass(frozen=True)
class DecodeConfig:
    # Decision #6B: Greedy (num_beams=1) and Beam Search (num_beams=5)
    default_num_beams: int = 5
    num_return_sequences: int = 3
    max_new_tokens: int = 256
    length_penalty: float = 1.0


@dataclass(frozen=True)
class ProjectConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    data_dir: Path = Path("data")
    results_dir: Path = Path("results")


CONFIG = ProjectConfig()
