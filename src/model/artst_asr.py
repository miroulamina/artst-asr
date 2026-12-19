"""
Member 2: ArTST ASR Model Wrapper (Decisions #2A, #4A, #6B, #9A).

Wraps Hugging Face `SpeechT5ForSpeechToText` initialized from `MBZUAI/artst_asr`
so `forward(batch)` conforms strictly to `ASRBatch` -> `ASRModelOutput` and
checkpoints save cleanly via `save_pretrained()` for Member 3.
"""

from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
from transformers import SpeechT5ForSpeechToText, SpeechT5Processor, SpeechT5Tokenizer

from config import CONFIG
from src.contracts import ASRBatch, ASRModelOutput


class ArTSTASRModel(nn.Module):
    def __init__(self, model_name_or_path: Union[str, Path] = CONFIG.model.model_id):
        super().__init__()
        self.model = SpeechT5ForSpeechToText.from_pretrained(str(model_name_or_path))
        self.tokenizer = SpeechT5Tokenizer.from_pretrained(str(model_name_or_path))
        self.processor = SpeechT5Processor.from_pretrained(
            str(model_name_or_path), tokenizer=self.tokenizer
        )

    def freeze_feature_encoder(self) -> None:
        """Freeze the 7-layer CNN speech pre-net during early fine-tuning steps."""
        for p in self.model.speecht5.encoder.prenet.feature_encoder.parameters():
            p.requires_grad = False

    def unfreeze_all(self) -> None:
        for p in self.model.parameters():
            p.requires_grad = True

    def forward(self, batch: ASRBatch) -> ASRModelOutput:
        labels = batch["tgt_tokens"].clone()
        pad_id = self.tokenizer.pad_token_id
        labels[labels == pad_id] = CONFIG.model.label_ignore_index

        outputs = self.model(
            input_values=batch["wav"],
            attention_mask=batch["wav_mask"],
            labels=labels,
        )
        enc_lengths = torch.clamp(
            batch["wav_lengths"] // CONFIG.model.downsample_factor, min=1
        )
        return {
            "decoder_logits": outputs.logits,
            "enc_lengths": enc_lengths,
            "loss": outputs.loss,
            "ctc_logits": None,  # Decision #6B: Seq2Seq CE only
        }

    def save_pretrained(self, save_dir: Union[str, Path]) -> None:
        """Handoff contract for Member 3: always save both model and processor."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        self.processor.save_pretrained(save_path)
