"""
Member 2: ArTST ASR Model Wrapper (Decisions #2A, #4A, #6B, #9A).

Wraps Hugging Face's `SpeechT5ForSpeechToText` (`MBZUAI/artst_asr`) so it:
1. Accepts Member 1's frozen `ASRBatch` dictionary.
2. Returns Member 2's frozen `ASRModelOutput` dictionary.
3. Saves model + tokenizer + processor together in Hugging Face format for Member 3.
"""

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
from transformers import (
    SpeechT5ForSpeechToText,
    SpeechT5Processor,
    SpeechT5Tokenizer,
)

from config import CONFIG
from src.contracts import ASRBatch, ASRModelOutput


class ArTSTASRModel(nn.Module):
    """Thin, readable wrapper around MBZUAI/artst_asr (SpeechT5ForSpeechToText)."""

    def __init__(self, model_name_or_path: Union[str, Path] = CONFIG.model.model_id):
        super().__init__()
        self.model_name_or_path = str(model_name_or_path)

        # Load the pretrained ArTST ASR model together with its SentencePiece tokenizer
        # and feature processor so train.py and Member 3 always use matching assets.
        self.model = SpeechT5ForSpeechToText.from_pretrained(self.model_name_or_path)
        self.tokenizer = SpeechT5Tokenizer.from_pretrained(self.model_name_or_path)
        self.processor = SpeechT5Processor.from_pretrained(self.model_name_or_path)

        # Verify pad token ID at runtime from the tokenizer (falls back to config default).
        self.pad_token_id: int = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else CONFIG.model.pad_token_id
        )

    def freeze_feature_encoder(self) -> None:
        """Freeze the 7-layer 1D CNN speech pre-net during early fine-tuning."""
        # Hugging Face's SpeechT5ForSpeechToText provides this helper directly;
        # it disables gradients on `speecht5.encoder.prenet.feature_encoder`.
        self.model.freeze_feature_encoder()

    def unfreeze_all(self) -> None:
        """Unfreeze all model parameters for full end-to-end fine-tuning."""
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, batch: ASRBatch) -> ASRModelOutput:
        """Run a Seq2Seq forward pass matching Decision #9A (`ASRModelOutput`)."""
        tgt_tokens: Optional[torch.Tensor] = batch.get("tgt_tokens")

        # Replace pad tokens with -100 so PyTorch CrossEntropyLoss ignores padded positions.
        # SpeechT5ForSpeechToText automatically shifts `labels` right to build decoder inputs.
        labels: Optional[torch.Tensor] = None
        if tgt_tokens is not None:
            labels = tgt_tokens.masked_fill(
                tgt_tokens == self.pad_token_id,
                CONFIG.model.label_ignore_index,
            )

        outputs = self.model(
            input_values=batch["wav"],
            attention_mask=batch["wav_mask"],
            labels=labels,
        )

        # The 7-layer CNN speech pre-net downsamples 16 kHz audio by 320x (5*2*2*2*2*2*2).
        enc_lengths = torch.clamp(
            batch["wav_lengths"] // CONFIG.model.downsample_factor,
            min=1,
        ).long()

        return {
            "decoder_logits": outputs.logits,
            "enc_lengths": enc_lengths,
            "loss": outputs.loss,
            "ctc_logits": None,  # Decision #6B: Seq2Seq CE only (no CTC head)
        }

    def save_pretrained(self, save_dir: Union[str, Path]) -> None:
        """Save model, tokenizer, and processor together for Member 3."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        self.processor.save_pretrained(save_path)
