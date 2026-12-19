"""
Member 2: ArTST ASR Model Wrapper (Decisions #2A, #4A, #6B, #9A).

TODO (Member 2):
1. Load `SpeechT5ForSpeechToText`, `SpeechT5Tokenizer`, and `SpeechT5Processor`
   from `model_name_or_path` (default: `CONFIG.model.model_id` = "MBZUAI/artst_asr").
2. Implement `forward(batch: ASRBatch) -> ASRModelOutput`:
   - Mask `pad_token_id` in `batch["tgt_tokens"]` to `CONFIG.model.label_ignore_index` (-100).
   - Pass `input_values=batch["wav"]`, `attention_mask=batch["wav_mask"]`, `labels=labels`.
   - Compute `enc_lengths = wav_lengths // CONFIG.model.downsample_factor`.
   - Return `{"decoder_logits", "enc_lengths", "loss", "ctc_logits": None}`.
   - Verify with `validate_model_output()` from `src/contracts.py`.
3. Implement `save_pretrained(save_dir)` saving model + tokenizer + processor together
   (mandatory handoff contract for Member 3).
"""

from pathlib import Path
from typing import Union

import torch.nn as nn

from config import CONFIG
from src.contracts import ASRBatch, ASRModelOutput


class ArTSTASRModel(nn.Module):
    def __init__(self, model_name_or_path: Union[str, Path] = CONFIG.model.model_id):
        super().__init__()
        raise NotImplementedError("TODO (Member 2): Load SpeechT5ForSpeechToText & tokenizer/processor")

    def freeze_feature_encoder(self) -> None:
        """Optionally freeze the 7-layer CNN speech pre-net during early fine-tuning."""
        raise NotImplementedError("TODO (Member 2): Implement freeze_feature_encoder")

    def unfreeze_all(self) -> None:
        """Unfreeze all model parameters for full fine-tuning."""
        raise NotImplementedError("TODO (Member 2): Implement unfreeze_all")

    def forward(self, batch: ASRBatch) -> ASRModelOutput:
        """Run Seq2Seq forward pass matching Decision #9A `ASRModelOutput`."""
        raise NotImplementedError("TODO (Member 2): Implement ArTSTASRModel.forward")

    def save_pretrained(self, save_dir: Union[str, Path]) -> None:
        """Save model, tokenizer, and processor in Hugging Face format for Member 3."""
        raise NotImplementedError("TODO (Member 2): Implement save_pretrained")
