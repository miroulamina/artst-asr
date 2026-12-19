"""
Member 3: Inference & Decoding Module (Requirement C.4).

Works immediately with `MBZUAI/artst_asr` on Day 1; swap `model_path` to
`checkpoints/best` once Member 2 finishes fine-tuning.
"""

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from transformers import SpeechT5ForSpeechToText, SpeechT5Processor, SpeechT5Tokenizer

from config import CONFIG
from src.data.audio import load_audio_16k


@dataclass
class Hypothesis:
    text: str
    confidence: Optional[float]  # Length-normalized exp(sequence_score) in (0, 1]


@dataclass
class TranscriptionResult:
    text: str
    confidence: Optional[float]
    hypotheses: List[Hypothesis]
    decoding_mode: str
    latency_sec: float


class ArTSTDecoder:
    def __init__(
        self,
        model_path: Union[str, Path] = CONFIG.model.model_id,
        device: Optional[str] = None,
    ):
        self.model_path = str(model_path)
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = SpeechT5Tokenizer.from_pretrained(self.model_path)
        self.processor = SpeechT5Processor.from_pretrained(
            self.model_path, tokenizer=self.tokenizer
        )
        self.model = SpeechT5ForSpeechToText.from_pretrained(self.model_path).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def transcribe_waveform(
        self,
        wav: torch.Tensor,
        mode: str = "beam",
        num_beams: int = CONFIG.decode.default_num_beams,
        num_return_sequences: int = CONFIG.decode.num_return_sequences,
        max_new_tokens: int = CONFIG.decode.max_new_tokens,
    ) -> TranscriptionResult:
        """Transcribe a single 1D 16 kHz waveform tensor."""
        t0 = time.perf_counter()
        if wav.numel() > CONFIG.data.max_audio_samples:
            wav = wav[: CONFIG.data.max_audio_samples]

        inputs = self.processor(
            audio=wav.cpu().numpy(),
            sampling_rate=CONFIG.data.sample_rate,
            return_tensors="pt",
        )
        input_values = inputs["input_values"].to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        use_beam = mode == "beam" and num_beams > 1
        effective_beams = num_beams if use_beam else 1
        effective_returns = min(num_return_sequences, effective_beams) if use_beam else 1

        gen_out = self.model.generate(
            input_values=input_values,
            attention_mask=attention_mask,
            num_beams=effective_beams,
            num_return_sequences=effective_returns,
            max_new_tokens=max_new_tokens,
            length_penalty=CONFIG.decode.length_penalty,
            return_dict_in_generate=True,
            output_scores=True,
        )

        decoded_texts = self.tokenizer.batch_decode(
            gen_out.sequences, skip_special_tokens=True
        )
        scores = getattr(gen_out, "sequences_scores", None)

        hypotheses: List[Hypothesis] = []
        for idx, text in enumerate(decoded_texts):
            conf: Optional[float] = None
            if scores is not None:
                conf = round(float(math.exp(scores[idx].item())), 4)
            hypotheses.append(Hypothesis(text=text.strip(), confidence=conf))

        latency = round(time.perf_counter() - t0, 3)
        top = hypotheses[0] if hypotheses else Hypothesis(text="", confidence=None)
        return TranscriptionResult(
            text=top.text,
            confidence=top.confidence,
            hypotheses=hypotheses,
            decoding_mode="beam" if use_beam else "greedy",
            latency_sec=latency,
        )

    def transcribe_file(
        self,
        audio_path: Union[str, Path],
        mode: str = "beam",
        num_beams: int = CONFIG.decode.default_num_beams,
        num_return_sequences: int = CONFIG.decode.num_return_sequences,
    ) -> TranscriptionResult:
        wav = load_audio_16k(audio_path)
        return self.transcribe_waveform(
            wav,
            mode=mode,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
        )

    def transcribe_batch_files(
        self,
        audio_paths: List[Union[str, Path]],
        mode: str = "beam",
        num_beams: int = CONFIG.decode.default_num_beams,
    ) -> List[Dict[str, object]]:
        results = []
        for p in audio_paths:
            res = self.transcribe_file(p, mode=mode, num_beams=num_beams)
            results.append(
                {
                    "audio_path": str(p),
                    "prediction": res.text,
                    "confidence": res.confidence,
                    "latency_sec": res.latency_sec,
                }
            )
        return results
