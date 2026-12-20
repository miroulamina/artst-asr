"""
Member 3: Inference & Decoding Module (Requirement C.4).

TODO (Member 3):
1. Load `SpeechT5ForSpeechToText`, `SpeechT5Tokenizer`, and `SpeechT5Processor` from
   `model_path` (start with `MBZUAI/artst_asr` today; swap to `checkpoints/best` tomorrow).
2. Implement `transcribe_waveform`:
   - Preprocess 16 kHz audio via `self.processor` (watch out for silent/quiet mic audio!).
   - Run `self.model.generate(...)` supporting both:
     * Greedy decoding (`mode="greedy"`, `num_beams=1`)
     * Beam search (`mode="beam"`, `num_beams=5`, `num_return_sequences=3`)
   - Compute confidence scores from `sequences_scores` (`math.exp(score)`), measure latency,
     and return `TranscriptionResult`.
3. Implement `transcribe_file` (loads 16 kHz audio via `load_audio_16k`) and `transcribe_batch_files`.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Union

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import SpeechT5ForSpeechToText, SpeechT5Processor, SpeechT5Tokenizer

from config import CONFIG
from src.data.audio import load_audio_16k


def _load_audio_fallback(path: Union[str, Path], target_sr: int = CONFIG.data.sample_rate) -> torch.Tensor:
    """
    Load any audio file (.wav, .mp3, .flac, .webm) as 16 kHz mono float32.
    Uses Member 1's `load_audio_16k` once implemented, otherwise falls back cleanly.
    """
    try:
        return load_audio_16k(path, target_sr=target_sr)
    except (NotImplementedError, RuntimeError):
        pass

    audio_path = Path(path)
    try:
        wav, sr = sf.read(str(audio_path), dtype="float32")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != target_sr:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    except Exception:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("Install ffmpeg (`sudo apt install -y ffmpeg`) to decode .webm/.mp3 files.")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            proc = subprocess.run(
                ["ffmpeg", "-y", "-i", str(audio_path), "-ac", "1", "-ar", str(target_sr), "-f", "wav", str(tmp_wav)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed on {audio_path.name}: {proc.stderr[-250:]}")
            wav, _ = sf.read(str(tmp_wav), dtype="float32")
        finally:
            tmp_wav.unlink(missing_ok=True)

    return torch.tensor(np.ascontiguousarray(wav), dtype=torch.float32)


@dataclass
class Hypothesis:
    text: str
    confidence: Optional[float]


@dataclass
class TranscriptionResult:
    text: str
    confidence: Optional[float]
    hypotheses: List[Hypothesis]
    decoding_mode: str
    latency_sec: float
    duration_sec: float = 0.0
    peak_level: float = 0.0
    warning: Optional[str] = None


class ArTSTDecoder:
    def __init__(
        self,
        model_path: Union[str, Path] = CONFIG.model.model_id,
        device: Optional[str] = None,
    ):
        self.model_path = str(model_path)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = SpeechT5Tokenizer.from_pretrained(self.model_path)
        self.processor = SpeechT5Processor.from_pretrained(self.model_path, tokenizer=self.tokenizer)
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
        """Transcribe a 1D 16 kHz waveform tensor using greedy or beam search."""
        start_time = time.perf_counter()

        # 1. Clean & cap audio length (max 40s) + gently boost quiet mic clips
        if wav.numel() > CONFIG.data.max_audio_samples:
            wav = wav[: CONFIG.data.max_audio_samples]
        duration_sec = round(wav.numel() / CONFIG.data.sample_rate, 2)
        wav = wav - wav.mean()
        peak = float(wav.abs().max().item()) if wav.numel() > 0 else 0.0
        warning: Optional[str] = None
        if wav.numel() < int(0.2 * CONFIG.data.sample_rate):
            warning = "Audio is shorter than 0.2s — record a longer clip."
        elif peak < 0.005:
            warning = "Audio appears silent (very low mic volume). Check your microphone."
        elif peak < 0.5:
            wav = wav * (0.8 / peak)

        # 2. Format audio into model inputs: input_values [1, T] + attention_mask [1, T]
        inputs = self.processor(
            audio=wav.cpu().numpy(),
            sampling_rate=CONFIG.data.sample_rate,
            return_tensors="pt",
        )
        input_values = inputs["input_values"].to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        # 3. Choose Greedy (1 beam) vs. Beam Search (e.g., 5 beams, return top 3)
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

        # 4. Turn predicted token IDs back into Arabic text + 0..1 confidence scores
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

        latency_sec = round(time.perf_counter() - start_time, 3)
        best = hypotheses[0] if hypotheses else Hypothesis(text="", confidence=None)
        return TranscriptionResult(
            text=best.text,
            confidence=best.confidence,
            hypotheses=hypotheses,
            decoding_mode="beam" if use_beam else "greedy",
            latency_sec=latency_sec,
            duration_sec=duration_sec,
            peak_level=round(peak, 4),
            warning=warning,
        )

    def transcribe_file(
        self,
        audio_path: Union[str, Path],
        mode: str = "beam",
        num_beams: int = CONFIG.decode.default_num_beams,
        num_return_sequences: int = CONFIG.decode.num_return_sequences,
    ) -> TranscriptionResult:
        """Load an audio file at 16 kHz and transcribe it."""
        wav = _load_audio_fallback(audio_path, target_sr=CONFIG.data.sample_rate)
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
        """Run batch transcription across multiple audio files."""
        results: List[Dict[str, object]] = []
        for path in audio_paths:
            res = self.transcribe_file(path, mode=mode, num_beams=num_beams)
            results.append(
                {
                    "audio_path": str(path),
                    "prediction": res.text,
                    "confidence": res.confidence,
                    "decoding_mode": res.decoding_mode,
                    "latency_sec": res.latency_sec,
                }
            )
        return results
