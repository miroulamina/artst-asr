"""
Member 3: FastAPI Web Application & REST API (Requirement C.6 & +1 Deployment Bonus).

Run locally:
    MODEL_PATH=MBZUAI/artst_asr uvicorn deploy.api:app --host 0.0.0.0 --port 8000
"""

import os
from pathlib import Path
import tempfile
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config import CONFIG
from src.inference.decoder import ArTSTDecoder, TranscriptionResult

STATIC_DIR = Path(__file__).parent / "static"
MODEL_PATH = os.getenv("MODEL_PATH", CONFIG.model.model_id)

app = FastAPI(title="ArTST Arabic ASR API", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_decoder: Optional[ArTSTDecoder] = None


def get_decoder() -> ArTSTDecoder:
    """Load ArTSTDecoder once on first use and reuse it for every later request."""
    global _decoder
    if _decoder is None:
        _decoder = ArTSTDecoder(model_path=MODEL_PATH)
    return _decoder


def validate_request(mode: str, num_beams: int, audio_bytes: bytes) -> None:
    """Reject bad decoding options or empty uploads with HTTP 400."""
    if mode not in {"greedy", "beam"}:
        raise HTTPException(status_code=400, detail="mode must be 'greedy' or 'beam'")
    if not (1 <= num_beams <= 10):
        raise HTTPException(status_code=400, detail="num_beams must be between 1 and 10")
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")


def save_temp_audio(audio_bytes: bytes, filename: Optional[str]) -> Path:
    """Write uploaded bytes to a temporary file, preserving the original audio extension."""
    suffix = Path(filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(audio_bytes)
        return Path(temp_file.name)


def format_response(result: TranscriptionResult) -> dict:
    """Convert a TranscriptionResult dataclass into the JSON payload sent to the browser."""
    return {
        "transcription": result.text,
        "confidence": result.confidence,
        "decoding_mode": result.decoding_mode,
        "latency_sec": result.latency_sec,
        "duration_sec": result.duration_sec,
        "peak_level": result.peak_level,
        "warning": result.warning,
        "hypotheses": [
            {"text": hyp.text, "confidence": hyp.confidence}
            for hyp in result.hypotheses
        ],
    }


@app.get("/")
def index() -> FileResponse:
    """Serve the Arabic ASR demo webpage."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    """Report server health and whether the model is loaded in memory."""
    return {
        "status": "ok",
        "model_path": MODEL_PATH,
        "loaded": _decoder is not None,
    }


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    mode: str = Form("beam"),
    num_beams: int = Form(CONFIG.decode.default_num_beams),
) -> dict:
    """Receive an audio upload, transcribe it with ArTST, and return JSON."""
    audio_bytes = await file.read()
    validate_request(mode, num_beams, audio_bytes)

    temp_audio_path = save_temp_audio(audio_bytes, file.filename)
    try:
        result = get_decoder().transcribe_file(temp_audio_path, mode=mode, num_beams=num_beams)
        print(
            f"[ASR] file={file.filename} dur={result.duration_sec}s "
            f"peak={result.peak_level} mode={result.decoding_mode} text={result.text!r}"
        )
        return format_response(result)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {error}") from error
    finally:
        temp_audio_path.unlink(missing_ok=True)
