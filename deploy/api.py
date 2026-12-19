"""
Member 3: FastAPI Web App + REST API (Requirement C.6 & +1 Deployment Bonus).

Run locally:
    MODEL_PATH=MBZUAI/artst_asr uvicorn deploy.api:app --host 0.0.0.0 --port 8000
"""

import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config import CONFIG
from src.inference.decoder import ArTSTDecoder

STATIC_DIR = Path(__file__).parent / "static"
MODEL_PATH = os.getenv("MODEL_PATH", CONFIG.model.model_id)

app = FastAPI(title="ArTST Arabic ASR API", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_decoder: Optional[ArTSTDecoder] = None


def get_decoder() -> ArTSTDecoder:
    global _decoder
    if _decoder is None:
        _decoder = ArTSTDecoder(model_path=MODEL_PATH)
    return _decoder


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_path": MODEL_PATH, "loaded": _decoder is not None}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    mode: str = Form("beam"),
    num_beams: int = Form(CONFIG.decode.default_num_beams),
) -> dict:
    if mode not in {"greedy", "beam"}:
        raise HTTPException(status_code=400, detail="mode must be 'greedy' or 'beam'")

    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        decoder = get_decoder()
        res = decoder.transcribe_file(tmp_path, mode=mode, num_beams=num_beams)
        return {
            "transcription": res.text,
            "confidence": res.confidence,
            "decoding_mode": res.decoding_mode,
            "latency_sec": res.latency_sec,
            "hypotheses": [
                {"text": h.text, "confidence": h.confidence} for h in res.hypotheses
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)
