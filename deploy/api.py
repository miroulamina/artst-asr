"""
Member 3: FastAPI Web Application & REST API (Requirement C.6 & +1 Deployment Bonus).

TODO (Member 3):
1. Initialize FastAPI app and mount `deploy/static/` for the frontend UI.
2. Lazy-load `ArTSTDecoder(model_path=os.getenv("MODEL_PATH", CONFIG.model.model_id))`.
3. Implement endpoints:
   - `GET /`           -> serve `deploy/static/index.html`
   - `GET /health`     -> return status + loaded model path
   - `POST /transcribe` -> accept uploaded audio file (`UploadFile`) + `mode` ("greedy" | "beam")
                           + `num_beams`, transcribe via `ArTSTDecoder`, and return JSON
                           with transcription, confidence, alternative hypotheses, and latency.

Run locally once implemented:
    MODEL_PATH=MBZUAI/artst_asr uvicorn deploy.api:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI

app = FastAPI(title="ArTST Arabic ASR API", version="0.1.0")


@app.get("/health")
def health() -> dict:
    raise NotImplementedError("TODO (Member 3): Implement /health, /, and /transcribe endpoints")
