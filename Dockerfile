# Member 3 — Production Container for ArTST Arabic ASR (+1 Deployment Bonus)
# Build locally:
#   docker build -t artst-asr .
# Run locally:
#   docker run -p 8000:8000 artst-asr
# Deploy to Google Cloud Run:
#   gcloud run deploy artst-asr --source . --region us-central1 --memory 4Gi --allow-unauthenticated

FROM python:3.12-slim

# 1. Install system audio tools (ffmpeg decodes browser .webm/.mp3 recordings)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 2. Install CPU PyTorch first (keeps Docker image small & fast on Cloud Run / Render)
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# 3. Copy application code
COPY config.py ./
COPY src/ ./src/
COPY deploy/ ./deploy/

# 4. Tomorrow: uncomment after Member 2 delivers checkpoints/best/ and switch MODEL_PATH
# COPY checkpoints/best ./checkpoints/best

ENV MODEL_PATH=MBZUAI/artst_asr
ENV MPLCONFIGDIR=/tmp/matplotlib
ENV PORT=8000

EXPOSE 8000

# 5. Start FastAPI server bound to $PORT (Cloud Run / Render inject PORT automatically)
CMD ["sh", "-c", "uvicorn deploy.api:app --host 0.0.0.0 --port ${PORT}"]
