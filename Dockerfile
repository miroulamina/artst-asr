FROM python:3.10-slim

# System audio libs required by librosa / soundfile / ffmpeg (for browser .webm recordings)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py ./
COPY src/ ./src/
COPY deploy/ ./deploy/
# Uncomment once Member 2's fine-tuned checkpoint is ready:
# COPY checkpoints/best ./checkpoints/best

ENV MODEL_PATH=MBZUAI/artst_asr
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn deploy.api:app --host 0.0.0.0 --port ${PORT}"]
