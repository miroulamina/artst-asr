# TODO (Member 3 — +1 Bonus Deployment, do AFTER required C.4/C.5/C.6 work):
# 1. Start from python:3.10-slim (or python:3.12-slim)
# 2. Install system packages: ffmpeg, libsndfile1
# 3. Copy requirements.txt and install Python dependencies (CPU torch + requirements.txt)
# 4. Copy config.py, src/, deploy/, and Member 2's checkpoints/best/
# 5. Expose $PORT (default 8000) and run:
#    uvicorn deploy.api:app --host 0.0.0.0 --port ${PORT}
FROM python:3.10-slim
WORKDIR /app
CMD ["echo", "TODO (Member 3): Complete Dockerfile for cloud deployment"]
