# Build context: ./ai_engine (set via docker-compose.yml context: ./ai_engine)
# All COPY paths below are relative to the ai_engine/ directory.
FROM python:3.11-slim

# Prevent Python from writing .pyc files and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# System libraries required by screening packages (scikit-learn C extensions, etc.)
# requirements-interview.txt contains heavy optional dependencies
# (torch, tensorflow, deepface, mediapipe, opencv-python).
# For the full interview AI engine build a separate image using
# ai_engine/Dockerfile.interview with requirements-interview.txt.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies before copying source for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY . .

# Runtime environment defaults (overridden by docker-compose environment block)
ENV AI_ENGINE_HOST=0.0.0.0
ENV AI_ENGINE_PORT=8000
ENV AI_ENGINE_RELOAD=false

EXPOSE 8000

CMD ["python", "worker.py"]
