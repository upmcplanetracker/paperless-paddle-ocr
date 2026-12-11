# syntax=docker/dockerfile:1
# Python 3.13 is the newest CPython that paddlepaddle publishes wheels for.
FROM python:3.13-slim-trixie

# System dependencies:
# - curl          : for the container HEALTHCHECK
# - libgl1        : OpenGL, required by OpenCV (a PaddleOCR dependency)
# - libglib2.0-0t64, libsm6, libxext6, libxrender1 : required by OpenCV/Paddle
# - libgomp1      : OpenMP, used by Paddle's CPU math kernels
#
# Note: poppler-utils is intentionally NOT installed — PDF pages are
# rendered with PyMuPDF (a pure Python wheel), so no external PDF binary
# is required.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0t64 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first so this layer is cached across code
# changes (only invalidated when requirements.txt changes).
# requirements.txt is a hashed lockfile generated from requirements.in
# (`make lock`), so every build installs exactly the same packages.
COPY requirements.txt .
RUN pip install --no-cache-dir --disable-pip-version-check --require-hashes -r requirements.txt

# Application code (vision_llm.py is the optional AI OCR client)
COPY ocr_worker.py vision_llm.py ./

# Non-root user for security. The model cache dir is created and owned by
# this user up front so PaddleOCR can download/cache weights at runtime
# even when the dir is a mounted volume (see docker-compose.yml).
RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/.paddle_cache \
    && chown -R appuser:appuser /app
USER appuser

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OCR_CACHE_DIR=/app/.paddle_cache

# Healthcheck hits the worker's internal HTTP server (see PAPERLESS_HEALTH_PORT)
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:${PAPERLESS_HEALTH_PORT:-8080}/health || exit 1

CMD ["python", "-u", "ocr_worker.py"]
