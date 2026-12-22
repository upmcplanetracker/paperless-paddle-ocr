"""The paperless-ngx OCR worker, started by ocr_worker.py. See docs/ARCHITECTURE.md."""

# First, whatever is imported next: it sets the model cache paths, which
# PaddleOCR and PaddleX read when they are imported.
from worker import configuration  # noqa: F401
