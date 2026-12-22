"""Run inside a built image by CI: real PyMuPDF, real PaddleOCR, real models, one page.

    docker run --rm -i -e PAPERLESS_BASE_URL=http://x -e PAPERLESS_API_TOKEN=x \\
        -e OCR_TIER=tiny IMAGE python - < tests/integration/image_smoke.py
"""

import sys

sys.path.insert(0, "/app")

import pymupdf  # noqa: E402

from worker import configuration, imaging, paddle_engine, recognition  # noqa: E402
from worker.ocr_process import OCR_PROCESS  # noqa: E402

doc = pymupdf.open()
for text in ("Invoice 12345", "Second page"):
    doc.new_page().insert_text((72, 144), text, fontsize=36)
data = doc.tobytes()

assert not configuration.CONFIG_ERRORS, configuration.CONFIG_ERRORS
assert imaging.sniff_mime_type(data) == "application/pdf"
assert paddle_engine.validate_ocr_engine_runtime() == []
assert paddle_engine.validate_ocr_model_config() is None
assert paddle_engine.PPOCRV6_LANGS_FROM_PADDLEOCR, "PaddleOCR moved _PPOCRV6_LANGS"
assert "paddle" not in sys.modules, "the worker process must not load Paddle"

found = recognition.extract_text(data, "application/pdf")
print(repr(found))
assert "12345" in found and "Second" in found

# The engine must come back by itself after its process dies.
OCR_PROCESS._proc.kill()
OCR_PROCESS._proc.wait()
assert "12345" in recognition.extract_text(data, "application/pdf")
assert paddle_engine.ocr_engine_error() is None
OCR_PROCESS.stop()
print("ok")
