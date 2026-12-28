"""Run inside a built image by CI: real PDFium, real PaddleOCR, real models, one page.

    docker run --rm -i -e PAPERLESS_BASE_URL=http://x -e PAPERLESS_API_TOKEN=x \\
        -e OCR_TIER=tiny IMAGE python - < tests/integration/image_smoke.py
"""

import sys

sys.path.insert(0, "/app")

import ctypes  # noqa: E402
import io  # noqa: E402

import pypdfium2 as pdfium  # noqa: E402
import pypdfium2.raw as pdfium_c  # noqa: E402
from PIL import Image  # noqa: E402

from worker import configuration, imaging, paddle_engine, recognition  # noqa: E402
from worker.ocr_process import OCR_PROCESS  # noqa: E402

doc = pdfium.PdfDocument.new()
# Text and its position, by page. The first page ends with a table row: two words far apart.
for texts in (
    (("Invoice 12345", 36, 72, 648), ("Subtotal", 18, 72, 500), ("4711", 18, 460, 500)),
    (("Second page", 36, 72, 648),),
):
    page = doc.new_page(612, 792)
    for text, size, x, y in texts:
        obj = pdfium_c.FPDFPageObj_NewTextObj(doc, b"Helvetica", ctypes.c_float(size))
        raw = ctypes.create_string_buffer(text.encode("utf-16-le") + b"\0\0")
        assert pdfium_c.FPDFText_SetText(obj, ctypes.cast(raw, pdfium_c.FPDF_WIDESTRING))
        pdfium_c.FPDFPageObj_Transform(obj, 1, 0, 0, 1, x, y)
        pdfium_c.FPDFPage_InsertObject(page, obj)
    page.gen_content()
out = io.BytesIO()
doc.save(out)
data = out.getvalue()

assert not configuration.CONFIG_ERRORS, configuration.CONFIG_ERRORS
assert imaging.sniff_mime_type(data) == "application/pdf"
assert paddle_engine.validate_ocr_engine_runtime() == []
assert paddle_engine.validate_ocr_model_config() is None
assert paddle_engine.PPOCRV6_LANGS_FROM_PADDLEOCR, "PaddleOCR moved _PPOCRV6_LANGS"
assert "pymupdf" not in sys.modules
assert "paddle" not in sys.modules, "the worker process must not load Paddle"

# Japanese in a font that isn't in the PDF: needs the image's fallback font.
japanese = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 4 0 R"
    b"/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
    b"4 0 obj<</Length 48>>stream\nBT /F1 24 Tf 20 40 Td <90bf8b818f91> Tj ET        \nendstream endobj\n"
    b"5 0 obj<</Type/Font/Subtype/Type0/BaseFont/HeiseiMin-W3/Encoding/90ms-RKSJ-H"
    b"/DescendantFonts[6 0 R]>>endobj\n"
    b"6 0 obj<</Type/Font/Subtype/CIDFontType0/BaseFont/HeiseiMin-W3/DW 1000"
    b"/CIDSystemInfo<</Registry(Adobe)/Ordering(Japan1)/Supplement 2>>>>endobj\n"
    b"trailer<</Size 7/Root 1 0 R>>\nstartxref\n0\n%%EOF\n"
)
[(_, drawn)] = imaging.iter_pdf_page_images(japanese, 72)
assert not isinstance(drawn, Exception), drawn
assert drawn.convert("L").getextrema()[0] < 128, "no fallback font for Japanese"

# Every image type the worker accepts must be built into this Pillow.
for name in ("JPEG", "PNG", "TIFF", "BMP", "WEBP", "GIF", "AVIF"):
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(buf, name)
    mime = imaging.sniff_mime_type(buf.getvalue())
    with imaging.open_image(buf.getvalue(), mime) as picture:
        picture.load()

found = recognition.extract_text(data, "application/pdf")
print(repr(found))
assert "12345" in found and "Second" in found
assert "Subtotal 4711" in found.splitlines(), "the table row is not on one line"

# The engine must come back by itself after its process dies.
OCR_PROCESS._proc.kill()
OCR_PROCESS._proc.wait()
assert "12345" in recognition.extract_text(data, "application/pdf")
assert paddle_engine.ocr_engine_error() is None
OCR_PROCESS.stop()
print("ok")
