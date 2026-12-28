"""File type detection, PDF rendering, embedded PDF text and image preparation."""

from __future__ import annotations

import io
import re

import numpy as np
from PIL import Image, ImageOps

from worker import pdf_page, runtime
from worker.configuration import Config
from worker.runtime import SHUTDOWN, ShutdownRequested, logger

# Image types the worker reads itself, and Pillow's names for them. For other
# images paperless' archived PDF is used (pipeline.skip_non_ocr_download).
_PILLOW_FORMATS = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/tiff": "TIFF",
    "image/bmp": "BMP",
    "image/webp": "WEBP",
    "image/gif": "GIF",
    "image/avif": "AVIF",
}
OCR_MIME_TYPES = {"application/pdf", *_PILLOW_FORMATS}

_HIGH_BIT_DEPTH_MODES = frozenset({"I", "I;16", "I;16B", "I;16L", "I;16N", "F"})


def to_bgr_array(image: Image.Image) -> np.ndarray:
    """Convert any PIL image to the 3-channel uint8 BGR array PaddleOCR expects.

    PaddleX passes a numpy array straight through as if it were already
    OpenCV-style BGR, and its preprocessing indexes ``shape[2]``. A
    grayscale or 1-bit scan (a 2-D array), a CMYK JPEG or an RGBA PNG would
    otherwise fail or be misread. Transparent areas are flattened onto
    white, since text is normally dark on a light page; that includes a PNG
    whose transparency is one of its colors. 16-bit and float images are
    scaled to 8-bit; float ones mostly run from 0 to 1, which would be black.
    """
    if image.mode in _HIGH_BIT_DEPTH_MODES:
        arr = np.nan_to_num(np.asarray(image, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(arr.max()) if arr.size else 0.0
        if peak > 255 or (image.mode == "F" and peak > 0):
            arr = arr * (255.0 / peak)
        image = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "L")
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.getchannel("A"))
        image = flat
    elif image.mode != "RGB":
        image = image.convert("RGB")
    # RGB -> BGR, copied into a contiguous array for OpenCV.
    return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])


def capped_scale(width: float, height: float, max_pixels: int) -> float:
    """Scale factor (<= 1) that brings a ``width`` x ``height`` page under
    ``max_pixels``. Returns 1.0 when it already fits or the cap is off (<= 0).
    """
    area = width * height
    if max_pixels <= 0 or area <= max_pixels:
        return 1.0
    return (max_pixels / area) ** 0.5


# Thresholds for trusting a page's embedded text. All of them err towards OCR.
EMBEDDED_MIN_CHARS = 50  # non-whitespace characters

EMBEDDED_MAX_IMAGE_COVERAGE = 0.15  # share of the page covered by images

EMBEDDED_MAX_BAD_CHAR_RATIO = 0.05  # unmapped glyphs from broken font encodings

EMBEDDED_MAX_CURVES = 200  # many curves usually means text drawn as outlines


def embedded_page_text(page) -> str | None:
    """Return a PDF page's embedded text if it can replace OCR, else None.

    Accepts only born-digital-looking pages: enough visible, decodable text
    and nothing that could hold more (images, outlined text, form fields,
    annotations). Invisible text is a scanner's or Tesseract's OCR layer.
    """
    text, bad = pdf_page.page_text(page)
    length = len("".join(text.split()))
    if length < EMBEDDED_MIN_CHARS or bad / length > EMBEDDED_MAX_BAD_CHAR_RATIO:
        return None
    if pdf_page.has_annotations(page) or pdf_page.has_hidden_text(page) or pdf_page.count_shapeless(page):
        return None
    if pdf_page.image_coverage(page) > EMBEDDED_MAX_IMAGE_COVERAGE:
        return None
    if pdf_page.count_curves(page, EMBEDDED_MAX_CURVES) > EMBEDDED_MAX_CURVES:
        return None
    return text


def find_embedded_text(pdf_bytes: bytes, doc_id: int | None = None) -> tuple[dict[int, str], int]:
    """Return ({page_number: embedded text} for pages not needing OCR, page count).

    Any failure returns ({}, 0), so the whole document is OCR'd as before.
    """
    found: dict[int, str] = {}
    try:
        doc = pdf_page.open_pdf(pdf_bytes)
        try:
            total = len(doc)
            # A damaged file may have lost text or pages.
            if pdf_page.is_damaged(doc):
                return {}, total
            for i in range(total):
                if SHUTDOWN.is_set():
                    raise ShutdownRequested
                page = doc[i]
                try:
                    text = embedded_page_text(page)
                finally:
                    page.close()
                if text is not None:
                    found[i + 1] = text
                runtime.HEARTBEAT.beat()
        finally:
            doc.close()
    except Exception as exc:  # noqa: BLE001 - detection is optional, OCR is the fallback
        logger.warning("[DOC:%s] Couldn't check for embedded text, OCR'ing all pages: %s", doc_id, exc)
        return {}, 0
    return found, total


def _render_page(doc, i: int, dpi: int, doc_id: int | None) -> Image.Image:
    """Render page ``i`` (from 0), at a lower DPI if OCR_MAX_PAGE_PIXELS requires it."""
    base_scale = dpi / 72
    page = pdf_page.load_for_rendering(doc, i)
    try:
        undrawn = pdf_page.check_drawable(page)
        if undrawn:
            logger.warning(
                "[DOC:%s] Page %d: %d letter(s) can't be drawn, because their font isn't in the PDF; "
                "OCR will miss them",
                doc_id,
                i + 1,
                undrawn,
            )
        width, height = page.get_size()
        scale = base_scale * capped_scale(width * base_scale, height * base_scale, Config.OCR_MAX_PAGE_PIXELS)
        if scale < base_scale:
            logger.info(
                "[DOC:%s] Page %d is %.0fx%.0f pt; rendering at %.0f DPI instead of %d "
                "to stay under OCR_MAX_PAGE_PIXELS",
                doc_id,
                i + 1,
                width,
                height,
                scale * 72,
                dpi,
            )
        return pdf_page.render(page, scale)
    finally:
        page.close()


def iter_pdf_page_images(
    pdf_bytes: bytes,
    dpi: int,
    doc_id: int | None = None,
    start_page: int = 1,
    embedded: dict[int, str] | None = None,
    only: list[int] | None = None,
):
    """Yield (page_number, PIL.Image) one page at a time to keep memory low.

    Pages that would exceed OCR_MAX_PAGE_PIXELS at ``dpi`` (a PDF page can be
    200 inches on a side) are rendered at a lower resolution instead.
    Pages before ``start_page`` (already OCR'd, from a checkpoint) aren't
    rendered at all; with ``only``, just those pages are. Pages listed in ``embedded`` yield their text (a str)
    instead of an image, and a page that can't be rendered yields the exception.
    """
    doc = pdf_page.open_pdf(pdf_bytes)
    try:
        numbers = range(max(1, start_page), len(doc) + 1) if only is None else only
        for i in (n - 1 for n in numbers):
            if embedded and i + 1 in embedded:
                yield i + 1, embedded[i + 1]
                continue
            try:
                rendered: Image.Image | Exception = _render_page(doc, i, dpi, doc_id)
            except Exception as exc:  # noqa: BLE001 - one damaged page mustn't end the document
                rendered = exc
            yield i + 1, rendered
    finally:
        doc.close()


def pdf_page_count(pdf_bytes: bytes, doc_id: int | None = None) -> int:
    """Return the number of pages in a PDF without rendering anything.

    PDFium silently rebuilds the index of a damaged PDF (e.g. a truncated
    archive file) when it opens it, which can drop pages; say so, so a short
    result written back to paperless isn't a silent loss.
    """
    doc = pdf_page.open_pdf(pdf_bytes)
    try:
        if pdf_page.is_damaged(doc):
            logger.warning(
                "[DOC:%s] PDF is damaged and was repaired when opened (%d page(s) readable); "
                "check the OCR'd text is complete",
                doc_id,
                len(doc),
            )
        return len(doc)
    finally:
        doc.close()


def fit_image(image: Image.Image, doc_id: int | None = None) -> Image.Image:
    """Apply the EXIF orientation and scale the image under OCR_MAX_PAGE_PIXELS.

    Phone photos are usually stored sideways with an EXIF rotation flag that
    viewers honour; PaddleOCR only sees the raw pixels. Returns a new image
    (the caller still owns and closes ``image``).
    """
    transposed = ImageOps.exif_transpose(image)
    # The caller closes each yielded page, so never hand back the source
    # image itself (it's still needed to seek to the next TIFF frame).
    image = transposed if transposed is not image else image.copy()
    scale = capped_scale(image.width, image.height, Config.OCR_MAX_PAGE_PIXELS)
    if scale < 1.0:
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        logger.info(
            "[DOC:%s] Image is %dx%d px; scaling to %dx%d to stay under OCR_MAX_PAGE_PIXELS",
            doc_id,
            image.width,
            image.height,
            *size,
        )
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def open_image(content: bytes, mime_type: str) -> Image.Image:
    """Open an image as the type it was identified as.

    Without ``formats`` Pillow tries each of its several dozen decoders on a
    file that the right one refuses.
    """
    return Image.open(io.BytesIO(content), formats=[_PILLOW_FORMATS[mime_type]])


def image_frame_count(image: Image.Image, mime_type: str) -> int:
    """Pages to OCR in an image file: every frame of a multi-page TIFF, else 1.

    Animated WebP/PNG/GIF/AVIF frames are animation, not pages, so only the
    first one is read.
    """
    if mime_type == "image/tiff":
        return max(1, int(getattr(image, "n_frames", 1)))
    return 1


def iter_image_frames(
    image: Image.Image,
    mime_type: str,
    doc_id: int | None = None,
    start_page: int = 1,
    only: list[int] | None = None,
):
    """Yield (page_number, PIL.Image) for each page of an image file,
    starting at ``start_page``, or for the pages in ``only``."""
    numbers = range(max(1, start_page), image_frame_count(image, mime_type) + 1) if only is None else only
    for index in (n - 1 for n in numbers):
        try:
            image.seek(index)
            frame: Image.Image | Exception = fit_image(image, doc_id)
        except Exception as exc:  # noqa: BLE001 - one damaged frame mustn't end the document
            frame = exc
        yield index + 1, frame


_PDF_HEADER = re.compile(rb"%PDF-\d")

# BITMAPCOREHEADER, OS/2 v2 (16/64), BITMAPINFOHEADER and its v2-v5 successors.
_BMP_DIB_SIZES = frozenset({12, 16, 40, 52, 56, 64, 108, 124})


def sniff_mime_type(content: bytes) -> str | None:
    """Identify the OCR-able formats from their leading bytes, else None.

    The download's Content-Type is only a label: a reverse proxy can serve a
    PDF as application/octet-stream, or answer with an HTML error/login page
    and a 200. Deciding from the bytes stops either from being mistaken for
    an unsupported document and dropped from the queue.
    """
    head = content[:1024]
    if _PDF_HEADER.search(head):  # the spec allows junk before the header
        return "application/pdf"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")):  # "+" is BigTIFF
        return "image/tiff"
    # "BM" alone is too weak: a plain-text document starting "BMW ..." would
    # be opened as a bitmap and error-tagged. Require a known DIB header size.
    if head.startswith(b"BM") and len(head) >= 18 and int.from_bytes(head[14:18], "little") in _BMP_DIB_SIZES:
        return "image/bmp"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    # The file type box lists every format the file follows. HEIC starts the
    # same way, but Pillow can't read it.
    if head[4:8] == b"ftyp" and re.search(rb"avi[fs]", head[8 : int.from_bytes(head[:4], "big")]):
        return "image/avif"
    return None
