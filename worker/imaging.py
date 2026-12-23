"""File type detection, PDF rendering, embedded PDF text and image preparation."""

from __future__ import annotations

import re

import numpy as np
import pymupdf
from PIL import Image, ImageOps

from worker import runtime
from worker.configuration import Config
from worker.runtime import SHUTDOWN, ShutdownRequested, logger

OCR_MIME_TYPES = {
    "application/pdf",
    "image/jpeg",
    "image/png",
    "image/tiff",
    "image/bmp",
    "image/webp",
}

_HIGH_BIT_DEPTH_MODES = frozenset({"I", "I;16", "I;16B", "I;16L", "I;16N", "F"})


def to_bgr_array(image: Image.Image) -> np.ndarray:
    """Convert any PIL image to the 3-channel uint8 BGR array PaddleOCR expects.

    PaddleX passes a numpy array straight through as if it were already
    OpenCV-style BGR, and its preprocessing indexes ``shape[2]``. A
    grayscale or 1-bit scan (a 2-D array), a CMYK JPEG or an RGBA PNG would
    otherwise fail or be misread. Transparent areas are flattened onto
    white, since text is normally dark on a light page; 16-bit and float
    images are scaled to 8-bit.
    """
    if image.mode in _HIGH_BIT_DEPTH_MODES:
        arr = np.asarray(image, dtype=np.float64)
        peak = float(arr.max()) if arr.size else 0.0
        if peak > 255:
            arr = arr * (255.0 / peak)
        image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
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
    text = page.get_text("text", sort=True).strip()
    chars = "".join(text.split())
    if len(chars) < EMBEDDED_MIN_CHARS:
        return None
    # isprintable() is False for control and private-use characters.
    bad = sum(1 for c in chars if c == "\ufffd" or not c.isprintable())
    if bad / len(chars) > EMBEDDED_MAX_BAD_CHAR_RATIO:
        return None
    if any(span["type"] == 3 or span["opacity"] == 0 for span in page.get_texttrace()):
        return None
    if page.first_widget or page.first_annot:
        return None
    # Image boxes and cropbox share unrotated coordinates. Overlaps are
    # counted twice, which only makes OCR more likely.
    width, height = page.cropbox.width, page.cropbox.height
    covered = 0.0
    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        covered += max(0.0, min(x1, width) - max(x0, 0.0)) * max(0.0, min(y1, height) - max(y0, 0.0))
    if covered > EMBEDDED_MAX_IMAGE_COVERAGE * width * height:
        return None
    curves = sum(1 for path in page.get_drawings() for item in path["items"] if item[0] == "c")
    if curves > EMBEDDED_MAX_CURVES:
        return None
    return text


def find_embedded_text(pdf_bytes: bytes, doc_id: int | None = None) -> tuple[dict[int, str], int]:
    """Return ({page_number: embedded text} for pages not needing OCR, page count).

    Any failure returns ({}, 0), so the whole document is OCR'd as before.
    """
    found: dict[int, str] = {}
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            total = doc.page_count
            # A repaired (damaged) file may have lost text or pages.
            if getattr(doc, "is_repaired", False):
                return {}, total
            for i in range(total):
                if SHUTDOWN.is_set():
                    raise ShutdownRequested
                text = embedded_page_text(doc[i])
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
    base_zoom = dpi / 72
    page = doc[i]
    zoom = base_zoom * capped_scale(
        page.rect.width * base_zoom, page.rect.height * base_zoom, Config.OCR_MAX_PAGE_PIXELS
    )
    if zoom < base_zoom:
        logger.info(
            "[DOC:%s] Page %d is %.0fx%.0f pt; rendering at %.0f DPI instead of %d "
            "to stay under OCR_MAX_PAGE_PIXELS",
            doc_id,
            i + 1,
            page.rect.width,
            page.rect.height,
            zoom * 72,
            dpi,
        )
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    mode = "RGB" if pix.n == 3 else "L"
    # frombytes copies the samples, so the pixmap can be freed now.
    img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
    del pix
    return img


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
    200 inches on a side) are rendered at a lower resolution instead. The
    pixmap's raw RGB samples are wrapped directly, with no PNG round-trip.
    Pages before ``start_page`` (already OCR'd, from a checkpoint) aren't
    rendered at all; with ``only``, just those pages are. Pages listed in ``embedded`` yield their text (a str)
    instead of an image, and a page that can't be rendered yields the exception.
    """
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        numbers = range(max(1, start_page), doc.page_count + 1) if only is None else only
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

    PyMuPDF silently repairs a damaged PDF (e.g. a truncated archive file)
    when it opens it, which can drop pages; say so, so a short result
    written back to paperless isn't a silent loss.
    """
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        if getattr(doc, "is_repaired", False):
            logger.warning(
                "[DOC:%s] PDF is damaged and was repaired when opened (%d page(s) readable); "
                "check the OCR'd text is complete",
                doc_id,
                doc.page_count,
            )
        return doc.page_count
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


def image_frame_count(image: Image.Image, mime_type: str) -> int:
    """Pages to OCR in an image file: every frame of a multi-page TIFF, else 1.

    Animated WebP/PNG/GIF frames are animation, not pages, so only the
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
    return None
