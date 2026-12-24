"""What the worker needs from PDFium: opening, rendering and inspecting PDF pages.

PDFium isn't thread-safe. Only the main loop calls this module; PaddleOCR,
which can use PDFium too, runs in its own process.
"""

from __future__ import annotations

import ctypes
from collections.abc import Iterator

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

# Text that isn't painted: a scanner's or Tesseract's OCR layer.
_UNPAINTED = (pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE, pdfium_c.FPDF_TEXTRENDERMODE_CLIP)

# Annotations that never hold content of their own.
_EMPTY_ANNOTATIONS = (pdfium_c.FPDF_ANNOT_LINK, pdfium_c.FPDF_ANNOT_POPUP)

_MAX_FORM_DEPTH = 15  # nested form XObjects


def open_pdf(pdf_bytes: bytes) -> pdfium.PdfDocument:
    """Open a PDF, with its form fields so that they are rendered too. The caller closes it."""
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        doc.init_forms()  # must come before any page is loaded
    except pdfium.PdfiumError:
        doc.close()
        raise
    return doc


def is_damaged(doc: pdfium.PdfDocument) -> bool:
    """True if the page index was missing or wrong, so PDFium rebuilt it from what it found."""
    return not pdfium_c.FPDF_DocumentHasValidCrossReferenceTable(doc)


def render(page: pdfium.PdfPage, scale: float) -> Image.Image:
    """Render a page on white as an RGB image, at ``scale`` pixels per point."""
    bitmap = page.render(scale=scale, rev_byteorder=True)
    try:
        # copy() so that the image doesn't depend on PDFium's buffer.
        return bitmap.to_pil().copy()
    finally:
        bitmap.close()


def has_annotations(page: pdfium.PdfPage) -> bool:
    """True if the page has form fields or annotations other than links."""
    for i in range(pdfium_c.FPDFPage_GetAnnotCount(page)):
        annot = pdfium_c.FPDFPage_GetAnnot(page, i)
        if not annot:
            continue
        subtype = pdfium_c.FPDFAnnot_GetSubtype(annot)
        pdfium_c.FPDFPage_CloseAnnot(annot)
        if subtype not in _EMPTY_ANNOTATIONS:
            return True
    return False


def page_text(page: pdfium.PdfPage) -> tuple[str, int]:
    """Return (the page's text from top to bottom, number of undecodable characters).

    PDFium returns text in the order the file draws it, so its lines are sorted
    by position, and lines side by side are joined. Text outside the visible
    page is left out.
    """
    left, bottom, right, top = page.get_cropbox()
    rotation = page.get_rotation()
    textpage = page.get_textpage()
    box = pdfium_c.FS_RECTF()
    bad = 0
    lines: list[tuple[float, float, float, str]] = []  # top, bottom, left (y down), text
    chars: list[str] = []
    edges: list[tuple[float, float, float]] = []

    def end_line() -> None:
        text = "".join(chars).strip()
        if text and edges:
            lines.append((min(e[0] for e in edges), max(e[1] for e in edges), min(e[2] for e in edges), text))
        chars.clear()
        edges.clear()

    try:
        for i in range(textpage.count_chars()):
            code = pdfium_c.FPDFText_GetUnicode(textpage, i)
            char = chr(code) if 0 < code <= 0x10FFFF else "\ufffd"
            if pdfium_c.FPDFText_IsGenerated(textpage, i) == 1:
                # Spaces and line breaks that PDFium infers from the layout.
                if char in "\r\n":
                    end_line()
                else:
                    chars.append(char)
                continue
            if not pdfium_c.FPDFText_GetLooseCharBox(textpage, i, ctypes.byref(box)):
                continue
            x, y = (box.left + box.right) / 2, (box.top + box.bottom) / 2
            if not (left <= x <= right and bottom <= y <= top):
                continue
            if pdfium_c.FPDFText_IsHyphen(textpage, i) == 1:
                char = "-"
            elif pdfium_c.FPDFText_HasUnicodeMapError(textpage, i) == 1:
                char = "\ufffd"
            if char in "\r\n":
                end_line()
                continue
            if not char.isspace() and (char == "\ufffd" or not char.isprintable()):
                bad += 1
            chars.append(char)
            edges.append(_as_displayed(box, rotation))
        end_line()
    finally:
        textpage.close()
    return _join_lines(lines), bad


def _as_displayed(box, rotation: int) -> tuple[float, float, float]:
    """(top, bottom, left) of a box on the rotated page, with y growing downwards."""
    if rotation == 90:
        return box.left, box.right, box.bottom
    if rotation == 180:
        return box.bottom, box.top, -box.right
    if rotation == 270:
        return -box.right, -box.left, -box.top
    return -box.top, -box.bottom, box.left


def _join_lines(lines: list[tuple[float, float, float, str]]) -> str:
    """Sort lines by position; those at the same height become one, left to right."""
    rows: list[list[tuple[float, float, float, str]]] = []
    for line in sorted(lines, key=lambda item: item[0] + item[1]):
        middle = (line[0] + line[1]) / 2
        # Compared with the row's first line, so that rows can't chain together.
        if rows and rows[-1][0][0] <= middle <= rows[-1][0][1]:
            first = rows[-1][0]
            if first[0] + 0.25 * (first[1] - first[0]) <= middle <= first[1] - 0.25 * (first[1] - first[0]):
                rows[-1].append(line)
                continue
        rows.append([line])
    return "\n".join(" ".join(item[3] for item in sorted(row, key=lambda item: item[2])) for row in rows)


def has_hidden_text(page: pdfium.PdfPage) -> bool:
    """True if any text on the page is invisible or fully transparent."""
    red, green, blue, alpha = (ctypes.c_uint() for _ in range(4))
    for obj, kind, _matrix in _objects(page):
        if kind != pdfium_c.FPDF_PAGEOBJ_TEXT:
            continue
        mode = pdfium_c.FPDFTextObj_GetTextRenderMode(obj)
        if mode in _UNPAINTED:
            return True
        color = (
            pdfium_c.FPDFPageObj_GetStrokeColor
            if mode in (pdfium_c.FPDF_TEXTRENDERMODE_STROKE, pdfium_c.FPDF_TEXTRENDERMODE_STROKE_CLIP)
            else pdfium_c.FPDFPageObj_GetFillColor
        )
        if color(obj, red, green, blue, alpha) and alpha.value == 0:
            return True
    return False


def image_coverage(page: pdfium.PdfPage) -> float:
    """Share of the visible page covered by images. Overlaps are counted twice."""
    left, bottom, right, top = page.get_cropbox()
    area = (right - left) * (top - bottom)
    if area <= 0:
        return 1.0
    covered = 0.0
    x0, y0, x1, y1 = (ctypes.c_float() for _ in range(4))
    for obj, kind, matrix in _objects(page):
        if kind != pdfium_c.FPDF_PAGEOBJ_IMAGE:
            continue
        if not pdfium_c.FPDFPageObj_GetBounds(obj, x0, y0, x1, y1):
            return 1.0  # unknown size: let OCR read the page
        bounds = matrix.on_rect(x0.value, y0.value, x1.value, y1.value)
        width = min(bounds[2], right) - max(bounds[0], left)
        height = min(bounds[3], top) - max(bounds[1], bottom)
        covered += max(0.0, width) * max(0.0, height)
    return covered / area


def count_curves(page: pdfium.PdfPage, limit: int) -> int:
    """Number of curves drawn on the page; stops counting once above ``limit``."""
    points = 0
    for obj, kind, _matrix in _objects(page):
        if kind != pdfium_c.FPDF_PAGEOBJ_PATH:
            continue
        for i in range(pdfium_c.FPDFPath_CountSegments(obj)):
            segment = pdfium_c.FPDFPath_GetPathSegment(obj, i)
            if pdfium_c.FPDFPathSegment_GetType(segment) == pdfium_c.FPDF_SEGMENT_BEZIERTO:
                points += 1  # each curve is three of these
                if points > 3 * limit:
                    return limit + 1
    return points // 3


def _objects(parent, matrix: pdfium.PdfMatrix | None = None, depth: int = 0) -> Iterator[tuple]:
    """Yield (object, type, matrix to page coordinates), descending into form XObjects."""
    matrix = matrix or pdfium.PdfMatrix()
    count, get = (
        (pdfium_c.FPDFFormObj_CountObjects, pdfium_c.FPDFFormObj_GetObject)
        if depth
        else (pdfium_c.FPDFPage_CountObjects, pdfium_c.FPDFPage_GetObject)
    )
    for i in range(count(parent)):
        obj = get(parent, i)
        kind = pdfium_c.FPDFPageObj_GetType(obj)
        yield obj, kind, matrix
        if kind == pdfium_c.FPDF_PAGEOBJ_FORM and depth < _MAX_FORM_DEPTH:
            raw = pdfium_c.FS_MATRIX()
            pdfium_c.FPDFPageObj_GetMatrix(obj, raw)
            yield from _objects(obj, pdfium.PdfMatrix.from_raw(raw).multiply(matrix), depth + 1)
