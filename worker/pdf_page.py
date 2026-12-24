"""What the worker needs from PDFium: opening, rendering and inspecting PDF pages.

PDFium isn't thread-safe. Only the main loop calls this module; PaddleOCR,
which can use PDFium too, runs in its own process.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import math
import re
from collections import Counter
from collections.abc import Iterator

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

# Text that isn't painted: a scanner's or Tesseract's OCR layer.
_UNPAINTED = (pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE, pdfium_c.FPDF_TEXTRENDERMODE_CLIP)

# Annotations that never hold content of their own.
_EMPTY_ANNOTATIONS = (pdfium_c.FPDF_ANNOT_LINK, pdfium_c.FPDF_ANNOT_POPUP)

_MAX_FORM_DEPTH = 15  # nested form XObjects

# A page where more of the text than this can't be drawn isn't worth OCR'ing.
_MAX_UNDRAWN_RATIO = 0.05

_LEGIBLE_SIZE = 1.0  # points; smaller letters are ignored
_MAX_LONE_SPACES = 20  # on a page without letters
_SCAN_COVERAGE = 0.5  # share of the page covered by images
_FLAT = 0.02  # of a letter's size

_OBJECT_START = re.compile(rb"\s*(\d+)\s+\d+\s+obj")
_INDEX_SECTION = re.compile(rb"\s*(\d+)\s+(\d+)\s*?[\r\n]\s*(?=\d{10} \d{5} [nf])")
_INDEX_ENTRY = re.compile(rb"(\d{10}) \d{5} ([nf])\s*")
_PREVIOUS_INDEX = re.compile(rb"/Prev\s+(\d+)")

# It answers every XFA form with advice on rebuilding PDFium.
logging.getLogger("pypdfium2").setLevel(logging.ERROR)


class UndrawableTextError(RuntimeError):
    """The page's text needs a font that is neither in the PDF nor in the image."""


def open_pdf(pdf_bytes: bytes) -> pdfium.PdfDocument:
    """Open a PDF, with its form fields so that they are rendered too. The caller closes it."""
    doc = None
    if _index_is_wrong(pdf_bytes):
        # PDFium trusts the index and would show the misplaced objects as blank.
        # Without a pointer to it, it searches the file for its objects instead.
        with contextlib.suppress(pdfium.PdfiumError):
            doc = pdfium.PdfDocument(pdf_bytes.replace(b"startxref", b"startxxxx"))
    doc = doc or pdfium.PdfDocument(pdf_bytes)
    try:
        doc.init_forms()  # must come before any page is loaded
    except pdfium.PdfiumError:
        doc.close()
        raise
    return doc


def is_damaged(doc: pdfium.PdfDocument) -> bool:
    """True if the page index was missing or wrong, so PDFium rebuilt it from what it found."""
    return not pdfium_c.FPDF_DocumentHasValidCrossReferenceTable(doc)


def _index_is_wrong(pdf_bytes: bytes) -> bool:
    """True if an entry of a classic cross-reference table doesn't point at its object.

    Newer files keep the index in a compressed stream, which isn't checked.
    """
    header = max(0, pdf_bytes.find(b"%PDF-", 0, 1024))  # offsets count from here
    found = re.match(rb"startxref\s+(\d+)", pdf_bytes[max(0, pdf_bytes.rfind(b"startxref")) :][:64])
    seen_tables: set[int] = set()
    seen_objects: set[int] = set()
    while found and (start := header + int(found[1])) not in seen_tables:
        seen_tables.add(start)
        if pdf_bytes[start : start + 4] != b"xref":
            return False
        position = start + 4
        while section := _INDEX_SECTION.match(pdf_bytes, position):
            position = section.end()
            for number in range(int(section[1]), int(section[1]) + int(section[2])):
                entry = _INDEX_ENTRY.match(pdf_bytes, position)
                if not entry:
                    return True
                position = entry.end()
                if number in seen_objects:
                    continue  # replaced by a later update of the file
                seen_objects.add(number)
                if entry[2] == b"n" and int(entry[1]):
                    target = _OBJECT_START.match(pdf_bytes, header + int(entry[1]))
                    if not target or int(target[1]) != number:
                        return True
        trailer = pdf_bytes[position : pdf_bytes.find(b"startxref", position)]
        found = _PREVIOUS_INDEX.search(trailer)
    return False


def load_for_rendering(doc: pdfium.PdfDocument, index: int) -> pdfium.PdfPage:
    """Load page ``index`` (from 0) so that render() shows everything on it. The caller closes it."""
    page = doc[index]
    if doc.formenv is None and pdfium_c.FPDF_ANNOT_WIDGET in _annotation_types(page):
        # Fields without a form, as left by tools that extract or merge pages.
        # PDFium only draws them once they are part of the page.
        # Flatten ignores an inherited page size and would cut the page to 612 x 792.
        page.set_mediabox(*page.get_bbox())
        pdfium_c.FPDFPage_Flatten(page, pdfium_c.FLAT_NORMALDISPLAY)
        page.close()
        page = doc[index]
    return page


def render(page: pdfium.PdfPage, scale: float) -> Image.Image:
    """Render a page on white as an RGB image, at ``scale`` pixels per point."""
    bitmap = page.render(scale=scale, rev_byteorder=True)
    try:
        # copy() so that the image doesn't depend on PDFium's buffer.
        return bitmap.to_pil().copy()
    finally:
        bitmap.close()


def _annotation_types(page: pdfium.PdfPage) -> list[int]:
    types = []
    for i in range(pdfium_c.FPDFPage_GetAnnotCount(page)):
        annot = pdfium_c.FPDFPage_GetAnnot(page, i)
        if annot:
            types.append(pdfium_c.FPDFAnnot_GetSubtype(annot))
            pdfium_c.FPDFPage_CloseAnnot(annot)
    return types


def has_annotations(page: pdfium.PdfPage) -> bool:
    """True if the page has form fields or annotations other than links."""
    return any(kind not in _EMPTY_ANNOTATIONS for kind in _annotation_types(page))


def page_text(page: pdfium.PdfPage) -> tuple[str, int]:
    """Return (the page's text from top to bottom, number of undecodable characters).

    PDFium returns text in the order the file draws it, so its lines are sorted
    by position, and lines side by side are joined. Text outside the visible
    page is left out.
    """
    left, bottom, right, top = page.get_bbox()
    textpage = page.get_textpage()
    rotation = _text_direction(textpage)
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
            ends_line = pdfium_c.FPDFText_IsHyphen(textpage, i) == 1  # PDFium adds no line break here
            if ends_line:
                char = "-"
            elif pdfium_c.FPDFText_HasUnicodeMapError(textpage, i) == 1:
                char = "\ufffd"
            if char in "\r\n":
                end_line()
                continue
            half = 0xD800 <= code <= 0xDFFF  # of a character beyond U+FFFF, such as an emoji
            if not half and not char.isspace() and (char == "\ufffd" or not char.isprintable()):
                bad += 1
            chars.append(char)
            edges.append(_as_read(box, rotation))
            if ends_line:
                end_line()
        end_line()
    finally:
        textpage.close()
    text = _join_lines(lines).encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return text, bad


def _text_direction(textpage: pdfium.PdfTextPage) -> int:
    """The direction most of the text runs in: 0, 90, 180 or 270 degrees counterclockwise."""
    directions: Counter[int] = Counter()
    for i in range(textpage.count_chars()):
        if pdfium_c.FPDFText_IsGenerated(textpage, i) != 1:
            angle = pdfium_c.FPDFText_GetCharAngle(textpage, i)  # clockwise, in radians; -1 on failure
            directions[-round(angle * 2 / math.pi) % 4 * 90 if angle >= 0 else 0] += 1
    return directions.most_common(1)[0][0] if directions else 0


def _as_read(box, direction: int) -> tuple[float, float, float]:
    """(top, bottom, left) of a box with the page turned so that its text is upright, y growing downwards."""
    if direction == 90:
        return box.left, box.right, box.bottom
    if direction == 180:
        return box.bottom, box.top, -box.right
    if direction == 270:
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
    """True if any text on the page is invisible, fully transparent or in a layer.

    Layers can be switched off, and PDFium returns their text either way.
    """
    return any(
        kind == pdfium_c.FPDF_PAGEOBJ_TEXT and _is_hidden(obj) for obj, kind, _matrix in _objects(page)
    )


def _is_hidden(obj) -> bool:
    """True if a text object is invisible, fully transparent or in a layer."""
    red, green, blue, alpha = (ctypes.c_uint() for _ in range(4))
    mode = pdfium_c.FPDFTextObj_GetTextRenderMode(obj)
    if mode in _UNPAINTED or _in_layer(obj):
        return True
    color = (
        pdfium_c.FPDFPageObj_GetStrokeColor
        if mode in (pdfium_c.FPDF_TEXTRENDERMODE_STROKE, pdfium_c.FPDF_TEXTRENDERMODE_STROKE_CLIP)
        else pdfium_c.FPDFPageObj_GetFillColor
    )
    return bool(color(obj, red, green, blue, alpha)) and alpha.value == 0


def _in_layer(obj) -> bool:
    """True if a page object belongs to an optional content group."""
    name = (ctypes.c_ushort * 8)()
    length = ctypes.c_ulong()
    for i in range(pdfium_c.FPDFPageObj_CountMarks(obj)):
        mark = pdfium_c.FPDFPageObj_GetMark(obj, i)
        if pdfium_c.FPDFPageObjMark_GetName(mark, name, ctypes.sizeof(name), length) and (
            bytes(name)[: length.value] == "OC\0".encode("utf-16-le")
        ):
            return True
    return False


def _foreign_fonts(page: pdfium.PdfPage) -> Iterator[tuple]:
    """Yield (text object, its font) for painted text whose font isn't in the PDF."""
    for obj, kind, _matrix in _objects(page):
        if kind == pdfium_c.FPDF_PAGEOBJ_TEXT:
            font = pdfium_c.FPDFTextObj_GetFont(obj)
            if (
                font
                and pdfium_c.FPDFFont_GetIsEmbedded(font) == 0
                and pdfium_c.FPDFTextObj_GetTextRenderMode(obj) not in _UNPAINTED
            ):
                yield obj, font


def count_shapeless(page: pdfium.PdfPage) -> int:
    """Return how many letters drawn one by one have no shape in PDFium, and so are lost.

    PDFium leaves out a text object with a single letter it has no shape for,
    in page_text() as well as in the image. What remains looks like a space, but
    unlike spaces, such letters come right after each other.
    """
    x0, y0, x1, y1 = (ctypes.c_float() for _ in range(4))
    size, matrix = ctypes.c_float(), pdfium_c.FS_MATRIX()
    count = 0
    last: tuple[float, float] | None = None
    for obj, _font in _foreign_fonts(page):
        empty = (
            pdfium_c.FPDFPageObj_GetBounds(obj, x0, y0, x1, y1)
            and x0.value == x1.value
            and y0.value == y1.value
        )
        if not empty:
            last = None
            continue
        pdfium_c.FPDFTextObj_GetFontSize(obj, size)
        pdfium_c.FPDFPageObj_GetMatrix(obj, matrix)
        reach = 1.5 * abs(size.value) * math.hypot(matrix.a, matrix.b)
        count += last is not None and 0 < math.dist(last, (x0.value, y0.value)) < reach
        last = x0.value, y0.value
    return count


def check_drawable(page: pdfium.PdfPage) -> int:
    """Return how many letters PDFium can't draw because their font isn't in the PDF.

    It leaves them blank, so OCR would miss them without a trace. Raises
    UndrawableTextError if they are a relevant part of the page's text.
    """
    fonts = {_font_name(font) for _obj, font in _foreign_fonts(page)}
    if not fonts:
        return 0
    letters = undrawn = 0
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    room = pdfium_c.FS_RECTF()
    page_left, page_bottom, page_right, page_top = page.get_bbox()
    visible: dict[int | None, bool] = {}  # by text object
    textpage = page.get_textpage()
    try:
        for i in range(textpage.count_chars()):
            code = pdfium_c.FPDFText_GetUnicode(textpage, i)
            if pdfium_c.FPDFText_IsGenerated(textpage, i) == 1 or not 32 < code <= 0x10FFFF:
                continue
            if not chr(code).isalnum():
                continue
            obj = pdfium_c.FPDFText_GetTextObject(textpage, i)
            if not obj:
                continue
            address = ctypes.cast(obj, ctypes.c_void_p).value
            if address not in visible:
                visible[address] = not _is_hidden(obj)
            if not visible[address]:
                continue
            if not pdfium_c.FPDFText_GetLooseCharBox(textpage, i, ctypes.byref(room)):
                continue
            x, y = (room.left + room.right) / 2, (room.top + room.bottom) / 2
            if not (page_left <= x <= page_right and page_bottom <= y <= page_top):
                continue
            size = min(abs(room.top - room.bottom), abs(room.right - room.left))
            if size < _LEGIBLE_SIZE:
                continue
            letters += 1
            font = pdfium_c.FPDFTextObj_GetFont(obj)
            if font and pdfium_c.FPDFFont_GetIsEmbedded(font) == 0:
                pdfium_c.FPDFText_GetCharBox(textpage, i, left, right, bottom, top)
                # The box of a missing shape is flat.
                undrawn += min(top.value - bottom.value, right.value - left.value) < _FLAT * size
    finally:
        textpage.close()
    shapeless = count_shapeless(page)
    if shapeless > max(letters, _MAX_LONE_SPACES):  # more than there can be runs of spaces
        undrawn += shapeless
        letters += shapeless
    # On a scan the text is in the image; what can't be drawn is a stamp or an OCR layer.
    if undrawn > _MAX_UNDRAWN_RATIO * letters and image_coverage(page) < _SCAN_COVERAGE:
        raise UndrawableTextError(
            f"{undrawn} of {letters} letters can't be drawn, because their font isn't in the PDF "
            f"({', '.join(sorted(fonts))}); OCR would miss them"
        )
    return undrawn


def _font_name(font) -> str:
    buffer = ctypes.create_string_buffer(128)
    pdfium_c.FPDFFont_GetBaseFontName(font, buffer, len(buffer))
    return buffer.value.decode("utf-8", "replace") or "unnamed font"


def image_coverage(page: pdfium.PdfPage) -> float:
    """Share of the visible page covered by images. Overlaps are counted twice."""
    left, bottom, right, top = page.get_bbox()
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
