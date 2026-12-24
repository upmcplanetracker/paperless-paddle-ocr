"""Builds small real PDFs for tests, byte by byte, so nothing but the worker parses them."""

from __future__ import annotations

from collections.abc import Sequence


def text(line: str, x: float = 50, y: float = 700, mode: int = 0, size: int = 10, font: str = "F1") -> str:
    """Content stream operators that draw ``line`` in text render mode ``mode``.

    Fonts: F1 is Helvetica, F2 an Arial whose letters A-F are the Cyrillic
    А-Е, F3 has an emoji for the letter A. None is embedded.
    """
    return f"BT /{font} {size} Tf {mode} Tr {x} {y} Td ({line}) Tj ET\n"


def image(width: float, height: float, x: float = 0, y: float = 0) -> str:
    """Operators that draw a gray image of this size in points."""
    return f"q {width} 0 0 {height} {x} {y} cm /Im1 Do Q\n"


def make_pdf(
    *contents: str,
    sizes: Sequence[tuple[float, float]] = (),
    page: str = "",
    annots: tuple[str, ...] = (),
    form: str = "",
    inherited: str = "",
) -> bytes:
    """A PDF with one page per content stream.

    Pages are 600 x 800 points unless ``sizes`` lists other sizes. ``page`` is
    added to every page's dictionary, ``annots`` are annotation dictionaries
    for every page, and ``form`` is the content of form XObject /Fm1.
    ``inherited`` goes on the page tree and replaces the pages' own MediaBox.
    /OC1 is a layer that is switched off.
    """
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b""]

    def add(body: str, stream: str | None = None) -> int:
        raw = body.encode("latin-1")
        if stream is not None:
            data = stream.encode("latin-1")
            raw = raw.removesuffix(b">>") + b"/Length %d >>\nstream\n%s\nendstream" % (len(data), data)
        objects.append(raw)
        return len(objects)

    font = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    picture = add(
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 >>",
        "\x80",
    )
    cyrillic = add(
        "<< /Type /Font /Subtype /TrueType /BaseFont /Arial /FirstChar 65 /LastChar 70 "
        "/Widths [600 600 600 600 600 600] /Encoding << /Type /Encoding /Differences "
        "[65 /afii10017 /afii10018 /afii10019 /afii10020 /afii10021 /afii10022] >> >>"
    )
    unicode_map = add("<< >>", "1 beginbfchar <41> <D83DDE00> endbfchar")
    emoji = add(f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode {unicode_map} 0 R >>")
    fonts = f"/Font << /F1 {font} 0 R /F2 {cyrillic} 0 R /F3 {emoji} 0 R >>"
    layer = add("<< /Type /OCG /Name (Off) >>")
    objects[0] = (
        f"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [{layer} 0 R] /D << /OFF [{layer} 0 R] >> >> >>"
    ).encode()
    inner = add(
        f"<< /Type /XObject /Subtype /Form /BBox [0 0 2000 2000] /Matrix [2 0 0 2 0 0] "
        f"/Resources << {fonts} /XObject << /Im1 {picture} 0 R >> >> >>",
        form,
    )
    transparent = add("<< /Type /ExtGState /ca 0 >>")
    resources = (
        f"<< {fonts} /XObject << /Im1 {picture} 0 R /Fm1 {inner} 0 R >> /ExtGState << /G0 {transparent} 0 R >> "
        f"/Properties << /OC1 {layer} 0 R >> >>"
    )
    notes = " ".join(f"{add(a)} 0 R" for a in annots)
    kids = []
    for content, (width, height) in zip(contents, sizes or [(600, 800)] * len(contents), strict=True):
        media = "" if inherited else f"/MediaBox [0 0 {width} {height}]"
        stream = add("<< >>", content)
        kids.append(
            add(
                f"<< /Type /Page /Parent 2 0 R {media} /Contents {stream} 0 R "
                f"/Resources {resources} /Annots [{notes}] {page} >>"
            )
        )
    objects[1] = (
        f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(f'{k} 0 R' for k in kids)}] {inherited} >>".encode()
    )

    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, start)
    return bytes(out)
