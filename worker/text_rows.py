"""Puts pieces of text that stand side by side on a page back on one line.

PaddleOCR reports a table row, or "Total:" with an amount at the other margin,
as separate pieces of text with their positions.
"""

from __future__ import annotations

import statistics
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

Point = Sequence[float]

# How far apart the middles of two pieces on one line may be, in heights of the smaller one.
_MAX_OFFSET = 0.5
# Text more than this much larger is a heading beside the line, not part of it.
_MAX_SIZE_RATIO = 2.0
# Taller than this many times its width: written downwards, and read by itself.
_VERTICAL = 1.5


@dataclass
class _Piece:
    text: str
    left: float
    middle: float
    height: float


def _slope(corners: Sequence[Point]) -> float | None:
    """Rise of a piece's top edge per pixel, or None if it is too short to tell."""
    (x0, y0), (x1, y1) = corners[0], corners[1]
    height = max(1.0, abs(corners[3][1] - y0))
    return (y1 - y0) / (x1 - x0) if x1 - x0 > 3 * height else None


def _reads_right_to_left(texts: Sequence[str]) -> bool:
    """True if most letters are of a script such as Arabic or Hebrew."""
    kinds = [unicodedata.bidirectional(char) for text in texts for char in text]
    return sum(kind in ("R", "AL") for kind in kinds) > kinds.count("L")


def join_rows(texts: Sequence[str], polygons: Sequence[Sequence[Point]]) -> list[str]:
    """The lines of a page, from its pieces of text and their four corners.

    Corners go clockwise from the top left. The slant of the longer pieces is
    taken out first: on a page scanned one degree askew, the two ends of a row
    are a whole line apart. Text written downwards stays on its own.
    """
    slopes = [s for corners in polygons if (s := _slope(corners)) is not None]
    slant = statistics.median(slopes) if slopes else 0.0

    pieces: list[tuple[_Piece, bool]] = []
    for text, corners in zip(texts, polygons, strict=True):
        xs, ys = [p[0] for p in corners], [p[1] for p in corners]
        width = max(xs) - min(xs)
        height = max(1.0, (corners[3][1] - corners[0][1] + corners[2][1] - corners[1][1]) / 2)
        middle = sum(ys) / len(ys) - slant * sum(xs) / len(xs)
        downwards = len(text) > 2 and max(ys) - min(ys) > _VERTICAL * width
        pieces.append((_Piece(text, min(xs), middle, height), downwards))

    rows: list[list[_Piece]] = []
    open_row: list[_Piece] | None = None
    for piece, downwards in sorted(pieces, key=lambda item: item[0].middle):
        if downwards:
            rows.append([piece])
            continue
        if open_row is not None:
            # Compared with the row's first piece, so that rows can't chain together.
            first = open_row[0]
            small, large = sorted((first.height, piece.height))
            if piece.middle - first.middle <= _MAX_OFFSET * small and large <= _MAX_SIZE_RATIO * small:
                open_row.append(piece)
                continue
        open_row = [piece]
        rows.append(open_row)

    lines = []
    for row in rows:
        backwards = _reads_right_to_left([piece.text for piece in row])
        row.sort(key=lambda piece: piece.left, reverse=backwards)
        lines.append(" ".join(piece.text for piece in row))
    return lines
