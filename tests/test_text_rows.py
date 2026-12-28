"""Pieces of text that stand side by side end up on one line."""

from __future__ import annotations

import math

import pytest
from PIL import Image

from worker import ocr_cache, ocr_child, paddle_engine
from worker.configuration import Config
from worker.text_rows import join_rows


def box(x, y, width, height=20):
    return [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]


def turned(corners, degrees):
    """The same corners on a page scanned askew."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return [[x * c - y * s, x * s + y * c] for x, y in corners]


INVOICE = [
    ("Item", box(50, 100, 60)),
    ("Qty", box(700, 103, 40)),
    ("Price", box(1200, 98, 70)),
    ("Desk lamp, black", box(50, 130, 220)),
    ("2", box(700, 131, 10)),
    ("39.98", box(1200, 129, 70)),
    ("Total", box(50, 160, 70)),
    ("39.98", box(1200, 161, 70)),
]
ROWS = ["Item Qty Price", "Desk lamp, black 2 39.98", "Total 39.98"]


def lines(pieces):
    return join_rows([text for text, _ in pieces], [corners for _, corners in pieces])


@pytest.mark.parametrize("degrees", [0, 1, -1, 2.5])
def test_table_rows_stay_together_even_when_the_scan_is_askew(degrees):
    assert lines([(text, turned(corners, degrees)) for text, corners in INVOICE]) == ROWS


def test_order_of_the_pieces_does_not_matter():
    assert lines(INVOICE[::-1]) == ROWS


def test_plain_paragraphs_keep_their_lines():
    pieces = [(f"line {n}", box(50, 100 + 24 * n, 900)) for n in range(30)]
    assert lines(pieces) == [f"line {n}" for n in range(30)]


def test_rows_do_not_chain_down_a_staircase():
    pieces = [(str(n), box(50 + 100 * n, 100 + 8 * n, 90)) for n in range(6)]
    assert lines(pieces) == ["0 1", "2 3", "4 5"]


def test_heading_beside_small_print_stays_apart():
    pieces = [("ACME", box(50, 100, 400, 80)), ("small print", box(700, 130, 200, 20))]
    assert lines(pieces) == ["ACME", "small print"]


def test_text_written_downwards_stays_on_its_own():
    pieces = [("縦書きの文", box(300, 100, 30, 400)), ("二行目です", box(200, 100, 30, 400))]
    assert sorted(lines(pieces)) == sorted(["縦書きの文", "二行目です"])


def test_arabic_and_hebrew_rows_read_from_the_right():
    pieces = [("39.98", box(50, 100, 70)), ("المجموع", box(900, 100, 120))]
    assert lines(pieces) == ["المجموع 39.98"]


def test_nothing_on_the_page():
    assert join_rows([], []) == []


class Engine:
    def __init__(self, result):
        self.result = result

    def predict(self, _image):
        return [self.result]


def read(**result):
    texts = [text for text, _ in INVOICE]
    return paddle_engine.ocr_image(
        Engine({"rec_texts": texts, "rec_scores": [1.0], **result}), Image.new("L", (9, 9))
    )


def test_pages_are_read_in_rows_unless_turned_off(monkeypatch):
    corners = [corners for _, corners in INVOICE]
    assert read(rec_polys=corners)[0] == "\n".join(ROWS)
    monkeypatch.setattr(Config, "OCR_JOIN_ROWS", False)
    assert read(rec_polys=corners)[0].splitlines() == [text for text, _ in INVOICE]
    assert ocr_cache._render_signature(False) == "no-rows"
    assert ocr_cache._render_signature(True) == ""


def test_texts_without_usable_positions_are_kept_as_they_are():
    assert read()[0].splitlines() == [text for text, _ in INVOICE]
    assert read(rec_polys=[])[0].splitlines() == [text for text, _ in INVOICE]


def test_child_leaves_out_corners_of_another_shape():
    [plain] = ocr_child._plain(
        [{"rec_texts": ["a"], "rec_scores": [1], "rec_polys": [[[0, 0], [1, 1], [2, 2]]]}]
    )
    assert plain["rec_polys"] == []
    assert ocr_child._plain([{"rec_texts": ["a"], "rec_scores": [1]}])[0]["rec_polys"] == []
