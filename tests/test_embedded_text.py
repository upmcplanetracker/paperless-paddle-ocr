"""Embedded-text detection and the all-pages-skipped tag path."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from pdfs import image, make_pdf, text

from worker import configuration, imaging, paddle_engine, paperless_api, pipeline, recognition

TEXT = "Invoice 1042 from Example Co. Total due 118.50 by 1 March. Thank you."


LINK = "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] >>"
CURVES = "0 0 m " + "1 1 2 2 3 3 c " * 201 + "S\n"


def _embedded(*contents, **kwargs):
    """Embedded text per page of a PDF with these content streams."""
    found, total = imaging.find_embedded_text(make_pdf(*contents, **kwargs))
    assert total == len(contents)
    return found


def test_born_digital_page_is_accepted():
    assert _embedded(text(TEXT)) == {1: TEXT}


@pytest.mark.parametrize(
    ("content", "kwargs"),
    [
        (image(100, 60), {}),
        (image(600, 800, x=600), {}),  # off the page
        (CURVES.replace("1 1 2 2 3 3 c ", "", 1), {}),
        ("", {"annots": (LINK,)}),
    ],
    ids=["small-logo", "image-off-page", "200-curves", "link"],
)
def test_harmless_extras_are_accepted(content, kwargs):
    assert _embedded(text(TEXT) + content, **kwargs) == {1: TEXT}


@pytest.mark.parametrize(
    ("content", "kwargs"),
    [
        (text("short"), {}),
        (text(TEXT + "\\001" * 10), {}),
        (text(TEXT, mode=3), {}),
        (text(TEXT) + text("hidden", y=600, mode=3), {}),
        (text(TEXT) + text("clip", y=600, mode=7), {}),
        ("/G0 gs " + text(TEXT), {}),
        (text(TEXT) + image(600, 800), {}),
        (text(TEXT) + "/Fm1 Do\n", {"form": image(200, 200)}),  # scaled to 400 x 400
        (text(TEXT) + "/Fm1 Do\n", {"form": text("hidden", y=300, mode=3)}),
        (text(TEXT), {"annots": ("<< /Type /Annot /Subtype /Widget /FT /Tx /Rect [0 0 10 10] >>",)}),
        (text(TEXT), {"annots": (LINK, "<< /Type /Annot /Subtype /FreeText /Rect [0 0 10 10] >>")}),
        (text(TEXT) + CURVES, {}),
        (text(TEXT, x=700), {}),
        (text(TEXT) + "/OC /OC1 BDC " + text("draft", y=600) + "EMC\n", {}),
        (text(TEXT) + "".join(text(c, x=50 + 9 * i, y=600, font="F2") for i, c in enumerate("ABC")), {}),
    ],
    ids=[
        "little-text",
        "bad-encoding",
        "ocr-layer",
        "some-hidden-text",
        "clip-only-text",
        "transparent",
        "scan",
        "image-in-form",
        "hidden-text-in-form",
        "form-field",
        "annotation",
        "outlines",
        "text-off-page",
        "hidden-layer",
        "letters-pdfium-drops",
    ],
)
def test_doubtful_pages_need_ocr(content, kwargs):
    assert _embedded(content, **kwargs) == {}


def test_text_is_sorted_by_position_not_drawing_order():
    drawn = text("Total 118.50", y=100) + text("amount", x=300) + text(TEXT, y=600) + text("Item", x=50)
    assert _embedded(drawn) == {1: f"Item amount\n{TEXT}\nTotal 118.50"}


@pytest.mark.parametrize(
    ("rotate", "matrix"),
    [(90, "0 1 -1 0 600 0"), (180, "-1 0 0 -1 600 800"), (270, "0 -1 1 0 0 800")],
)
def test_text_of_a_rotated_page_is_sorted_as_displayed(rotate, matrix):
    lines = text("Second line", y=300) + text(TEXT, y=400)
    assert _embedded(f"q {matrix} cm {lines} Q", page=f"/Rotate {rotate}") == {1: f"{TEXT}\nSecond line"}


def test_cropped_page_ignores_what_the_crop_hides():
    drawn = text(TEXT) + text("printer mark", y=20)
    assert _embedded(drawn, page="/CropBox [0 100 600 800]") == {1: TEXT}


def test_page_size_inherited_from_the_page_tree():
    drawn = text(TEXT) + text("top", y=830) + text("far right", x=1000)
    assert _embedded(drawn, inherited="/MediaBox [0 0 1191 842]") == {1: f"top\n{TEXT} far right"}


def test_crop_inherited_from_the_page_tree():
    drawn = text(TEXT) + text("printer mark", y=20)
    boxes = "/MediaBox [0 0 600 800] /CropBox [0 100 600 800]"
    assert _embedded(drawn, inherited=boxes) == {1: TEXT}


def test_hyphen_at_a_line_end_keeps_its_line():
    drawn = text("Ref ABC-", y=600) + text(TEXT, y=300) + text("middle line", y=450)
    assert _embedded(drawn) == {1: f"Ref ABC-\nmiddle line\n{TEXT}"}


def test_emoji_survives():
    assert _embedded(text(TEXT) + text("A", y=600, font="F3")) == {1: f"{TEXT}\n\U0001f600"}


def test_sideways_text_on_an_unrotated_page_is_sorted_as_read():
    lines = text("Second line", y=300) + text(TEXT, y=400)
    assert _embedded(f"q 0 1 -1 0 600 0 cm {lines} Q") == {1: f"{TEXT}\nSecond line"}


def test_lone_spaces_do_not_force_ocr():
    drawn = text(TEXT) + "".join(text(" ", x=50 + 60 * i, y=600) for i in range(5))
    assert _embedded(drawn) == {1: TEXT}


def test_pages_are_judged_separately():
    assert _embedded(text(TEXT), image(600, 800), text(TEXT)) == {1: TEXT, 3: TEXT}


@pytest.mark.parametrize("cut", [0.5, 0.95])
def test_truncated_pdf_is_ocrd_in_full(cut, caplog):
    data = make_pdf(text(TEXT), text(TEXT))
    found, _ = imaging.find_embedded_text(data[: int(len(data) * cut)])
    assert found == {}


def test_unreadable_pdf_falls_back_to_ocr():
    assert imaging.find_embedded_text(b"%PDF-1.7 not really") == ({}, 0)


def test_embedded_pages_are_merged_in_page_order(monkeypatch):
    image = MagicMock()
    monkeypatch.setattr(paddle_engine, "ocr_image", lambda *_a: ("scanned", 0.9))
    parts = recognition._ocr_pages(MagicMock(), [(1, "digital"), (2, image)], 2, 1)
    assert parts == ["digital", "scanned"]
    image.close.assert_called_once()


@pytest.fixture
def worker(monkeypatch):
    """A queued PDF tagged to_ocr; returns (document tags, update mock, extract mock)."""
    ids = {"to_ocr": 7, "ocr_skipped": 30, "paddle_processed": 10, "paddle_processing": 5}
    tags = [7]
    for name, value in (
        ("PAPERLESS_INPUT_TAG", "to_ocr"),
        ("PAPERLESS_PROCESSED_TAG", "paddle_processed"),
        ("PAPERLESS_PROCESSING_TAG", "paddle_processing"),
        ("PAPERLESS_SKIPPED_TAG", "ocr_skipped"),
        ("PAPERLESS_USE_EMBEDDED_TEXT", True),
        ("PAPERLESS_DRY_RUN", False),
        ("PAPERLESS_REPROCESS", False),
    ):
        monkeypatch.setattr(configuration.Config, name, value)
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", ids.get)
    monkeypatch.setattr(paperless_api, "fetch_document_tags", lambda _id: list(tags))
    resp = MagicMock(content=b"%PDF-1.7 fake", headers={"Content-Type": "application/pdf"})
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=resp))
    monkeypatch.setattr(paperless_api, "has_no_content", lambda _id: False)
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", MagicMock())
    update = MagicMock(return_value=[])
    extract = MagicMock(return_value="ocr text")
    monkeypatch.setattr(paperless_api, "update_document", update)
    monkeypatch.setattr(recognition, "extract_text", extract)
    monkeypatch.setattr(imaging, "find_embedded_text", lambda *_a: ({1: TEXT}, 1))
    return tags, update, extract


def test_all_embedded_document_is_tagged_and_content_left_alone(worker):
    _tags, update, extract = worker
    pipeline.process_document({"id": 1})
    extract.assert_not_called()
    update.assert_called_once()
    assert update.call_args.kwargs["add"] == ["ocr_skipped"]
    assert "to_ocr" in update.call_args.kwargs["remove"]
    assert "content" not in update.call_args.kwargs


def test_reapplying_input_tag_forces_ocr(worker):
    tags, update, extract = worker
    tags.append(30)
    pipeline.process_document({"id": 1})
    assert "embedded" not in extract.call_args.kwargs
    assert "ocr_skipped" in update.call_args.kwargs["remove"]
    assert update.call_args.kwargs["content"] == "ocr text"
