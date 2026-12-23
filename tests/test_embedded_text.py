"""Embedded-text detection and the all-pages-skipped tag path."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from worker import configuration, imaging, paddle_engine, paperless_api, pipeline, recognition

TEXT = "Invoice 1042 from Example Co. Total due 118.50 by 1 March. Thank you."


def _page(text=TEXT, render=0, images=(), widget=None, annot=None, curves=0):
    """A stand-in for pymupdf.Page with only what the detector reads."""
    return SimpleNamespace(
        get_text=lambda *a, **k: text,
        get_texttrace=lambda: [{"type": render, "opacity": 1}],
        first_widget=widget,
        first_annot=annot,
        cropbox=SimpleNamespace(width=600, height=800),
        get_image_info=lambda: [{"bbox": box} for box in images],
        get_drawings=lambda: [{"items": [("c",)] * curves}],
    )


def test_born_digital_page_is_accepted():
    assert imaging.embedded_page_text(_page()) == TEXT


def test_small_logo_is_accepted():
    assert imaging.embedded_page_text(_page(images=[(0, 0, 100, 60)])) == TEXT


@pytest.mark.parametrize(
    "page",
    [
        _page(text="short"),
        _page(text="" * 80),
        _page(render=3),
        _page(images=[(0, 0, 600, 800)]),
        _page(widget=object()),
        _page(annot=object()),
        _page(curves=500),
    ],
    ids=["little-text", "bad-encoding", "ocr-layer", "scan", "form", "annotation", "outlines"],
)
def test_doubtful_pages_need_ocr(page):
    assert imaging.embedded_page_text(page) is None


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
