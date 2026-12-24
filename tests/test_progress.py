"""Progress logging for long PDFs (GitHub issue #29)."""

import logging
from unittest.mock import MagicMock

import pytest

from worker import configuration, imaging, paddle_engine, recognition, runtime


class FakeClock:
    """Monotonic clock stand-in advanced manually by tests."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _progress_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "OCR progress" in r.getMessage()]


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "0s"), (42, "42s"), (185, "3m05s"), (7629, "2h07m09s"), (-5, "0s")],
)
def test_format_duration(seconds, expected):
    assert runtime._format_duration(seconds) == expected


def test_logs_each_milestone_once(caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    tracker = runtime.ProgressTracker(7, total_pages=8, percent=25, clock=FakeClock())
    for page in range(1, 9):
        tracker.page_done(page)

    lines = _progress_lines(caplog)
    assert len(lines) == 4
    assert lines[0].startswith("[DOC:7] OCR progress: 2/8 pages (25%)")
    assert lines[-1].startswith("[DOC:7] OCR progress: 8/8 pages (100%)")


def test_elapsed_and_eta_use_running_average(caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    clock = FakeClock()
    tracker = runtime.ProgressTracker(1, total_pages=8, percent=50, clock=clock)
    for page in range(1, 5):
        clock.now += 10
        tracker.page_done(page)

    assert _progress_lines(caplog) == ["[DOC:1] OCR progress: 4/8 pages (50%), elapsed 40s, ETA 40s"]


def test_crossing_several_milestones_logs_one_line(caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    tracker = runtime.ProgressTracker(1, total_pages=3, percent=25, clock=FakeClock())
    for page in range(1, 4):
        tracker.page_done(page)

    # 33% (crosses 25), 66% (crosses 50), 100% (crosses 75 and 100 at once)
    assert len(_progress_lines(caplog)) == 3


@pytest.mark.parametrize(("percent", "pages"), [(0, 100), (-10, 100), (25, 1), (25, 0)])
def test_disabled_cases_log_nothing(caplog, percent, pages):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    tracker = runtime.ProgressTracker(1, total_pages=pages, percent=percent, clock=FakeClock())
    assert not tracker.enabled
    for page in range(1, pages + 1):
        tracker.page_done(page)
    assert _progress_lines(caplog) == []


def test_percent_above_100_is_clamped(caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    tracker = runtime.ProgressTracker(1, total_pages=4, percent=250, clock=FakeClock())
    for page in range(1, 5):
        tracker.page_done(page)
    assert len(_progress_lines(caplog)) == 1


def _stub_pdf_pipeline(monkeypatch, pages: int) -> None:
    """Replace rendering and OCR so extract_text runs without PaddleOCR or a PDF."""
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", lambda *_args: None)
    monkeypatch.setattr(imaging, "pdf_page_count", lambda _b, *_args: pages)
    monkeypatch.setattr(
        imaging,
        "iter_pdf_page_images",
        lambda _b, _dpi, *_args, **_kwargs: ((n, MagicMock()) for n in range(1, pages + 1)),
    )
    monkeypatch.setattr(paddle_engine, "ocr_image", lambda _ocr, _img: ("text", 0.9))


def test_extract_text_logs_progress_with_doc_id(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    monkeypatch.setattr(configuration.Config, "OCR_PROGRESS_PERCENT", 50)
    _stub_pdf_pipeline(monkeypatch, pages=4)

    result = recognition.extract_text(b"%PDF", "application/pdf", doc_id=42)

    assert result == "text\n\ntext\n\ntext\n\ntext"
    lines = _progress_lines(caplog)
    assert len(lines) == 2
    assert all(line.startswith("[DOC:42] ") for line in lines)


def test_extract_text_progress_disabled(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    monkeypatch.setattr(configuration.Config, "OCR_PROGRESS_PERCENT", 0)
    _stub_pdf_pipeline(monkeypatch, pages=10)

    recognition.extract_text(b"%PDF", "application/pdf", doc_id=42)

    assert _progress_lines(caplog) == []


def test_extract_text_beats_heartbeat_per_page(monkeypatch):
    _stub_pdf_pipeline(monkeypatch, pages=5)
    heartbeat = MagicMock()
    monkeypatch.setattr(runtime, "HEARTBEAT", heartbeat)

    recognition.extract_text(b"%PDF", "application/pdf", doc_id=1)

    assert heartbeat.beat.call_count == 5
