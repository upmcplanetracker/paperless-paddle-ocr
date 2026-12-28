"""The OCR child process, for real: started, killed, crashed and restarted (PaddleOCR itself is faked)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from worker import configuration, ocr_process
from worker.ocr_process import OCR_PROCESS, OcrEngine, OCRProcessDied, OCRProcessError, OCRTimeoutError
from worker.runtime import SHUTDOWN, ShutdownRequested

RAISES, HANGS, KILLED, NOISY_EXIT = 301, 302, 303, 304  # as in fake_paddle/paddleocr.py
FAKE = Path(__file__).parent / "fake_paddle"
REAL_START = ocr_process.OcrProcess.ensure_started


def page(height=50):
    return np.zeros((height, 20, 3), np.uint8)


@pytest.fixture
def child(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", str(FAKE))
    monkeypatch.setattr(configuration, "OCR_TMP_DIR", tmp_path / "tmp")
    monkeypatch.setattr(OCR_PROCESS, "ensure_started", lambda: REAL_START(OCR_PROCESS))
    monkeypatch.setattr(ocr_process, "_POLL_SECONDS", 0.05)
    yield OCR_PROCESS
    OCR_PROCESS.stop()


def _env_of(pid):
    raw = Path(f"/proc/{pid}/environ").read_bytes()
    return dict(e.split("=", 1) for e in raw.decode().split("\0") if "=" in e)


def test_reads_pages_and_keeps_one_process(child):
    engine = OcrEngine()
    assert engine.predict(page()) == [
        {
            "rec_texts": ["page text"],
            "rec_scores": [0.9],
            "rec_polys": [[[10.0, 10.0], [90.0, 10.0], [90.0, 30.0], [10.0, 30.0]]],
        }
    ]
    pid = child._proc.pid
    engine.predict(page())
    assert child._proc.pid == pid != os.getpid()


def test_temp_dir_is_on_the_cache_volume(child, tmp_path):
    """PaddleX moves a finished download from there into the cache; only a rename is atomic."""
    OcrEngine()
    assert _env_of(child._proc.pid)["TMPDIR"] == str(tmp_path / "tmp")
    assert (tmp_path / "tmp").is_dir()


def test_large_page_crosses_the_pipe(child):
    assert OcrEngine().predict(np.zeros((5000, 7000, 3), np.uint8))


def test_exception_is_reported_and_the_process_survives(child):
    engine = OcrEngine()
    pid = child._proc.pid
    with pytest.raises(OCRProcessError, match="RuntimeError: inference failed"):
        engine.predict(page(RAISES))
    assert engine.predict(page())
    assert child._proc.pid == pid


def test_bad_model_fails_when_the_engine_is_built(child):
    with pytest.raises(OCRProcessError, match="unknown model"):
        OcrEngine(text_recognition_model_name="no_such_rec")


def test_hung_page_is_stopped_and_the_next_one_works(child):
    engine = OcrEngine()
    pid = child._proc.pid
    started = time.monotonic()
    with pytest.raises(OCRTimeoutError, match="longer than 0.5s"):
        engine.predict(page(HANGS), timeout=0.5)
    assert time.monotonic() - started < 5
    assert not Path(f"/proc/{pid}").exists()
    assert engine.predict(page())  # rebuilt in a new process


@pytest.mark.parametrize(
    "height,reason", [(KILLED, "SIGKILL, probably out of memory"), (NOISY_EXIT, "exit code 3")]
)
def test_dead_process_is_reported_and_replaced(child, height, reason):
    engine = OcrEngine()
    with pytest.raises(OCRProcessDied, match=reason):
        engine.predict(page(height))
    assert engine.predict(page())


def test_stop_request_ends_a_long_page_after_the_grace_period(child, monkeypatch):
    monkeypatch.setattr(ocr_process, "SHUTDOWN_GRACE", 0.3)
    engine = OcrEngine()
    threading.Timer(0.2, SHUTDOWN.set).start()
    started = time.monotonic()
    with pytest.raises(ShutdownRequested):
        engine.predict(page(HANGS))
    assert time.monotonic() - started < 5
    assert child._proc is None


def test_stop_request_lets_a_short_page_finish(child):
    engine = OcrEngine()
    SHUTDOWN.set()
    assert engine.predict(page())


def test_child_exits_when_the_worker_dies(child):
    OcrEngine()
    proc = child._proc
    child._conn.close()
    assert proc.wait(5) == 0


def test_missing_paddleocr_is_a_clear_error(child, monkeypatch, tmp_path):
    (tmp_path / "paddleocr.py").write_text("raise ImportError('libGL.so.1 is missing')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    with pytest.raises(OCRProcessError, match="libGL"):
        OcrEngine()
