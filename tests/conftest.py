"""
Shared pytest setup.

The worker imports `pymupdf`, and reads several environment variables, at
*module import time*; PaddleOCR only runs in a child process. To unit test the plumbing
logic (tag handling, config parsing, paperless API helpers) without
installing the heavy paddlepaddle/paddleocr/pymupdf binary packages, this
file installs fake stand-ins and sets the required env vars before
any test module imports the worker.

pytest always imports a directory's conftest.py before collecting test
files in that directory, so the module-level code below runs first.

If you're adding a test that needs real OCR/PDF behaviour, write an
integration test gated behind the `integration` marker instead of relying
on these stubs (see pyproject.toml for marker registration).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import pytest

# Make the repo root importable (ocr_worker.py lives at the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# --- Minimum required env vars so Config validates at import time ----------
os.environ.setdefault("PAPERLESS_BASE_URL", "http://paperless.test")
os.environ.setdefault("PAPERLESS_API_TOKEN", "test-token")
# ocr_worker defaults OCR_CACHE_DIR to /app/.paddle_cache, which only exists
# inside the Docker image. Outside of it (e.g. CI runners, local dev) that
# path isn't writable, so point it at a temp dir before ocr_worker imports.
os.environ.setdefault("OCR_CACHE_DIR", str(Path(tempfile.gettempdir()) / "paddle_ocr_test_cache"))


# --- Fake heavy dependencies -------------------------------------------
class _FakeEngine:
    """Stand-in for ocr_process.OcrEngine; records init kwargs only."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def predict(self, _image, timeout=None):  # pragma: no cover - not exercised
        return []


if "pymupdf" not in sys.modules:
    _fake_pymupdf = types.ModuleType("pymupdf")
    _fake_pymupdf.Matrix = lambda *a, **k: None
    _fake_pymupdf.open = lambda *a, **k: None
    sys.modules["pymupdf"] = _fake_pymupdf


@pytest.fixture(autouse=True)
def _no_ocr_process(monkeypatch):
    """No test starts PaddleOCR's process unless it asks to (test_ocr_process.py)."""
    from worker import ocr_process, paddle_engine

    def refuse():
        raise AssertionError("a unit test tried to start the OCR process")

    monkeypatch.setattr(paddle_engine, "OcrEngine", _FakeEngine)
    monkeypatch.setattr(paddle_engine, "PPOCRV6_LANGS", paddle_engine.CORE_PPOCRV6_LANGS)
    monkeypatch.setattr(ocr_process.OCR_PROCESS, "ensure_started", refuse)
    yield
    ocr_process.OCR_PROCESS.stop()


@pytest.fixture(autouse=True)
def _clear_ocr_results_cache():
    """Wipe the on-disk OCR results cache so tests don't leak cached text
    between each other (e.g. two tests using the same doc id/checksum)."""
    from worker import configuration

    def wipe():
        shutil.rmtree(configuration.OCR_RESULTS_CACHE_DIR, ignore_errors=True)
        # AI outage-note markers live next to results/ and outlast a process.
        for marker in configuration.Config.OCR_CACHE_DIR.glob("ai-outage-noted*"):
            marker.unlink(missing_ok=True)

    wipe()
    configuration.OCR_RESULTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    yield
    wipe()


@pytest.fixture(autouse=True)
def _whole_list_tag_writes(monkeypatch):
    """Most tests assert on the single PATCH body of the whole-list write mode.
    Atomic bulk_edit writes (the default) are tested in test_atomic_tags.py."""
    from worker import configuration, paperless_api

    monkeypatch.setattr(configuration.Config, "PAPERLESS_ATOMIC_TAGS", False)
    monkeypatch.setattr(paperless_api, "_BULK_EDIT_UNAVAILABLE", False)


@pytest.fixture(autouse=True)
def _unconfirmed_patches(monkeypatch):
    """Most fakes answer a PATCH with an empty body, which the real worker
    rejects. That check is tested in test_boundaries_3.py."""
    from worker import paperless_api

    monkeypatch.setattr(
        paperless_api,
        "_patch_document",
        lambda url, _doc_id, body: paperless_api.SESSION.patch(url, json=body),
    )


@pytest.fixture(autouse=True)
def _fresh_process_state(monkeypatch):
    """main() locks the cache; runs collect stats."""
    from worker import paperless_api, pipeline, runtime, startup

    monkeypatch.setattr(startup, "_cache_lock_fh", None)
    monkeypatch.setattr(pipeline, "_BROKE_AI", set())
    monkeypatch.setattr(pipeline, "_UNSUPPORTED", set())
    monkeypatch.setattr(paperless_api, "_DONE_WARNED", set())
    monkeypatch.setattr(runtime, "RUN_STATS", runtime.RunStats())


@pytest.fixture(autouse=True)
def _reset_shutdown_state():
    """main() installs SIGTERM/SIGINT handlers and tests may request a
    shutdown; restore the handlers and clear the flags after every test."""
    import signal

    from worker import http_api, runtime

    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)
    runtime.SHUTDOWN.clear()
    http_api.WAKE.wait(0)


@pytest.fixture
def listed_tags_are_current(monkeypatch):
    """Serve each document's *listed* tags as its current tags in paperless.

    process_document() and update_document() re-read a document's tags with
    fetch_document_tags() before acting on them. Tests that hand
    process_document() a document dict get those tags back from that call,
    as if nothing had changed in paperless since the candidate list was
    fetched. The returned dict ({doc_id: [tag ids]}) can be edited (e.g.
    from a fake extract_text) to simulate changes made in paperless while
    the worker was busy; documents
    not in it are reported as deleted (DocumentGoneError). Tags written by a
    successful update_document() call are recorded in it too.
    """
    from worker import paperless_api, pipeline

    current: dict[int, list[int]] = {}
    real_process_document = pipeline.process_document

    def process_document(doc):
        if doc.get("id"):
            current[doc["id"]] = paperless_api.get_tag_ids_from_doc(doc)
        return real_process_document(doc)

    def fetch_document_tags(doc_id):
        if doc_id not in current:
            raise paperless_api.DocumentGoneError(doc_id)
        return list(current[doc_id])

    real_update_document = paperless_api.update_document

    def update_document(doc_id, *args, **kwargs):
        written = real_update_document(doc_id, *args, **kwargs)
        current[doc_id] = list(written)
        return written

    monkeypatch.setattr(pipeline, "process_document", process_document)
    monkeypatch.setattr(paperless_api, "fetch_document_tags", fetch_document_tags)
    monkeypatch.setattr(paperless_api, "update_document", update_document)
    return current
