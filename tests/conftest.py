"""
Shared pytest setup.

ocr_worker.py imports `paddleocr` and `pymupdf`, and reads several
environment variables, at *module import time*. To unit test the plumbing
logic (tag handling, config parsing, paperless API helpers) without
installing the heavy paddlepaddle/paddleocr/pymupdf binary packages, this
file installs fake stand-in modules and sets the required env vars before
any test module gets to `import ocr_worker`.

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
if "paddleocr" not in sys.modules:
    _fake_paddleocr = types.ModuleType("paddleocr")

    class _FakePaddleOCR:
        """Stand-in for paddleocr.PaddleOCR; records init kwargs only."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def predict(self, _image):  # pragma: no cover - not exercised
            return []

    _fake_paddleocr.PaddleOCR = _FakePaddleOCR
    sys.modules["paddleocr"] = _fake_paddleocr

if "pymupdf" not in sys.modules:
    _fake_pymupdf = types.ModuleType("pymupdf")
    _fake_pymupdf.Matrix = lambda *a, **k: None
    _fake_pymupdf.open = lambda *a, **k: None
    sys.modules["pymupdf"] = _fake_pymupdf


@pytest.fixture(autouse=True)
def _clear_ocr_results_cache():
    """Wipe the on-disk OCR results cache so tests don't leak cached text
    between each other (e.g. two tests using the same doc id/checksum)."""
    import ocr_worker

    def wipe():
        shutil.rmtree(ocr_worker.OCR_RESULTS_CACHE_DIR, ignore_errors=True)
        # AI outage-note markers live next to results/ and outlast a process.
        for marker in ocr_worker.Config.OCR_CACHE_DIR.glob("ai-outage-noted*"):
            marker.unlink(missing_ok=True)

    wipe()
    ocr_worker.OCR_RESULTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    yield
    wipe()


@pytest.fixture(autouse=True)
def _whole_list_tag_writes(monkeypatch):
    """Most tests assert on the single PATCH body of the whole-list write mode.
    Atomic bulk_edit writes (the default) are tested in test_atomic_tags.py."""
    import ocr_worker

    monkeypatch.setattr(ocr_worker.Config, "PAPERLESS_ATOMIC_TAGS", False)
    monkeypatch.setattr(ocr_worker, "_BULK_EDIT_UNAVAILABLE", False)


@pytest.fixture(autouse=True)
def _unconfirmed_patches(monkeypatch):
    """Most fakes answer a PATCH with an empty body, which the real worker
    rejects. That check is tested in test_boundaries_3.py."""
    import ocr_worker

    monkeypatch.setattr(
        ocr_worker, "_patch_document", lambda url, _doc_id, body: ocr_worker.SESSION.patch(url, json=body)
    )


@pytest.fixture(autouse=True)
def _fresh_process_state(monkeypatch):
    """main() moves the temp dir and locks the cache; runs collect stats."""
    import ocr_worker

    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setattr(ocr_worker, "_cache_lock_fh", None)
    monkeypatch.setattr(ocr_worker, "RUN_STATS", ocr_worker.RunStats())


@pytest.fixture(autouse=True)
def _reset_shutdown_state():
    """main() installs SIGTERM/SIGINT handlers and tests may request a
    shutdown; restore the handlers and clear the flags after every test."""
    import signal

    import ocr_worker

    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)
    ocr_worker.SHUTDOWN.clear()
    ocr_worker.WAKE.wait(0)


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
    import ocr_worker

    current: dict[int, list[int]] = {}
    real_process_document = ocr_worker.process_document

    def process_document(doc):
        if doc.get("id"):
            current[doc["id"]] = ocr_worker.get_tag_ids_from_doc(doc)
        return real_process_document(doc)

    def fetch_document_tags(doc_id):
        if doc_id not in current:
            raise ocr_worker.DocumentGoneError(doc_id)
        return list(current[doc_id])

    real_update_document = ocr_worker.update_document

    def update_document(doc_id, *args, **kwargs):
        written = real_update_document(doc_id, *args, **kwargs)
        current[doc_id] = list(written)
        return written

    monkeypatch.setattr(ocr_worker, "process_document", process_document)
    monkeypatch.setattr(ocr_worker, "fetch_document_tags", fetch_document_tags)
    monkeypatch.setattr(ocr_worker, "update_document", update_document)
    return current
