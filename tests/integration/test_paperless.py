"""The whole worker, as a process, against a real paperless-ngx.

Unit tests fake paperless' answers, and a fake can be wrong in the same way
as the code. These check what the worker relies on: that writes are
confirmed, tags change, a redirect loses nothing, a deleted document is
recognised. PaddleOCR is faked (tests/fake_paddle), PDF rendering is real.
See docker-compose.yml here for how to run them.
"""

from __future__ import annotations

import http.server
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest
import requests

pytestmark = pytest.mark.integration

URL = os.environ.get("INTEGRATION_PAPERLESS_URL", "http://127.0.0.1:18000")
ROOT = Path(__file__).resolve().parents[2]
RAISES = 301  # tests/fake_paddle/paddleocr.py: a page this many pixels high fails


@pytest.fixture(scope="session")
def api():
    """An authenticated session, once paperless is up (first start migrates the database)."""
    deadline = time.monotonic() + 300
    while True:
        try:
            resp = requests.post(
                f"{URL}/api/token/", json={"username": "admin", "password": "integration-test"}, timeout=5
            )
            if resp.ok:
                break
        except requests.RequestException:
            pass
        assert time.monotonic() < deadline, "paperless did not start"
        time.sleep(3)
    session = requests.Session()
    session.headers["Authorization"] = f"Token {resp.json()['token']}"
    return session


def _tag(api, name):
    found = api.get(f"{URL}/api/tags/", params={"name__iexact": name}).json()["results"]
    if found:
        return found[0]["id"]
    resp = api.post(f"{URL}/api/tags/", json={"name": name})
    resp.raise_for_status()
    return resp.json()["id"]


def _version(api):
    major, minor = api.get(f"{URL}/api/tags/").headers["X-Version"].lstrip("v").split(".")[:2]
    return int(major), int(minor)


def _doc(api, doc_id):
    resp = api.get(f"{URL}/api/documents/{doc_id}/")
    resp.raise_for_status()
    return resp.json()


def _tags(api, doc_id):
    names = {
        t["id"]: t["name"] for t in api.get(f"{URL}/api/tags/", params={"page_size": 100}).json()["results"]
    }
    return {names[i] for i in _doc(api, doc_id)["tags"]}


@pytest.fixture
def queued(api, monkeypatch):
    """Upload a PDF whose pages have the given heights and tag it to_ocr; returns its ID."""
    monkeypatch.delitem(sys.modules, "pymupdf")  # conftest's stand-in
    import pymupdf

    created = []

    def upload(*heights):
        title = f"it-{uuid.uuid4().hex}"
        pdf = pymupdf.open()
        for height in heights:
            pdf.new_page(width=200, height=height).insert_text((10, 20), title)
        api.post(
            f"{URL}/api/documents/post_document/",
            files={"document": (f"{title}.pdf", pdf.tobytes(), "application/pdf")},
            data={"title": title},
        ).raise_for_status()
        deadline = time.monotonic() + 120
        while not (
            docs := api.get(f"{URL}/api/documents/", params={"title__icontains": title}).json()["results"]
        ):
            assert time.monotonic() < deadline, "paperless did not consume the PDF"
            time.sleep(1)
        doc_id = docs[0]["id"]
        # A tag the worker doesn't know must survive everything it does.
        tags = [_tag(api, "to_ocr"), _tag(api, "keep-me")]
        api.patch(f"{URL}/api/documents/{doc_id}/", json={"tags": tags, "content": "OLD"}).raise_for_status()
        created.append(doc_id)
        return doc_id

    yield upload
    for doc_id in created:
        api.delete(f"{URL}/api/documents/{doc_id}/")


@pytest.fixture
def run_worker(api, tmp_path):
    """Run ocr_worker.py once; returns the finished process with its log."""

    def run(url=URL, code=0, **env):
        settings = {
            "PAPERLESS_BASE_URL": url,
            "PAPERLESS_API_TOKEN": api.headers["Authorization"].split()[1],
            "PAPERLESS_RUN_MODE": "oneshot",
            "PAPERLESS_INPUT_TAG": "to_ocr",
            "PAPERLESS_OUTPUT_TAG": "ocr_done",
            "PAPERLESS_ERROR_TAG": "ocr_failed",
            "PAPERLESS_USE_EMBEDDED_TEXT": "false",
            "PAPERLESS_DELAY_SECONDS": "0",
            "PAPERLESS_HEALTH_PORT": "18099",
            "OCR_CACHE_DIR": str(tmp_path / "cache"),
            "OCR_DPI": "72",  # so a page's height in points is its height in pixels
            "PYTHONPATH": str(ROOT / "tests" / "fake_paddle"),
        }
        proc = subprocess.run(
            [sys.executable, str(ROOT / "ocr_worker.py")],
            env={**os.environ, **settings, **env},
            capture_output=True,
            text=True,
            timeout=180,
        )
        log = proc.stdout + proc.stderr
        assert proc.returncode == code, log
        return log

    return run


@pytest.mark.parametrize("atomic", ["true", "false"])
def test_document_is_ocrd_and_retagged(api, queued, run_worker, atomic):
    doc_id = queued(200, 220)
    log = run_worker(PAPERLESS_ATOMIC_TAGS=atomic)
    assert _doc(api, doc_id)["content"] == "page text\n\npage text", log
    assert _tags(api, doc_id) == {"keep-me", "paddle_processed", "ocr_done"}, log
    assert "no usable bulk_edit" not in log
    if atomic == "true":
        # 2.x changes tags at once; 3.5+ only queues it, which must be noticed.
        assert ("queues bulk tag changes" in log) is (_version(api) >= (3, 5)), log


def test_unreadable_page_is_marked_and_tagged(api, queued, run_worker):
    doc_id = queued(200, RAISES, 220)
    log = run_worker()
    assert "page 2 could not be read" in _doc(api, doc_id)["content"], log
    assert _tags(api, doc_id) == {"keep-me", "paddle_processed", "ocr_done", "ocr_partial"}, log


def test_unreadable_document_gets_the_error_tag_and_keeps_its_text(api, queued, run_worker):
    doc_id = queued(RAISES)
    log = run_worker()
    assert _doc(api, doc_id)["content"] == "OLD", log
    assert _tags(api, doc_id) == {"keep-me", "ocr_failed"}, log


@pytest.mark.parametrize("status,written", [(301, False), (308, True)])
def test_redirecting_address_never_loses_text(api, queued, run_worker, status, written):
    """/x redirects to /moved/x, which is passed on to paperless.

    One address for both, like http -> https on a real host: requests drops
    the token on a redirect to another host or port.
    """

    class Front(http.server.BaseHTTPRequestHandler):
        def _any(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not self.path.startswith("/moved"):
                self.send_response(status)
                self.send_header("Location", "/moved" + self.path)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            keep = {k: v for k, v in self.headers.items() if k in ("Authorization", "Content-Type")}
            answer = requests.request(
                self.command, URL + self.path.removeprefix("/moved"), data=body, headers=keep, timeout=60
            )
            self.send_response(answer.status_code)
            self.send_header("Content-Type", answer.headers.get("Content-Type", ""))
            self.send_header("Content-Length", str(len(answer.content)))
            self.end_headers()
            self.wfile.write(answer.content)

        do_GET = do_POST = do_PATCH = _any  # noqa: N815

        def log_message(self, *_a):
            pass

    for name in (
        "paddle_processing",
        "paddle_processed",
        "ocr_done",
        "ocr_failed",
        "ocr_skipped",
        "ocr_partial",
    ):
        _tag(api, name)
    doc_id = queued(200)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Front)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        log = run_worker(url=f"http://127.0.0.1:{server.server_port}")
    finally:
        server.shutdown()
        server.server_close()
    if written:
        assert _doc(api, doc_id)["content"] == "page text", log
    else:
        assert "set PAPERLESS_BASE_URL to the final address" in log
        assert _doc(api, doc_id)["content"] == "OLD", log
        assert _tags(api, doc_id) == {"keep-me", "to_ocr"}, log


def test_answers_the_worker_depends_on(api, queued, monkeypatch):
    """Deleted documents, and downloads that say how long they are."""
    from worker import paperless_api
    from worker.configuration import Config

    monkeypatch.setattr(Config, "PAPERLESS_BASE_URL", URL)
    monkeypatch.setitem(paperless_api.SESSION.headers, "Authorization", api.headers["Authorization"])
    with pytest.raises(paperless_api.DocumentGoneError):
        paperless_api.fetch_document_tags(99_999_999)

    doc_id = queued(200)
    resp = paperless_api.SESSION.get(
        f"{URL}/api/documents/{doc_id}/download/", headers={"Accept-Encoding": "identity"}
    )
    assert int(resp.headers["Content-Length"]) == len(resp.content)
    meta = api.get(f"{URL}/api/documents/{doc_id}/metadata/").json()
    assert len(resp.content) == (
        meta["archive_size"] if meta["has_archive_version"] else meta["original_size"]
    )


def test_reapplied_input_tag_completes_a_partial_document(api, queued, run_worker):
    """The processed tag it already has must not hide it, and good pages aren't read again."""
    doc_id = queued(200, RAISES, 220)
    run_worker()
    tags = [*_doc(api, doc_id)["tags"], _tag(api, "to_ocr")]
    api.patch(f"{URL}/api/documents/{doc_id}/", json={"tags": tags}).raise_for_status()
    log = run_worker(FAKE_PADDLE_WORKS="1")
    assert "Reading only page(s) 2 again; 2 page(s) kept" in log
    assert _doc(api, doc_id)["content"] == "page text\n\npage text\n\npage text", log
    assert _tags(api, doc_id) == {"keep-me", "paddle_processed", "ocr_done"}, log


def test_notes_blank_content_and_permissions_are_understood(api, queued, monkeypatch):
    from worker import paperless_api, vision
    from worker.configuration import Config

    monkeypatch.setattr(Config, "PAPERLESS_BASE_URL", URL)
    monkeypatch.setitem(paperless_api.SESSION.headers, "Authorization", api.headers["Authorization"])
    doc_id = queued(200)
    assert not vision._note_exists(doc_id, "hello")
    vision._post_note(doc_id, "hello")
    assert vision._note_exists(doc_id, "hello")

    assert not paperless_api.has_no_content(doc_id)
    api.patch(f"{URL}/api/documents/{doc_id}/", json={"content": ""}).raise_for_status()
    assert paperless_api.has_no_content(doc_id)

    listed = paperless_api._paginate_documents({"fields": paperless_api._LIST_FIELDS, "page_size": 100})
    assert {d["user_can_change"] for d in listed if d["id"] == doc_id} == {True}


def test_dry_run_changes_nothing(api, queued, run_worker):
    doc_id = queued(200)
    before = _doc(api, doc_id)
    run_worker(PAPERLESS_DRY_RUN="true")
    after = _doc(api, doc_id)
    assert (after["content"], after["tags"]) == (before["content"], before["tags"])
