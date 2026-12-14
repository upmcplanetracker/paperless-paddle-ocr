"""GET /status: the JSON a dashboard (Homepage customapi) reads."""

from __future__ import annotations

import json
import threading
import urllib.request

import pytest

import ocr_worker


@pytest.fixture
def status(monkeypatch):
    fresh = ocr_worker.WorkerStatus()
    monkeypatch.setattr(ocr_worker, "STATUS", fresh)
    monkeypatch.setattr(ocr_worker, "_MODEL_HEALTH", {})
    return fresh


def test_run_lifecycle_is_reported(status):
    status.begin_run()
    status.start_document(42, "paddle")
    status.page(10, 1600)
    snap = status.snapshot()
    assert snap["state"] == "running"
    assert snap["current"]["document"] == 42 and snap["current"]["pages_done"] == 10
    assert snap["current"]["pages_total"] == 1600

    stats = ocr_worker.RunStats(docs_found=3, docs_paddle=1, docs_ai=1, docs_failed=1, ai_pages=4)
    status.end_run(stats, ok=True)
    status.set_next_run(3600)
    snap = status.snapshot()
    assert snap["state"] == "idle" and snap["current"] is None and snap["runs"] == 1
    last = snap["last_run"]
    assert (last["found"], last["ocrd"], last["failed"], last["ai_pages"], last["ok"]) == (3, 2, 1, 4, True)
    assert last["ai_tokens_in"] is None  # not reported by the backend
    assert snap["next_run"] and snap["next_run"][-6] in "+-"  # ISO time with UTC offset


def test_status_endpoint_serves_json(status, monkeypatch):
    monkeypatch.setattr(ocr_worker.Config, "PAPERLESS_HEALTH_PORT", 0)
    server = ocr_worker.ThreadingHTTPServer(("127.0.0.1", 0), ocr_worker.HealthHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/status"
        with urllib.request.urlopen(url, timeout=5) as resp:
            assert resp.headers["Content-Type"] == "application/json"
            body = json.loads(resp.read())
        assert body["state"] == "starting" and body["ai"]["enabled"] in (True, False)
        assert body["healthy"] is True
    finally:
        server.shutdown()


def test_run_once_counts_found_documents_and_clears_current(status, monkeypatch):
    monkeypatch.setattr(ocr_worker, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(ocr_worker, "fetch_candidate_documents", lambda: [{"id": 1, "tags": []}])
    monkeypatch.setattr(ocr_worker, "resolve_ai_tag_ids", set)
    monkeypatch.setattr(ocr_worker.Config, "PAPERLESS_DELAY_SECONDS", 0)
    monkeypatch.setattr(ocr_worker, "RUN_STATS", ocr_worker.RunStats())

    def process(doc):
        ocr_worker.STATUS.start_document(doc["id"], "paddle")
        raise RuntimeError("boom")

    monkeypatch.setattr(ocr_worker, "process_document", process)
    ocr_worker.run_once()
    assert ocr_worker.RUN_STATS.docs_found == 1
    assert status.snapshot()["current"] is None
