"""GET /status: the JSON a dashboard (Homepage customapi) reads."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from worker import accounts, configuration, http_api, paperless_api, pipeline, runtime, worker_status


@pytest.fixture
def status(monkeypatch):
    fresh = worker_status.WorkerStatus()
    monkeypatch.setattr(worker_status, "STATUS", fresh)
    monkeypatch.setattr(accounts, "_MODEL_HEALTH", {})
    return fresh


def test_run_lifecycle_is_reported(status):
    status.begin_run()
    status.start_document(42, "paddle")
    status.page(10, 1600)
    snap = status.snapshot()
    assert snap["state"] == "running"
    assert snap["current"]["document"] == 42 and snap["current"]["pages_done"] == 10
    assert snap["current"]["pages_total"] == 1600

    stats = runtime.RunStats(docs_found=3, docs_paddle=1, docs_ai=1, docs_failed=1, ai_pages=4)
    status.end_run(stats, ok=True)
    status.set_next_run(3600)
    snap = status.snapshot()
    assert snap["state"] == "idle" and snap["current"] is None and snap["runs"] == 1
    last = snap["last_run"]
    assert (last["found"], last["ocrd"], last["failed"], last["ai_pages"], last["ok"]) == (3, 2, 1, 4, True)
    assert last["ai_tokens_in"] is None  # not reported by the backend
    assert snap["next_run"] and snap["next_run"][-6] in "+-"  # ISO time with UTC offset


def test_status_endpoint_serves_json(status, monkeypatch):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_HEALTH_PORT", 0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), http_api.HealthHandler)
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
    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(paperless_api, "fetch_candidate_documents", lambda: [{"id": 1, "tags": []}])
    monkeypatch.setattr(paperless_api, "resolve_ai_tag_ids", set)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DELAY_SECONDS", 0)
    monkeypatch.setattr(runtime, "RUN_STATS", runtime.RunStats())

    def process(doc):
        worker_status.STATUS.start_document(doc["id"], "paddle")
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "process_document", process)
    pipeline.run_once()
    assert runtime.RUN_STATS.docs_found == 1
    assert status.snapshot()["current"] is None


def test_documents_the_worker_leaves_alone_are_listed(status):
    stats = runtime.RunStats(already_done=set(range(1, 31)), view_only={5, 6, 7}, changeable={6})
    status.end_run(stats, ok=True)
    last = status.snapshot()["last_run"]
    assert last["already_done"] == 30 and last["already_done_ids"] == list(range(1, 21))
    # 6 may be changed by another user, who gets it done.
    assert last["view_only"] == 2 and last["view_only_ids"] == [5, 7]
