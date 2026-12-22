"""Third boundary audit: writes that looked saved but weren't, failures blamed
on the wrong thing, and work lost across restarts. Each test pins one way the
worker used to lose text, drain its queue or redo finished OCR.
"""

from __future__ import annotations

import fcntl
import http.server
import json
import logging
import os
import tempfile
import threading
import time
from unittest.mock import MagicMock

import pytest
import requests
from PIL import Image

import ocr_worker
import vision_llm
from worker import (
    configuration,
    http_api,
    imaging,
    ocr_cache,
    paddle_engine,
    paperless_api,
    pipeline,
    recognition,
    runtime,
    startup,
    vision,
    worker_status,
)

# conftest swaps in an unchecked version for the other test files.
REAL_PATCH_DOCUMENT = paperless_api._patch_document

INPUT, PROCESSING, PROCESSED, ERROR = 7, 11, 10, 30
TAG_IDS = {
    "to_ocr": INPUT,
    "paddle_processing": PROCESSING,
    "paddle_processed": PROCESSED,
    "ocr_failed": ERROR,
}
PDF = b"%PDF-1.7 body"
DRF_404 = {"detail": "No Document matches the given query."}


def _response(json_data=None, status_code=200, content=b"", headers=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = status_code < 400
    if isinstance(json_data, Exception):
        resp.json.side_effect = json_data
    else:
        resp.json.return_value = json_data
    resp.content = content
    resp.headers = {"Content-Length": str(len(content))} if headers is None else headers
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}", response=resp)
    return resp


HTML = requests.exceptions.JSONDecodeError("not JSON", "<html>", 0)


@pytest.fixture
def tags(monkeypatch):
    cfg = configuration.Config
    for name, value in {
        "PAPERLESS_DRY_RUN": False,
        "PAPERLESS_INPUT_TAG": "to_ocr",
        "PAPERLESS_PROCESSING_TAG": "paddle_processing",
        "PAPERLESS_PROCESSED_TAG": "paddle_processed",
        "PAPERLESS_OUTPUT_TAG": None,
        "PAPERLESS_ERROR_TAG": "ocr_failed",
        "PAPERLESS_USE_EMBEDDED_TEXT": False,
        "PAPERLESS_DELAY_SECONDS": 0,
    }.items():
        monkeypatch.setattr(cfg, name, value)
    monkeypatch.setattr(
        paperless_api, "get_or_create_tag_id", lambda name: TAG_IDS.get(name) if name else None
    )


@pytest.fixture
def ledger(monkeypatch, tmp_path):
    monkeypatch.setattr(configuration, "RECOVERY_LEDGER_PATH", tmp_path / "recoveries.json")
    return configuration.RECOVERY_LEDGER_PATH


@pytest.fixture
def paperless(monkeypatch, tags, ledger):
    """One paperless document (id 1) whose tags and content can be inspected."""
    state = {"tags": [INPUT], "content": "old text", "download": PDF}

    def get(url, params=None, **_k):
        if url.endswith("/download/"):
            return _response(content=state["download"])
        return _response({"id": 1, "tags": list(state["tags"])})

    def patch(_url, json=None, **_k):
        state["tags"] = json.get("tags", state["tags"])
        state["content"] = json.get("content", state["content"])
        return _response({"id": 1})

    monkeypatch.setattr(paperless_api, "_patch_document", REAL_PATCH_DOCUMENT)
    state["get"], state["patch"] = MagicMock(side_effect=get), MagicMock(side_effect=patch)
    monkeypatch.setattr(paperless_api.SESSION, "get", state["get"])
    monkeypatch.setattr(paperless_api.SESSION, "patch", state["patch"])
    return state


DOC = {"id": 1, "title": "x", "tags": [INPUT]}


def _cached_files():
    return sorted(p.name for p in configuration.OCR_RESULTS_CACHE_DIR.iterdir())


# --- writes that looked saved ---------------------------------------------------


@pytest.fixture
def redirecting_server():
    """Redirects /r<status> to /final, which answers 200 like paperless does to an empty PATCH."""
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def _any(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append((self.command, self.path, body))
            redirect = self.path.startswith("/r")
            self.send_response(int(self.path[2:]) if redirect else 200)
            if redirect:
                self.send_header("Location", "/final")
            self.send_header("Content-Length", "0" if redirect else "2")
            self.end_headers()
            if not redirect:
                self.wfile.write(b"{}")

        do_GET = do_PATCH = do_POST = _any  # noqa: N815

        def log_message(self, *_a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("method", ["PATCH", "POST"])
@pytest.mark.parametrize("status", [301, 302, 303])
def test_redirected_write_is_an_error_not_a_success(redirecting_server, method, status):
    """requests drops the body on these; the 200 that follows confirmed nothing."""
    url, seen = redirecting_server
    session = paperless_api.TimeoutSession(5)
    session.trust_env = False
    with pytest.raises(runtime.UnexpectedResponseError, match="PAPERLESS_BASE_URL"):
        session.request(method, f"{url}/r{status}", json={"content": "text"})
    assert [path for _, path, _ in seen] == [f"/r{status}"]


def test_redirects_that_keep_the_body_and_reads_are_followed(redirecting_server):
    url, seen = redirecting_server
    session = paperless_api.TimeoutSession(5)
    session.trust_env = False
    assert session.patch(f"{url}/r308", json={"content": "text"}).ok  # Caddy's http -> https
    assert seen[-1] == ("PATCH", "/final", b'{"content": "text"}')
    assert session.get(f"{url}/r301").ok


@pytest.mark.parametrize("answer", [HTML, {}, {"id": 2}, ["x"]])
def test_unconfirmed_content_update_keeps_the_cached_text(monkeypatch, paperless, answer):
    monkeypatch.setattr(recognition, "extract_text", lambda *_a, **_k: "hours of OCR")
    claim = paperless["patch"].side_effect

    def patch(url, json=None, **k):
        return _response(answer) if "content" in json else claim(url, json=json, **k)

    paperless["patch"].side_effect = patch
    pipeline.process_document(dict(DOC))

    assert [n for n in _cached_files() if n.endswith(".txt")]
    assert paperless["tags"] == [INPUT]  # still queued, claim released
    assert runtime.RUN_STATS.docs_retry == 1


def test_unconfirmed_bulk_edit_is_an_error(monkeypatch, paperless):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ATOMIC_TAGS", True)
    monkeypatch.setattr(paperless_api.SESSION, "post", MagicMock(return_value=_response(HTML)))
    with pytest.raises(requests.RequestException):
        paperless_api.update_document(1, add=["paddle_processing"])


# --- 404s that aren't paperless' --------------------------------------------------


def test_proxy_404_does_not_discard_finished_ocr(monkeypatch, paperless):
    """Traefik answers 404 for a container that is restarting."""

    def ocr(*_a, **_k):
        paperless["get"].side_effect = lambda *_a, **_k: _response(HTML, 404)
        return "hours of OCR"

    monkeypatch.setattr(recognition, "extract_text", ocr)
    pipeline.process_document(dict(DOC))
    assert [n for n in _cached_files() if n.endswith(".txt")]


def test_paperless_404_still_means_deleted(paperless):
    paperless["get"].side_effect = lambda *_a, **_k: _response(DRF_404, 404)
    with pytest.raises(paperless_api.DocumentGoneError):
        paperless_api.fetch_document_tags(1)


def test_proxy_404_does_not_switch_off_atomic_tags(monkeypatch, paperless):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ATOMIC_TAGS", True)
    monkeypatch.setattr(paperless_api.SESSION, "post", MagicMock(return_value=_response(HTML, 404)))
    with pytest.raises(runtime.UnexpectedResponseError):
        paperless_api.update_document(1, add=["paddle_processing"])
    assert paperless_api._BULK_EDIT_UNAVAILABLE is False


def test_list_that_shrinks_between_pages_ends_normally(monkeypatch):
    pages = [
        _response({"results": [{"id": 1}], "next": "p2"}),
        _response({"detail": "Invalid page."}, 404),
    ]
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(side_effect=pages))
    assert [d["id"] for d in paperless_api._paginate_documents({})] == [1]


# --- downloads ----------------------------------------------------------------------


def _serve(paperless, content, headers, metadata):
    real = paperless["get"].side_effect

    def get(url, params=None, **k):
        if url.endswith("/download/"):
            return _response(content=content, headers=headers)
        if url.endswith("/metadata/"):
            return metadata
        return real(url, params=params, **k)

    paperless["get"].side_effect = get


@pytest.mark.parametrize(
    "size,metadata,ocrd",
    [
        (len(PDF) + 100, None, False),
        (len(PDF), None, True),
        (None, _response(HTML, 500), True),  # can't check: use it, as before
    ],
)
def test_short_download_without_framing_is_not_ocrd(monkeypatch, paperless, size, metadata, ocrd):
    extract = MagicMock(return_value="text")
    monkeypatch.setattr(recognition, "extract_text", extract)
    metadata = metadata or _response({"has_archive_version": True, "archive_size": size, "original_size": 1})
    _serve(paperless, PDF, {}, metadata)
    pipeline.process_document(dict(DOC))
    assert extract.called is ocrd
    assert paperless["tags"] == ([PROCESSED] if ocrd else [INPUT])


def test_framed_download_makes_no_metadata_call(monkeypatch, paperless):
    monkeypatch.setattr(recognition, "extract_text", lambda *_a, **_k: "text")
    pipeline.process_document(dict(DOC))
    assert not [c for c in paperless["get"].call_args_list if "metadata" in c.args[0]]


def test_pdf_without_pages_fails_instead_of_finishing_as_blank(monkeypatch, paperless):
    monkeypatch.setattr(imaging, "pdf_page_count", lambda *_a: 0)
    pipeline.process_document(dict(DOC))
    assert paperless["tags"] == [ERROR]


@pytest.mark.parametrize("magic", [b"II+\x00", b"MM\x00+"])
def test_bigtiff_is_recognised(magic):
    assert imaging.sniff_mime_type(magic + b"\x08\x00" * 20) == "image/tiff"


# --- text that can't be stored ----------------------------------------------------------


def test_lone_surrogate_is_replaced_before_checkpoint_and_cache(tmp_path):
    checkpoint = ocr_cache.PageCheckpoint(tmp_path / "1-k.pages", 1)
    pages = [(1, Image.new("RGB", (4, 4))), (2, Image.new("RGB", (4, 4)))]
    recognize = MagicMock(return_value=("bad \ud83d\x00 text", None))
    recognize.progress_detail = None
    parts = recognition._ocr_pages(None, pages, 2, 1, on_page=checkpoint.append, recognize=recognize)
    assert parts == ["bad \ufffd text"] * 2
    assert checkpoint.load() == parts


def test_single_page_with_a_surrogate_finishes(monkeypatch, paperless):
    monkeypatch.setattr(recognition, "extract_text", lambda *_a, **_k: "caf\ud800 ok")
    pipeline.process_document(dict(DOC))
    assert paperless["content"] == "caf\ufffd ok"
    assert paperless["tags"] == [PROCESSED]


def test_failed_encode_leaves_no_temp_file(tmp_path):
    with pytest.raises(UnicodeEncodeError):
        ocr_cache._atomic_write_text(tmp_path / "f", "\ud800")
    assert list(tmp_path.iterdir()) == []


# --- who is to blame -------------------------------------------------------------------


def _engine(monkeypatch, works):
    """PaddleOCR engines that fail or work per build; returns the build log."""
    builds = []
    paddle_engine._OCR_ENGINES.clear()

    class Engine:
        def __init__(self, **_k):
            self.ok = works[min(len(builds), len(works) - 1)]
            builds.append(self.ok)

        def predict(self, _image):
            if not self.ok:
                raise RuntimeError("CL_OUT_OF_RESOURCES")
            return []

    monkeypatch.setattr(paddle_engine, "PaddleOCR", Engine)
    monkeypatch.setattr(recognition, "extract_text", MagicMock(side_effect=RuntimeError("inference failed")))
    return builds


def test_dead_ocr_runtime_keeps_the_queue(monkeypatch, paperless, request):
    request.addfinalizer(paddle_engine._OCR_ENGINES.clear)
    _engine(monkeypatch, [False])
    with pytest.raises(runtime.OCREngineUnavailableError, match="stopped working"):
        pipeline.process_document(dict(DOC))
    assert paperless["tags"] == [INPUT]
    assert paddle_engine._OCR_ENGINES == {}  # rebuilt on the next run


@pytest.mark.parametrize("works,builds", [([True], 1), ([False, True], 2)])
def test_document_is_error_tagged_when_the_engine_works_or_recovers(
    monkeypatch, paperless, request, works, builds
):
    """Otherwise one document that breaks the GPU context would block the queue forever."""
    request.addfinalizer(paddle_engine._OCR_ENGINES.clear)
    built = _engine(monkeypatch, works)
    pipeline.process_document(dict(DOC))
    assert paperless["tags"] == [ERROR]
    assert len(built) == builds


@pytest.mark.parametrize(
    "probe,held",
    [
        (vision_llm.LLMTimeoutError("hangs"), True),
        (vision_llm.LLMUnavailableError("refused"), True),
        (vision_llm.LLMRequestError("odd answer"), False),
        (None, False),
    ],
)
def test_llm_timeout_blames_the_page_only_if_the_server_answers(monkeypatch, probe, held):
    client = MagicMock()
    client.probe.side_effect = probe
    monkeypatch.setattr(vision, "get_ai_client", lambda _m=None: client)
    timeout = vision_llm.LLMTimeoutError("no answer in 120s")
    if held:
        with pytest.raises(vision_llm.LLMUnavailableError):
            vision.confirm_llm_answers(1, None, timeout)
    else:
        vision.confirm_llm_answers(1, None, timeout)


def test_claim_that_timed_out_is_released_and_not_counted(monkeypatch, paperless, ledger):
    """paperless added the tag; only the answer was lost."""
    apply = paperless["patch"].side_effect
    calls = []

    def patch(url, json=None, **k):
        calls.append(json)
        apply(url, json=json, **k)
        if len(calls) == 1:
            raise requests.ReadTimeout("read timed out")
        return _response({"id": 1})

    paperless["patch"].side_effect = patch
    extract = MagicMock()
    monkeypatch.setattr(recognition, "extract_text", extract)
    pipeline.process_document(dict(DOC))
    extract.assert_not_called()
    assert paperless["tags"] == [INPUT]
    assert not ledger.exists()


# --- restarts and the cache ---------------------------------------------------------------


def _old_file(name):
    path = configuration.OCR_RESULTS_CACHE_DIR / name
    path.write_text("finished OCR")
    os.utime(path, (time.time() - 90 * 86400,) * 2)
    return path


def test_old_results_survive_startup_and_queued_documents(monkeypatch):
    """A worker off for 90 days deleted finished OCR just before using it."""
    for module, name in (
        (startup, "acquire_singleton_lock"),
        (startup, "acquire_cache_lock"),
        (paperless_api, "wait_for_paperless"),
        (http_api, "start_health_server"),
        (startup, "ensure_model_tags_exist"),
    ):
        monkeypatch.setattr(module, name, lambda: None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RUN_MODE", "oneshot")
    mine, queued, gone = _old_file("1-a.txt"), _old_file("12-a.txt"), _old_file("120-a.txt")

    def run_once():
        assert mine.exists() and queued.exists() and gone.exists()
        runtime.RUN_STATS.retry_later(1)
        runtime.RUN_STATS.hold(12)

    monkeypatch.setattr(pipeline, "run_once", run_once)
    ocr_worker.main()
    assert mine.exists() and queued.exists()
    assert not gone.exists()


def test_temp_files_live_on_the_cache_volume_and_leftovers_go(monkeypatch, tmp_path):
    """PaddleX moves a model from the temp dir into the cache; only a rename is atomic."""
    monkeypatch.setattr(configuration.Config, "OCR_CACHE_DIR", tmp_path)
    (tmp_path / "tmp" / "half-a-model").mkdir(parents=True)
    startup.use_cache_tmpdir()
    with tempfile.TemporaryDirectory() as td:
        assert os.path.dirname(td) == str(tmp_path / "tmp")
        assert os.stat(td).st_dev == os.stat(tmp_path).st_dev
    assert list((tmp_path / "tmp").iterdir()) == []


def test_second_worker_on_the_same_cache_refuses_to_start(monkeypatch, tmp_path):
    import fcntl

    monkeypatch.setattr(configuration.Config, "OCR_CACHE_DIR", tmp_path)
    with open(tmp_path / ".worker.lock", "a+") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit):
            startup.acquire_cache_lock()
    startup.acquire_cache_lock()


def test_cache_without_flock_support_only_warns(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(configuration.Config, "OCR_CACHE_DIR", tmp_path)
    monkeypatch.setattr(fcntl, "flock", MagicMock(side_effect=OSError(95, "not supported")))
    startup.acquire_cache_lock()
    assert "won't be noticed" in caplog.text


def test_unreadable_ledger_is_not_overwritten(monkeypatch, ledger):
    ledger.write_text(json.dumps({"5": 2}))
    path_type = type(ledger)
    with monkeypatch.context() as m:
        m.setattr(path_type, "read_text", MagicMock(side_effect=OSError(5, "I/O error")))
        ocr_cache._note_released_claim(9)
    assert json.loads(ledger.read_text()) == {"5": 2}


def test_cache_key_follows_render_settings_but_defaults_keep_old_keys(monkeypatch):
    cfg = configuration.Config
    assert ocr_cache._render_signature(False) == ocr_cache._render_signature(True) == ""
    monkeypatch.setattr(cfg, "OCR_DPI", 300)
    monkeypatch.setattr(cfg, "OCR_DOC_UNWARPING", False)
    monkeypatch.setattr(cfg, "AI_OCR_DPI", 200)
    assert ocr_cache._render_signature(False) == "dpi:300|no-unwarping"
    assert ocr_cache._render_signature(True) == "dpi:200"


# --- work nobody came back for -------------------------------------------------------------


def test_webhook_only_worker_retries_what_a_run_left_queued(monkeypatch):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INTERVAL_SECONDS", 0)
    assert ocr_worker.next_wait_timeout() is None
    assert ocr_worker.next_wait_timeout(retry=True) == ocr_worker.WEBHOOK_ONLY_RETRY_SECONDS
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INTERVAL_SECONDS", 60)
    assert ocr_worker.next_wait_timeout(retry=True) == 60


def test_documents_left_queued_show_in_status_and_summary(caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    stats = runtime.RunStats()
    stats.retry_later(1)
    stats.retry_later(1)
    status = worker_status.WorkerStatus()
    status.end_run(stats, ok=True)
    worker_status.log_run_summary(stats)
    assert status.last_run["retry"] == 1
    assert "1 left queued after an error" in caplog.text


# --- environment -----------------------------------------------------------------------------


def test_dry_run_creates_no_tags_and_lists_nothing_for_a_missing_input_tag(monkeypatch):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", True)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", "to_ocr")
    paperless_api._TAG_ID_CACHE.clear()
    get = MagicMock(return_value=_response({"results": []}))
    post = MagicMock()
    monkeypatch.setattr(paperless_api.SESSION, "get", get)
    monkeypatch.setattr(paperless_api.SESSION, "post", post)
    assert paperless_api.fetch_candidate_documents() == []
    post.assert_not_called()
    assert all(c.args[0].endswith("/api/tags/") for c in get.call_args_list)


def test_unknown_log_level_is_a_config_error(monkeypatch):
    monkeypatch.setattr(configuration, "CONFIG_ERRORS", [])
    monkeypatch.setenv("LOG_LEVEL", "verbose")
    assert configuration._env_log_level("LOG_LEVEL", "INFO") == "INFO"
    assert "LOG_LEVEL" in configuration.CONFIG_ERRORS[0]


def test_startup_timeout_names_the_last_problem(monkeypatch):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_STARTUP_TIMEOUT", 0.05)
    monkeypatch.setattr(runtime, "_interruptible_sleep", lambda _s: time.sleep(0.1))
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=_response(HTML, 502)))
    with pytest.raises(RuntimeError, match="HTTP 502"):
        paperless_api.wait_for_paperless()


# --- LLM answers ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text", ["[[NO_TEXT]].", "`[[NO_TEXT]]`", '"[[NO_TEXT]]"', "[[NO\\_TEXT]]", "**[[no_text]]**"]
)
def test_no_text_marker_variants_mean_a_blank_page(text):
    assert vision_llm.clean_transcription(text) == ""


def test_marker_inside_real_text_is_kept():
    assert vision_llm.clean_transcription("Total 5\n[[NO_TEXT]]") == "Total 5\n[[NO_TEXT]]"


def _llm(*bodies, provider="openrouter"):
    session = MagicMock()
    session.post.side_effect = [_response(b) for b in bodies]
    settings = vision_llm.build_settings(provider, "http://llm.test", "m", "k", retries=1)
    return vision_llm.VisionLLMClient(settings, session=session, sleep=lambda _s: None)


PAGE = Image.new("RGB", (8, 8))
GOOD = {"choices": [{"message": {"content": "text"}, "finish_reason": "stop"}]}


def _relayed(code):
    return {"error": {"code": code, "message": "upstream"}}


def test_relayed_overload_is_retried_like_the_http_status():
    assert _llm(_relayed(502), GOOD).transcribe(PAGE) == "text"


@pytest.mark.parametrize("bodies", [[_relayed(429)] * 2, [_relayed("503")] * 2, [_relayed(402)]])
def test_relayed_outage_holds_documents(bodies):
    with pytest.raises(vision_llm.LLMUnavailableError):
        _llm(*bodies).transcribe(PAGE)


def test_relayed_page_error_still_fails_the_page():
    with pytest.raises(vision_llm.LLMRequestError):
        _llm(_relayed(403)).transcribe(PAGE)


@pytest.mark.parametrize(
    "provider,body",
    [
        ("openrouter", {"choices": [{"message": {"content": "half a pa"}, "finish_reason": "error"}]}),
        (
            "anthropic",
            {
                "content": [{"type": "text", "text": "half a pa"}],
                "stop_reason": "model_context_window_exceeded",
            },
        ),
    ],
)
def test_partial_answer_is_not_saved_as_the_page(provider, body):
    with pytest.raises(vision_llm.LLMRequestError):
        _llm(body, provider=provider).transcribe(PAGE)
