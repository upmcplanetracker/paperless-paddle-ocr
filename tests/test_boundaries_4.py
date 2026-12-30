"""Fourth boundary audit: documents that waited forever without a word, one bad
page holding up the LLM queue, and answers that were slow, lost or misread.
Apart from a few counterparts that show what must not change, each test fails
without its fix.
"""

from __future__ import annotations

import http.server
import logging
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from PIL import Image
from test_boundaries_3 import (
    DOC,
    ERROR,
    INPUT,
    PROCESSED,
    TAG_IDS,
    _cached_files,
    _response,
    ledger,  # noqa: F401 - fixture
    paperless,  # noqa: F401 - fixture
    tags,  # noqa: F401 - fixture
)

import ocr_worker
import vision_llm
from worker import (
    accounts,
    configuration,
    imaging,
    ocr_cache,
    paperless_api,
    pipeline,
    recognition,
    runtime,
    startup,
    vision,
    worker_status,
)

PARTIAL, SKIPPED = 40, 50
CONFIG = configuration.Config


@pytest.fixture
def queue(monkeypatch, paperless):  # noqa: F811
    """run_once() against a list of documents; paddle OCR answers "text"."""
    ids = {**TAG_IDS, "ocr_partial": PARTIAL, "ocr_skipped": SKIPPED}
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", lambda name: ids.get(name) if name else None)
    monkeypatch.setattr(CONFIG, "PAPERLESS_PARTIAL_TAG", "ocr_partial")
    monkeypatch.setattr(CONFIG, "PAPERLESS_SKIPPED_TAG", "ocr_skipped")
    monkeypatch.setattr(CONFIG, "PAPERLESS_REPROCESS", False)
    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(pipeline.paddle_engine, "get_ocr_engine", MagicMock())
    monkeypatch.setattr(recognition, "extract_text", MagicMock(return_value="text"))
    single, extra = paperless["get"].side_effect, {}

    def get(url, params=None, **k):
        if not url.endswith("/api/documents/"):
            return single(url, params=params, **k)
        none = {int(i) for i in str((params or {}).get("tags__id__none", "")).split(",") if i}
        listed = [] if none & set(paperless["tags"]) else [{**DOC, "tags": list(paperless["tags"]), **extra}]
        return _response({"results": listed, "next": None})

    paperless["get"].side_effect = get
    paperless["extra"] = extra
    paperless["downloads"] = lambda: [
        c for c in paperless["get"].call_args_list if c.args[0].endswith("/download/")
    ]
    return paperless


# --- documents nobody came back for ------------------------------------------------------


@pytest.mark.parametrize("retry_tag", [PARTIAL, ERROR])
def test_reapplying_the_input_tag_retries_a_partial_or_failed_document(queue, retry_tag):
    """The log and the docs say to do this, but the processed tag hid the document."""
    queue["tags"] = [INPUT, PROCESSED, retry_tag]
    pipeline.run_once()
    assert queue["content"] == "text"
    assert queue["tags"] == [PROCESSED]


def test_finished_document_with_the_input_tag_is_skipped_but_reported_once(queue, caplog):
    queue["tags"] = [INPUT, PROCESSED]
    pipeline.run_once()
    pipeline.run_once()
    assert queue["content"] == "old text"
    assert caplog.text.count("remove 'paddle_processed' from it") == 1
    assert runtime.RUN_STATS.already_done == {1}


def test_partial_document_is_not_repeated_without_an_input_tag(monkeypatch, queue):
    monkeypatch.setattr(CONFIG, "PAPERLESS_INPUT_TAG", None)
    queue["tags"] = [PROCESSED, PARTIAL]
    pipeline.run_once()
    assert queue["content"] == "old text"


def test_failed_document_is_not_repeated_without_an_input_tag(monkeypatch, queue):
    """In "process all" mode nothing took it out of the queue: OCR'd on every poll."""
    monkeypatch.setattr(CONFIG, "PAPERLESS_INPUT_TAG", None)
    monkeypatch.setattr(recognition, "extract_text", MagicMock(side_effect=ValueError("corrupt")))
    queue["tags"] = []
    pipeline.run_once()
    pipeline.run_once()
    assert queue["tags"] == [ERROR]
    assert recognition.extract_text.call_count == 1


def test_unsupported_document_is_downloaded_once_without_an_input_tag(monkeypatch, queue):
    monkeypatch.setattr(CONFIG, "PAPERLESS_INPUT_TAG", None)
    monkeypatch.setattr(paperless_api, "fetch_document_file_info", lambda _id: ("text/plain", False))
    queue["tags"], queue["download"] = [], b"plain text"
    pipeline.run_once()
    pipeline.run_once()
    assert len(queue["downloads"]()) == 1


@pytest.mark.parametrize("users,level", [(1, "WARNING"), (2, "INFO")])
def test_view_only_document_is_not_downloaded(monkeypatch, queue, caplog, users, level):
    """It was downloaded on every poll, and with one user nothing said why it never got done."""
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    monkeypatch.setattr(accounts, "USERS", [accounts.PaperlessUser(f"u{i}", "t") for i in range(users)])
    queue["extra"]["user_can_change"] = False
    pipeline.run_once()
    assert queue["downloads"]() == []
    assert runtime.RUN_STATS.view_only == {1} and not runtime.RUN_STATS.changeable
    assert [r.levelname for r in caplog.records if "may view but not change" in r.getMessage()] == [level]


def test_webhook_run_is_followed_by_one_more_look(monkeypatch):
    """paperless sends the webhook before it commits the new document."""
    monkeypatch.setattr(CONFIG, "PAPERLESS_INTERVAL_SECONDS", 0)
    assert ocr_worker.next_wait_timeout(recheck=True) == 60
    assert ocr_worker.next_wait_timeout(recheck=False) is None
    monkeypatch.setattr(CONFIG, "PAPERLESS_INTERVAL_SECONDS", 3600)
    assert ocr_worker.next_wait_timeout(retry=True, recheck=True) == 60
    monkeypatch.setattr(CONFIG, "PAPERLESS_INTERVAL_SECONDS", 20)
    assert ocr_worker.next_wait_timeout(recheck=True) == 20


def test_main_rechecks_only_after_a_webhook_run(monkeypatch):
    for module, name in (
        (startup, "acquire_singleton_lock"),
        (startup, "acquire_cache_lock"),
        (ocr_worker.http_api, "start_health_server"),
        (startup, "ensure_model_tags_exist"),
        (paperless_api, "wait_for_paperless"),
        (pipeline, "run_once"),
    ):
        monkeypatch.setattr(module, name, lambda: None)
    monkeypatch.setattr(CONFIG, "PAPERLESS_RUN_MODE", "daemon")
    seen, outcomes = [], iter([True, False, False])

    def wait(run_ended_at, retry, recheck):
        seen.append(recheck)
        if len(seen) == 3:
            raise runtime.ShutdownRequested
        return next(outcomes)

    monkeypatch.setattr(ocr_worker, "wait_for_next_run", wait)
    ocr_worker.main()
    assert seen == [False, True, False]


# --- one bad page and the LLM queue ---------------------------------------------------------


def _llm(*bodies_or_statuses, retries=1, **settings):
    def answer(item):
        return _response({"error": {"message": "x"}}, item) if isinstance(item, int) else _response(item)

    session = MagicMock()
    session.post.side_effect = [answer(i) for i in bodies_or_statuses]
    built = vision_llm.build_settings("openrouter", "http://llm.test", "m", "k", retries=retries, **settings)
    return vision_llm.VisionLLMClient(built, session=session, sleep=lambda _s: None)


PAGE = Image.new("RGB", (8, 8))
GOOD = {"choices": [{"message": {"content": "text"}, "finish_reason": "stop"}]}


@pytest.mark.parametrize(
    "answers",
    [[403], [500, 500], [502, 502], [504, 504], [520, 520], [530, 530], [{"error": {"code": 500}}] * 2],
    ids=str,
)
def test_server_errors_are_neither_the_page_nor_the_server_yet(answers):
    with pytest.raises(vision_llm.LLMServerError):
        _llm(*answers).transcribe(PAGE)


def test_cloudflare_errors_are_retried_except_its_timeout():
    assert _llm(521, GOOD).transcribe(PAGE) == "text"
    client = _llm(524, GOOD)
    with pytest.raises(vision_llm.LLMTimeoutError):
        client.transcribe(PAGE)
    assert client._session.post.call_count == 1


@pytest.mark.parametrize("probe_fails", [True, False])
def test_page_that_crashes_the_llm_is_marked_and_an_outage_holds(monkeypatch, probe_fails):
    """Held as an outage, the page came first again on every run and nothing behind it was done."""
    broken = vision_llm.LLMServerError("HTTP 500")
    client = MagicMock()
    client.settings.model = "m"
    client.transcribe_with_usage.side_effect = [
        ("one", vision_llm.Usage()),
        broken,
        broken,
        ("three", vision_llm.Usage()),
    ]
    client.probe.side_effect = broken if probe_fails else None
    monkeypatch.setattr(vision, "get_ai_client", lambda _m=None: client)
    monkeypatch.setattr(imaging, "pdf_page_count", lambda *_a: 3)
    monkeypatch.setattr(
        imaging, "iter_pdf_page_images", lambda *_a, **_k: ((n, PAGE.copy()) for n in (1, 2, 3))
    )

    if probe_fails:
        with pytest.raises(vision_llm.LLMUnavailableError):
            recognition.extract_text(b"", "application/pdf", ai=True)
    else:
        text = recognition.extract_text(b"", "application/pdf", ai=True)
        assert recognition.failed_pages(text) == [2]
        assert "one" in text and "three" in text


def test_document_that_broke_the_llm_goes_last_next_time(monkeypatch, tags):  # noqa: F811
    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(paperless_api, "fetch_candidate_documents", lambda: [{"id": 1}, {"id": 2}])
    runs = [[], []]

    def process(doc):
        runs[-1 if runs[0] else 0].append(doc["id"])
        if doc["id"] == 1:
            raise runtime.AIBackendUnavailableError("connection reset")

    monkeypatch.setattr(pipeline, "process_document", process)
    pipeline.run_once()
    runs[1].clear()
    pipeline.run_once()
    assert runs[1] == [2, 1]


@pytest.fixture
def slow_llm():
    """Sends headers at once, then nothing ("stall") or a space every 0.1s ("drip")."""
    seen = SimpleNamespace(mode="stall", hits=0)
    stop = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.hits += 1
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                while not stop.wait(0.1):
                    if seen.mode == "drip":
                        self.wfile.write(b"1\r\n \r\n")
            except OSError:
                pass

        def log_message(self, *_a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    seen.url = f"http://127.0.0.1:{server.server_port}"
    yield seen
    stop.set()
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("mode", ["stall", "drip"])
def test_ai_ocr_timeout_covers_the_whole_answer(slow_llm, mode):
    """A stalled body was sent (and billed) three times as "can't connect"; a
    dripping one was waited for without any limit."""
    slow_llm.mode = mode
    settings = vision_llm.build_settings("litellm", slow_llm.url, "m", None, timeout=0.5, retries=2)
    client = vision_llm.VisionLLMClient(settings, sleep=lambda _s: None)
    raised = []

    def ask():
        try:
            client.transcribe(PAGE)
        except vision_llm.LLMError as exc:
            raised.append(exc)

    thread = threading.Thread(target=ask, daemon=True)
    started = time.monotonic()
    thread.start()
    thread.join(8)
    assert raised and isinstance(raised[0], vision_llm.LLMTimeoutError)
    assert time.monotonic() - started < 5
    assert slow_llm.hits == 1


def test_streamed_answer_is_still_parsed():
    """The real requests.Response, not a mock, must end up with a readable body."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"choices": [{"message": {"content": "caf\\u00e9"}, "finish_reason": "stop"}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        settings = vision_llm.build_settings("litellm", f"http://127.0.0.1:{server.server_port}", "m", None)
        assert vision_llm.VisionLLMClient(settings).transcribe(PAGE) == "café"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Let me read it.\n</think>\n\nInvoice 1", "Invoice 1"),
        ("<think>hm</think>Invoice 1", "Invoice 1"),
        ("reasoning</think>[[NO_TEXT]]", ""),
        ("Invoice 1", "Invoice 1"),
    ],
)
def test_reasoning_without_its_opening_tag_is_not_saved(raw, expected):
    assert vision_llm.clean_transcription(raw) == expected


# --- answers from paperless that were lost or misread -----------------------------------------


@pytest.mark.parametrize(
    "failure",
    [
        requests.ReadTimeout("read timed out"),
        requests.HTTPError("HTTP 504", response=_response(status_code=504)),
    ],
    ids=["timeout", "gateway"],
)
def test_update_that_arrived_without_an_answer_is_finished(monkeypatch, queue, failure):
    """The cached text stayed behind and answered the next request to OCR it again."""
    apply = queue["patch"].side_effect

    def patch(url, json=None, **k):
        apply(url, json=json, **k)
        if "content" in json:
            raise failure
        return _response({"id": 1})

    queue["patch"].side_effect = patch
    pipeline.run_once()
    assert queue["content"] == "text" and queue["tags"] == [PROCESSED]
    assert _cached_files() == []
    assert runtime.RUN_STATS.docs_retry == 0


def test_update_that_did_not_arrive_keeps_the_cached_text(queue):
    apply = queue["patch"].side_effect

    def patch(url, json=None, **k):
        if "content" in json:
            raise requests.ReadTimeout("read timed out")
        return apply(url, json=json, **k)

    queue["patch"].side_effect = patch
    pipeline.run_once()
    assert queue["tags"] == [INPUT]
    assert len(_cached_files()) == 1
    assert runtime.RUN_STATS.docs_retry == 1


@pytest.mark.parametrize("max_age,kept", [(30, 1), (0, 0)])
def test_text_of_a_document_moved_to_the_trash_is_kept(monkeypatch, queue, max_age, kept):
    """Hours of OCR; restored from paperless' trash the document is still queued."""
    monkeypatch.setattr(CONFIG, "OCR_RESULTS_CACHE_MAX_AGE_DAYS", max_age)
    real = paperless_api.update_document

    def update(doc_id, **k):
        if k.get("content"):
            raise paperless_api.DocumentGoneError(doc_id)
        return real(doc_id, **k)

    monkeypatch.setattr(paperless_api, "update_document", update)
    pipeline.run_once()
    assert len(_cached_files()) == kept


def test_claim_that_lands_after_its_timeout_is_not_counted_as_a_crash(queue):
    """Three slow answers in a row error-tagged a document that was never OCR'd."""
    queue["patch"].side_effect = requests.ReadTimeout("read timed out")
    pipeline.run_once()
    assert queue["tags"] == [INPUT]  # paperless is still busy with the claim
    assert ocr_cache._load_recovery_ledger().released == {"1"}


@pytest.mark.parametrize(
    "answer,notes,posted",
    [
        (_response([{"note": "n"}]), [], True),
        (_response({"error": "Error saving note"}), [], False),  # paperless sends this with a 200
        (requests.ReadTimeout("slow"), [{"note": "n"}], True),
        (requests.ReadTimeout("slow"), [], False),
        (_response(status_code=403), [{"note": "n"}], False),
    ],
    ids=["ok", "failed-with-200", "timeout-arrived", "timeout-lost", "forbidden"],
)
def test_outage_note_counts_only_if_paperless_has_it(monkeypatch, answer, notes, posted):
    monkeypatch.setattr(paperless_api.SESSION, "post", MagicMock(side_effect=[answer]))
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=_response(notes)))
    if posted:
        vision._post_note(1, "n")
    else:
        with pytest.raises(requests.RequestException):
            vision._post_note(1, "n")


@pytest.mark.parametrize(
    "content,stored", [("", True), (None, True), (" \n", True), ("already there", False)]
)
def test_embedded_text_is_stored_if_paperless_has_none(monkeypatch, queue, content, stored):
    """ "OCR not needed" on a document without any text left it unsearchable."""
    get = queue["get"].side_effect

    def with_content(url, params=None, **k):
        if (params or {}).get("fields") == "id,content":
            return _response({"id": 1, "content": content})
        return get(url, params=params, **k)

    queue["get"].side_effect = with_content
    monkeypatch.setattr(CONFIG, "PAPERLESS_USE_EMBEDDED_TEXT", True)
    monkeypatch.setattr(imaging, "find_embedded_text", lambda *_a: ({1: "digital"}, 1))
    pipeline.run_once()
    assert queue["tags"] == ([PROCESSED] if stored else [SKIPPED])
    assert recognition.extract_text.called is stored
    if stored:
        assert recognition.extract_text.call_args.kwargs["embedded"] == {1: "digital"}


def test_null_tags_in_a_listing_do_not_end_the_run():
    assert paperless_api.get_tag_ids_from_doc({"id": 1, "tags": None}) == []


# --- settings ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["AI_OCR_API_KEY", "PAPERLESS_WEBHOOK_TOKEN"])
@pytest.mark.parametrize("value", ["sk-abc\u2026", "\u201csk-abc\u201d", "sk\nabc"])
def test_token_that_no_header_can_carry_is_a_config_error(monkeypatch, name, value):
    """UnicodeEncodeError per request; for the LLM key, every AI document got the error tag."""
    monkeypatch.setattr(accounts, "USERS", [])
    monkeypatch.setattr(CONFIG, name, value)
    errors = [e for e in startup.validate_runtime_config() if name in e]
    assert len(errors) == 1 and value not in errors[0]


def test_comment_after_a_token_is_a_config_error(monkeypatch):
    # Podman and `docker run --env-file` hand the whole rest of the line to the worker
    monkeypatch.setattr(CONFIG, "PAPERLESS_WEBHOOK_TOKEN", "s3cret          # required in webhook mode")
    errors = [e for e in startup.validate_runtime_config() if "PAPERLESS_WEBHOOK_TOKEN" in e]
    assert len(errors) == 1 and "contains a space" in errors[0] and "s3cret" not in errors[0]


@pytest.mark.parametrize("template", [".env.example", "podman/paperless-paddle-ocr.env.example"])
def test_env_templates_have_no_comment_after_a_value(template):
    lines = (Path(__file__).parent.parent / template).read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if re.match(r"#? ?[A-Z][A-Z0-9_]+=.*\s#", line)] == []


def test_bad_user_tokens_are_named(monkeypatch):
    monkeypatch.setattr(accounts, "USERS", [accounts.PaperlessUser("bob", "t\u2026", "k\u2026")])
    text = " ".join(startup.validate_runtime_config())
    assert "PAPERLESS_API_TOKEN_BOB" in text and "AI_OCR_API_KEY_BOB" in text


@pytest.mark.parametrize("ai", [True, False])
def test_page_size_limit_is_part_of_the_cache_key(monkeypatch, ai):
    before = ocr_cache._render_signature(ai)
    monkeypatch.setattr(CONFIG, "OCR_MAX_PAGE_PIXELS", 80_000_000)
    assert before == "" and ocr_cache._render_signature(ai) == "max-pixels:80000000"


@pytest.mark.parametrize("limit,stale,warned", [(600, 1800, 0), (3600, 1800, 1), (0, 1800, 1), (0, 0, 0)])
def test_page_limit_beyond_the_health_threshold_is_reported(monkeypatch, limit, stale, warned):
    monkeypatch.setattr(CONFIG, "OCR_PAGE_TIMEOUT", limit)
    monkeypatch.setattr(CONFIG, "PAPERLESS_HEALTH_STALE_SECONDS", stale)
    assert len(startup.health_threshold_warnings()) == warned


def test_status_survives_a_model_added_meanwhile(monkeypatch):
    """/status is read by another thread while the worker adds outage records."""

    class Adding:
        def __init__(self, records):
            self.records = records

        @property
        def down(self):
            self.records[("", f"m{len(self.records)}")] = SimpleNamespace(down=False)
            return True

    records: dict = {}
    records[("", "a")] = Adding(records)
    records[("", "b")] = Adding(records)
    monkeypatch.setattr(accounts, "_MODEL_HEALTH", records)
    assert worker_status.STATUS.snapshot()["ai"]["models_down"] == ["a", "b"]


def test_finished_document_with_an_ai_tag_is_not_reported_as_skipped(monkeypatch, queue, caplog):
    """The LLM redoes it whatever other tags it has."""
    monkeypatch.setattr(paperless_api, "resolve_ai_tag_ids", lambda: {60})
    docs = [{"id": 1, "tags": [INPUT, PROCESSED, 60]}, {"id": 2, "tags": [INPUT, PROCESSED]}]
    assert [d["id"] for d in paperless_api._drop_done(docs)] == [1]
    assert runtime.RUN_STATS.already_done == {2}
