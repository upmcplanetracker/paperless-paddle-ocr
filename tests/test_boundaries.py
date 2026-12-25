"""External-boundary hardening: env vars, paperless API responses, file I/O,
and stop/restart behaviour. Each test pins one way an unexpected input, a
partial write or an interrupted run used to lose data, crash, or redo work.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import stat
from unittest.mock import MagicMock

import pytest
import requests
from PIL import Image

import ocr_worker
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
)

INPUT, PROCESSING, PROCESSED, ERROR, OTHER = 7, 11, 10, 30, 99
TAG_IDS = {
    "to_ocr": INPUT,
    "paddle_processing": PROCESSING,
    "paddle_processed": PROCESSED,
    "ocr_failed": ERROR,
}


def _response(json_data=None, status_code=200, content=b"", headers=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.content = content
    resp.headers = headers or {}
    resp.raise_for_status.return_value = None
    return resp


@pytest.fixture
def tags(monkeypatch):
    """Standard tag config: input/processing/processed/error, real writes."""
    cfg = configuration.Config
    monkeypatch.setattr(cfg, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(cfg, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(cfg, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(cfg, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(cfg, "PAPERLESS_OUTPUT_TAG", None)
    monkeypatch.setattr(cfg, "PAPERLESS_ERROR_TAG", "ocr_failed")
    monkeypatch.setattr(
        paperless_api, "get_or_create_tag_id", lambda name: TAG_IDS.get(name) if name else None
    )


# --- Environment variables ----------------------------------------------------


@pytest.mark.parametrize("raw", ["inf", "nan", "-inf"])
def test_env_float_rejects_non_finite(monkeypatch, raw):
    monkeypatch.setattr(configuration, "CONFIG_ERRORS", [])
    monkeypatch.setenv("SOME_FLOAT", raw)
    assert configuration._env_float("SOME_FLOAT", 5.0) == 5.0
    assert "finite" in configuration.CONFIG_ERRORS[0]


def test_env_str_strips_whitespace(monkeypatch):
    monkeypatch.setenv("PAPERLESS_INPUT_TAG", "to_ocr \t")
    assert configuration._env_str("PAPERLESS_INPUT_TAG") == "to_ocr"


@pytest.mark.parametrize("raw", ["", "   "])
def test_blank_string_setting_means_the_default(monkeypatch, raw):
    """OCR_CACHE_DIR= (blank, e.g. copied from a template) used to put the cache in
    the working directory, losing cached text, checkpoints and the ledger on restart."""
    monkeypatch.setenv("OCR_CACHE_DIR", raw)
    assert configuration._env_str("OCR_CACHE_DIR", "/app/.paddle_cache") == "/app/.paddle_cache"


def test_default_config_is_valid():
    assert startup.validate_runtime_config() == []


@pytest.mark.parametrize(
    ("attr", "value", "expected"),
    [
        ("PAPERLESS_RUN_MODE", "one-shot", "PAPERLESS_RUN_MODE"),
        ("OCR_ENGINE", "openvin0", "OCR_ENGINE"),
        ("PAPERLESS_BASE_URL", "paperless:8000", "PAPERLESS_BASE_URL"),
        ("PAPERLESS_HTTP_TIMEOUT", 0, "PAPERLESS_HTTP_TIMEOUT must be greater than 0"),
        ("OCR_DPI", 0, "OCR_DPI must be greater than 0"),
        ("OCR_THREADS", -1, "OCR_THREADS must be greater than 0"),
        ("PAPERLESS_DELAY_SECONDS", -1, "PAPERLESS_DELAY_SECONDS must not be negative"),
        ("PAPERLESS_STARTUP_TIMEOUT", -5, "PAPERLESS_STARTUP_TIMEOUT must not be negative"),
        ("PAPERLESS_HEALTH_PORT", 70000, "PAPERLESS_HEALTH_PORT"),
    ],
)
def test_runtime_config_rejects_bad_values(monkeypatch, attr, value, expected):
    monkeypatch.setattr(configuration.Config, attr, value)
    errors = startup.validate_runtime_config()
    assert len(errors) == 1
    assert expected in errors[0]


def test_processing_tag_equal_to_input_tag_is_rejected(monkeypatch, tags):
    """Stale-claim recovery would strip it from every queued document."""
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "TO_OCR")
    errors = startup.validate_runtime_config()
    assert errors == [
        "PAPERLESS_INPUT_TAG and PAPERLESS_PROCESSING_TAG are both 'to_ocr'; they must be different tags."
    ]


def test_input_tag_equal_to_error_tag_is_rejected(monkeypatch, tags):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", "to_ocr")
    assert "PAPERLESS_INPUT_TAG and PAPERLESS_ERROR_TAG" in startup.validate_runtime_config()[0]


def test_one_done_tag_is_still_allowed(monkeypatch, tags):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", "ocr_done")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "ocr_done")
    assert startup.validate_runtime_config() == []


def test_reprocess_everything_forever_is_rejected_in_daemon_mode(monkeypatch):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_REPROCESS", True)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RUN_MODE", "daemon")
    assert "re-OCR every document" in startup.validate_runtime_config()[0]
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RUN_MODE", "oneshot")
    assert startup.validate_runtime_config() == []


def test_unwritable_cache_dir_is_reported_not_raised(monkeypatch, tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setattr(configuration.Config, "OCR_CACHE_DIR", blocker / "cache")
    monkeypatch.setattr(configuration, "OCR_RESULTS_CACHE_DIR", blocker / "cache" / "results")
    error = configuration._prepare_cache_dirs()
    assert error is not None
    assert "UserNS=keep-id" in error


# --- paperless API responses --------------------------------------------------


def test_strict_tag_parse_rejects_missing_or_unreadable_tags():
    with pytest.raises(runtime.UnexpectedResponseError):
        paperless_api.parse_tag_ids_strict({"id": 1}, "doc")
    with pytest.raises(runtime.UnexpectedResponseError):
        paperless_api.parse_tag_ids_strict({"id": 1, "tags": [3, {"name": "x"}]}, "doc")
    with pytest.raises(runtime.UnexpectedResponseError):
        paperless_api.parse_tag_ids_strict({"id": 1, "tags": [True]}, "doc")
    assert paperless_api.parse_tag_ids_strict({"tags": [3, "4", {"id": 5}]}, "doc") == [3, 4, 5]


def test_update_never_patches_when_current_tags_are_unreadable(monkeypatch, tags):
    """A body without 'tags' used to read as "no tags", and the PATCH then
    replaced every tag on the document with just the worker's."""
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=_response({"id": 5})))
    patch_mock = MagicMock()
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)

    with pytest.raises(requests.RequestException):
        paperless_api.update_document(5, add=["paddle_processing"])
    patch_mock.assert_not_called()


def test_non_object_json_is_an_api_failure(monkeypatch):
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=_response(["not", "a", "doc"])))
    with pytest.raises(runtime.UnexpectedResponseError):
        paperless_api.fetch_document_tags(5)


def test_tag_lookup_validates_the_body(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=_response({"detail": "nope"})))
    with pytest.raises(runtime.UnexpectedResponseError):
        paperless_api.get_or_create_tag_id("to_ocr")


def test_tag_lookup_prefers_the_exact_spelling(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    body = {"count": 2, "results": [{"id": 1, "name": "TO_OCR"}, {"id": 2, "name": "to_ocr"}]}
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=_response(body)))
    assert paperless_api.get_or_create_tag_id("to_ocr") == 2


def test_pagination_is_ordered_and_deduplicated(monkeypatch):
    page1 = _response({"results": [{"id": 1}, {"id": 2}], "next": "p2"})
    page2 = _response({"results": [{"id": 2}, {"id": 3}], "next": None})
    get_mock = MagicMock(side_effect=[page1, page2])
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)

    docs = paperless_api._paginate_documents({"page_size": 100})

    assert [d["id"] for d in docs] == [1, 2, 3]
    assert get_mock.call_args.kwargs["params"]["ordering"] == "id"


def test_pagination_with_a_malformed_page_fails_loudly(monkeypatch):
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=_response({"results": None})))
    with pytest.raises(runtime.UnexpectedResponseError):
        paperless_api._paginate_documents({})


def test_pagination_that_never_advances_fails_instead_of_looping(monkeypatch):
    """A proxy that drops the query string serves page 1 forever with "next" set."""
    same = _response({"results": [{"id": 1}], "next": "p2"})
    get_mock = MagicMock(return_value=same)
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)
    with pytest.raises(runtime.UnexpectedResponseError, match="added no new documents"):
        paperless_api._paginate_documents({})
    assert get_mock.call_count == 2


def test_bad_token_fails_startup_immediately(monkeypatch):
    get_mock = MagicMock(return_value=_response(status_code=401))
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)
    with pytest.raises(RuntimeError, match="rejected PAPERLESS_API_TOKEN"):
        paperless_api.wait_for_paperless()
    assert get_mock.call_count == 1


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"%PDF-1.7\n...", "application/pdf"),
        (b"\r\n%PDF-1.4", "application/pdf"),
        (b"\xff\xd8\xff\xe0JFIF", "image/jpeg"),
        (b"\x89PNG\r\n\x1a\n....", "image/png"),
        (b"II*\x00....", "image/tiff"),
        (b"MM\x00*....", "image/tiff"),
        (b"BM" + bytes(12) + (40).to_bytes(4, "little") + bytes(8), "image/bmp"),
        (b"BMW service record, 2019\nOil change", None),  # a text document, not a bitmap
        (b"Notes on the %PDF- header format", None),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"GIF89a....", "image/gif"),
        (b"GIF a day calendar", None),
        (b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00avifmif1miaf....", "image/avif"),
        (b"\x00\x00\x00\x1cftypmif1\x00\x00\x00\x00mif1avifmiaf....", "image/avif"),
        (b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic....avif", None),  # Pillow can't read HEIC
        (b"\x00\x00\x00\x0cJXL \r\n\x87\n", None),
        (b"<!DOCTYPE html><title>Sign in</title>", None),
        (b"plain text", None),
        (b"", None),
    ],
)
def test_sniff_mime_type(content, expected):
    assert imaging.sniff_mime_type(content) == expected


# --- process_document: downloads, engine, shutdown ----------------------------


@pytest.fixture
def doc_env(monkeypatch, tags, listed_tags_are_current, tmp_path):
    """process_document wired to fakes; returns (current tags, patch mock)."""
    monkeypatch.setattr(configuration, "RECOVERY_LEDGER_PATH", tmp_path / "recoveries.json")
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", lambda *_a, **_k: None)
    patch_mock = MagicMock(return_value=_response({}))
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)
    return listed_tags_are_current, patch_mock


def _serve_download(monkeypatch, content, content_type):
    get_mock = MagicMock(return_value=_response(content=content, headers={"Content-Type": content_type}))
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)
    return get_mock


def test_pdf_served_as_octet_stream_is_still_ocrd(monkeypatch, doc_env):
    current, _ = doc_env
    _serve_download(monkeypatch, b"%PDF-1.7 body", "application/octet-stream")
    seen = {}
    monkeypatch.setattr(
        recognition, "extract_text", lambda _c, mime, **_k: seen.setdefault("mime", mime) and "text"
    )

    pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT]})

    assert seen["mime"] == "application/pdf"
    assert sorted(current[1]) == [PROCESSED]


def test_login_page_instead_of_a_pdf_keeps_the_document_queued(monkeypatch, doc_env, caplog):
    """A proxy/SSO page served with 200 used to be "unsupported MIME type",
    and the input tag was removed without OCR or error tag."""
    current, patch_mock = doc_env
    _serve_download(monkeypatch, b"<html>Sign in</html>", "text/html")
    monkeypatch.setattr(paperless_api, "fetch_document_file_info", lambda _id: ("application/pdf", True))
    extract_mock = MagicMock()
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT]})

    extract_mock.assert_not_called()
    patch_mock.assert_not_called()
    assert current[1] == [INPUT]
    assert "Keeping it queued" in caplog.text


def test_office_original_without_archive_is_still_skipped(monkeypatch, doc_env):
    current, _ = doc_env
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DOWNLOAD_ORIGINAL", True)
    _serve_download(monkeypatch, b"PK\x03\x04docx", "application/vnd.openxmlformats")
    monkeypatch.setattr(
        paperless_api, "fetch_document_file_info", lambda _id: ("application/vnd.openxmlformats", True)
    )

    pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT, OTHER]})

    assert current[1] == [OTHER]


@pytest.mark.parametrize("has_archive", [True, False])
@pytest.mark.parametrize("mime", ["image/heic", "image/jxl"])
def test_image_only_paperless_can_read(monkeypatch, doc_env, caplog, mime, has_archive):
    """With PAPERLESS_DOWNLOAD_ORIGINAL, HEIC photos left the queue without OCR."""
    caplog.set_level("INFO")
    current, _ = doc_env
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DOWNLOAD_ORIGINAL", True)
    monkeypatch.setattr(paperless_api, "fetch_document_file_info", lambda _id: (mime, has_archive))
    asked = []

    def get(url, params=None, **_kwargs):
        if url.endswith("/download/"):
            asked.append(params)
        content, served_as = (
            (b"\x00\x00\x00\x18ftyp????", mime) if params else (b"%PDF-1.7", "application/pdf")
        )
        return _response(content=content, headers={"Content-Type": served_as, "Content-Length": "8"})

    monkeypatch.setattr(paperless_api.SESSION, "get", get)
    seen = []
    monkeypatch.setattr(recognition, "extract_text", lambda _c, mime, **_k: seen.append(mime) or "text")

    pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT]})

    if has_archive:
        assert asked == [{"original": "true"}, None]
        assert seen == ["application/pdf"]
        assert sorted(current[1]) == [PROCESSED]
        assert f"Can't read {mime}" in caplog.text
    else:
        assert asked == [{"original": "true"}]
        assert not seen and current[1] == []


def test_archive_that_is_no_pdf_either_keeps_the_document_queued(monkeypatch, doc_env):
    """The second download must not lead to a third."""
    current, _ = doc_env
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DOWNLOAD_ORIGINAL", True)
    monkeypatch.setattr(paperless_api, "fetch_document_file_info", lambda _id: ("image/heic", True))
    get_mock = _serve_download(monkeypatch, b"<html>Sign in</html>", "text/html")

    pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT]})

    assert sum(c.args[0].endswith("/download/") for c in get_mock.call_args_list) == 2
    assert current[1] == [INPUT]


def test_unavailable_engine_stops_the_run_without_touching_documents(monkeypatch, doc_env):
    """A model-download failure used to error-tag every queued document."""
    current, patch_mock = doc_env
    _serve_download(monkeypatch, b"%PDF-1.7", "application/pdf")

    def broken_engine(*_a, **_k):
        raise RuntimeError("model download failed")

    monkeypatch.setattr(paddle_engine, "get_ocr_engine", broken_engine)
    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DELAY_SECONDS", 0)
    docs = [{"id": 1, "title": "a", "tags": [INPUT]}, {"id": 2, "title": "b", "tags": [INPUT]}]
    monkeypatch.setattr(paperless_api, "fetch_candidate_documents", lambda: docs)
    seen = []
    real = pipeline.process_document
    monkeypatch.setattr(pipeline, "process_document", lambda d: seen.append(d["id"]) or real(d))

    with pytest.raises(runtime.OCREngineUnavailableError):
        pipeline.run_once()

    assert seen == [1]
    patch_mock.assert_not_called()
    assert current[1] == [INPUT]


def test_nul_characters_are_stripped_before_the_update(monkeypatch, doc_env):
    _, patch_mock = doc_env
    _serve_download(monkeypatch, b"%PDF-1.7", "application/pdf")
    monkeypatch.setattr(recognition, "extract_text", lambda *_a, **_k: "a\x00b")

    pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT]})

    assert patch_mock.call_args_list[-1].kwargs["json"]["content"] == "ab"


def _stub_pdf_pages(monkeypatch, pages, on_ocr=None):
    """Real extract_text/_ocr_pages over fake pages; records pages OCR'd."""
    ocrd = []
    starts = []
    monkeypatch.setattr(imaging, "pdf_page_count", lambda *_a: pages)

    def iter_pages(_b, _dpi, _doc_id=None, start_page=1):
        starts.append(start_page)
        return ((n, MagicMock()) for n in range(start_page, pages + 1))

    def ocr_page(_ocr, _img):
        ocrd.append(len(ocrd) + 1)
        if on_ocr:
            on_ocr(len(ocrd))
        return f"p{len(ocrd)}", 0.9

    monkeypatch.setattr(imaging, "iter_pdf_page_images", iter_pages)
    monkeypatch.setattr(paddle_engine, "ocr_image", ocr_page)
    return ocrd, starts


def test_stop_mid_document_releases_it_and_the_next_run_resumes(monkeypatch, doc_env, caplog):
    """SIGTERM used to be ignored (PID 1) until SIGKILL: the claim stayed,
    counted as a crash, and the OCR restarted at page 1."""
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    current, _ = doc_env
    content = b"%PDF-1.7 four pages"
    _serve_download(monkeypatch, content, "application/pdf")
    ocrd, starts = _stub_pdf_pages(monkeypatch, 4, on_ocr=lambda n: n == 2 and runtime.SHUTDOWN.set())

    with pytest.raises(runtime.ShutdownRequested):
        pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT]})

    # released for the next run: input tag kept, no error tag, not counted
    assert current[1] == [INPUT]
    assert not configuration.RECOVERY_LEDGER_PATH.exists()
    key = ocr_cache._result_cache_key(
        hashlib.sha256(content).hexdigest(), paddle_engine.resolve_ocr_model_kwargs()
    )
    checkpoint = ocr_cache.PageCheckpoint(ocr_cache._checkpoint_path(1, key))
    assert checkpoint.load() == ["p1", "p2"]

    # restart: only pages 3-4 are OCR'd, and the result is complete
    runtime.SHUTDOWN.clear()
    ocrd.clear()
    pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT]})

    assert starts[-1] == 3
    assert len(ocrd) == 2
    assert sorted(current[1]) == [PROCESSED]
    assert not checkpoint.path.exists()
    assert "Resuming OCR at page 3/4" in caplog.text


def test_page_checkpoint_survives_a_torn_last_line(tmp_path):
    path = tmp_path / "1-k.pages"
    cp = ocr_cache.PageCheckpoint(path)
    cp.append(1, "one")
    cp.append(2, "two")
    with path.open("ab") as fh:
        fh.write(b'{"page": 3, "te')  # killed mid-write

    assert cp.load() == ["one", "two"]
    cp.append(3, "three")
    assert cp.load() == ["one", "two", "three"]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_page_checkpoint_ignores_out_of_order_pages(tmp_path):
    path = tmp_path / "1-k.pages"
    path.write_text(json.dumps({"page": 1, "text": "a"}) + "\n" + json.dumps({"page": 3, "text": "c"}) + "\n")
    assert ocr_cache.PageCheckpoint(path).load() == ["a"]


def test_checkpoint_longer_than_document_is_discarded(monkeypatch, tmp_path):
    cp = ocr_cache.PageCheckpoint(tmp_path / "1-k.pages")
    for n in range(1, 6):
        cp.append(n, "x")
    ocrd, _ = _stub_pdf_pages(monkeypatch, 3)
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", lambda *_a, **_k: None)

    recognition.extract_text(b"%PDF", "application/pdf", doc_id=1, checkpoint=cp)

    assert len(ocrd) == 3


def test_progress_after_resume_skips_passed_milestones(caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    clock = iter([0.0, 10.0])
    tracker = runtime.ProgressTracker(1, 4, 25, clock=lambda: next(clock), resumed_pages=2)
    tracker.page_done(3)
    lines = [r.getMessage() for r in caplog.records if "OCR progress" in r.getMessage()]
    # 25% and 50% were reached before the restart; ETA uses this run's 1 page in 10s
    assert lines == ["[DOC:1] OCR progress: 3/4 pages (75%), elapsed 10s, ETA 10s"]


# --- results cache / ledger file I/O -----------------------------------------


def test_undecodable_cache_file_is_a_miss_and_is_removed():
    path = ocr_cache._result_cache_path(1, "key")
    path.write_bytes(b"\xff\xfe\xfa not utf-8")
    assert ocr_cache._load_cached_text(1, "key") is None
    assert not path.exists()


def test_reusing_cached_text_keeps_it_from_being_pruned():
    ocr_cache._save_cached_text(1, "key", "text")
    path = ocr_cache._result_cache_path(1, "key")
    os.utime(path, (0, 0))
    assert ocr_cache._load_cached_text(1, "key") == "text"
    assert ocr_cache.prune_results_cache(max_age_days=30) == 0
    assert path.exists()


def test_ledger_write_is_atomic_and_private(monkeypatch, tmp_path):
    ledger = tmp_path / "recoveries.json"
    monkeypatch.setattr(configuration, "RECOVERY_LEDGER_PATH", ledger)
    ocr_cache._save_recovery_ledger(ocr_cache.RecoveryLedger(counts={"5": 2}))
    assert json.loads(ledger.read_text()) == {"5": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["recoveries.json"]


def test_stale_claim_recovery_keeps_tags_changed_since_its_listing(monkeypatch, tags, tmp_path):
    monkeypatch.setattr(configuration, "RECOVERY_LEDGER_PATH", tmp_path / "recoveries.json")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RECOVER_STALE_CLAIMS", True)
    listed = {"id": 4, "title": "x", "tags": [INPUT, PROCESSING]}

    def get(url, params=None, **_k):
        if url.endswith("/api/documents/"):
            return _response({"results": [listed], "next": None})
        return _response({"id": 4, "tags": [INPUT, PROCESSING, OTHER]})  # user added OTHER since

    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(side_effect=get))
    patch_mock = MagicMock(return_value=_response({}))
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)

    pipeline.recover_stale_claims()

    assert patch_mock.call_args.kwargs["json"] == {"tags": [INPUT, OTHER]}


# --- main loop exit behaviour ---------------------------------------------------


@pytest.fixture
def quiet_main(monkeypatch):
    for module, name in (
        (startup, "acquire_singleton_lock"),
        (paperless_api, "wait_for_paperless"),
        (http_api, "start_health_server"),
        (pipeline, "recover_stale_claims"),
    ):
        monkeypatch.setattr(module, name, lambda: None)


def test_failed_oneshot_run_exits_nonzero(monkeypatch, quiet_main):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RUN_MODE", "oneshot")

    def unreachable():
        raise requests.ConnectionError("paperless down")

    monkeypatch.setattr(paperless_api, "fetch_candidate_documents", unreachable)
    with pytest.raises(SystemExit) as exc:
        ocr_worker.main()
    assert exc.value.code == 1


def test_shutdown_during_a_run_exits_cleanly(monkeypatch, quiet_main, caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RUN_MODE", "daemon")

    def stop_mid_run():
        raise runtime.ShutdownRequested

    monkeypatch.setattr(pipeline, "run_once", stop_mid_run)
    ocr_worker.main()  # returns instead of looping or raising
    assert "Worker stopped." in caplog.text


def test_stop_requested_during_startup_starts_no_run(monkeypatch, quiet_main):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RUN_MODE", "daemon")
    run_mock = MagicMock()
    monkeypatch.setattr(pipeline, "run_once", run_mock)
    monkeypatch.setattr(startup, "preload_custom_ocr_engine", runtime.SHUTDOWN.set)
    ocr_worker.main()
    run_mock.assert_not_called()


def test_sigterm_requests_a_graceful_stop():
    ocr_worker.install_signal_handlers()
    signal.raise_signal(signal.SIGTERM)
    assert runtime.SHUTDOWN.is_set()
    with pytest.raises(runtime.ShutdownRequested):
        ocr_worker.wait_for_next_run(run_ended_at=0.0)


# --- oversized images -------------------------------------------------------------


def _png(size=(10, 10)):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", size).save(buf, "PNG")
    return buf.getvalue()


def test_image_over_pillows_limit_raises_a_clear_error(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)  # 10x10 is over 2 x 10
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", lambda *_a, **_k: None)
    with pytest.raises(runtime.ImageTooLargeError, match=r"too large to open \(Image size \(100 pixels\)"):
        recognition.extract_text(_png(), "image/png", doc_id=1)


def test_oversized_image_is_logged_as_an_error_and_error_tagged(monkeypatch, doc_env, caplog):
    current, _ = doc_env
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    _serve_download(monkeypatch, _png(), "image/png")

    pipeline.process_document({"id": 1, "title": "huge scan", "tags": [INPUT, OTHER]})

    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "[DOC:1] OCR failed: image is too large to open" in errors[0].getMessage()
    assert "OCR_MAX_PAGE_PIXELS" in errors[0].getMessage()
    assert not errors[0].exc_info  # explained failure, no traceback
    assert sorted(current[1]) == [ERROR, OTHER]  # error tag added, input tag removed


# --- an LLM page is abandoned on stop -------------------------------------------


def test_stop_during_a_slow_llm_page_does_not_wait_for_the_answer():
    """A page can take AI_OCR_TIMEOUT x retries; waiting it out outlasted the
    stop timeout, got the worker SIGKILLed and counted against the document."""
    import threading
    import time

    release = threading.Event()

    def slow_page():
        release.wait(30)
        return "late"

    threading.Timer(0.3, runtime.SHUTDOWN.set).start()
    started = time.monotonic()
    try:
        with pytest.raises(runtime.ShutdownRequested):
            vision._call_until_shutdown(slow_page)
        assert time.monotonic() - started < 5
    finally:
        release.set()


def test_call_until_shutdown_returns_values_and_raises_errors():
    assert vision._call_until_shutdown(lambda: 42) == 42

    def boom():
        raise ValueError("bad page")

    with pytest.raises(ValueError, match="bad page"):
        vision._call_until_shutdown(boom)


def test_failed_release_on_stop_is_not_counted_later(monkeypatch, tags, tmp_path):
    """The claim stays if paperless is down while stopping; the next start must
    release it without counting an interruption."""
    monkeypatch.setattr(configuration, "RECOVERY_LEDGER_PATH", tmp_path / "recoveries.json")
    monkeypatch.setattr(
        paperless_api, "update_document", MagicMock(side_effect=requests.ConnectionError("paperless down"))
    )
    pipeline.release_claim_for_shutdown(5, claimed=True)
    assert ocr_cache._load_recovery_ledger().released == {"5"}


# --- log timestamps -------------------------------------------------------------


@pytest.mark.parametrize(
    ("tz", "expected"),
    [("UTC", "2026-12-14 11:57:01,250 +0000"), ("America/New_York", "2026-12-14 06:57:01,250 -0500")],
)
def test_log_timestamps_use_tz_and_show_the_offset(monkeypatch, tz, expected):
    import time

    monkeypatch.setenv("TZ", tz)
    time.tzset()
    try:
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "msg", None, None)
        record.created, record.msecs = 1797249421.25, 250.0  # 2026-12-14 11:57:01.25 UTC
        assert runtime.OffsetFormatter("%(asctime)s").format(record) == expected
    finally:
        monkeypatch.undo()
        time.tzset()


# --- content-size guard (PAPERLESS_MAX_CONTENT_BYTES) -----------------------------


@pytest.mark.parametrize("text", ["line of text\n" * 40_000, "Zeile mit Umlauten äöü ✓\n" * 20_000])
def test_fit_content_stays_under_the_limit_including_json_escapes(text):
    limit = 100_000
    fitted = ocr_cache.fit_content(text, limit, doc_id=5)
    assert ocr_cache.json_size(fitted) + ocr_cache._CONTENT_ENVELOPE_BYTES <= limit
    assert "text cut off here" in fitted and "truncated/5.txt" in fitted
    body = fitted.split("\n\n[paperless-paddle-ocr")[0]
    assert text.startswith(body) and body.endswith(text.split("\n")[0])  # cut at a line break


def test_fit_content_leaves_short_text_alone():
    text = "short"
    assert ocr_cache.fit_content(text, 100_000) is text
    assert ocr_cache.fit_content("x" * 10**6, 0) == "x" * 10**6  # 0 = no limit


def test_oversized_text_is_truncated_tagged_and_kept_in_full(monkeypatch, doc_env, tmp_path):
    current, patch_mock = doc_env
    monkeypatch.setattr(configuration.Config, "PAPERLESS_MAX_CONTENT_BYTES", 100_000)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_TRUNCATED_TAG", "ocr_truncated")
    monkeypatch.setattr(ocr_cache, "TRUNCATED_TEXT_DIR", tmp_path / "truncated")
    monkeypatch.setitem(TAG_IDS, "ocr_truncated", 77)
    full = "page text\n" * 30_000
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: full)
    _serve_download(monkeypatch, b"%PDF-1.7 x", "application/pdf")

    pipeline.process_document({"id": 9, "title": "big", "tags": [INPUT]})

    body = patch_mock.call_args.kwargs["json"]
    assert len(json.dumps(body)) <= 100_000 and "text cut off here" in body["content"]
    assert 77 in current[9] and INPUT not in current[9]
    assert (tmp_path / "truncated" / "9.txt").read_text() == full


def test_text_that_fits_clears_an_old_truncated_tag(monkeypatch, doc_env):
    current, patch_mock = doc_env
    monkeypatch.setattr(configuration.Config, "PAPERLESS_MAX_CONTENT_BYTES", 100_000)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_TRUNCATED_TAG", "ocr_truncated")
    monkeypatch.setitem(TAG_IDS, "ocr_truncated", 77)
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "short text")
    _serve_download(monkeypatch, b"%PDF-1.7 x", "application/pdf")

    pipeline.process_document({"id": 9, "title": "small", "tags": [INPUT, 77]})

    assert patch_mock.call_args.kwargs["json"]["content"] == "short text"
    assert 77 not in current[9]


def test_tiny_content_limit_is_a_config_error(monkeypatch):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_MAX_CONTENT_BYTES", 1000)
    assert any("PAPERLESS_MAX_CONTENT_BYTES" in e for e in startup.validate_runtime_config())
