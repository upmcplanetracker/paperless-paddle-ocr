"""AI (vision LLM) OCR routing in the worker: tag handling, failure paths,
candidate selection and configuration checks."""

from __future__ import annotations

import io
import json
import time
from unittest.mock import MagicMock

import pytest
from PIL import Image

import ocr_worker
import vision_llm
from worker import (
    accounts,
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
    tag_config,
    vision,
    worker_status,
)

INPUT, AI, PROCESSING, PROCESSED, ERROR, DONE, OTHER = 7, 8, 11, 10, 30, 20, 99
TAG_IDS = {
    "to_ocr": INPUT,
    "to_ocr_ai": AI,
    "paddle_processing": PROCESSING,
    "paddle_processed": PROCESSED,
    "ocr_failed": ERROR,
    "ocr_done": DONE,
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
def ai_on(monkeypatch):
    """AI OCR enabled against a fake Ollama; real tag writes."""
    cfg = configuration.Config
    monkeypatch.setattr(cfg, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(cfg, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(cfg, "PAPERLESS_AI_INPUT_TAG", "to_ocr_ai")
    monkeypatch.setattr(cfg, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(cfg, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(cfg, "PAPERLESS_OUTPUT_TAG", "ocr_done")
    monkeypatch.setattr(cfg, "PAPERLESS_ERROR_TAG", "ocr_failed")
    monkeypatch.setattr(cfg, "PAPERLESS_REPROCESS", False)
    monkeypatch.setattr(cfg, "AI_OCR_PROVIDER", "ollama")
    monkeypatch.setattr(cfg, "AI_OCR_BASE_URL", "http://ollama:11434")
    monkeypatch.setattr(cfg, "AI_OCR_MODEL", "qwen2.5vl")
    monkeypatch.setattr(cfg, "AI_OCR_API_KEY", None)
    monkeypatch.setattr(cfg, "AI_OCR_NOTIFY_AFTER", 120)
    monkeypatch.setattr(accounts, "AI_HEALTH", accounts.AIHealth())
    monkeypatch.setattr(vision, "_AI_CLIENT", None)
    monkeypatch.setattr(
        paperless_api, "get_or_create_tag_id", lambda name: TAG_IDS.get(name) if name else None
    )
    paperless_api._TAG_ID_CACHE.clear()


@pytest.fixture
def doc_env(ai_on, monkeypatch, listed_tags_are_current, tmp_path):
    """process_document wired to fakes; returns (current tags, patch mock, extract calls)."""
    monkeypatch.setattr(configuration, "RECOVERY_LEDGER_PATH", tmp_path / "recoveries.json")
    monkeypatch.setattr(
        paperless_api.SESSION,
        "get",
        MagicMock(return_value=_response(content=b"%PDF-1.7", headers={"Content-Type": "application/pdf"})),
    )
    patch_mock = MagicMock(return_value=_response({}))
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)
    engine = MagicMock(side_effect=AssertionError("PaddleOCR must not be built for an AI document"))
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", engine)
    calls: list[dict] = []

    def fake_extract(_content, _mime, **kwargs):
        calls.append(kwargs)
        return "handwritten text"

    monkeypatch.setattr(recognition, "extract_text", fake_extract)
    return listed_tags_are_current, patch_mock, calls


# --- feature off ------------------------------------------------------------------


def test_everything_is_inert_without_a_provider(monkeypatch):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", "to_ocr")
    assert not tag_config.ai_enabled()
    assert tag_config.ai_tag_name() is None
    assert paperless_api.resolve_ai_tag_id() is None
    assert tag_config.input_tag_names() == ["to_ocr"]


def test_ai_tag_is_ignored_when_the_feature_is_off(monkeypatch, doc_env):
    """With no provider configured a to_ocr_ai tag means nothing."""
    current, _, calls = doc_env
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "")

    pipeline.process_document({"id": 1, "title": "x", "tags": [AI]})

    assert calls == []
    assert current[1] == [AI]


# --- routing and tags -------------------------------------------------------------


def test_ai_tagged_document_goes_to_the_llm_and_finishes_like_any_other(doc_env):
    current, patch_mock, calls = doc_env

    pipeline.process_document({"id": 1, "title": "x", "tags": [AI, OTHER]})

    assert calls == [
        {
            "doc_id": 1,
            "model_kwargs": None,
            "checkpoint": calls[0]["checkpoint"],
            "ai": True,
            "ai_stats": calls[0]["ai_stats"],
            "ai_model": None,
        }
    ]
    assert patch_mock.call_args_list[-1].kwargs["json"]["content"] == "handwritten text"
    # AI tag and processing tag gone, ocr_done + processed added, unrelated tag kept.
    assert sorted(current[1]) == sorted([PROCESSED, DONE, OTHER])


def test_both_tags_route_to_ai_and_both_are_removed(doc_env):
    """to_ocr is auto-applied to every consumed document, so a handwritten one
    carries both; the explicit AI tag wins and to_ocr must not linger."""
    current, _, calls = doc_env

    pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT, AI]})

    assert calls[0]["ai"] is True
    assert sorted(current[1]) == sorted([PROCESSED, DONE])


def test_regular_tag_still_uses_paddle(monkeypatch, doc_env):
    current, _, calls = doc_env
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", lambda *_a, **_k: None)

    pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT]})

    assert calls[0]["ai"] is False
    assert sorted(current[1]) == sorted([PROCESSED, DONE])


def test_ai_tag_reprocesses_a_document_paddle_already_did(doc_env):
    """Someone tags an already ocr_done document to_ocr_ai because Paddle read
    it badly: that explicit request must beat the processed-tag skip."""
    current, _, calls = doc_env

    pipeline.process_document({"id": 1, "title": "x", "tags": [AI, PROCESSED, DONE]})

    assert len(calls) == 1
    assert AI not in current[1]
    assert PROCESSED in current[1]


def test_a_document_that_lost_its_queue_tags_is_skipped(doc_env):
    """Candidate lists can be hours old; a doc whose tags were removed meanwhile is left alone."""
    _, _, calls = doc_env

    pipeline.process_document({"id": 1, "title": "x", "tags": [OTHER]})

    assert calls == []


def test_ai_documents_use_a_distinct_result_cache_key(ai_on):
    paddle = ocr_cache._result_cache_key("abc", {"lang": "en"})
    ai = ocr_cache._result_cache_key("abc", {}, ai_signature=vision.ai_settings().signature())
    other_model = ocr_cache._result_cache_key("abc", {}, ai_signature="other")
    assert len({paddle, ai, other_model}) == 3


# --- failure paths ----------------------------------------------------------------


def test_a_page_the_llm_rejects_error_tags_the_document(monkeypatch, doc_env):
    current, _, _ = doc_env

    def reject(*_a, **_k):
        raise vision_llm.LLMRequestError("rejected the page (HTTP 400): too big")

    monkeypatch.setattr(recognition, "extract_text", reject)

    pipeline.process_document({"id": 1, "title": "x", "tags": [INPUT, AI, OTHER]})

    # Both queue tags and the processing tag removed; error tag added.
    assert sorted(current[1]) == sorted([ERROR, OTHER])


def _down_run(monkeypatch, docs):
    """run_once with an unreachable LLM; returns the ids process_document saw."""

    def down(*_a, **_k):
        raise vision_llm.LLMUnavailableError("can't connect to ollama:11434")

    monkeypatch.setattr(
        recognition, "extract_text", lambda *a, ai=False, **k: down() if ai else "paddle text"
    )
    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DELAY_SECONDS", 0)
    monkeypatch.setattr(paperless_api, "fetch_candidate_documents", lambda: docs)
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", lambda *a, **k: MagicMock())
    seen = []
    real = pipeline.process_document
    monkeypatch.setattr(pipeline, "process_document", lambda d: seen.append(d["id"]) or real(d))
    return seen


def test_unreachable_backend_holds_ai_documents_but_still_processes_the_rest(monkeypatch, doc_env):
    current, _, _ = doc_env
    docs = [
        {"id": 1, "title": "a", "tags": [AI]},
        {"id": 2, "title": "b", "tags": [AI]},
        {"id": 3, "title": "c", "tags": [INPUT]},
    ]
    seen = _down_run(monkeypatch, docs)

    pipeline.run_once()  # must not raise

    assert seen == [1, 3]  # doc 2 held without being attempted; doc 3 (to_ocr) still ran
    assert accounts.AI_HEALTH.down


def test_held_document_keeps_its_queue_tag_and_claim_is_released(monkeypatch, doc_env):
    current, _, _ = doc_env
    _down_run(monkeypatch, [{"id": 1, "title": "a", "tags": [AI]}])
    pipeline.run_once()
    assert current[1] == [AI]


def test_later_runs_hold_ai_documents_without_attempting_them(monkeypatch, doc_env):
    docs = [{"id": 1, "title": "a", "tags": [AI]}]
    seen = _down_run(monkeypatch, docs)
    probe = MagicMock(side_effect=vision_llm.LLMUnavailableError("still down"))
    monkeypatch.setattr(vision_llm.VisionLLMClient, "probe", probe)
    accounts.AI_HEALTH.mark_down()

    pipeline.run_once()

    assert seen == []
    probe.assert_called_once()


def test_recovery_resumes_ai_documents(monkeypatch, doc_env):
    docs = [{"id": 1, "title": "a", "tags": [AI]}]
    seen = _down_run(monkeypatch, docs)
    monkeypatch.setattr(vision_llm.VisionLLMClient, "probe", lambda self: 0.1)
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "ok")
    accounts.AI_HEALTH.mark_down()

    pipeline.run_once()

    assert seen == [1]
    assert not accounts.AI_HEALTH.down


def test_outage_note_is_posted_once_after_the_delay(monkeypatch, doc_env):
    docs = [{"id": 1, "title": "a", "tags": [AI]}, {"id": 2, "title": "b", "tags": [AI]}]
    _down_run(monkeypatch, docs)
    monkeypatch.setattr(
        vision_llm.VisionLLMClient, "probe", MagicMock(side_effect=vision_llm.LLMUnavailableError("x"))
    )
    post = MagicMock(return_value=_response([{"id": 1, "note": "..."}]))
    monkeypatch.setattr(paperless_api.SESSION, "post", post)
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    pipeline.run_once()  # outage starts now: under 120s, no note
    post.assert_not_called()

    clock[0] += 121
    pipeline.run_once()  # long enough: one note on the first held document
    pipeline.run_once()  # same outage: no second note
    pipeline.run_once()

    assert post.call_count == 1
    url = post.call_args.args[0]
    assert url.endswith("/api/documents/1/notes/")
    note = post.call_args.kwargs["json"]["note"]
    assert "check the AI server manually" in note and "start of every run" in note
    # Names the configured tags, not a hard-coded 'to_ocr'.
    assert "'to_ocr_ai' are on hold" in note and "'to_ocr' documents are processed" in note


def test_outage_note_is_not_reposted_after_a_restart(monkeypatch, doc_env, tmp_path):
    marker = tmp_path / "ai-outage-noted"
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    first = accounts.AIHealth(marker)
    first.mark_down()
    clock[0] += 200
    assert first.claim_notice() is True
    assert not marker.exists()  # only once the note is actually posted
    first.confirm_notice()
    assert marker.exists()

    restarted = accounts.AIHealth(marker)  # same outage, new process
    restarted.mark_down()
    clock[0] += 200
    assert restarted.claim_notice() is False

    restarted.mark_up()  # recovery clears it for the next outage
    assert not marker.exists()
    restarted.mark_down()
    clock[0] += 200
    assert restarted.claim_notice() is True


def test_failed_note_clears_the_marker(monkeypatch, doc_env, tmp_path):
    marker = tmp_path / "m"
    health = accounts.AIHealth(marker)
    health.mark_down()
    monkeypatch.setattr(time, "monotonic", lambda: health.down_since + 500)
    assert health.claim_notice()
    health.release_notice()
    assert not marker.exists() and health.claim_notice()


def test_restart_before_the_note_is_posted_still_posts_it(monkeypatch, doc_env, tmp_path):
    """The marker used to be written before the POST: a restart in between
    suppressed the note for the whole outage."""
    marker = tmp_path / "ai-outage-noted"
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    first = accounts.AIHealth(marker)
    first.mark_down()
    clock[0] += 200
    assert first.claim_notice() is True  # ...and the process dies before posting

    restarted = accounts.AIHealth(marker)
    restarted.mark_down()
    clock[0] += 200
    assert restarted.claim_notice() is True


def test_note_goes_on_the_document_that_was_held(monkeypatch, doc_env):
    """AI dies on doc 2 after doc 1 succeeded: the note belongs on doc 2."""
    docs = [{"id": 1, "title": "a", "tags": [AI]}, {"id": 2, "title": "b", "tags": [AI]}]
    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(paperless_api, "fetch_candidate_documents", lambda: docs)
    monkeypatch.setattr(configuration.Config, "AI_OCR_NOTIFY_AFTER", 1)
    accounts.AI_HEALTH.down_since = None
    calls = iter([None, runtime.AIBackendUnavailableError("down")])

    def process(doc):
        outcome = next(calls)
        if outcome:
            accounts.AI_HEALTH.down_since = 0.0  # down long enough already
            raise outcome

    monkeypatch.setattr(pipeline, "process_document", process)
    noted = []
    monkeypatch.setattr(vision, "notify_ai_down", noted.append)
    pipeline.run_once()
    assert noted == [2]


def test_successful_ai_document_clears_a_stale_outage(monkeypatch, doc_env, tmp_path):
    marker = tmp_path / "m"
    marker.touch()
    monkeypatch.setattr(accounts, "AI_HEALTH", accounts.AIHealth(marker))
    accounts.AI_HEALTH.mark_down()
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "text")
    pipeline.process_document({"id": 9, "title": "t", "tags": [AI]})
    assert not accounts.AI_HEALTH.down and not marker.exists()


def test_a_new_outage_after_recovery_gets_a_new_note(monkeypatch, doc_env):
    post = MagicMock(return_value=_response([{"id": 1, "note": "..."}]))
    monkeypatch.setattr(paperless_api.SESSION, "post", post)
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    health = accounts.AI_HEALTH
    health.mark_down()
    clock[0] += 200
    assert health.claim_notice() is True
    assert health.claim_notice() is False
    health.mark_up()
    health.mark_down()
    clock[0] += 200
    assert health.claim_notice() is True


def test_failed_note_is_retried_next_run(monkeypatch, doc_env):
    import requests

    accounts.AI_HEALTH.mark_down()
    monkeypatch.setattr(paperless_api.SESSION, "post", MagicMock(side_effect=requests.ConnectionError("no")))
    monkeypatch.setattr(time, "monotonic", lambda: accounts.AI_HEALTH.down_since + 500)
    assert accounts.AI_HEALTH.claim_notice()
    vision.notify_ai_down(1)  # must not raise
    assert accounts.AI_HEALTH.claim_notice()  # released for another attempt


def test_notify_after_zero_never_posts(monkeypatch, doc_env):
    monkeypatch.setattr(configuration.Config, "AI_OCR_NOTIFY_AFTER", 0)
    accounts.AI_HEALTH.mark_down()
    monkeypatch.setattr(time, "monotonic", lambda: accounts.AI_HEALTH.down_since + 10_000)
    assert accounts.AI_HEALTH.claim_notice() is False


def test_dry_run_posts_no_note(monkeypatch, doc_env):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", True)
    accounts.AI_HEALTH.mark_down()
    monkeypatch.setattr(time, "monotonic", lambda: accounts.AI_HEALTH.down_since + 500)
    monkeypatch.setattr(
        vision_llm.VisionLLMClient, "probe", MagicMock(side_effect=vision_llm.LLMUnavailableError("x"))
    )
    post = MagicMock()
    monkeypatch.setattr(paperless_api.SESSION, "post", post)
    assert vision.ai_gate([{"id": 1}]) is False
    post.assert_not_called()


def test_dry_run_changes_nothing(monkeypatch, doc_env):
    current, patch_mock, calls = doc_env
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", True)

    pipeline.process_document({"id": 1, "title": "x", "tags": [AI]})

    assert len(calls) == 1
    patch_mock.assert_not_called()


# --- extract_text with the AI recognizer -------------------------------------------


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(buf, format="PNG")
    return buf.getvalue()


def test_extract_text_sends_every_page_to_the_llm(monkeypatch, ai_on):
    pages = [Image.new("RGBA", (30, 20)) for _ in range(3)]
    monkeypatch.setattr(imaging, "pdf_page_count", lambda *_a: 3)
    dpis = []
    monkeypatch.setattr(
        imaging,
        "iter_pdf_page_images",
        lambda _b, dpi, *_a, **_k: dpis.append(dpi) or iter(enumerate(pages, 1)),
    )
    sent = []
    client = MagicMock()
    client.transcribe_with_usage.side_effect = lambda img: (
        sent.append(img.mode) or f"p{len(sent)}",
        vision_llm.Usage(),
    )
    monkeypatch.setattr(vision, "get_ai_client", lambda *_a: client)
    monkeypatch.setattr(configuration.Config, "AI_OCR_DPI", 111)

    text = recognition.extract_text(b"%PDF", "application/pdf", doc_id=1, ai=True)

    assert text == "p1\n\np2\n\np3"
    assert dpis == [111]
    assert sent == ["RGB", "RGB", "RGB"]  # transparency flattened before upload


def test_extract_text_page_limit_stops_before_any_page_is_sent(monkeypatch, ai_on):
    monkeypatch.setattr(imaging, "pdf_page_count", lambda *_a: 500)
    monkeypatch.setattr(configuration.Config, "AI_OCR_MAX_PAGES", 100)
    client = MagicMock()
    monkeypatch.setattr(vision, "get_ai_client", lambda *_a: client)

    with pytest.raises(runtime.AIPageLimitError, match="AI_OCR_MAX_PAGES=100"):
        recognition.extract_text(b"%PDF", "application/pdf", doc_id=1, ai=True)

    client.transcribe.assert_not_called()


def test_page_limit_of_zero_means_unlimited(monkeypatch, ai_on):
    monkeypatch.setattr(configuration.Config, "AI_OCR_MAX_PAGES", 0)
    client = MagicMock()
    client.transcribe_with_usage.return_value = ("ok", vision_llm.Usage())
    monkeypatch.setattr(vision, "get_ai_client", lambda *_a: client)
    assert recognition.extract_text(_png(), "image/png", doc_id=1, ai=True) == "ok"


def test_ai_client_never_sees_the_paperless_token(ai_on):
    client = vision.get_ai_client()
    assert client._session is not paperless_api.SESSION
    assert "Authorization" not in client._session.headers


# --- candidate selection ------------------------------------------------------------


def _serve_lists(monkeypatch, by_tag):
    """Answer document listings by their ``tags__id`` filter; records the params."""
    seen = []

    def get(url, params=None, **_k):
        seen.append(dict(params))
        return _response({"results": by_tag[params["tags__id"]], "next": None})

    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(side_effect=get))
    return seen


def test_candidates_include_ai_tagged_documents_even_if_already_processed(monkeypatch, ai_on):
    seen = _serve_lists(
        monkeypatch,
        {
            INPUT: [{"id": 1, "title": "a", "tags": [INPUT]}, {"id": 3, "title": "c", "tags": [INPUT, AI]}],
            AI: [
                {"id": 3, "title": "c", "tags": [INPUT, AI]},
                {"id": 2, "title": "b", "tags": [AI, PROCESSED]},
            ],
        },
    )

    docs = paperless_api.fetch_candidate_documents()

    assert [d["id"] for d in docs] == [1, 2, 3]  # merged, de-duplicated, in id order
    regular, ai = seen
    assert regular["tags__id__none"] == str(PROCESSING)  # finished ones are sorted out by the worker
    assert ai["tags__id__none"] == str(PROCESSING)  # processed tag does NOT exclude AI requests


def test_candidates_are_unchanged_without_ai(monkeypatch, ai_on):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "")
    seen = _serve_lists(monkeypatch, {INPUT: [{"id": 1, "title": "a", "tags": [INPUT]}]})
    assert [d["id"] for d in paperless_api.fetch_candidate_documents()] == [1]
    assert len(seen) == 1


# --- stale claims -------------------------------------------------------------------


def test_stale_claim_recovery_covers_ai_documents(monkeypatch, ai_on, tmp_path):
    monkeypatch.setattr(configuration, "RECOVERY_LEDGER_PATH", tmp_path / "recoveries.json")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RECOVER_STALE_CLAIMS", True)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_MAX_RECOVERIES", 3)
    docs = [
        {"id": 1, "title": "ai only", "tags": [AI, PROCESSING]},  # claimed AI doc: no to_ocr on it
        {"id": 2, "title": "regular", "tags": [INPUT, PROCESSING]},
        {"id": 3, "title": "unrelated", "tags": [PROCESSING]},  # someone's own use of the tag
    ]

    def get(url, params=None, **_k):
        if url.endswith("/api/documents/"):
            return _response({"results": docs, "next": None})
        doc = next(d for d in docs if d["id"] == int(url.rstrip("/").rsplit("/", 1)[1]))
        return _response({"id": doc["id"], "tags": list(doc["tags"])})

    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(side_effect=get))
    patch_mock = MagicMock(return_value=_response({}))
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)

    pipeline.recover_stale_claims()

    patched = {
        c.args[0].rstrip("/").rsplit("/", 1)[1]: c.kwargs["json"]["tags"] for c in patch_mock.call_args_list
    }
    assert patched == {"1": [AI], "2": [INPUT]}
    assert json.loads((tmp_path / "recoveries.json").read_text()) == {"1": 1, "2": 1}


def test_stale_give_up_removes_both_queue_tags(monkeypatch, ai_on, tmp_path):
    ledger = tmp_path / "recoveries.json"
    ledger.write_text(json.dumps({"1": 3}))
    monkeypatch.setattr(configuration, "RECOVERY_LEDGER_PATH", ledger)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RECOVER_STALE_CLAIMS", True)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_MAX_RECOVERIES", 3)
    docs = [{"id": 1, "title": "x", "tags": [INPUT, AI, PROCESSING, OTHER]}]

    def get(url, params=None, **_k):
        if url.endswith("/api/documents/"):
            return _response({"results": docs, "next": None})
        return _response({"id": 1, "tags": list(docs[0]["tags"])})

    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(side_effect=get))
    patch_mock = MagicMock(return_value=_response({}))
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)

    pipeline.recover_stale_claims()

    assert patch_mock.call_args.kwargs["json"]["tags"] == [ERROR, OTHER]


# --- configuration ------------------------------------------------------------------


def test_valid_ai_config_has_no_problems(ai_on):
    assert startup.validate_ai_config() == []
    assert startup.validate_runtime_config() == []


def test_ai_config_is_not_checked_when_off(monkeypatch, ai_on):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "")
    monkeypatch.setattr(configuration.Config, "AI_OCR_MODEL", "")
    monkeypatch.setattr(configuration.Config, "AI_OCR_BASE_URL", "")
    assert startup.validate_ai_config() == []


def test_ai_settings_without_a_provider_are_an_error_not_silently_off(monkeypatch, ai_on):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "")
    (error,) = startup.validate_ai_config()
    assert "AI_OCR_MODEL" in error
    assert "AI_OCR_PROVIDER" in error


@pytest.mark.parametrize(
    ("attr", "value", "needle"),
    [
        ("AI_OCR_PROVIDER", "nope", "AI_OCR_PROVIDER must be one of"),
        ("AI_OCR_MODEL", "", "AI_OCR_MODEL is required"),
        ("AI_OCR_BASE_URL", "", "AI_OCR_BASE_URL is required"),
        ("AI_OCR_BASE_URL", "ollama:11434", "http://"),
        ("PAPERLESS_AI_INPUT_TAG", None, "PAPERLESS_AI_INPUT_TAG"),
        ("PAPERLESS_INPUT_TAG", None, "PAPERLESS_INPUT_TAG"),
        ("AI_OCR_TIMEOUT", 0, "AI_OCR_TIMEOUT"),
        ("AI_OCR_MAX_TOKENS", 0, "AI_OCR_MAX_TOKENS"),
        ("AI_OCR_DPI", 0, "AI_OCR_DPI"),
        ("AI_OCR_RETRIES", -1, "AI_OCR_RETRIES"),
        ("AI_OCR_NUM_CTX", -1, "AI_OCR_NUM_CTX"),
        ("AI_OCR_MAX_PAGES", -1, "AI_OCR_MAX_PAGES"),
        ("AI_OCR_MAX_DIMENSION", -5, "AI_OCR_MAX_DIMENSION"),
        ("AI_OCR_TEMPERATURE", 3.0, "AI_OCR_TEMPERATURE"),
    ],
)
def test_invalid_ai_config_is_reported(monkeypatch, ai_on, attr, value, needle):
    monkeypatch.setattr(configuration.Config, attr, value)
    errors = startup.validate_ai_config()
    assert any(needle in e for e in errors), errors


def test_hosted_provider_needs_a_key(monkeypatch, ai_on):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "anthropic")
    monkeypatch.setattr(configuration.Config, "AI_OCR_BASE_URL", "")
    assert any("AI_OCR_API_KEY" in e for e in startup.validate_ai_config())
    monkeypatch.setattr(configuration.Config, "AI_OCR_API_KEY", "k")
    assert startup.validate_ai_config() == []


def test_ai_tag_must_differ_from_the_other_tags(monkeypatch, ai_on):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_AI_INPUT_TAG", "to_ocr")
    assert any("PAPERLESS_AI_INPUT_TAG" in e for e in startup.validate_runtime_config())


def test_startup_creates_the_ai_tag(monkeypatch, ai_on):
    created = []
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", lambda name: created.append(name))
    startup.ensure_model_tags_exist()
    assert "to_ocr_ai" in created


def _banner(monkeypatch, caplog):
    """Run main() up to the point where startup stops, and return the log text."""
    caplog.set_level("INFO", logger=runtime.logger.name)
    for module, name in (
        (startup, "acquire_singleton_lock"),
        (paperless_api, "wait_for_paperless"),
        (http_api, "start_health_server"),
    ):
        monkeypatch.setattr(module, name, lambda: None)
    monkeypatch.setattr(startup, "preload_custom_ocr_engine", runtime.SHUTDOWN.set)
    ocr_worker.main()
    return caplog.text


def test_startup_logs_the_builtin_prompt(monkeypatch, ai_on, caplog):
    text = _banner(monkeypatch, caplog)
    assert "AI_OCR PROMPT          : built-in default" in text
    assert "You are an OCR engine." in text


def test_startup_logs_a_custom_prompt(monkeypatch, ai_on, caplog):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROMPT", "Read\nthe page.")
    text = _banner(monkeypatch, caplog)
    assert "custom (AI_OCR_PROMPT)" in text
    assert "AI_OCR PROMPT TEXT     : Read the page." in text


# -- startup probe -----------------------------------------------------------
def _probe_client(outcomes):
    """Client whose probe() raises/returns the given outcomes in order."""
    client = MagicMock()
    client.probe.side_effect = outcomes
    return client


def test_probe_logs_connected_once_the_backend_answers(ai_on, caplog):
    caplog.set_level("INFO", logger=runtime.logger.name)
    assert vision.probe_ai_backend(_probe_client([0.4])) is True
    assert "AI OCR: connected" in caplog.text


def test_probe_retries_until_the_backend_comes_up(monkeypatch, ai_on, caplog):
    waits = []
    monkeypatch.setattr(runtime.SHUTDOWN, "wait", lambda t=None: waits.append(t) or False)
    outcomes = [vision_llm.LLMUnavailableError("down"), vision_llm.LLMRequestError("busy"), 0.2]
    assert vision.probe_ai_backend(_probe_client(outcomes)) is True
    assert waits == [5.0, 10.0]
    assert caplog.text.count("NOT connected") == 2
    assert "unreachable" in caplog.text and "rejected the test page" in caplog.text


def test_probe_backoff_is_capped(monkeypatch, ai_on):
    waits = []
    monkeypatch.setattr(runtime.SHUTDOWN, "wait", lambda t=None: waits.append(t) or False)
    outcomes = [vision_llm.LLMUnavailableError("down")] * 6 + [0.1]
    vision.probe_ai_backend(_probe_client(outcomes))
    assert waits == [5.0, 10.0, 20.0, 40.0, 60.0, 60.0]


def test_probe_stops_on_shutdown(monkeypatch, ai_on):
    monkeypatch.setattr(runtime.SHUTDOWN, "wait", lambda t=None: True)
    client = _probe_client([vision_llm.LLMUnavailableError("down")])
    assert vision.probe_ai_backend(client) is False
    assert client.probe.call_count == 1


def test_probe_thread_only_starts_when_enabled(monkeypatch, ai_on):
    started = []
    monkeypatch.setattr(vision, "probe_ai_backend", lambda *a: started.append(1))
    monkeypatch.setattr(configuration.Config, "AI_OCR_STARTUP_CHECK", False)
    assert vision.start_ai_probe() == []
    monkeypatch.setattr(configuration.Config, "AI_OCR_STARTUP_CHECK", True)
    for thread in vision.start_ai_probe():
        thread.join(2)
    assert started == [1]
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "")
    assert vision.start_ai_probe() == []


def test_client_probe_sends_a_real_request(ai_on):
    session = MagicMock()
    session.post.return_value = _response({"message": {"content": "[[NO_TEXT]]"}, "done_reason": "stop"})
    client = vision_llm.VisionLLMClient(vision.ai_settings(), session=session)
    assert client.probe() >= 0
    assert session.post.call_count == 1


def test_view_only_document_is_skipped_quietly(monkeypatch, doc_env, caplog):
    """Multi-user: a doc shared view-only can't be claimed; that's not an error."""
    import requests

    _, patch_mock, calls = doc_env
    forbidden = _response({})
    forbidden.status_code = 403
    forbidden.raise_for_status.side_effect = requests.HTTPError("403", response=forbidden)
    patch_mock.return_value = forbidden
    caplog.set_level("INFO", logger=runtime.logger.name)
    pipeline.process_document({"id": 3, "title": "shared", "tags": [AI]})
    assert calls == []  # never OCR'd
    assert "may view but not change" in caplog.text
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


# --- per-page fallback ---------------------------------------------------------------


def _recognizer(monkeypatch, pages, *, fallback=True, paddle=("", None)):
    """An AIPageRecognizer fed ``pages`` (text or an exception per page) and a fake PaddleOCR."""
    monkeypatch.setattr(configuration.Config, "AI_OCR_FALLBACK", fallback)
    client = MagicMock()
    client.transcribe_with_usage.side_effect = [
        p if isinstance(p, Exception) else (p, vision_llm.Usage(100, 10)) for p in pages
    ]
    engine_calls: list[int] = []
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", lambda *_a: engine_calls.append(1) or "engine")
    paddle_calls: list[Image.Image] = []
    monkeypatch.setattr(paddle_engine, "ocr_image", lambda _e, img: paddle_calls.append(img) or paddle)
    stats = runtime.AIDocStats(model="m")
    return recognition.AIPageRecognizer(client, stats, doc_id=5), stats, engine_calls, paddle_calls


def test_empty_llm_page_is_retried_with_paddle(monkeypatch, ai_on):
    rec, stats, engine_calls, paddle_calls = _recognizer(monkeypatch, [""], paddle=("two words", 0.9))
    assert rec(Image.new("RGB", (20, 20))) == ("two words", 0.9)
    assert (stats.pages, stats.fallback_pages, stats.fallback_found) == (1, 1, 1)
    assert len(paddle_calls) == 1 and engine_calls == [1]


def test_blank_page_stays_blank_after_the_fallback(monkeypatch, ai_on):
    rec, stats, *_ = _recognizer(monkeypatch, [""], paddle=("", None))
    assert rec(Image.new("RGB", (20, 20)))[0] == ""
    assert (stats.fallback_pages, stats.fallback_found) == (1, 0)


def test_pages_with_text_never_touch_paddle(monkeypatch, ai_on):
    rec, stats, engine_calls, paddle_calls = _recognizer(monkeypatch, ["hello"])
    assert rec(Image.new("RGB", (20, 20)))[0] == "hello"
    assert engine_calls == [] and paddle_calls == [] and stats.fallback_pages == 0


def test_fallback_can_be_turned_off(monkeypatch, ai_on):
    rec, stats, engine_calls, _ = _recognizer(monkeypatch, [""], fallback=False)
    assert rec(Image.new("RGB", (20, 20)))[0] == ""
    assert engine_calls == [] and stats.fallback_pages == 0


def test_a_rejected_request_is_not_hidden_by_the_fallback(monkeypatch, ai_on):
    rec, _, engine_calls, _ = _recognizer(monkeypatch, [vision_llm.LLMRequestError("model not found")])
    with pytest.raises(vision_llm.LLMRequestError):
        rec(Image.new("RGB", (20, 20)))
    assert engine_calls == []


def test_a_broken_paddle_engine_never_fails_the_document(monkeypatch, ai_on, caplog):
    rec, stats, *_ = _recognizer(monkeypatch, ["", ""])
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", MagicMock(side_effect=RuntimeError("no model")))
    assert rec(Image.new("RGB", (20, 20)))[0] == ""
    assert rec(Image.new("RGB", (20, 20)))[0] == ""
    assert caplog.text.count("fallback unavailable") == 1  # warned once, not per page
    assert stats.fallback_pages == 0


def test_resumed_pages_keep_the_page_numbers_right(monkeypatch, ai_on, caplog):
    caplog.set_level("INFO", logger=runtime.logger.name)
    rec, *_ = _recognizer(monkeypatch, [""], paddle=("x", None))
    rec.page = 3  # extract_text sets this when a checkpoint supplied pages 1-3
    rec(Image.new("RGB", (20, 20)))
    assert "Page 4:" in caplog.text


# --- usage and summaries ---------------------------------------------------------------


def test_doc_stats_line_reports_pages_time_tokens_and_fallbacks():
    stats = runtime.AIDocStats(
        model="qwen-7b",
        tag="to_ocr_ai_hq",
        pages=4,
        seconds=40.0,
        scan_seconds=43.5,
        tokens_in=4200,
        tokens_out=980,
        tokens_reported=True,
    )
    stats.fallback_pages, stats.fallback_found = 1, 1
    line = stats.describe()
    assert "4 page(s) via qwen-7b (tag to_ocr_ai_hq), scan 43.5s (LLM 40.0s, 10.0s/page)" in line
    assert "tokens in/out 4,200/980" in line
    assert "1 empty page(s) retried with PaddleOCR (1 had text)" in line


def test_doc_stats_say_when_the_backend_reports_no_tokens():
    assert "tokens in/out not reported" in runtime.AIDocStats(model="m", pages=1).describe()


def test_recognizer_accumulates_tokens_and_time(monkeypatch, ai_on):
    rec, stats, *_ = _recognizer(monkeypatch, ["a", "b"])
    rec(Image.new("RGB", (20, 20)))
    rec(Image.new("RGB", (20, 20)))
    assert (stats.pages, stats.tokens_in, stats.tokens_out, stats.tokens_reported) == (2, 200, 20, True)


def test_idle_run_logs_one_short_line(ai_on, caplog):
    caplog.set_level("INFO", logger=runtime.logger.name)
    worker_status.log_run_summary(runtime.RunStats())
    assert caplog.text.count("Run summary") == 1
    assert "nothing processed" in caplog.text


def test_run_summary_lists_engines_failures_held_and_ai_usage(ai_on, caplog):
    caplog.set_level("INFO", logger=runtime.logger.name)
    stats = runtime.RunStats(docs_paddle=3, docs_ai=2, docs_failed=1, docs_held=4, docs_cached=1)
    stats.add_ai(
        runtime.AIDocStats(
            model="m",
            pages=6,
            seconds=30.0,
            tokens_in=1000,
            tokens_out=200,
            tokens_reported=True,
            fallback_pages=2,
        )
    )
    stats.ai_errors = 1
    stats.paddle_seconds += 12.0
    worker_status.log_run_summary(stats)
    text = caplog.text
    assert "5 OCR'd (3 PaddleOCR, 2 AI)" in text
    assert "1 from cache, 1 failed, 4 held (AI unreachable)" in text
    assert "PaddleOCR time 12.0s" in text
    assert "AI 6 page(s) in 30.0s (5.0s/page), tokens in/out 1,000/200" in text
    assert "2 empty page(s) retried with PaddleOCR, 1 LLM error(s)" in text


def test_run_users_resets_and_logs_the_summary(monkeypatch, ai_on, caplog):
    caplog.set_level("INFO", logger=runtime.logger.name)
    runtime.RUN_STATS.docs_paddle = 99  # left over from an earlier run
    monkeypatch.setattr(pipeline, "run_once", lambda: runtime.RUN_STATS.__setattr__("docs_ai", 1))
    pipeline.run_users([])
    assert "1 OCR'd (0 PaddleOCR, 1 AI)" in caplog.text


def test_run_summary_is_logged_even_when_the_run_fails(monkeypatch, ai_on, caplog):
    caplog.set_level("INFO", logger=runtime.logger.name)
    monkeypatch.setattr(pipeline, "run_once", MagicMock(side_effect=RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        pipeline.run_users([])
    assert "Run summary" in caplog.text


def test_document_counters_follow_the_outcome(doc_env):
    runtime.RUN_STATS = runtime.RunStats()
    pipeline.process_document({"id": 1, "title": "x", "tags": [AI]})
    assert runtime.RUN_STATS.docs_ai == 1 and runtime.RUN_STATS.docs_paddle == 0


# --- tag -> model routing -----------------------------------------------------------------

FAST, HQ = 41, 42


@pytest.fixture
def routed(ai_on, monkeypatch):
    monkeypatch.setattr(
        configuration.Config, "AI_OCR_TAG_MODELS", "to_ocr_ai_fast=qwen-3b, to_ocr_ai_hq=qwen-7b"
    )
    monkeypatch.setitem(TAG_IDS, "to_ocr_ai_fast", FAST)
    monkeypatch.setitem(TAG_IDS, "to_ocr_ai_hq", HQ)
    monkeypatch.setattr(vision, "_AI_MODEL_CLIENTS", {})
    paperless_api._TAG_ID_CACHE.clear()


def test_parse_ai_tag_models():
    assert tag_config.parse_ai_tag_models(" a=m1 ,b = m2,, ") == {"a": "m1", "b": "m2"}
    assert tag_config.parse_ai_tag_models("") == {}


@pytest.mark.parametrize("raw", ["a", "a=", "=m", "a=m1,A=m2"])
def test_parse_ai_tag_models_rejects_bad_entries(raw):
    with pytest.raises(ValueError, match="AI_OCR_TAG_MODELS"):
        tag_config.parse_ai_tag_models(raw)


def test_routed_tags_are_ai_tags_too(routed):
    assert tag_config.ai_tag_names() == ["to_ocr_ai", "to_ocr_ai_fast", "to_ocr_ai_hq"]
    assert paperless_api.resolve_ai_tag_ids() == {AI, FAST, HQ}
    assert tag_config.input_tag_names() == ["to_ocr", "to_ocr_ai", "to_ocr_ai_fast", "to_ocr_ai_hq"]


def test_routing_is_inert_when_ai_is_off(routed, monkeypatch):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "")
    assert tag_config.ai_tag_models() == {} and tag_config.ai_tag_names() == []


def test_model_choice_follows_the_tag(routed):
    assert paperless_api.select_ai_model_for_doc([AI]) == (None, [])
    assert paperless_api.select_ai_model_for_doc([FAST, OTHER]) == ("qwen-3b", ["to_ocr_ai_fast"])
    with pytest.raises(paperless_api.AITagConflictError):
        paperless_api.select_ai_model_for_doc([FAST, HQ])


def test_routed_tag_sends_its_model_to_the_llm(routed, doc_env):
    _, patch_mock, calls = doc_env
    pipeline.process_document({"id": 1, "title": "x", "tags": [HQ]})
    assert calls[0]["ai"] is True and calls[0]["ai_model"] == "qwen-7b"
    assert patch_mock.call_args_list[-1].kwargs["json"]["content"] == "handwritten text"
    assert HQ not in patch_mock.call_args_list[-1].kwargs["json"]["tags"]  # queue tag removed when done


def test_plain_ai_tag_still_uses_the_default_model(routed, doc_env):
    _, _, calls = doc_env
    pipeline.process_document({"id": 1, "title": "x", "tags": [AI]})
    assert calls[0]["ai_model"] is None


def test_conflicting_routed_tags_are_rejected_without_ocr(routed, doc_env, caplog):
    current, patch_mock, calls = doc_env
    pipeline.process_document({"id": 1, "title": "x", "tags": [FAST, HQ, OTHER]})
    assert calls == []
    assert "pick different OCR models" in caplog.text
    tags = patch_mock.call_args.kwargs["json"]["tags"]
    assert ERROR in tags and OTHER in tags and FAST not in tags and HQ not in tags


def test_each_model_gets_its_own_client_and_the_default_is_shared(routed, monkeypatch):
    monkeypatch.setattr(configuration.Config, "AI_OCR_MODEL", "qwen-default")
    default = vision.get_ai_client()
    fast = vision.get_ai_client("qwen-3b")
    assert default.settings.model == "qwen-default" and fast.settings.model == "qwen-3b"
    assert vision.get_ai_client("qwen-3b") is fast
    assert vision.get_ai_client("qwen-default") is default


def test_cache_signature_differs_per_model(routed):
    a = vision.ai_settings(model="qwen-3b").signature()
    b = vision.ai_settings(model="qwen-7b").signature()
    assert a != b


def test_candidates_include_every_ai_tag_once(routed, monkeypatch):
    seen = _serve_lists(
        monkeypatch,
        {
            INPUT: [],
            AI: [{"id": 1, "title": "a", "tags": [AI]}],
            FAST: [{"id": 2, "title": "b", "tags": [FAST]}, {"id": 1, "title": "a", "tags": [AI, FAST]}],
            HQ: [{"id": 3, "title": "c", "tags": [HQ, PROCESSED]}],
        },
    )
    docs = paperless_api.fetch_candidate_documents()
    assert [d["id"] for d in docs] == [1, 2, 3]
    assert len(seen) == 4  # input tag + three AI tags


def test_validation_accepts_routed_tags(routed):
    assert startup.validate_ai_config() == []


@pytest.mark.parametrize(
    ("raw", "needle"),
    [
        ("to_ocr_ai=m", "PAPERLESS_AI_INPUT_TAG"),
        ("to_ocr=m", "PAPERLESS_INPUT_TAG"),
        ("ocr_done=m", "PAPERLESS_OUTPUT_TAG"),
        ("broken", "must look like"),
    ],
)
def test_validation_rejects_routed_tags_that_collide(routed, monkeypatch, raw, needle):
    monkeypatch.setattr(configuration.Config, "AI_OCR_TAG_MODELS", raw)
    assert any(needle in e for e in startup.validate_ai_config())


def test_routed_tags_without_a_provider_are_an_error(monkeypatch):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "")
    monkeypatch.setattr(configuration.Config, "AI_OCR_TAG_MODELS", "a=m")
    assert any("AI_OCR_TAG_MODELS" in e for e in startup.validate_ai_config())


def test_progress_lines_name_the_model_and_tokens_so_far(monkeypatch, ai_on, caplog):
    caplog.set_level("INFO", logger=runtime.logger.name)
    monkeypatch.setattr(configuration.Config, "OCR_PROGRESS_PERCENT", 50)
    rec, stats, *_ = _recognizer(monkeypatch, ["a", "b"])
    stats.model, stats.tag = "qwen-7b", "to_ocr_ai_hq"
    pages = iter([(1, Image.new("RGB", (20, 20))), (2, Image.new("RGB", (20, 20)))])
    recognition._ocr_pages(None, pages, 2, 9, recognize=rec)
    assert "model qwen-7b, tag to_ocr_ai_hq, tokens in/out so far 200/20" in caplog.text


def test_document_line_includes_scan_time_and_model(doc_env, caplog):
    caplog.set_level("INFO", logger=runtime.logger.name)
    pipeline.process_document({"id": 1, "title": "x", "tags": [AI]})
    assert "AI OCR: 0 page(s) via qwen2.5vl (tag to_ocr_ai), scan " in caplog.text


def test_routed_tag_is_named_in_the_document_line(routed, doc_env, caplog):
    caplog.set_level("INFO", logger=runtime.logger.name)
    pipeline.process_document({"id": 1, "title": "x", "tags": [HQ]})
    assert "via qwen-7b (tag to_ocr_ai_hq), scan " in caplog.text


def _thread_running_for(seconds):
    """Started daemon thread that sleeps ``seconds``."""
    import threading
    import time as _time

    t = threading.Thread(target=_time.sleep, args=(seconds,), daemon=True)
    t.start()
    return t


def test_startup_wait_returns_true_once_probe_finishes(ai_on):
    assert vision.wait_for_ai_probe([_thread_running_for(0.05)], timeout=2) is True


def test_startup_wait_times_out_and_lets_the_scan_run(ai_on, caplog):
    caplog.set_level("INFO", logger=runtime.logger.name)
    assert vision.wait_for_ai_probe([_thread_running_for(5)], timeout=0.2) is False
    assert "starting the first scan anyway" in caplog.text


def test_startup_wait_zero_or_no_probe_does_not_wait(ai_on):
    assert vision.wait_for_ai_probe([_thread_running_for(5)], timeout=0) is True
    assert vision.wait_for_ai_probe([], timeout=30) is True


def test_startup_wait_defaults_to_config(monkeypatch, ai_on):
    monkeypatch.setattr(configuration.Config, "AI_OCR_STARTUP_WAIT", 0.2)
    assert vision.wait_for_ai_probe([_thread_running_for(5)]) is False


# --- an unusable routed model holds only its own documents ----------------------


def _routed_run(monkeypatch, docs, bad_model="qwen-3b"):
    """run_once where ``bad_model`` is unknown to the server (404) and every other model works."""

    def extract(*_a, ai=False, ai_model=None, **_k):
        if ai and ai_model == bad_model:
            raise vision_llm.LLMUnavailableError(
                "ollama:11434 refused (HTTP 404): model not found", model_specific=True
            )
        return "text"

    monkeypatch.setattr(recognition, "extract_text", extract)
    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DELAY_SECONDS", 0)
    monkeypatch.setattr(paperless_api, "fetch_candidate_documents", lambda: docs)
    monkeypatch.setattr(accounts, "_MODEL_HEALTH", {})
    seen = []
    real = pipeline.process_document
    monkeypatch.setattr(pipeline, "process_document", lambda d: seen.append(d["id"]) or real(d))
    return seen


def test_unknown_routed_model_does_not_hold_other_ai_documents(routed, monkeypatch, doc_env):
    """A typo in AI_OCR_TAG_MODELS used to mark the whole backend down: every
    AI document behind it in the run was held, the next run's test page (default
    model) passed, and the same thing happened again, forever, with no note."""
    current, _, _ = doc_env
    docs = [
        {"id": 1, "title": "a", "tags": [FAST]},
        {"id": 2, "title": "b", "tags": [FAST]},
        {"id": 3, "title": "c", "tags": [AI]},
        {"id": 4, "title": "d", "tags": [HQ]},
    ]
    seen = _routed_run(monkeypatch, docs)

    pipeline.run_once()

    assert seen == [1, 3, 4]  # doc 2 held without a request; plain and other routed AI docs ran
    assert not accounts.AI_HEALTH.down
    assert current[1] == [FAST] and 2 not in current  # held docs keep their queue tag; doc 2 untouched
    assert DONE in current[3] and DONE in current[4]
    assert accounts.ai_model_health("qwen-3b").down


def test_unknown_routed_model_gets_one_note(routed, monkeypatch, doc_env):
    docs = [{"id": 1, "title": "a", "tags": [FAST]}]
    _routed_run(monkeypatch, docs)
    post = MagicMock(return_value=_response([{"id": 1, "note": "..."}]))
    monkeypatch.setattr(paperless_api.SESSION, "post", post)
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    pipeline.run_once()
    post.assert_not_called()
    clock[0] += 3600
    pipeline.run_once()
    pipeline.run_once()

    assert post.call_count == 1
    note = post.call_args.kwargs["json"]["note"]
    assert "'qwen-3b'" in note and "'to_ocr_ai_fast' are on hold" in note


def test_routed_model_recovers_when_a_document_goes_through(routed, monkeypatch, doc_env):
    docs = [{"id": 1, "title": "a", "tags": [FAST]}]
    _routed_run(monkeypatch, docs)
    pipeline.run_once()
    assert accounts.ai_model_health("qwen-3b").down

    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "text")
    pipeline.run_once()
    assert not accounts.ai_model_health("qwen-3b").down


def test_unknown_default_model_still_holds_the_backend(routed, monkeypatch, doc_env):
    """A 404 for AI_OCR_MODEL itself is the backend's problem, as before."""
    _routed_run(monkeypatch, [{"id": 1, "title": "a", "tags": [AI]}], bad_model=None)
    monkeypatch.setattr(
        recognition,
        "extract_text",
        MagicMock(side_effect=vision_llm.LLMUnavailableError("404", model_specific=True)),
    )
    pipeline.run_once()
    assert accounts.AI_HEALTH.down


# --- low-confidence PaddleOCR pages re-read by the LLM ------------------------------


def _page():
    return Image.new("RGB", (40, 20), "white")


@pytest.fixture
def low_conf(ai_on, monkeypatch):
    monkeypatch.setattr(configuration.Config, "AI_OCR_LOW_CONFIDENCE", 0.8)
    scores = {"conf": 0.5}
    monkeypatch.setattr(paddle_engine, "ocr_image", lambda engine, image: ("p4ddle txt", scores["conf"]))
    client = MagicMock()
    client.transcribe_with_usage.return_value = ("paddle text", vision_llm.Usage(100, 5))
    monkeypatch.setattr(vision, "get_ai_client", lambda model=None: client)
    return scores, client


def test_low_confidence_page_uses_the_llm_text(low_conf):
    _, client = low_conf
    stats = runtime.AIDocStats()
    text, _ = recognition.LowConfidenceRecognizer(None, stats, 1)(_page())
    assert text == "paddle text"
    assert stats.pages == 1 and stats.upgraded_pages == 1 and stats.tokens_in == 100


def test_confident_page_never_reaches_the_llm(low_conf):
    scores, client = low_conf
    scores["conf"] = 0.97
    text, conf = recognition.LowConfidenceRecognizer(None, runtime.AIDocStats(), 1)(_page())
    assert (text, conf) == ("p4ddle txt", 0.97)
    client.transcribe_with_usage.assert_not_called()


def test_llm_failure_keeps_paddle_text_and_stops_asking(low_conf):
    _, client = low_conf
    client.transcribe_with_usage.side_effect = vision_llm.LLMUnavailableError("down")
    rec = recognition.LowConfidenceRecognizer(None, runtime.AIDocStats(), 1)
    assert rec(_page())[0] == "p4ddle txt"
    assert rec(_page())[0] == "p4ddle txt"
    assert client.transcribe_with_usage.call_count == 1


def test_empty_llm_answer_keeps_paddle_text(low_conf):
    _, client = low_conf
    client.transcribe_with_usage.return_value = ("", vision_llm.Usage())
    assert recognition.LowConfidenceRecognizer(None, runtime.AIDocStats(), 1)(_page())[0] == "p4ddle txt"


def test_low_confidence_changes_the_cache_key_only_when_on(low_conf, monkeypatch):
    base = ocr_cache._result_cache_key("abc", {"lang": "en"})
    assert ocr_cache._result_cache_key("abc", {"lang": "en"}, extra=None) == base
    assert ocr_cache._result_cache_key("abc", {"lang": "en"}, extra="lowconf:0.8|x") != base


@pytest.mark.parametrize("value", [-0.1, 1.0, 1.5])
def test_low_confidence_must_be_a_fraction(ai_on, monkeypatch, value):
    monkeypatch.setattr(configuration.Config, "AI_OCR_LOW_CONFIDENCE", value)
    assert any("AI_OCR_LOW_CONFIDENCE" in e for e in startup.validate_ai_config())


def test_low_confidence_without_a_provider_is_an_error(monkeypatch):
    monkeypatch.setattr(configuration.Config, "AI_OCR_PROVIDER", "")
    monkeypatch.setattr(configuration.Config, "AI_OCR_LOW_CONFIDENCE", 0.8)
    assert any("AI_OCR_LOW_CONFIDENCE" in e for e in startup.validate_ai_config())
