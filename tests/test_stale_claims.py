"""Recovery of processing claims left behind by an interrupted worker."""

import json
import logging
from unittest.mock import MagicMock

import pytest

import ocr_worker
from worker import configuration, http_api, ocr_cache, paperless_api, pipeline, recognition, startup

INPUT, PROCESSING, ERROR, OTHER = 7, 11, 13, 99
TAG_IDS = {"to_ocr": INPUT, "paddle_processing": PROCESSING, "ocr_failed": ERROR}


def _response(json_data=None):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = json_data or {}
    resp.raise_for_status.return_value = None
    return resp


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Single worker with input/processing/error tags and a temp ledger."""
    ledger = tmp_path / "recoveries.json"
    monkeypatch.setattr(configuration, "RECOVERY_LEDGER_PATH", ledger)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RECOVER_STALE_CLAIMS", True)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_MAX_RECOVERIES", 3)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", "ocr_failed")
    monkeypatch.setattr(
        paperless_api, "get_or_create_tag_id", lambda name: TAG_IDS.get(name) if name else None
    )
    patch_mock = MagicMock(return_value=_response())
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)
    return ledger, patch_mock


def _serve_docs(monkeypatch, docs):
    """Serve ``docs`` as the document list, and each one by ID with its tags
    (update_document re-reads a document right before PATCHing it)."""

    def get(url, params=None, **_kwargs):
        if url.endswith("/api/documents/"):
            return _response({"results": docs, "next": None})
        doc_id = int(url.rstrip("/").rsplit("/", 1)[1])
        doc = next(d for d in docs if d["id"] == doc_id)
        return _response({"id": doc_id, "tags": list(doc["tags"])})

    get_mock = MagicMock(side_effect=get)
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)
    return get_mock


def _list_params(get_mock):
    return next(c.kwargs["params"] for c in get_mock.call_args_list if c.args[0].endswith("/api/documents/"))


def _patched_tags(patch_mock, call=0):
    return patch_mock.call_args_list[call].kwargs["json"]["tags"]


def test_releases_stale_claim_and_counts_it(monkeypatch, env, caplog):
    ledger, patch_mock = env
    get_mock = _serve_docs(monkeypatch, [{"id": 868, "title": "CHIP", "tags": [INPUT, PROCESSING, OTHER]}])
    caplog.set_level(logging.WARNING, logger="paperless-paddle-ocr")

    pipeline.recover_stale_claims()

    assert _list_params(get_mock)["tags__id__all"] == f"{PROCESSING},{INPUT}"
    assert _patched_tags(patch_mock) == [INPUT, OTHER]
    assert json.loads(ledger.read_text()) == {"868": 1}
    assert "recovery 1/3" in caplog.text


def test_gives_up_after_max_recoveries(monkeypatch, env, caplog):
    ledger, patch_mock = env
    ledger.write_text(json.dumps({"868": 3}))
    _serve_docs(monkeypatch, [{"id": 868, "title": "CHIP", "tags": [INPUT, PROCESSING, OTHER]}])
    caplog.set_level(logging.ERROR, logger="paperless-paddle-ocr")

    pipeline.recover_stale_claims()

    # error tag added; processing and input tags removed so it leaves the queue
    assert _patched_tags(patch_mock) == [ERROR, OTHER]
    assert json.loads(ledger.read_text()) == {}
    assert "giving up" in caplog.text


def test_give_up_without_input_tag_parks_document(monkeypatch, env):
    ledger, patch_mock = env
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", None)
    ledger.write_text(json.dumps({"5": 3}))
    docs = [{"id": 5, "title": "x", "tags": [PROCESSING]}]
    get_mock = _serve_docs(monkeypatch, docs)

    pipeline.recover_stale_claims()

    assert _list_params(get_mock)["tags__id__all"] == str(PROCESSING)
    # processing tag kept, otherwise "process all" mode would re-queue it at once
    assert _patched_tags(patch_mock) == [PROCESSING, ERROR]
    assert json.loads(ledger.read_text()) == {"5": 4}

    # later polls leave it alone without patching again
    docs[0]["tags"] = [PROCESSING, ERROR]
    patch_mock.reset_mock()
    pipeline.recover_stale_claims()
    patch_mock.assert_not_called()


def test_zero_max_recoveries_gives_up_immediately(monkeypatch, env):
    _ledger, patch_mock = env
    monkeypatch.setattr(configuration.Config, "PAPERLESS_MAX_RECOVERIES", 0)
    _serve_docs(monkeypatch, [{"id": 1, "title": "x", "tags": [INPUT, PROCESSING]}])

    pipeline.recover_stale_claims()

    assert _patched_tags(patch_mock) == [ERROR]


def test_ignores_docs_missing_a_required_tag(monkeypatch, env):
    _ledger, patch_mock = env
    # paperless filter returned a doc without the input tag; double-check catches it
    _serve_docs(monkeypatch, [{"id": 1, "title": "x", "tags": [PROCESSING]}])

    pipeline.recover_stale_claims()

    patch_mock.assert_not_called()


def test_dry_run_changes_nothing(monkeypatch, env):
    ledger, patch_mock = env
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", True)
    _serve_docs(monkeypatch, [{"id": 1, "title": "x", "tags": [INPUT, PROCESSING]}])

    pipeline.recover_stale_claims()

    patch_mock.assert_not_called()
    assert not ledger.exists()


def test_disabled_makes_no_api_calls(monkeypatch, env):
    _ledger, patch_mock = env
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RECOVER_STALE_CLAIMS", False)
    get_mock = _serve_docs(monkeypatch, [{"id": 1, "title": "x", "tags": [INPUT, PROCESSING]}])

    pipeline.recover_stale_claims()

    get_mock.assert_not_called()
    patch_mock.assert_not_called()


def test_failed_patch_does_not_count(monkeypatch, env):
    import requests

    ledger, patch_mock = env
    patch_mock.return_value.raise_for_status.side_effect = requests.HTTPError("boom")
    _serve_docs(monkeypatch, [{"id": 1, "title": "x", "tags": [INPUT, PROCESSING]}])

    pipeline.recover_stale_claims()

    assert not ledger.exists()


def test_corrupt_ledger_starts_fresh(monkeypatch, env):
    ledger, _patch_mock = env
    ledger.write_text("{not json")
    _serve_docs(monkeypatch, [{"id": 1, "title": "x", "tags": [INPUT, PROCESSING]}])

    pipeline.recover_stale_claims()

    assert json.loads(ledger.read_text()) == {"1": 1}


def test_successful_update_clears_recovery_count(monkeypatch, env, listed_tags_are_current):
    ledger, _patch_mock = env
    ledger.write_text(json.dumps({"868": 2, "5": 1}))
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", None)
    get_resp = _response()
    get_resp.content = b"%PDF-1.7 fake"
    get_resp.headers = {"Content-Type": "application/pdf"}
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=get_resp))
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "hello")

    pipeline.process_document({"id": 868, "title": "CHIP", "tags": [INPUT]})

    assert json.loads(ledger.read_text()) == {"5": 1}


def test_main_recovers_before_fetching(monkeypatch):
    calls = []
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RUN_MODE", "oneshot")
    monkeypatch.setattr(startup, "acquire_singleton_lock", lambda: None)
    monkeypatch.setattr(paperless_api, "wait_for_paperless", lambda: None)
    monkeypatch.setattr(http_api, "start_health_server", lambda: None)
    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: calls.append("recover"))
    monkeypatch.setattr(paperless_api, "fetch_candidate_documents", lambda: calls.append("fetch") or [])

    ocr_worker.main()

    assert calls == ["recover", "fetch"]


# --- claims that aren't crashes ---------------------------------------------------


def test_claim_given_back_on_purpose_is_released_without_counting(monkeypatch, env):
    """A stop, AI outage or failed final update whose release PATCH failed."""
    ledger, patch_mock = env
    ledger.write_text(json.dumps({"868": 2, "_released": ["868"]}))
    _serve_docs(monkeypatch, [{"id": 868, "title": "CHIP", "tags": [INPUT, PROCESSING]}])

    pipeline.recover_stale_claims()

    assert _patched_tags(patch_mock) == [INPUT]
    assert json.loads(ledger.read_text()) == {"868": 2}  # count unchanged, flag consumed


def _checkpoint(doc_id, pages):
    path = ocr_cache._checkpoint_path(doc_id, "abc-123")
    path.write_text("".join(json.dumps({"page": n, "text": "t"}) + "\n" for n in range(1, pages + 1)))


def test_interruption_after_progress_resets_the_count(monkeypatch, env, caplog):
    """A long PDF killed three times while still advancing used to be error-tagged
    and dropped from the queue, hours of OCR in."""
    ledger, patch_mock = env
    ledger.write_text(json.dumps({"868": 3, "_progress": {"868": 400}}))
    _checkpoint(868, 731)
    _serve_docs(monkeypatch, [{"id": 868, "title": "CHIP", "tags": [INPUT, PROCESSING]}])
    caplog.set_level(logging.WARNING, logger="paperless-paddle-ocr")

    pipeline.recover_stale_claims()

    assert _patched_tags(patch_mock) == [INPUT]  # released, not given up
    assert json.loads(ledger.read_text()) == {"868": 1, "_progress": {"868": 731}}
    assert "recovery 1/3; OCR had progressed" in caplog.text


def test_interruption_without_progress_still_counts(monkeypatch, env):
    """A page that kills the worker every time never advances the checkpoint."""
    ledger, patch_mock = env
    ledger.write_text(json.dumps({"868": 3, "_progress": {"868": 731}}))
    _checkpoint(868, 731)
    _serve_docs(monkeypatch, [{"id": 868, "title": "CHIP", "tags": [INPUT, PROCESSING]}])

    pipeline.recover_stale_claims()

    assert _patched_tags(patch_mock) == [ERROR]  # gave up
    assert json.loads(ledger.read_text()) == {}


def test_a_cached_full_result_counts_as_progress():
    ocr_cache._save_cached_text(12, "abc-123", "text")
    _checkpoint(123, 5)  # another document whose id starts with 12
    assert ocr_cache._doc_progress(12) == ocr_cache.RESULT_CACHED_PROGRESS
    assert ocr_cache._doc_progress(123) == 5
    assert ocr_cache._doc_progress(99) == 0


def test_success_forgets_progress_and_released_flags(env):
    ledger, _ = env
    ledger.write_text(json.dumps({"868": 1, "_progress": {"868": 4}, "_released": ["868"]}))
    ocr_cache._clear_recovery_count(868)
    assert json.loads(ledger.read_text()) == {}
