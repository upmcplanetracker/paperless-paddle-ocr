import hashlib
import logging
from unittest.mock import MagicMock

import pytest

from worker import configuration, ocr_cache, paddle_engine, paperless_api, pipeline, recognition

# Documents keep the tags they were listed with unless a test changes them.
pytestmark = pytest.mark.usefixtures("listed_tags_are_current")

# Cache files are keyed by the sha256 of the downloaded bytes.
_FAKE_PDF_SHA256 = hashlib.sha256(b"%PDF-1.7 fake").hexdigest()


def _mock_response(content=b"", headers=None, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    resp.headers = headers or {"Content-Type": "application/pdf"}
    resp.raise_for_status.return_value = None
    return resp


def test_process_document_dry_run_does_not_patch(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", True)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", None)

    monkeypatch.setattr(
        paperless_api.SESSION, "get", MagicMock(return_value=_mock_response(content=b"%PDF-1.7 fake"))
    )
    patch_mock = MagicMock()
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)
    monkeypatch.setattr(paperless_api.SESSION, "post", MagicMock(return_value=_mock_response({"id": 1})))

    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "hello world")
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", lambda name: 1 if name else None)

    doc = {"id": 123, "title": "Test Doc", "tags": []}
    pipeline.process_document(doc)

    patch_mock.assert_not_called()


def test_process_document_skips_unsupported_mime(monkeypatch):
    monkeypatch.setattr(paperless_api, "fetch_document_file_info", lambda _id: ("text/plain", False))
    monkeypatch.setattr(
        paperless_api.SESSION,
        "get",
        MagicMock(return_value=_mock_response(headers={"Content-Type": "text/plain"})),
    )
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", lambda _: None)
    extract_mock = MagicMock()
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    doc = {"id": 456, "title": "Unsupported", "tags": []}
    pipeline.process_document(doc)

    extract_mock.assert_not_called()


def test_process_document_removes_input_tag_for_unsupported_mime(monkeypatch):
    monkeypatch.setattr(paperless_api, "fetch_document_file_info", lambda _id: ("text/plain", False))
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", lambda name: 7 if name == "to_ocr" else None)
    monkeypatch.setattr(
        paperless_api.SESSION,
        "get",
        MagicMock(return_value=_mock_response(headers={"Content-Type": "text/plain"})),
    )
    patch_mock = MagicMock(return_value=_mock_response())
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)

    pipeline.process_document({"id": 456, "title": "Unsupported", "tags": [7, 8]})

    patch_mock.assert_called_once()
    assert patch_mock.call_args.kwargs["json"] == {"tags": [8]}


def test_process_document_missing_id_is_noop(monkeypatch):
    get_mock = MagicMock()
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)
    pipeline.process_document({"title": "No ID"})
    get_mock.assert_not_called()


def test_process_document_skips_document_with_processing_tag(monkeypatch):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", lambda _: 11)
    get_mock = MagicMock()
    extract_mock = MagicMock()
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    pipeline.process_document({"id": 123, "title": "In Flight", "tags": [11]})

    get_mock.assert_not_called()
    extract_mock.assert_not_called()


def _tag_id_lookup(name):
    return {"paddle_processing": 11, "paddle_processed": 10, "ocr_done": 20, "ocr_failed": 30}.get(name)


def test_process_document_claims_tracking_tag_before_ocr(monkeypatch):
    """Concurrency hardening for GH #23: claim a document before OCR runs."""
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(
        paperless_api,
        "get_or_create_tag_id",
        lambda name: 7 if name == "to_ocr" else _tag_id_lookup(name),
    )

    monkeypatch.setattr(
        paperless_api.SESSION, "get", MagicMock(return_value=_mock_response(content=b"%PDF-1.7 fake"))
    )

    call_order = []

    def fake_patch(url, json):
        call_order.append(("patch", json["tags"]))
        return _mock_response()

    def fake_extract_text(*a, **k):
        call_order.append(("extract", None))
        return "hello world"

    monkeypatch.setattr(paperless_api.SESSION, "patch", fake_patch)
    monkeypatch.setattr(recognition, "extract_text", fake_extract_text)

    doc = {"id": 123, "title": "Test Doc", "tags": [7]}
    pipeline.process_document(doc)

    # The claim PATCH (carrying the tracking tag) must happen before OCR,
    # and OCR must be followed by the final content+tags PATCH.
    assert [step for step, _ in call_order] == ["patch", "extract", "patch"]
    claim_tags = call_order[0][1]
    assert claim_tags == [7, 11]
    assert call_order[2][1] == [10]


def test_process_document_rolls_back_claim_on_ocr_failure(monkeypatch):
    """If OCR fails after the document was claimed, the tracking tag must be
    removed again so the document is retried on a later run instead of
    being silently treated as permanently done."""
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", "ocr_failed")
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", _tag_id_lookup)

    monkeypatch.setattr(
        paperless_api.SESSION, "get", MagicMock(return_value=_mock_response(content=b"%PDF-1.7 fake"))
    )
    claim_response = _mock_response()
    cleanup_response = _mock_response()
    patch_mock = MagicMock(side_effect=[claim_response, cleanup_response])
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)

    def failing_extract_text(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(recognition, "extract_text", failing_extract_text)

    doc = {"id": 456, "title": "Bad Doc", "tags": []}
    pipeline.process_document(doc)

    # First call = the pre-OCR claim (tracking tag 10). Second call = the
    # post-failure update, which must drop the tracking tag and add the
    # error tag instead of leaving the document marked "done".
    assert patch_mock.call_count == 2
    claim_tags = patch_mock.call_args_list[0].kwargs["json"]["tags"]
    failure_tags = patch_mock.call_args_list[1].kwargs["json"]["tags"]
    assert claim_tags == [11]
    assert 11 not in failure_tags
    assert 10 not in failure_tags
    assert 30 in failure_tags
    cleanup_response.raise_for_status.assert_called_once()


def test_process_document_removes_input_tag_on_ocr_failure(monkeypatch):
    """A failed OCR leaves the queue: input and processing tags are removed
    and the error tag is applied, so a document that fails every time isn't
    re-OCR'd on every poll. Re-applying the input tag retries it."""
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", "ocr_done")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", "ocr_failed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(
        paperless_api,
        "get_or_create_tag_id",
        lambda name: 7 if name == "to_ocr" else _tag_id_lookup(name),
    )
    monkeypatch.setattr(
        paperless_api.SESSION, "get", MagicMock(return_value=_mock_response(content=b"%PDF-1.7 fake"))
    )
    patch_mock = MagicMock(side_effect=[_mock_response(), _mock_response()])
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)

    def failing_extract_text(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(recognition, "extract_text", failing_extract_text)

    pipeline.process_document({"id": 457, "title": "Bad Doc", "tags": [7, 99]})

    assert patch_mock.call_count == 2
    assert patch_mock.call_args_list[0].kwargs["json"]["tags"] == [7, 11, 99]
    # Input (7) and processing (11) gone, unrelated tag (99) kept, error (30) added.
    assert patch_mock.call_args_list[1].kwargs["json"]["tags"] == [30, 99]


def test_process_document_processed_tag_can_double_as_output_tag(monkeypatch):
    """Setting PAPERLESS_PROCESSED_TAG to the same tag as PAPERLESS_OUTPUT_TAG
    leaves a single "done" tag on the document instead of two."""
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "ocr_done")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", "ocr_done")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", "ocr_failed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(
        paperless_api,
        "get_or_create_tag_id",
        lambda name: 7 if name == "to_ocr" else _tag_id_lookup(name),
    )
    monkeypatch.setattr(
        paperless_api.SESSION, "get", MagicMock(return_value=_mock_response(content=b"%PDF-1.7 fake"))
    )
    patch_mock = MagicMock(side_effect=[_mock_response(), _mock_response()])
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "hello world")

    pipeline.process_document({"id": 458, "title": "Doc", "tags": [7, 30]})

    # Input (7), processing (11) and a stale error tag (30) removed; only ocr_done (20) left.
    assert patch_mock.call_args_list[1].kwargs["json"]["tags"] == [20]


def test_process_document_removes_processing_tag_when_final_update_fails(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", None)
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", _tag_id_lookup)
    monkeypatch.setattr(
        paperless_api.SESSION, "get", MagicMock(return_value=_mock_response(content=b"%PDF-1.7 fake"))
    )
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "hello world")

    import requests

    claim_response = _mock_response()
    update_response = _mock_response()
    update_response.raise_for_status.side_effect = requests.HTTPError("server error")
    cleanup_response = _mock_response()
    patch_mock = MagicMock(side_effect=[claim_response, update_response, cleanup_response])
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)

    pipeline.process_document({"id": 456, "title": "Update Error", "tags": []})

    assert patch_mock.call_count == 3
    assert patch_mock.call_args_list[2].kwargs["json"]["tags"] == []
    cleanup_response.raise_for_status.assert_called_once()


def test_process_document_aborts_before_ocr_if_claim_fails(monkeypatch):
    """If the pre-OCR claim PATCH itself fails, we must not proceed to run
    OCR at all -- otherwise we've lost the whole point of claiming first."""
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", _tag_id_lookup)

    monkeypatch.setattr(
        paperless_api.SESSION, "get", MagicMock(return_value=_mock_response(content=b"%PDF-1.7 fake"))
    )

    import requests

    monkeypatch.setattr(
        paperless_api.SESSION, "patch", MagicMock(side_effect=requests.RequestException("network down"))
    )
    extract_mock = MagicMock()
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    doc = {"id": 789, "title": "Unclaimable", "tags": []}
    pipeline.process_document(doc)

    extract_mock.assert_not_called()


def test_process_document_caches_text_and_clears_it_on_success(monkeypatch, tmp_path):
    """The extracted text should be cached before the update PATCH, and the
    cache file removed once the update succeeds."""
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration, "OCR_RESULTS_CACHE_DIR", tmp_path)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", None)
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", _tag_id_lookup)
    monkeypatch.setattr(
        paperless_api.SESSION, "get", MagicMock(return_value=_mock_response(content=b"%PDF-1.7 fake"))
    )
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "hello world")
    monkeypatch.setattr(paperless_api.SESSION, "patch", MagicMock(return_value=_mock_response()))

    doc = {"id": 999, "title": "Cached Doc", "tags": []}
    pipeline.process_document(doc)

    assert not list(tmp_path.iterdir())


def test_process_document_keeps_cache_and_reuses_on_update_failure(monkeypatch, tmp_path):
    """A failed final update must keep the cached OCR text, and a later run
    should reuse it instead of re-running OCR."""
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration, "OCR_RESULTS_CACHE_DIR", tmp_path)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", None)
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", _tag_id_lookup)
    monkeypatch.setattr(
        paperless_api.SESSION, "get", MagicMock(return_value=_mock_response(content=b"%PDF-1.7 fake"))
    )
    extract_mock = MagicMock(return_value="hello world")
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    import requests

    claim_response = _mock_response()
    update_response = _mock_response()
    update_response.raise_for_status.side_effect = requests.HTTPError("bad request")
    cleanup_response = _mock_response()
    monkeypatch.setattr(
        paperless_api.SESSION,
        "patch",
        MagicMock(side_effect=[claim_response, update_response, cleanup_response]),
    )

    doc = {"id": 999, "title": "Cached Doc", "tags": []}
    pipeline.process_document(doc)

    cache_key = ocr_cache._result_cache_key(_FAKE_PDF_SHA256, paddle_engine.resolve_ocr_model_kwargs())
    cache_path = ocr_cache._result_cache_path(999, cache_key)
    assert cache_path.read_text(encoding="utf-8") == "hello world"

    # A second run should reuse the cached text instead of re-running OCR.
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(
        paperless_api.SESSION,
        "patch",
        MagicMock(side_effect=[_mock_response(), _mock_response()]),
    )
    pipeline.process_document(doc)

    extract_mock.assert_called_once()


# --- review fixes: fresh tags, empty text, deleted docs, original download ----


def _full_config(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_REPROCESS", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_processed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_OUTPUT_TAG", "ocr_done")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", "ocr_failed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(
        paperless_api, "get_or_create_tag_id", lambda name: 7 if name == "to_ocr" else _tag_id_lookup(name)
    )
    get_mock = MagicMock(return_value=_mock_response(content=b"%PDF-1.7 fake"))
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)
    patch_mock = MagicMock(return_value=_mock_response())
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)
    return get_mock, patch_mock


def test_tags_added_in_paperless_during_ocr_survive(monkeypatch, listed_tags_are_current):
    """A tag added in paperless while a long OCR runs must not be wiped by
    the final update, which used to write back the tags listed at run start."""
    _get, patch_mock = _full_config(monkeypatch)

    def slow_ocr(*_a, **_k):
        listed_tags_are_current[500].append(99)  # someone tags the doc meanwhile
        return "hello"

    monkeypatch.setattr(recognition, "extract_text", slow_ocr)
    pipeline.process_document({"id": 500, "title": "Long", "tags": [7]})

    final = patch_mock.call_args_list[-1].kwargs["json"]
    assert final == {"tags": [10, 20, 99], "content": "hello"}


def test_document_untagged_since_listing_is_skipped(monkeypatch, listed_tags_are_current):
    _get, patch_mock = _full_config(monkeypatch)
    extract_mock = MagicMock()
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    real = paperless_api.fetch_document_tags
    monkeypatch.setattr(
        paperless_api, "fetch_document_tags", lambda doc_id: [i for i in real(doc_id) if i != 7]
    )
    pipeline.process_document({"id": 501, "title": "Untagged", "tags": [7]})

    extract_mock.assert_not_called()
    patch_mock.assert_not_called()


def test_document_processed_since_listing_is_skipped(monkeypatch, listed_tags_are_current):
    _get, patch_mock = _full_config(monkeypatch)
    extract_mock = MagicMock()
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    real = paperless_api.fetch_document_tags
    monkeypatch.setattr(paperless_api, "fetch_document_tags", lambda doc_id: real(doc_id) + [10])
    pipeline.process_document({"id": 502, "title": "Done", "tags": [7]})

    extract_mock.assert_not_called()


def test_deleted_document_is_skipped(monkeypatch, listed_tags_are_current):
    get_mock, patch_mock = _full_config(monkeypatch)

    def gone(doc_id):
        raise paperless_api.DocumentGoneError(doc_id)

    monkeypatch.setattr(paperless_api, "fetch_document_tags", gone)
    pipeline.process_document({"id": 503, "title": "Gone", "tags": [7]})

    get_mock.assert_not_called()
    patch_mock.assert_not_called()


def test_document_deleted_during_ocr_discards_result(monkeypatch, listed_tags_are_current, caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    _get, patch_mock = _full_config(monkeypatch)

    def ocr_then_delete(*_a, **_k):
        listed_tags_are_current.pop(504)
        return "hello"

    monkeypatch.setattr(recognition, "extract_text", ocr_then_delete)
    pipeline.process_document({"id": 504, "title": "Gone later", "tags": [7]})

    assert patch_mock.call_count == 1  # only the claim
    assert "Deleted from paperless while it was being OCR'd" in caplog.text


def test_empty_ocr_result_keeps_existing_content(monkeypatch, listed_tags_are_current):
    _get, patch_mock = _full_config(monkeypatch)
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "  \n ")

    pipeline.process_document({"id": 505, "title": "Blank", "tags": [7]})

    final = patch_mock.call_args_list[-1].kwargs["json"]
    assert "content" not in final
    assert final["tags"] == [10, 20]


def _download_call(get_mock):
    return next(c for c in get_mock.call_args_list if c.args[0].endswith("/download/"))


def test_original_file_is_downloaded_when_configured(monkeypatch, listed_tags_are_current):
    get_mock, _patch = _full_config(monkeypatch)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DOWNLOAD_ORIGINAL", True)
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "hello")

    pipeline.process_document({"id": 506, "title": "Orig", "tags": [7]})

    assert _download_call(get_mock).kwargs["params"] == {"original": "true"}


def test_archived_file_is_downloaded_by_default(monkeypatch, listed_tags_are_current):
    get_mock, _patch = _full_config(monkeypatch)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DOWNLOAD_ORIGINAL", False)
    monkeypatch.setattr(recognition, "extract_text", lambda *a, **k: "hello")

    pipeline.process_document({"id": 507, "title": "Archive", "tags": [7]})

    assert _download_call(get_mock).kwargs["params"] is None


# --- run_once: one document's failure doesn't end the run ---------------------


def test_run_once_continues_after_an_unexpected_error(monkeypatch, caplog):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DELAY_SECONDS", 0)
    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(paperless_api, "fetch_candidate_documents", lambda: [{"id": 1}, {"id": 2}, {"id": 3}])
    done = []

    def process(doc):
        if doc["id"] == 2:
            raise KeyError("results")
        done.append(doc["id"])

    monkeypatch.setattr(pipeline, "process_document", process)
    pipeline.run_once()

    assert done == [1, 3]
    assert "[DOC:2] Unexpected error" in caplog.text


def test_run_once_refreshes_tag_ids(monkeypatch):
    paperless_api._TAG_ID_CACHE["to_ocr"] = 1234
    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(paperless_api, "fetch_candidate_documents", lambda: [])
    pipeline.run_once()
    assert "to_ocr" not in paperless_api._TAG_ID_CACHE
