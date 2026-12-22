"""Atomic tag writes: bulk_edit modify_tags instead of PATCHing the whole list."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from worker import paperless_api, runtime
from worker.configuration import Config

INPUT, PROCESSING, DONE, OTHER, USER_EDIT = 7, 11, 20, 99, 55
TAG_IDS = {"to_ocr": INPUT, "paddle_processing": PROCESSING, "ocr_done": DONE}


def _resp(status=200, body=None):
    resp = MagicMock()
    resp.status_code = status
    resp.ok = status < 400
    resp.json.return_value = {"result": "OK"} if body is None else body

    def raise_for_status():
        if status >= 400:
            import requests

            err = requests.HTTPError(f"{status}")
            err.response = resp
            raise err

    resp.raise_for_status.side_effect = raise_for_status
    return resp


@pytest.fixture
def atomic(monkeypatch):
    monkeypatch.setattr(Config, "PAPERLESS_ATOMIC_TAGS", True)
    monkeypatch.setattr(
        paperless_api, "get_or_create_tag_id", lambda name: TAG_IDS.get(name) if name else None
    )
    monkeypatch.setattr(paperless_api, "fetch_document_tags", lambda doc_id: [INPUT, PROCESSING, OTHER])
    patch = MagicMock(return_value=_resp())
    post = MagicMock(return_value=_resp())
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch)
    monkeypatch.setattr(paperless_api.SESSION, "post", post)
    return patch, post


def test_tags_change_through_bulk_edit_and_content_through_patch(atomic):
    patch, post = atomic
    tags = paperless_api.update_document(
        1, add=["ocr_done"], remove=["to_ocr", "paddle_processing"], content="text"
    )
    # Content alone in the PATCH, so the tag list is never overwritten...
    assert patch.call_args.kwargs["json"] == {"content": "text"}
    # ...and only the worker's own tags change, server-side.
    assert post.call_args.args[0].endswith("/api/documents/bulk_edit/")
    assert post.call_args.kwargs["json"] == {
        "documents": [1],
        "method": "modify_tags",
        "parameters": {"add_tags": [DONE], "remove_tags": [INPUT, PROCESSING]},
    }
    assert tags == [DONE, OTHER]


def test_content_is_written_before_tags(atomic):
    patch, post = atomic
    order = []
    patch.side_effect = lambda *a, **k: order.append("content") or _resp()
    post.side_effect = lambda *a, **k: order.append("tags") or _resp()
    paperless_api.update_document(1, add=["ocr_done"], content="text")
    assert order == ["content", "tags"]


def test_failed_content_write_sends_no_tag_change(atomic):
    """Tags first could mark a document done without its text."""
    patch, post = atomic
    patch.return_value = _resp(413)
    with pytest.raises(Exception, match="413"):
        paperless_api.update_document(1, add=["ocr_done"], content="huge")
    post.assert_not_called()


def test_tag_only_change_sends_no_patch(atomic):
    patch, post = atomic
    paperless_api.update_document(1, remove=["paddle_processing"])
    patch.assert_not_called()
    assert post.call_args.kwargs["json"]["parameters"] == {"add_tags": [], "remove_tags": [PROCESSING]}


def test_deleted_document_is_reported_as_gone(atomic, monkeypatch):
    _, post = atomic
    post.return_value = _resp(400, {"documents": ["Some documents don't exist"]})
    calls = iter([[INPUT, PROCESSING], paperless_api.DocumentGoneError(1)])

    def fetch(doc_id):
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(paperless_api, "fetch_document_tags", fetch)
    with pytest.raises(paperless_api.DocumentGoneError):
        paperless_api.update_document(1, remove=["paddle_processing"])


def test_missing_bulk_edit_endpoint_falls_back_to_patch_once(atomic, caplog):
    patch, post = atomic
    post.return_value = _resp(405, {"detail": 'Method "POST" not allowed.'})
    paperless_api.update_document(1, remove=["paddle_processing"])
    assert patch.call_args.kwargs["json"] == {"tags": [INPUT, OTHER]}
    post.reset_mock()
    paperless_api.update_document(2, remove=["paddle_processing"])
    post.assert_not_called()  # remembered for the rest of the process
    assert caplog.text.count("no usable bulk_edit endpoint") == 1


def test_queued_change_is_waited_for_and_bulk_edit_is_not_used_again(atomic, monkeypatch):
    """Since paperless 3.5 "OK" only means the change was queued."""
    patch, post = atomic
    post.return_value = _resp(200, {"result": "OK", "task_id": "abc"})
    reads = iter([[INPUT, OTHER], [INPUT, OTHER], [INPUT, OTHER], [INPUT, OTHER, PROCESSING]])
    monkeypatch.setattr(paperless_api, "fetch_document_tags", lambda _id: next(reads))
    monkeypatch.setattr(paperless_api.time, "sleep", lambda _s: None)
    paperless_api.update_document(1, add=["paddle_processing"])
    assert next(reads, None) is None

    monkeypatch.setattr(paperless_api, "fetch_document_tags", lambda _id: [INPUT, OTHER, PROCESSING])
    post.reset_mock()
    paperless_api.update_document(1, remove=["paddle_processing"])
    post.assert_not_called()
    assert patch.call_args.kwargs["json"] == {"tags": [INPUT, OTHER]}


def test_queued_change_that_never_happens_is_an_error(atomic, monkeypatch):
    _, post = atomic
    post.return_value = _resp(200, {"result": "OK", "task_id": "abc"})
    monkeypatch.setattr(paperless_api, "QUEUED_TAGS_TIMEOUT", 0)
    with pytest.raises(runtime.UnexpectedResponseError, match="queued"):
        paperless_api.update_document(1, add=["ocr_done"])


@pytest.mark.parametrize(
    "version,queued",
    [("3.6.3", True), ("3.5.0", True), ("v4.0", True), ("3.4.9", False), ("2.20.0", False), ("", False)],
)
def test_version_header_decides_before_the_first_write(monkeypatch, version, queued):
    monkeypatch.setattr(Config, "PAPERLESS_ATOMIC_TAGS", True)
    resp = _resp(200, {"id": 1, "tags": []})
    resp.headers = {"X-Version": version}
    monkeypatch.setattr(paperless_api.SESSION, "get", lambda *_a, **_k: resp)
    paperless_api.fetch_document_tags(1)
    assert paperless_api._BULK_EDIT_UNAVAILABLE is queued


def test_view_only_document_still_surfaces_403(atomic):
    _, post = atomic
    post.return_value = _resp(403)
    with pytest.raises(Exception) as info:
        paperless_api.update_document(1, add=["ocr_done"])
    assert info.value.response.status_code == 403
