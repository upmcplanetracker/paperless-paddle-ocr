"""Atomic tag writes: bulk_edit modify_tags instead of PATCHing the whole list."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from worker import configuration, paperless_api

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
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ATOMIC_TAGS", True)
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


def test_view_only_document_still_surfaces_403(atomic):
    _, post = atomic
    post.return_value = _resp(403)
    with pytest.raises(Exception) as info:
        paperless_api.update_document(1, add=["ocr_done"])
    assert info.value.response.status_code == 403
