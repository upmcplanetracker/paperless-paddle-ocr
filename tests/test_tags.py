from unittest.mock import MagicMock

import pytest
import requests

from worker import paperless_api


def test_get_tag_ids_from_doc_with_dicts():
    doc = {"tags": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}
    assert paperless_api.get_tag_ids_from_doc(doc) == [1, 2]


def test_get_tag_ids_from_doc_with_plain_ints():
    doc = {"tags": [3, 4]}
    assert paperless_api.get_tag_ids_from_doc(doc) == [3, 4]


def test_get_tag_ids_from_doc_with_digit_strings():
    doc = {"tags": ["5", "6"]}
    assert paperless_api.get_tag_ids_from_doc(doc) == [5, 6]


def test_get_tag_ids_from_doc_mixed_and_ignores_junk():
    doc = {"tags": [{"id": 1}, 2, "3", "not-a-number", {"no_id_field": True}]}
    assert paperless_api.get_tag_ids_from_doc(doc) == [1, 2, 3]


def test_get_tag_ids_from_doc_no_tags_key():
    assert paperless_api.get_tag_ids_from_doc({}) == []


# --- update_document: re-read tags, change only the named ones ---------------


class FakePaperless:
    """Routes SESSION.get/patch for one document and a tag table."""

    def __init__(self, doc_tags, tag_ids, patch_statuses=(200,)):
        self.doc_tags = list(doc_tags)
        self.tag_ids = dict(tag_ids)  # name -> id
        self.patch_statuses = list(patch_statuses)
        self.patches = []
        self.doc_status = 200

    def get(self, url, params=None, **_kwargs):
        resp = MagicMock()
        if url.endswith("/api/tags/"):
            name = params["name__iexact"]
            found = [{"id": self.tag_ids[name]}] if name in self.tag_ids else []
            resp.status_code = 200
            resp.json.return_value = {"count": len(found), "results": found}
        else:
            resp.status_code = self.doc_status
            resp.json.return_value = {"id": 1, "tags": list(self.doc_tags)}
            if self.doc_status >= 400:
                resp.json.return_value = {"detail": "No Document matches the given query."}
                resp.raise_for_status.side_effect = requests.HTTPError(f"{self.doc_status}")
        return resp

    def patch(self, url, json=None, **_kwargs):
        self.patches.append(json)
        status = self.patch_statuses.pop(0) if self.patch_statuses else 200
        resp = MagicMock()
        resp.status_code = status
        if status >= 400:
            resp.json.return_value = {"detail": "No Document matches the given query."}
            resp.raise_for_status.side_effect = requests.HTTPError(f"{status}", response=resp)
        else:
            self.doc_tags = list(json["tags"])
        return resp


@pytest.fixture
def paperless(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()

    def make(doc_tags, tag_ids, patch_statuses=(200,)):
        fake = FakePaperless(doc_tags, tag_ids, patch_statuses)
        monkeypatch.setattr(paperless_api.SESSION, "get", fake.get)
        monkeypatch.setattr(paperless_api.SESSION, "patch", fake.patch)
        return fake

    yield make
    paperless_api._TAG_ID_CACHE.clear()


def test_update_document_keeps_tags_changed_in_paperless_meanwhile(paperless):
    # Listed with [1]; since then someone added 99 in paperless.
    fake = paperless(doc_tags=[1, 99], tag_ids={"to_ocr": 1, "ocr_done": 3})
    written = paperless_api.update_document(1, add=["ocr_done"], remove=["to_ocr"])
    assert fake.patches == [{"tags": [3, 99]}]
    assert written == [3, 99]


def test_update_document_ignores_unset_tag_names(paperless):
    fake = paperless(doc_tags=[1], tag_ids={"to_ocr": 1, "ocr_done": 3})
    paperless_api.update_document(1, add=["ocr_done", None], remove=[None, "to_ocr"])
    assert fake.patches == [{"tags": [3]}]


def test_update_document_skips_patch_when_nothing_changes(paperless):
    fake = paperless(doc_tags=[3], tag_ids={"to_ocr": 1, "ocr_done": 3})
    assert paperless_api.update_document(1, add=["ocr_done"], remove=["to_ocr"]) == [3]
    assert fake.patches == []


def test_update_document_sends_content_even_if_tags_unchanged(paperless):
    fake = paperless(doc_tags=[3], tag_ids={"ocr_done": 3})
    paperless_api.update_document(1, add=["ocr_done"], content="text")
    assert fake.patches == [{"tags": [3], "content": "text"}]


def test_update_document_raises_gone_when_document_was_deleted(paperless):
    fake = paperless(doc_tags=[1], tag_ids={"to_ocr": 1})
    fake.doc_status = 404
    with pytest.raises(paperless_api.DocumentGoneError):
        paperless_api.update_document(1, remove=["to_ocr"])
    assert fake.patches == []


def test_update_document_raises_gone_on_patch_404(paperless):
    paperless(doc_tags=[1], tag_ids={"to_ocr": 1}, patch_statuses=[404])
    with pytest.raises(paperless_api.DocumentGoneError):
        paperless_api.update_document(1, remove=["to_ocr"])


def test_update_document_retries_once_with_fresh_tag_ids(paperless):
    """A tag deleted and recreated in paperless gets a new ID; the cached
    old ID makes the PATCH fail with 400, so re-resolve and retry once."""
    fake = paperless(doc_tags=[], tag_ids={"ocr_done": 3}, patch_statuses=[400, 200])
    paperless_api.get_or_create_tag_id("ocr_done")  # caches 3
    fake.tag_ids["ocr_done"] = 33  # recreated in paperless
    paperless_api.update_document(1, add=["ocr_done"])
    assert fake.patches == [{"tags": [3]}, {"tags": [33]}]


def test_update_document_400_with_unchanged_tag_ids_is_not_retried(paperless):
    fake = paperless(doc_tags=[], tag_ids={"ocr_done": 3}, patch_statuses=[400, 200])
    with pytest.raises(requests.HTTPError):
        paperless_api.update_document(1, add=["ocr_done"], content="too big")
    assert len(fake.patches) == 1


def test_fetch_document_tags_reads_the_document(paperless):
    paperless(doc_tags=[4, 5], tag_ids={})
    assert paperless_api.fetch_document_tags(1) == [4, 5]


def test_created_tag_has_no_owner(monkeypatch):
    """An owned tag is hidden from other paperless users."""
    paperless_api._TAG_ID_CACHE.clear()
    lookup = MagicMock()
    lookup.json.return_value = {"results": []}
    created = MagicMock()
    created.json.return_value = {"id": 5}
    post = MagicMock(return_value=created)
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=lookup))
    monkeypatch.setattr(paperless_api.SESSION, "post", post)

    assert paperless_api.get_or_create_tag_id("ocr_skipped") == 5
    assert post.call_args.kwargs["json"] == {"name": "ocr_skipped", "owner": None}
