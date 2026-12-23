from unittest.mock import MagicMock

from worker import configuration, paperless_api


def _mock_response(json_data=None, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.raise_for_status.return_value = None
    return resp


def test_get_or_create_tag_id_returns_existing(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(
        paperless_api.SESSION,
        "get",
        MagicMock(return_value=_mock_response({"count": 1, "results": [{"id": 42}]})),
    )
    tag_id = paperless_api.get_or_create_tag_id("to_ocr")
    assert tag_id == 42


def test_get_or_create_tag_id_creates_when_missing(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(
        paperless_api.SESSION,
        "get",
        MagicMock(return_value=_mock_response({"count": 0, "results": []})),
    )
    monkeypatch.setattr(
        paperless_api.SESSION,
        "post",
        MagicMock(return_value=_mock_response({"id": 99})),
    )
    tag_id = paperless_api.get_or_create_tag_id("brand_new_tag")
    assert tag_id == 99


def test_get_or_create_tag_id_uses_cache(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    paperless_api._TAG_ID_CACHE["cached_tag"] = 7
    get_mock = MagicMock()
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)
    tag_id = paperless_api.get_or_create_tag_id("cached_tag")
    assert tag_id == 7
    get_mock.assert_not_called()


def test_get_or_create_tag_id_none_name_returns_none():
    assert paperless_api.get_or_create_tag_id(None) is None
    assert paperless_api.get_or_create_tag_id("") is None


def test_fetch_candidate_documents_paginates(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_REPROCESS", True)

    page1 = _mock_response({"results": [{"id": 1}], "next": "page2"})
    page2 = _mock_response({"results": [{"id": 2}], "next": None})
    get_mock = MagicMock(side_effect=[page1, page2])
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", lambda _: None)

    docs = paperless_api.fetch_candidate_documents()
    assert [d["id"] for d in docs] == [1, 2]
    assert get_mock.call_args.kwargs["params"]["fields"] == "id,title,tags,user_can_change"


def test_fetch_candidate_documents_excludes_processed_and_processing_tags(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_REPROCESS", False)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_ERROR_TAG", "ocr_failed")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_ocr")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(
        paperless_api,
        "get_or_create_tag_id",
        lambda name: {"paddle_ocr": 10, "paddle_processing": 20, "ocr_skipped": 30, "ocr_failed": 40}[name],
    )
    get_mock = MagicMock(return_value=_mock_response({"results": [], "next": None}))
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)

    paperless_api.fetch_candidate_documents()

    assert get_mock.call_args.kwargs["params"]["tags__id__none"] == "10,20,30,40"
    assert "tags__id__not" not in get_mock.call_args.kwargs["params"]


def test_fetch_candidate_documents_reprocess_excludes_only_processing_tag(monkeypatch):
    paperless_api._TAG_ID_CACHE.clear()
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INPUT_TAG", None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_REPROCESS", True)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSED_TAG", "paddle_ocr")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_PROCESSING_TAG", "paddle_processing")
    monkeypatch.setattr(
        paperless_api,
        "get_or_create_tag_id",
        lambda name: {"paddle_ocr": 10, "paddle_processing": 20}[name],
    )
    get_mock = MagicMock(return_value=_mock_response({"results": [], "next": None}))
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)

    paperless_api.fetch_candidate_documents()

    assert get_mock.call_args.kwargs["params"]["tags__id__none"] == "20"
