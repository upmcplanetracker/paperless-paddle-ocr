"""Tests for per-document model selection via OCR_TAG_MODELS.

The input tag (``to_ocr``) still queues a document; an optional model tag
on the same document (``ppocr_ar``...) picks the OCR model for it.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from worker import configuration, paddle_engine, paperless_api, pipeline, recognition, startup

# Documents keep the tags they were listed with unless a test changes them.
pytestmark = pytest.mark.usefixtures("listed_tags_are_current")

V6_LANGS = frozenset({"ch", "chinese_cht", "en", "japan", "fr", "de"})

TAG_IDS = {
    "to_ocr": 7,
    "paddle_processing": 11,
    "paddle_processed": 10,
    "ocr_failed": 30,
    "ppocr_ar": 50,
    "ppocr_ru": 51,
    "ppocr_arabic": 52,
}

ARABIC = {
    "text_detection_model_name": "PP-OCRv5_server_det",
    "text_recognition_model_name": "arabic_PP-OCRv5_mobile_rec",
}


@pytest.fixture
def cfg(monkeypatch):
    """Known model defaults, tag names and tag ids; returns a Config setter."""
    monkeypatch.setattr(paddle_engine, "PPOCRV6_LANGS", V6_LANGS)
    monkeypatch.setattr(paddle_engine, "_OCR_ENGINES", {})
    defaults = {
        "OCR_LANG": "en",
        "OCR_TIER": "small",
        "OCR_REC_MODEL": None,
        "OCR_DET_MODEL": None,
        "OCR_TAG_MODELS": "",
        "PAPERLESS_INPUT_TAG": "to_ocr",
        "PAPERLESS_OUTPUT_TAG": None,
        "PAPERLESS_ERROR_TAG": None,
        "PAPERLESS_PROCESSING_TAG": "paddle_processing",
        "PAPERLESS_PROCESSED_TAG": "paddle_processed",
        "PAPERLESS_DRY_RUN": False,
    }
    for name, value in defaults.items():
        monkeypatch.setattr(configuration.Config, name, value)
    monkeypatch.setattr(
        paperless_api, "get_or_create_tag_id", lambda name: TAG_IDS.get(name) if name else None
    )

    def _set(**values):
        for name, value in values.items():
            monkeypatch.setattr(configuration.Config, name, value)

    return _set


def _mock_response(content=b"%PDF-1.7 fake", content_type="application/pdf"):
    resp = MagicMock()
    resp.status_code = 200
    resp.content = content
    resp.headers = {"Content-Type": content_type}
    resp.raise_for_status.return_value = None
    return resp


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def test_unset_mapping_is_empty(cfg):
    assert paddle_engine.get_tag_models() == {}


def test_parse_language_code_values(cfg):
    mapping = paddle_engine.parse_tag_models("ppocr_ar=ar, ppocr_en=en, ppocr_ja=ja")
    assert mapping["ppocr_ar"] == {"lang": "ar"}
    assert mapping["ppocr_en"] == {
        "text_detection_model_name": "PP-OCRv6_small_det",
        "text_recognition_model_name": "PP-OCRv6_small_rec",
    }
    # ja is normalised to PaddleOCR's "japan", which PP-OCRv6 covers.
    assert mapping["ppocr_ja"]["text_recognition_model_name"] == "PP-OCRv6_small_rec"


def test_parse_rec_model_value_pairs_default_det(cfg):
    assert paddle_engine.parse_model_value("arabic_PP-OCRv5_mobile_rec") == ARABIC
    cfg(OCR_TIER="medium")
    assert paddle_engine.parse_model_value("PP-OCRv6_medium_rec") == {
        "text_detection_model_name": "PP-OCRv6_medium_det",
        "text_recognition_model_name": "PP-OCRv6_medium_rec",
    }


def test_parse_rec_det_pair(cfg):
    assert paddle_engine.parse_model_value(" devanagari_PP-OCRv5_mobile_rec : PP-OCRv6_tiny_det ") == {
        "text_detection_model_name": "PP-OCRv6_tiny_det",
        "text_recognition_model_name": "devanagari_PP-OCRv5_mobile_rec",
    }


def test_parse_ignores_default_rec_model_for_language_values(cfg):
    # OCR_REC_MODEL is the *default* model; it must not leak into a tag
    # whose value is a language code.
    cfg(OCR_REC_MODEL="korean_PP-OCRv5_mobile_rec")
    assert paddle_engine.parse_model_value("ru") == {"lang": "ru"}


def test_parse_keeps_tag_spelling_and_skips_empty_entries(cfg):
    assert list(paddle_engine.parse_tag_models("PPOCR_Ar=ar,, ")) == ["PPOCR_Ar"]


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        ("ppocr_ar", "tag=model"),
        ("=ar", "tag=model"),
        ("ppocr_ar=", "tag=model"),
        ("ppocr_ar=ar, PPOCR_AR=ru", "more than once"),
        ("ppocr_x=:PP-OCRv5_server_det", "rec_model:det_model"),
        ("ppocr_x=arabic_PP-OCRv5_mobile_rec:", "rec_model:det_model"),
    ],
)
def test_parse_rejects_bad_entries(cfg, raw, fragment):
    with pytest.raises(ValueError, match=fragment):
        paddle_engine.parse_tag_models(raw)


# ---------------------------------------------------------------------------
# Startup validation
# ---------------------------------------------------------------------------
def test_validate_accepts_good_mapping(cfg):
    cfg(OCR_TAG_MODELS="ppocr_ar=ar, ppocr_ru=ru")
    assert paddle_engine.validate_ocr_model_config() is None


def test_validate_reports_parse_errors(cfg):
    cfg(OCR_TAG_MODELS="ppocr_ar")
    error = paddle_engine.validate_ocr_model_config()
    assert error is not None and "OCR_TAG_MODELS" in error


@pytest.mark.parametrize(
    ("tag", "var"),
    [
        ("TO_OCR", "PAPERLESS_INPUT_TAG"),
        ("paddle_processing", "PAPERLESS_PROCESSING_TAG"),
        ("paddle_processed", "PAPERLESS_PROCESSED_TAG"),
        ("ocr_failed", "PAPERLESS_ERROR_TAG"),
    ],
)
def test_validate_rejects_worker_managed_tags(cfg, tag, var):
    cfg(PAPERLESS_ERROR_TAG="ocr_failed", OCR_TAG_MODELS=f"{tag}=ar")
    error = paddle_engine.validate_ocr_model_config()
    assert error is not None and var in error


# ---------------------------------------------------------------------------
# Per-document selection
# ---------------------------------------------------------------------------
def test_select_without_mapping_uses_default(cfg):
    assert paperless_api.select_model_for_doc([7, 50]) == (None, [])


def test_select_without_model_tag_uses_default(cfg):
    cfg(OCR_TAG_MODELS="ppocr_ar=ar")
    assert paperless_api.select_model_for_doc([7]) == (None, [])


def test_select_single_model_tag(cfg):
    cfg(OCR_TAG_MODELS="ppocr_ar=ar, ppocr_ru=ru")
    assert paperless_api.select_model_for_doc([7, 51]) == ({"lang": "ru"}, ["ppocr_ru"])


def test_select_tags_resolving_to_same_model_are_not_a_conflict(cfg):
    cfg(OCR_TAG_MODELS="ppocr_ar=arabic_PP-OCRv5_mobile_rec, ppocr_arabic=arabic_PP-OCRv5_mobile_rec")
    model, tags = paperless_api.select_model_for_doc([7, 50, 52])
    assert model == ARABIC
    assert tags == ["ppocr_ar", "ppocr_arabic"]


def test_select_conflicting_tags_raise(cfg):
    cfg(OCR_TAG_MODELS="ppocr_ar=ar, ppocr_ru=ru")
    with pytest.raises(paddle_engine.ModelTagConflictError) as excinfo:
        paperless_api.select_model_for_doc([7, 50, 51])
    assert excinfo.value.tags == ["ppocr_ar", "ppocr_ru"]


# ---------------------------------------------------------------------------
# Engine cache
# ---------------------------------------------------------------------------
def test_engine_built_once_per_model_and_shared_with_default(cfg):
    default = paddle_engine.get_ocr_engine()
    same_as_default = paddle_engine.get_ocr_engine(paddle_engine.parse_model_value("en"))
    arabic = paddle_engine.get_ocr_engine(paddle_engine.parse_model_value("ar"))

    assert same_as_default is default
    assert arabic is not default
    assert arabic.kwargs["lang"] == "ar"
    assert paddle_engine.get_ocr_engine({"lang": "ar"}) is arabic
    assert len(paddle_engine._OCR_ENGINES) == 2


def test_preload_builds_every_mapped_model(cfg, monkeypatch):
    cfg(OCR_TAG_MODELS="ppocr_ar=ar, ppocr_ru=ru")
    built = []
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", lambda model_kwargs=None: built.append(model_kwargs))

    startup.preload_custom_ocr_engine()

    # Default (stock PP-OCRv6 English) stays lazy; both mapped models are built.
    assert built == [{"lang": "ar"}, {"lang": "ru"}]


def test_preload_exits_on_bad_mapped_model(cfg, monkeypatch, caplog):
    cfg(OCR_TAG_MODELS="ppocr_x=nope_rec")

    def _bad(model_kwargs=None):
        raise ValueError("unknown model")

    monkeypatch.setattr(paddle_engine, "get_ocr_engine", _bad)
    with pytest.raises(SystemExit) as excinfo:
        startup.preload_custom_ocr_engine()
    assert excinfo.value.code == 1
    assert "ppocr_x" in caplog.text and "nope_rec" in caplog.text


def test_ensure_model_tags_exist_creates_each_tag(cfg, monkeypatch):
    cfg(OCR_TAG_MODELS="ppocr_ar=ar, ppocr_ru=ru")
    seen = []
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", lambda name: seen.append(name))
    startup.ensure_model_tags_exist()
    assert seen == ["ppocr_ar", "ppocr_ru"]


# ---------------------------------------------------------------------------
# process_document integration
# ---------------------------------------------------------------------------
def test_process_document_uses_tagged_model_and_keeps_model_tag(cfg, monkeypatch, caplog):
    cfg(OCR_TAG_MODELS="ppocr_ar=arabic_PP-OCRv5_mobile_rec")
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=_mock_response()))
    patch_mock = MagicMock(return_value=_mock_response())
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)
    extract_mock = MagicMock(return_value="مرحبا")
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    with caplog.at_level("INFO"):
        pipeline.process_document({"id": 42, "title": "Arabic letter", "tags": [7, 50]})

    assert extract_mock.call_args.kwargs["model_kwargs"] == ARABIC
    assert "Using PP-OCRv5_server_det + arabic_PP-OCRv5_mobile_rec (tag ppocr_ar)" in caplog.text
    final_tags = patch_mock.call_args_list[-1].kwargs["json"]["tags"]
    # Input and processing tags gone, processed tag added, model tag kept.
    assert final_tags == [10, 50]


def test_process_document_without_model_tag_uses_default(cfg, monkeypatch):
    cfg(OCR_TAG_MODELS="ppocr_ar=ar")
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=_mock_response()))
    monkeypatch.setattr(paperless_api.SESSION, "patch", MagicMock(return_value=_mock_response()))
    extract_mock = MagicMock(return_value="hello")
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    pipeline.process_document({"id": 43, "title": "English letter", "tags": [7]})

    assert extract_mock.call_args.kwargs["model_kwargs"] is None


def test_process_document_conflict_tags_error_and_skips_ocr(cfg, monkeypatch, caplog):
    cfg(OCR_TAG_MODELS="ppocr_ar=ar, ppocr_ru=ru", PAPERLESS_ERROR_TAG="ocr_failed")
    get_mock = MagicMock()
    monkeypatch.setattr(paperless_api.SESSION, "get", get_mock)
    patch_mock = MagicMock(return_value=_mock_response())
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)
    extract_mock = MagicMock()
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    pipeline.process_document({"id": 44, "title": "Mixed", "tags": [7, 50, 51]})

    get_mock.assert_not_called()  # decided from tags alone, no download
    extract_mock.assert_not_called()
    patch_mock.assert_called_once()
    # Input tag removed, error tag added, model tags left for the person to fix.
    assert patch_mock.call_args.kwargs["json"] == {"tags": [30, 50, 51]}
    assert "ppocr_ar, ppocr_ru" in caplog.text


def test_process_document_conflict_dry_run_writes_nothing(cfg, monkeypatch):
    cfg(OCR_TAG_MODELS="ppocr_ar=ar, ppocr_ru=ru", PAPERLESS_DRY_RUN=True)
    patch_mock = MagicMock()
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)
    pipeline.process_document({"id": 45, "title": "Mixed", "tags": [7, 50, 51]})
    patch_mock.assert_not_called()


def test_process_document_conflict_patch_failure_is_logged(cfg, monkeypatch, caplog):
    cfg(OCR_TAG_MODELS="ppocr_ar=ar, ppocr_ru=ru")
    failing = _mock_response()
    failing.raise_for_status.side_effect = requests.HTTPError("boom")
    monkeypatch.setattr(paperless_api.SESSION, "patch", MagicMock(return_value=failing))
    pipeline.process_document({"id": 46, "title": "Mixed", "tags": [7, 50, 51]})
    assert "Failed to update tags after model tag conflict" in caplog.text


def test_cached_text_is_not_reused_across_models(cfg, monkeypatch, tmp_path):
    """Text cached by one model after a failed update must not be reused
    when the document is re-tagged for a different model."""
    cfg(OCR_TAG_MODELS="ppocr_ar=ar, ppocr_ru=ru")
    monkeypatch.setattr(configuration, "OCR_RESULTS_CACHE_DIR", tmp_path)
    monkeypatch.setattr(paperless_api.SESSION, "get", MagicMock(return_value=_mock_response()))
    extract_mock = MagicMock(side_effect=["arabic text", "russian text"])
    monkeypatch.setattr(recognition, "extract_text", extract_mock)

    failing_update = _mock_response()
    failing_update.raise_for_status.side_effect = requests.HTTPError("bad request")
    monkeypatch.setattr(
        paperless_api.SESSION,
        "patch",
        MagicMock(side_effect=[_mock_response(), failing_update, _mock_response()]),
    )
    pipeline.process_document({"id": 47, "title": "Doc", "tags": [7, 50]})
    assert extract_mock.call_count == 1

    patch_mock = MagicMock(return_value=_mock_response())
    monkeypatch.setattr(paperless_api.SESSION, "patch", patch_mock)
    pipeline.process_document({"id": 47, "title": "Doc", "tags": [7, 51]})

    assert extract_mock.call_count == 2
    assert patch_mock.call_args_list[-1].kwargs["json"]["content"] == "russian text"
