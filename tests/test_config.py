import os

import pytest

import ocr_worker
from worker import configuration, paddle_engine


def test_env_bool_true_values(monkeypatch):
    for value in ("1", "true", "True", "TRUE", "yes", "on"):
        monkeypatch.setenv("SOME_FLAG", value)
        assert configuration._env_bool("SOME_FLAG", False) is True


def test_env_bool_false_values(monkeypatch):
    for value in ("0", "false", "False", "no", "off", " off "):
        monkeypatch.setenv("SOME_FLAG", value)
        assert configuration._env_bool("SOME_FLAG", True) is False


def test_env_bool_blank_uses_default(monkeypatch):
    monkeypatch.setenv("SOME_FLAG", "  ")
    assert configuration._env_bool("SOME_FLAG", True) is True
    assert configuration._env_bool("SOME_FLAG", False) is False


def test_env_bool_typo_is_a_config_error_not_false(monkeypatch):
    """PAPERLESS_DRY_RUN=ture must not quietly mean "write for real"."""
    monkeypatch.setattr(configuration, "CONFIG_ERRORS", [])
    monkeypatch.setenv("SOME_FLAG", "ture")
    assert configuration._env_bool("SOME_FLAG", True) is True
    assert configuration.CONFIG_ERRORS == ["SOME_FLAG must be true or false (got 'ture')."]


def test_env_bool_uses_default_when_unset(monkeypatch):
    monkeypatch.delenv("SOME_FLAG", raising=False)
    assert configuration._env_bool("SOME_FLAG", True) is True
    assert configuration._env_bool("SOME_FLAG", False) is False


def test_processed_tag_name_prefers_new_environment_variable(monkeypatch):
    monkeypatch.setenv("PAPERLESS_PROCESSED_TAG", "paddle_ocr")
    monkeypatch.setenv("PAPERLESS_TRACKING_TAG", "legacy_processed")
    assert configuration._processed_tag_name() == "paddle_ocr"


def test_processed_tag_name_supports_legacy_environment_variable(monkeypatch):
    monkeypatch.delenv("PAPERLESS_PROCESSED_TAG", raising=False)
    monkeypatch.setenv("PAPERLESS_TRACKING_TAG", "legacy_processed")
    assert configuration._processed_tag_name() == "legacy_processed"


def test_config_defaults_are_sane():
    assert configuration.Config.OCR_TIER == "small"
    assert configuration.Config.OCR_ENGINE == "paddle"
    assert configuration.Config.PAPERLESS_RUN_MODE == "daemon"
    assert configuration.Config.PAPERLESS_HEALTH_PORT == 8080


def test_paddlex_cache_uses_current_environment_variable():
    assert os.environ["PADDLE_PDX_CACHE_HOME"] == str(configuration.Config.OCR_CACHE_DIR / "paddlex")


def test_doc_preprocessing_defaults_on():
    assert configuration.Config.OCR_DOC_ORIENTATION is True
    assert configuration.Config.OCR_DOC_UNWARPING is True


def _build_engine_kwargs(monkeypatch, orientation: bool, unwarping: bool) -> dict:
    monkeypatch.setattr(paddle_engine, "_OCR_ENGINES", {})
    monkeypatch.setattr(configuration.Config, "OCR_DOC_ORIENTATION", orientation)
    monkeypatch.setattr(configuration.Config, "OCR_DOC_UNWARPING", unwarping)
    # conftest's fake PaddleOCR records the kwargs it was built with.
    return paddle_engine.get_ocr_engine().kwargs


def test_doc_preprocessing_flags_passed_to_paddleocr(monkeypatch):
    kwargs = _build_engine_kwargs(monkeypatch, orientation=True, unwarping=False)
    assert kwargs["use_doc_orientation_classify"] is True
    assert kwargs["use_doc_unwarping"] is False


def test_doc_preprocessing_both_disabled(monkeypatch):
    kwargs = _build_engine_kwargs(monkeypatch, orientation=False, unwarping=False)
    assert kwargs["use_doc_orientation_classify"] is False
    assert kwargs["use_doc_unwarping"] is False
    assert kwargs["use_textline_orientation"] is True


def test_bad_numbers_are_collected_not_raised(monkeypatch):
    monkeypatch.setattr(configuration, "CONFIG_ERRORS", [])
    monkeypatch.setenv("SOME_INT", "ten")
    monkeypatch.setenv("SOME_FLOAT", "1,5")
    assert configuration._env_int("SOME_INT", 3) == 3
    assert configuration._env_float("SOME_FLOAT", 2.0) == 2.0
    assert len(configuration.CONFIG_ERRORS) == 2
    assert "SOME_INT" in configuration.CONFIG_ERRORS[0]


def test_blank_numbers_use_the_default(monkeypatch):
    monkeypatch.setattr(configuration, "CONFIG_ERRORS", [])
    monkeypatch.setenv("SOME_INT", "  ")
    assert configuration._env_int("SOME_INT", 3) == 3
    assert configuration.CONFIG_ERRORS == []


def test_main_exits_on_config_errors(monkeypatch):
    monkeypatch.setattr(configuration, "CONFIG_ERRORS", ["OCR_DPI must be a whole number (got 'x')."])
    with pytest.raises(SystemExit):
        ocr_worker.main()
