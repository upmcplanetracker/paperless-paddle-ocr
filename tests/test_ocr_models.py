"""Tests for OCR model selection (OCR_LANG / OCR_TIER / OCR_REC_MODEL / OCR_DET_MODEL).

PaddleOCR ignores ``lang`` whenever a model name is passed, so the resolver
must emit either both model names or ``lang`` alone, never a mix.
"""

from __future__ import annotations

import pytest

import ocr_worker

V6_LANGS = frozenset({"ch", "chinese_cht", "en", "japan", "fr", "de"})


@pytest.fixture
def ocr_config(monkeypatch):
    """Reset model settings to defaults with a known PP-OCRv6 language set."""
    monkeypatch.setattr(ocr_worker, "PPOCRV6_LANGS", V6_LANGS)
    monkeypatch.setattr(ocr_worker.Config, "OCR_LANG", "en")
    monkeypatch.setattr(ocr_worker.Config, "OCR_TIER", "small")
    monkeypatch.setattr(ocr_worker.Config, "OCR_REC_MODEL", None)
    monkeypatch.setattr(ocr_worker.Config, "OCR_DET_MODEL", None)
    monkeypatch.setattr(ocr_worker.Config, "OCR_TAG_MODELS", "")
    monkeypatch.setattr(ocr_worker, "_OCR_ENGINES", {})

    def _set(**values):
        for name, value in values.items():
            monkeypatch.setattr(ocr_worker.Config, name, value)

    return _set


def test_model_overrides_default_to_unset():
    # conftest doesn't set these, so this reflects the real env defaults.
    assert ocr_worker.Config.OCR_REC_MODEL is None
    assert ocr_worker.Config.OCR_DET_MODEL is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("ja", "japan"), ("ZH", "ch"), ("ko", "korean"), (" ur ", "ur"), ("japan", "japan")],
)
def test_normalize_ocr_lang(raw, expected):
    assert ocr_worker._normalize_ocr_lang(raw) == expected


def test_v6_language_uses_tiered_v6_models_without_lang(ocr_config):
    ocr_config(OCR_LANG="fr", OCR_TIER="medium")
    assert ocr_worker.resolve_ocr_model_kwargs() == {
        "text_detection_model_name": "PP-OCRv6_medium_det",
        "text_recognition_model_name": "PP-OCRv6_medium_rec",
    }
    assert ocr_worker.uses_default_ocr_models() is True


def test_non_v6_language_passes_lang_only(ocr_config):
    ocr_config(OCR_LANG="ur")
    assert ocr_worker.resolve_ocr_model_kwargs() == {"lang": "ur"}
    assert ocr_worker.uses_default_ocr_models() is False
    assert "lang=ur" in ocr_worker.describe_ocr_models()


def test_explicit_v5_rec_model_pairs_with_v5_det(ocr_config):
    ocr_config(OCR_LANG="ur", OCR_REC_MODEL="arabic_PP-OCRv5_mobile_rec")
    assert ocr_worker.resolve_ocr_model_kwargs() == {
        "text_detection_model_name": "PP-OCRv5_server_det",
        "text_recognition_model_name": "arabic_PP-OCRv5_mobile_rec",
    }
    assert ocr_worker.uses_default_ocr_models() is False


def test_explicit_v6_rec_model_pairs_with_tiered_v6_det(ocr_config):
    ocr_config(OCR_TIER="tiny", OCR_REC_MODEL="PP-OCRv6_medium_rec")
    assert ocr_worker.resolve_ocr_model_kwargs() == {
        "text_detection_model_name": "PP-OCRv6_tiny_det",
        "text_recognition_model_name": "PP-OCRv6_medium_rec",
    }


def test_explicit_det_model_wins(ocr_config):
    ocr_config(OCR_REC_MODEL="devanagari_PP-OCRv5_mobile_rec", OCR_DET_MODEL="PP-OCRv6_medium_det")
    assert ocr_worker.resolve_ocr_model_kwargs() == {
        "text_detection_model_name": "PP-OCRv6_medium_det",
        "text_recognition_model_name": "devanagari_PP-OCRv5_mobile_rec",
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"OCR_LANG": "en"},
        {"OCR_LANG": "ru"},
        {"OCR_REC_MODEL": "korean_PP-OCRv5_mobile_rec"},
    ],
)
def test_engine_never_mixes_lang_with_model_names(ocr_config, settings):
    ocr_config(**settings)
    kwargs = ocr_worker.get_ocr_engine().kwargs  # conftest's fake records kwargs
    has_lang = "lang" in kwargs
    has_models = "text_recognition_model_name" in kwargs or "text_detection_model_name" in kwargs
    assert has_lang != has_models


def test_validate_accepts_defaults(ocr_config):
    assert ocr_worker.validate_ocr_model_config() is None


def test_validate_rejects_unknown_tier(ocr_config):
    ocr_config(OCR_TIER="large")
    error = ocr_worker.validate_ocr_model_config()
    assert error is not None and "OCR_TIER" in error


def test_validate_rejects_det_model_without_rec_model(ocr_config):
    ocr_config(OCR_DET_MODEL="PP-OCRv5_server_det")
    error = ocr_worker.validate_ocr_model_config()
    assert error is not None and "OCR_REC_MODEL" in error


def test_preload_skipped_for_default_models(ocr_config, monkeypatch):
    def _boom(*_args):
        raise AssertionError("engine should not be built eagerly")

    monkeypatch.setattr(ocr_worker, "get_ocr_engine", _boom)
    ocr_worker.preload_custom_ocr_engine()


def test_preload_exits_on_bad_custom_model(ocr_config, monkeypatch):
    ocr_config(OCR_REC_MODEL="nope_rec")

    def _bad(*_args):
        raise ValueError("unknown model")

    monkeypatch.setattr(ocr_worker, "get_ocr_engine", _bad)
    with pytest.raises(SystemExit) as excinfo:
        ocr_worker.preload_custom_ocr_engine()
    assert excinfo.value.code == 1


# --- OCR_ENGINE: onnxruntime / openvino -------------------------------------------


def test_paddle_engine_adds_no_kwargs(monkeypatch):
    monkeypatch.setattr(ocr_worker.Config, "OCR_ENGINE", "paddle")
    assert ocr_worker.ocr_engine_kwargs() == {}


def test_openvino_uses_paddleocrs_onnxruntime_engine(monkeypatch):
    """PaddleOCR 3.8 rejects engine="openvino"; passing it through failed every run."""
    monkeypatch.setattr(ocr_worker.Config, "OCR_ENGINE", "openvino")
    monkeypatch.setattr(ocr_worker.Config, "OCR_OPENVINO_DEVICE", "GPU")
    monkeypatch.setattr(ocr_worker.Config, "OCR_THREADS", 6)
    kwargs = ocr_worker.ocr_engine_kwargs()
    assert kwargs["engine"] == "onnxruntime"
    config = kwargs["engine_config"]
    assert config["providers"] == ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
    assert config["provider_options"][0]["device_type"] == "GPU"
    assert config["provider_options"][0]["cache_dir"].endswith("openvino")
    assert config["intra_op_num_threads"] == 6


def test_onnxruntime_engine_is_cpu_only(monkeypatch):
    monkeypatch.setattr(ocr_worker.Config, "OCR_ENGINE", "onnxruntime")
    assert ocr_worker.ocr_engine_kwargs()["engine_config"]["providers"] == ["CPUExecutionProvider"]


def _fake_ort(monkeypatch, providers, devices):
    import sys
    import types

    ort = types.ModuleType("onnxruntime")
    ort.get_available_providers = lambda: providers
    capi = types.ModuleType("onnxruntime.capi")
    state = types.ModuleType("onnxruntime.capi._pybind_state")
    state.get_available_openvino_device_ids = lambda: devices
    capi._pybind_state = state
    ort.capi = capi
    for name, mod in (
        ("onnxruntime", ort),
        ("onnxruntime.capi", capi),
        ("onnxruntime.capi._pybind_state", state),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def test_engine_runtime_missing_points_to_the_openvino_image(monkeypatch):
    import sys

    monkeypatch.setattr(ocr_worker.Config, "OCR_ENGINE", "openvino")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # import fails
    assert "latest-openvino" in ocr_worker.validate_ocr_engine_runtime()[0]


def test_gpu_not_passed_through_is_reported_at_startup(monkeypatch):
    monkeypatch.setattr(ocr_worker.Config, "OCR_ENGINE", "openvino")
    monkeypatch.setattr(ocr_worker.Config, "OCR_OPENVINO_DEVICE", "GPU")
    _fake_ort(monkeypatch, ["OpenVINOExecutionProvider", "CPUExecutionProvider"], ["CPU"])
    errors = ocr_worker.validate_ocr_engine_runtime()
    assert "only sees CPU" in errors[0] and "/dev/dri" in errors[0]


@pytest.mark.parametrize("device", ["GPU", "GPU.0", "AUTO:GPU,CPU", "CPU"])
def test_visible_or_composite_devices_pass(monkeypatch, device):
    monkeypatch.setattr(ocr_worker.Config, "OCR_ENGINE", "openvino")
    monkeypatch.setattr(ocr_worker.Config, "OCR_OPENVINO_DEVICE", device)
    _fake_ort(monkeypatch, ["OpenVINOExecutionProvider", "CPUExecutionProvider"], ["CPU", "GPU"])
    assert ocr_worker.validate_ocr_engine_runtime() == []


def test_onnxruntime_without_openvino_provider(monkeypatch):
    monkeypatch.setattr(ocr_worker.Config, "OCR_ENGINE", "openvino")
    _fake_ort(monkeypatch, ["CPUExecutionProvider"], [])
    assert "no OpenVINO provider" in ocr_worker.validate_ocr_engine_runtime()[0]
