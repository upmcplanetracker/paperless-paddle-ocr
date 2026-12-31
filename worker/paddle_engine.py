"""PaddleOCR: which models to use, building the engines, reading one image."""

from __future__ import annotations

from PIL import Image, ImageDraw

from worker import configuration, imaging, text_rows
from worker.configuration import Config
from worker.ocr_process import OCR_PROCESS, OcrEngine, OCRProcessError
from worker.runtime import HEARTBEAT, logger

# Languages the unified PP-OCRv6 model covers (Chinese, English, Japanese and
# the Latin-script group). PaddleOCR keeps this list in a private module, so
# the OCR process reports it (see v6_languages()). If a release moves it, the
# core set is used and startup says so; that only means Latin-script languages
# other than English get PaddleOCR's v5 Latin model instead of v6.
CORE_PPOCRV6_LANGS = frozenset({"ch", "chinese_cht", "en", "japan"})
PPOCRV6_LANGS: frozenset[str] | None = None  # None: not asked yet
PPOCRV6_LANGS_FROM_PADDLEOCR = False

# Seconds the test image of ocr_engine_error() may take, model loading excluded.
ENGINE_TEST_TIMEOUT = 60.0

OCR_TIERS = ("tiny", "small", "medium")

# Detection model PaddleOCR itself pairs with every PP-OCRv5 recognition model.
PPOCRV5_DEFAULT_DET_MODEL = "PP-OCRv5_server_det"

# Resolved PaddleOCR model-selection kwargs: either {"lang": ...} alone, or
# both text_detection_model_name and text_recognition_model_name.
ModelKwargs = dict[str, str]

ModelKey = tuple[tuple[str, str], ...]

# One engine per distinct model choice, built on first use (or at startup by
# preload_custom_ocr_engine()) and kept for the life of the process.
_OCR_ENGINES: dict[ModelKey, OcrEngine] = {}


class ModelTagConflictError(ValueError):
    """A document carries OCR_TAG_MODELS tags that pick different models."""

    def __init__(self, tags: list[str]) -> None:
        super().__init__(f"model tags pick different models: {', '.join(tags)}")
        self.tags = tags


def v6_languages() -> frozenset[str]:
    """Languages PP-OCRv6 covers, from the installed PaddleOCR (starts the OCR process once)."""
    global PPOCRV6_LANGS, PPOCRV6_LANGS_FROM_PADDLEOCR
    if PPOCRV6_LANGS is None:
        OCR_PROCESS.ensure_started()
        reported = OCR_PROCESS.v6_languages
        PPOCRV6_LANGS_FROM_PADDLEOCR = reported is not None
        PPOCRV6_LANGS = frozenset(reported) if reported is not None else CORE_PPOCRV6_LANGS
    return PPOCRV6_LANGS


def _model_key(model_kwargs: ModelKwargs) -> ModelKey:
    """Hashable identity of a model choice; equal choices share an engine."""
    return tuple(sorted(model_kwargs.items()))


def _resolve_model_kwargs(lang: str, rec: str | None, det: str | None) -> ModelKwargs:
    """Return the PaddleOCR() kwargs that choose the detection/recognition models.

    PaddleOCR ignores ``lang`` whenever an explicit model name is passed, so
    these are mutually exclusive: either both model names, or ``lang`` alone.

    1. ``rec`` set: use it, with ``det`` or a matching default detection
       model (``PP-OCRv6_<tier>_det`` for a v6 rec model, else
       ``PP-OCRv5_server_det``).
    2. ``lang`` covered by PP-OCRv6: ``PP-OCRv6_<tier>_det/_rec``.
    3. Any other language: pass ``lang`` and let PaddleOCR pick its PP-OCRv5
       model for that script (``OCR_TIER`` doesn't apply).
    """
    tier = Config.OCR_TIER
    if rec:
        if not det:
            det = f"PP-OCRv6_{tier}_det" if rec.startswith("PP-OCRv6_") else PPOCRV5_DEFAULT_DET_MODEL
        return {"text_detection_model_name": det, "text_recognition_model_name": rec}
    if lang in v6_languages():
        return {
            "text_detection_model_name": f"PP-OCRv6_{tier}_det",
            "text_recognition_model_name": f"PP-OCRv6_{tier}_rec",
        }
    return {"lang": lang}


def resolve_ocr_model_kwargs() -> ModelKwargs:
    """Default model choice, from OCR_LANG / OCR_TIER / OCR_REC_MODEL / OCR_DET_MODEL."""
    return _resolve_model_kwargs(Config.OCR_LANG, Config.OCR_REC_MODEL, Config.OCR_DET_MODEL)


def parse_model_value(value: str) -> ModelKwargs:
    """Resolve one OCR_TAG_MODELS value to model kwargs.

    ``rec_model:det_model`` sets both models; a value ending in ``_rec`` is a
    recognition model with the default detection pairing; anything else is
    a PaddleOCR language code, resolved exactly like OCR_LANG. Raises
    ValueError for an empty value or a half-empty ``rec:det`` pair.
    """
    value = value.strip()
    if not value:
        raise ValueError("model value is empty")
    if ":" in value:
        rec, _, det = (part.strip() for part in value.partition(":"))
        if not rec or not det:
            raise ValueError(f"{value!r} must look like 'rec_model:det_model'")
        return _resolve_model_kwargs(Config.OCR_LANG, rec, det)
    if value.endswith("_rec"):
        return _resolve_model_kwargs(Config.OCR_LANG, value, None)
    return _resolve_model_kwargs(configuration._normalize_ocr_lang(value), None, None)


def parse_tag_models(raw: str) -> dict[str, ModelKwargs]:
    """Parse OCR_TAG_MODELS ("tag=value, tag=value") into {tag name: model kwargs}.

    Tag names keep their spelling (it's used if the tag has to be created in
    paperless) but must be unique case-insensitively, matching paperless'
    ``name__iexact`` lookup. Raises ValueError describing the bad entry.
    """
    mapping: dict[str, ModelKwargs] = {}
    seen: set[str] = set()
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        tag, sep, value = entry.partition("=")
        tag = tag.strip()
        if not sep or not tag or not value.strip():
            raise ValueError(f"OCR_TAG_MODELS entry {entry!r} must look like 'tag=model'.")
        if tag.lower() in seen:
            raise ValueError(f"OCR_TAG_MODELS lists tag {tag!r} more than once.")
        seen.add(tag.lower())
        try:
            mapping[tag] = parse_model_value(value)
        except ValueError as exc:
            raise ValueError(f"OCR_TAG_MODELS entry {entry!r}: {exc}.") from None
    return mapping


def get_tag_models() -> dict[str, ModelKwargs]:
    """The configured tag -> model mapping (empty when OCR_TAG_MODELS is unset).

    Re-parsed on each call (it's tiny); validate_ocr_model_config() has
    already rejected anything that would raise here.
    """
    return parse_tag_models(Config.OCR_TAG_MODELS)


def uses_default_ocr_models() -> bool:
    """True when the default model is the stock PP-OCRv6 one (case 2 above)."""
    return Config.OCR_REC_MODEL is None and Config.OCR_LANG in v6_languages()


def describe_model_kwargs(model_kwargs: ModelKwargs) -> str:
    """One-line, human-readable summary of a model choice for logs."""
    if "lang" in model_kwargs:
        return f"PaddleOCR's PP-OCRv5 model for lang={model_kwargs['lang']} (OCR_TIER not used)"
    return f"{model_kwargs['text_detection_model_name']} + {model_kwargs['text_recognition_model_name']}"


def describe_ocr_models() -> str:
    """Summary of the default model choice for the startup log."""
    return describe_model_kwargs(resolve_ocr_model_kwargs())


def validate_ocr_model_config() -> str | None:
    """Return an error message if the OCR model settings can't work, else None."""
    if Config.OCR_TIER not in OCR_TIERS:
        return f"OCR_TIER must be one of {', '.join(OCR_TIERS)} (got {Config.OCR_TIER!r})."
    if Config.OCR_DET_MODEL and not Config.OCR_REC_MODEL:
        # A detection-only override makes PaddleOCR drop `lang` and fall back
        # to its default recognition model, which is never what was meant.
        return "OCR_DET_MODEL is only valid together with OCR_REC_MODEL."
    try:
        v6_languages()
    except OCRProcessError as exc:
        return f"PaddleOCR couldn't be started: {exc}"
    try:
        tag_models = get_tag_models()
    except ValueError as exc:
        return str(exc)
    # A model tag doubling as a tag the worker adds/removes itself would be
    # stripped or re-added mid-run and change which model later runs pick.
    managed = {
        name.lower(): var
        for var, name in (
            ("PAPERLESS_INPUT_TAG", Config.PAPERLESS_INPUT_TAG),
            ("PAPERLESS_OUTPUT_TAG", Config.PAPERLESS_OUTPUT_TAG),
            ("PAPERLESS_ERROR_TAG", Config.PAPERLESS_ERROR_TAG),
            ("PAPERLESS_TRUNCATED_TAG", Config.PAPERLESS_TRUNCATED_TAG),
            ("PAPERLESS_PARTIAL_TAG", Config.PAPERLESS_PARTIAL_TAG),
            ("PAPERLESS_REVIEW_TAG", Config.PAPERLESS_REVIEW_TAG),
            ("PAPERLESS_PROCESSING_TAG", Config.PAPERLESS_PROCESSING_TAG),
            ("PAPERLESS_PROCESSED_TAG", Config.PAPERLESS_PROCESSED_TAG),
            ("PAPERLESS_SKIPPED_TAG", Config.PAPERLESS_SKIPPED_TAG),
        )
        if name
    }
    for tag in tag_models:
        if tag.lower() in managed:
            return f"OCR_TAG_MODELS tag {tag!r} is also {managed[tag.lower()]}; use a separate tag."
    return None


def get_ocr_engine(model_kwargs: ModelKwargs | None = None) -> OcrEngine:
    """Return the PaddleOCR engine for ``model_kwargs`` (default model if None).

    Each distinct model choice is built once and cached, so switching
    between tagged languages doesn't reload models.
    """
    if model_kwargs is None:
        model_kwargs = resolve_ocr_model_kwargs()
    key = _model_key(model_kwargs)
    engine = _OCR_ENGINES.get(key)
    if engine is None:
        logger.info(
            "Initialising PaddleOCR (models=%s, engine=%s, threads=%s, doc_orientation=%s, doc_unwarping=%s)",
            describe_model_kwargs(model_kwargs),
            Config.OCR_ENGINE,
            Config.OCR_THREADS,
            Config.OCR_DOC_ORIENTATION,
            Config.OCR_DOC_UNWARPING,
        )
        kwargs = dict(
            **model_kwargs,
            # Page-level preprocessing. When disabled, PaddleOCR skips loading
            # the PP-LCNet_x1_0_doc_ori / UVDoc models entirely.
            use_doc_orientation_classify=Config.OCR_DOC_ORIENTATION,
            use_doc_unwarping=Config.OCR_DOC_UNWARPING,
            use_textline_orientation=True,
            # oneDNN can hit unimplemented op conversions on some CPU/model
            # combinations, so it's opt-in rather than the default.
            enable_mkldnn=Config.OCR_ENABLE_MKLDNN,
            cpu_threads=Config.OCR_THREADS,
        )
        kwargs.update(ocr_engine_kwargs())
        engine = OcrEngine(**kwargs)
        _OCR_ENGINES[key] = engine
    return engine


def ocr_engine_error(model_kwargs: ModelKwargs | None = None) -> Exception | None:
    """OCR a small test image; None if the engine works, else why it doesn't.

    Asked after a page failed, to tell a bad page from a dead runtime. A
    failing engine is rebuilt in a new process and tried once more, so a page
    that breaks the GPU context is skipped instead of blocking the queue on
    every run.
    """
    image = Image.new("RGB", (320, 64), "white")
    ImageDraw.Draw(image).text((10, 20), "OCR engine test 123", fill="black")
    error: Exception | None = None
    for _attempt in range(2):
        try:
            HEARTBEAT.beat()
            ocr_image(get_ocr_engine(model_kwargs), image, timeout=ENGINE_TEST_TIMEOUT)
            return None
        except Exception as exc:  # noqa: BLE001 - whatever it raises, it doesn't work
            error = exc
            _OCR_ENGINES.pop(_model_key(model_kwargs or resolve_ocr_model_kwargs()), None)
            OCR_PROCESS.stop()
    return error


def ocr_engine_kwargs() -> dict[str, object]:
    """PaddleOCR ``engine``/``engine_config`` for OCR_ENGINE ({} for "paddle").

    PaddleOCR 3.8 has no "openvino" engine: it rejects the name, so passing
    OCR_ENGINE straight through (as older releases did) failed every run.
    Both non-paddle choices use its "onnxruntime" engine, which downloads the
    official *_onnx model packages; "openvino" asks ONNX Runtime for Intel's
    OpenVINO execution provider on OCR_OPENVINO_DEVICE, with plain CPU as the
    fallback for any operator OpenVINO can't run. Compiled models are cached
    under OCR_CACHE_DIR/openvino, so a GPU only compiles them once.
    """
    if Config.OCR_ENGINE == "paddle":
        return {}
    config: dict[str, object] = {"intra_op_num_threads": Config.OCR_THREADS}
    if Config.OCR_ENGINE == "openvino":
        config["providers"] = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
        config["provider_options"] = [
            {"device_type": Config.OCR_OPENVINO_DEVICE, "cache_dir": str(Config.OCR_CACHE_DIR / "openvino")},
            {},
        ]
    else:
        config["providers"] = ["CPUExecutionProvider"]
    return {"engine": "onnxruntime", "engine_config": config}


_OPENVINO_SIMPLE_DEVICES = ("CPU", "GPU", "NPU")


def validate_ocr_engine_runtime() -> list[str]:
    """Check that the image can run OCR_ENGINE, before any document is touched.

    Without this a missing runtime or an unpassed GPU failed every run with a
    PaddleOCR traceback while the documents waited, and a restart loop of
    identical errors is all anyone saw.
    """
    if Config.OCR_ENGINE not in ("onnxruntime", "openvino"):
        return []
    try:
        import onnxruntime as ort
    except ImportError:
        return [
            f"OCR_ENGINE={Config.OCR_ENGINE} needs ONNX Runtime, which only the "
            "ghcr.io/upmcplanetracker/paperless-paddle-ocr:latest-openvino image includes."
        ]
    if Config.OCR_ENGINE == "onnxruntime":
        return []
    if "OpenVINOExecutionProvider" not in ort.get_available_providers():
        return [
            "OCR_ENGINE=openvino: this ONNX Runtime has no OpenVINO provider "
            f"({', '.join(ort.get_available_providers())}); use the :latest-openvino image."
        ]
    try:
        from onnxruntime.capi import _pybind_state

        devices = list(_pybind_state.get_available_openvino_device_ids())
    except (ImportError, AttributeError):
        return []  # can't list devices; OpenVINO reports a bad one itself
    device = Config.OCR_OPENVINO_DEVICE
    base = device.split(".")[0]
    if base in _OPENVINO_SIMPLE_DEVICES and not any(d.split(".")[0] == base for d in devices):
        hint = (
            " Pass the GPU into the container (Podman: AddDevice=/dev/dri and GroupAdd=keep-groups, "
            "with your user in the host's render group; Docker: devices /dev/dri and group_add the "
            "render group's ID), or set OCR_OPENVINO_DEVICE=CPU."
            if base == "GPU"
            else ""
        )
        return [
            f"OCR_OPENVINO_DEVICE={device}, but OpenVINO only sees {', '.join(devices) or 'no devices'}.{hint}"
        ]
    return []


def ocr_image(ocr: OcrEngine, image: Image.Image, timeout: float | None = None) -> tuple[str, float | None]:
    """Run OCR on a single PIL image. Returns (text, avg_confidence)."""
    array = imaging.to_bgr_array(image)
    results = ocr.predict(array) if timeout is None else ocr.predict(array, timeout=timeout)

    lines: list[str] = []
    scores: list[float] = []
    for result in results:
        texts = [text.strip() for text in result.get("rec_texts", [])]
        corners = result.get("rec_polys", [])
        if Config.OCR_JOIN_ROWS and len(corners) == len(texts):
            found = [(text, points) for text, points in zip(texts, corners, strict=True) if text]
            lines += text_rows.join_rows([text for text, _ in found], [points for _, points in found])
        else:
            lines += filter(None, texts)
        scores.extend(result.get("rec_scores", []) or [])

    avg_conf = sum(scores) / len(scores) if scores else None
    return "\n".join(lines), avg_conf
