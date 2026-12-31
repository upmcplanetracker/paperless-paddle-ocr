"""Settings from the environment (``Config``) and the cache directories.

Imported before PaddleOCR anywhere: it points the model caches at OCR_CACHE_DIR.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import vision_llm

# Bad env values are collected here instead of raising at import time
# (before logging is set up, as a bare traceback); main() reports them all
# at once and exits.
CONFIG_ERRORS: list[str] = []

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _env_bool(name: str, default: bool) -> bool:
    """Read a true/false env var; unset or blank means ``default``.

    Anything other than 1/true/yes/on or 0/false/no/off is a config error
    instead of a silent "false", so a typo such as PAPERLESS_DRY_RUN=ture
    can't turn a dry run into real writes.
    """
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    CONFIG_ERRORS.append(f"{name} must be true or false (got {raw!r}).")
    return default


def _env_str(name: str, default: str = "") -> str:
    """Read a string env var with surrounding whitespace removed; unset or blank means ``default``.

    Env files keep trailing spaces, and a tag name like "to_ocr " would
    never match the real tag (the worker would create a second one). A blank
    value (``OCR_CACHE_DIR=`` copied from a template) must mean the default
    like every other setting: taken literally it put the cache in the
    container's working directory, so cached OCR text, checkpoints and the
    recovery ledger were lost on every restart.
    """
    return os.environ.get(name, "").strip() or default


def _env_int(name: str, default: int) -> int:
    """Read an integer env var; unset or blank means ``default``."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        CONFIG_ERRORS.append(f"{name} must be a whole number (got {raw!r}).")
        return default


def _env_float(name: str, default: float) -> float:
    """Read a number env var; unset or blank means ``default``."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        CONFIG_ERRORS.append(f"{name} must be a number (got {raw!r}).")
        return default
    if not math.isfinite(value):
        # float() accepts "inf" and "nan"; neither is a usable timeout or delay.
        CONFIG_ERRORS.append(f"{name} must be a finite number (got {raw!r}).")
        return default
    return value


def _env_opt_float(name: str) -> float | None:
    """Like ``_env_float`` but unset or blank means "not set" (None)."""
    if not os.environ.get(name, "").strip():
        return None
    return _env_float(name, 0.0)


def secret_problem(name: str, value: str | None) -> str | None:
    """Why ``value`` can't be sent in an HTTP header, or None.

    A "smart" quote or an ellipsis copied along with a token raised
    UnicodeEncodeError on every request; for an LLM key that error-tagged
    every AI document. A space means that something follows the token: Podman
    and ``docker run --env-file`` keep a comment on the same line.
    """
    if not value:
        return None
    if " " in value or "\t" in value:
        return f"{name} contains a space. Only the token belongs there, and a comment on a line of its own."
    if value.isascii() and value.isprintable():
        return None
    return f"{name} contains a character that can't be part of a token (copied with a quote or an ellipsis?)."


def _env_log_level(name: str, default: str) -> str:
    """Read a logging level name; an unknown one is an error, not a silent INFO."""
    level = _env_str(name, default).upper()
    if level not in logging.getLevelNamesMapping():
        CONFIG_ERRORS.append(
            f"{name} must be a logging level such as DEBUG, INFO or WARNING (got {level!r})."
        )
        return default
    return level


# ISO-style codes people reach for (and that older docs here suggested) that
# PaddleOCR spells differently. Unknown codes pass through unchanged.
OCR_LANG_ALIASES = {"ja": "japan", "zh": "ch", "ko": "korean"}


def _normalize_ocr_lang(value: str) -> str:
    """Map common ISO-style language codes to PaddleOCR's codes."""
    lang = value.strip()
    return OCR_LANG_ALIASES.get(lang.lower(), lang)


def _processed_tag_name() -> str:
    return _env_str("PAPERLESS_PROCESSED_TAG") or _env_str("PAPERLESS_TRACKING_TAG", "paddle_processed")


class Config:
    # Paperless connection
    PAPERLESS_BASE_URL = _env_str("PAPERLESS_BASE_URL").rstrip("/")
    PAPERLESS_API_TOKEN = _env_str("PAPERLESS_API_TOKEN")
    PAPERLESS_VERIFY_SSL = _env_bool("PAPERLESS_VERIFY_SSL", True)
    PAPERLESS_HTTP_TIMEOUT = _env_float("PAPERLESS_HTTP_TIMEOUT", 300)
    PAPERLESS_DOWNLOAD_ORIGINAL = _env_bool("PAPERLESS_DOWNLOAD_ORIGINAL", False)
    PAPERLESS_ATOMIC_TAGS = _env_bool("PAPERLESS_ATOMIC_TAGS", True)

    # Tagging / workflow
    PAPERLESS_INPUT_TAG = _env_str("PAPERLESS_INPUT_TAG") or None
    PAPERLESS_OUTPUT_TAG = _env_str("PAPERLESS_OUTPUT_TAG") or None
    PAPERLESS_ERROR_TAG = _env_str("PAPERLESS_ERROR_TAG") or None
    PAPERLESS_TRUNCATED_TAG = _env_str("PAPERLESS_TRUNCATED_TAG") or None
    PAPERLESS_PARTIAL_TAG = _env_str("PAPERLESS_PARTIAL_TAG", "ocr_partial")
    PAPERLESS_REVIEW_TAG = _env_str("PAPERLESS_REVIEW_TAG") or None
    PAPERLESS_MAX_CONTENT_BYTES = _env_int("PAPERLESS_MAX_CONTENT_BYTES", 0)
    PAPERLESS_PROCESSING_TAG = _env_str("PAPERLESS_PROCESSING_TAG", "paddle_processing")
    PAPERLESS_PROCESSED_TAG = _processed_tag_name()
    PAPERLESS_USE_EMBEDDED_TEXT = _env_bool("PAPERLESS_USE_EMBEDDED_TEXT", True)
    PAPERLESS_SKIPPED_TAG = _env_str("PAPERLESS_SKIPPED_TAG", "ocr_skipped")
    PAPERLESS_REPROCESS = _env_bool("PAPERLESS_REPROCESS", False)
    PAPERLESS_DRY_RUN = _env_bool("PAPERLESS_DRY_RUN", False)
    PAPERLESS_RECOVER_STALE_CLAIMS = _env_bool("PAPERLESS_RECOVER_STALE_CLAIMS", True)
    PAPERLESS_MAX_RECOVERIES = _env_int("PAPERLESS_MAX_RECOVERIES", 3)

    # Run behaviour
    PAPERLESS_RUN_MODE = _env_str("PAPERLESS_RUN_MODE", "daemon").lower()
    PAPERLESS_INTERVAL_SECONDS = _env_int("PAPERLESS_INTERVAL_SECONDS", 3600)
    PAPERLESS_DELAY_SECONDS = _env_float("PAPERLESS_DELAY_SECONDS", 1.0)
    PAPERLESS_STARTUP_TIMEOUT = _env_int("PAPERLESS_STARTUP_TIMEOUT", 60)
    PAPERLESS_HEALTH_PORT = _env_int("PAPERLESS_HEALTH_PORT", 8080)
    PAPERLESS_HEALTH_STALE_SECONDS = _env_int("PAPERLESS_HEALTH_STALE_SECONDS", 1800)
    PAPERLESS_TRIGGER_MODE = _env_str("PAPERLESS_TRIGGER_MODE", "poll").lower()
    PAPERLESS_WEBHOOK_TOKEN = _env_str("PAPERLESS_WEBHOOK_TOKEN") or None
    PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED = _env_bool("PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED", False)
    PAPERLESS_WEBHOOK_COOLDOWN_SECONDS = _env_int("PAPERLESS_WEBHOOK_COOLDOWN_SECONDS", 60)

    # OCR engine
    OCR_LANG = _normalize_ocr_lang(_env_str("OCR_LANG", "en"))
    OCR_DPI = _env_int("OCR_DPI", 200)
    OCR_TIER = _env_str("OCR_TIER", "small").lower()
    OCR_REC_MODEL = _env_str("OCR_REC_MODEL") or None
    OCR_DET_MODEL = _env_str("OCR_DET_MODEL") or None
    OCR_TAG_MODELS = _env_str("OCR_TAG_MODELS")
    OCR_ENGINE = _env_str("OCR_ENGINE", "paddle").lower()
    OCR_OPENVINO_DEVICE = _env_str("OCR_OPENVINO_DEVICE", "GPU").upper()
    OCR_ENABLE_MKLDNN = _env_bool("OCR_ENABLE_MKLDNN", False)
    OCR_THREADS = _env_int("OCR_THREADS", 4)
    OCR_PAGE_TIMEOUT = _env_float("OCR_PAGE_TIMEOUT", 600)
    OCR_MAX_FAILED_PAGES = _env_int("OCR_MAX_FAILED_PAGES", 5)
    OCR_DOC_ORIENTATION = _env_bool("OCR_DOC_ORIENTATION", True)
    OCR_DOC_UNWARPING = _env_bool("OCR_DOC_UNWARPING", True)
    OCR_JOIN_ROWS = _env_bool("OCR_JOIN_ROWS", True)
    OCR_REVIEW_CONFIDENCE = _env_float("OCR_REVIEW_CONFIDENCE", 0.8)
    OCR_PROGRESS_PERCENT = _env_int("OCR_PROGRESS_PERCENT", 25)
    OCR_MAX_PAGE_PIXELS = _env_int("OCR_MAX_PAGE_PIXELS", 50_000_000)
    OCR_RESULTS_CACHE_MAX_AGE_DAYS = _env_int("OCR_RESULTS_CACHE_MAX_AGE_DAYS", 30)
    OCR_CACHE_DIR = Path(_env_str("OCR_CACHE_DIR", "/app/.paddle_cache"))

    # AI (vision LLM) OCR. Off unless AI_OCR_PROVIDER is set; see vision_llm.py.
    PAPERLESS_AI_INPUT_TAG = _env_str("PAPERLESS_AI_INPUT_TAG", "to_ocr_ai") or None
    AI_OCR_PROVIDER = _env_str("AI_OCR_PROVIDER").lower()
    AI_OCR_BASE_URL = _env_str("AI_OCR_BASE_URL").rstrip("/")
    AI_OCR_MODEL = _env_str("AI_OCR_MODEL")
    AI_OCR_TAG_MODELS = _env_str("AI_OCR_TAG_MODELS")
    AI_OCR_FALLBACK = _env_bool("AI_OCR_FALLBACK", True)
    AI_OCR_LOW_CONFIDENCE = _env_float("AI_OCR_LOW_CONFIDENCE", 0.0)
    AI_OCR_API_KEY = _env_str("AI_OCR_API_KEY") or None
    AI_OCR_PROMPT = _env_str("AI_OCR_PROMPT") or vision_llm.DEFAULT_PROMPT
    AI_OCR_TIMEOUT = _env_float("AI_OCR_TIMEOUT", 120)
    AI_OCR_MAX_TOKENS = _env_int("AI_OCR_MAX_TOKENS", 4096)
    AI_OCR_TEMPERATURE = _env_opt_float("AI_OCR_TEMPERATURE")
    AI_OCR_RETRIES = _env_int("AI_OCR_RETRIES", 2)
    AI_OCR_DPI = _env_int("AI_OCR_DPI", 150)
    AI_OCR_MAX_DIMENSION = _env_int("AI_OCR_MAX_DIMENSION", 2000)
    AI_OCR_MAX_PAGES = _env_int("AI_OCR_MAX_PAGES", 100)
    AI_OCR_MAX_PAGES_PER_DAY = _env_int("AI_OCR_MAX_PAGES_PER_DAY", 0)
    AI_OCR_VERIFY_SSL = _env_bool("AI_OCR_VERIFY_SSL", True)
    AI_OCR_STARTUP_CHECK = _env_bool("AI_OCR_STARTUP_CHECK", True)
    AI_OCR_NOTIFY_AFTER = _env_int("AI_OCR_NOTIFY_AFTER", 120)
    AI_OCR_STARTUP_WAIT = _env_int("AI_OCR_STARTUP_WAIT", 60)
    AI_OCR_NUM_CTX = _env_int("AI_OCR_NUM_CTX", vision_llm.DEFAULT_OLLAMA_NUM_CTX)
    AI_OCR_AZURE_API_VERSION = _env_str("AI_OCR_AZURE_API_VERSION", vision_llm.DEFAULT_AZURE_API_VERSION)

    LOG_LEVEL = _env_log_level("LOG_LEVEL", "INFO")
    LOG_HEARTBEAT_SECONDS = _env_int("LOG_HEARTBEAT_SECONDS", 3600)


# Point PaddleOCR/PaddleX/HF model caches at a writable, persistent dir
# BEFORE paddleocr is imported anywhere below.
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(Config.OCR_CACHE_DIR / "paddlex"))

os.environ.setdefault("HF_HOME", str(Config.OCR_CACHE_DIR / "huggingface"))

os.environ.setdefault("MODELSCOPE_CACHE", str(Config.OCR_CACHE_DIR / "modelscope"))

# Skip the network connectivity probe PaddleX does on every startup.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

# Extracted text is cached here before the PATCH to paperless, so a failed
# update (e.g. an oversized payload rejected by Django) doesn't throw away
# hours of OCR work — see docs/CONFIGURATION.md#troubleshooting. Per-page
# checkpoints of a running OCR live here too, see PageCheckpoint.
OCR_RESULTS_CACHE_DIR = Config.OCR_CACHE_DIR / "results"


# Temp dir of the OCR process, see ocr_process.py and startup.clear_ocr_tmpdir().
OCR_TMP_DIR = Config.OCR_CACHE_DIR / "tmp"


def _prepare_cache_dirs() -> str | None:
    """Create OCR_CACHE_DIR and results/ and prove they're writable.

    Returns an error message instead of raising: this runs at import time,
    before logging is configured. The usual cause is a rootless Podman bind
    mount owned by the host user, which the container's uid 1000 can't write.
    """
    try:
        Config.OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # The cached text is the full content of the user's documents, so keep
        # the directory (and each file, see _atomic_write_text) private.
        OCR_RESULTS_CACHE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        probe = OCR_RESULTS_CACHE_DIR / f".write-test-{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        return (
            f"OCR_CACHE_DIR {Config.OCR_CACHE_DIR} is not writable by uid {os.getuid()}: {exc}. "
            "With a bind mount under rootless Podman, add UserNS=keep-id:uid=1000,gid=1000 to the "
            "Quadlet (or mount it with :U), or use a named volume."
        )
    return None


_cache_dir_error = _prepare_cache_dirs()

if _cache_dir_error:
    CONFIG_ERRORS.append(_cache_dir_error)

# Per-document count of stale processing claims released after the worker
# was interrupted mid-document; see recover_stale_claims().
RECOVERY_LEDGER_PATH = Config.OCR_CACHE_DIR / "recoveries.json"
