#!/usr/bin/env python3
"""
Paperless-ngx PaddleOCR Worker
===============================
Polls a paperless-ngx instance for documents tagged for OCR, runs PaddleOCR
(PP-OCRv6) against the PDF/image content, and writes the extracted text back
to the document via the paperless-ngx API.

PDF pages are rendered with PyMuPDF (no poppler / system OCR binaries
needed). Text is extracted with the current PaddleOCR `predict()` API
(the old `ocr.ocr()` API used in earlier PaddleOCR releases is deprecated
and was removed from this script).

All behaviour is controlled via environment variables so the container can
be configured entirely from docker-compose.yml or the Podman Quadlet in
podman/ — see README/.env.example or the table below. Every value is checked
at startup and all problems are reported at once. A blank value means the
default for every setting; true/false settings accept 1/true/yes/on or
0/false/no/off, and anything else is an error rather than a silent "false".

SIGTERM/SIGINT stop the worker gracefully: the current page finishes and is
checkpointed (an AI page still waiting on the LLM is abandoned), the
document is handed back to the queue (not counted as a crash), and the
process exits 0. Allow a stop timeout of a couple of minutes (StopTimeout /
stop_grace_period). A second signal exits at once.

Paperless connection
---------------------
PAPERLESS_BASE_URL        Base URL of the paperless-ngx instance (required)
PAPERLESS_API_TOKEN       API token (required unless PAPERLESS_USERS is set)
PAPERLESS_USERS           Comma-separated user names for a multi-user setup, e.g.
                          "alice,bob". Each needs PAPERLESS_API_TOKEN_<NAME>
                          (upper-cased) and may have AI_OCR_API_KEY_<NAME>, which
                          falls back to AI_OCR_API_KEY. Tags are shared: create
                          them once as an admin, visible to every user.
PAPERLESS_VERIFY_SSL      Verify TLS certs ("true"/"false", default: true)
PAPERLESS_HTTP_TIMEOUT    Read timeout in seconds for every paperless API
                           call (default: 300). Connect timeout is fixed at
                           10s. Stops a stalled paperless from hanging the
                           worker forever.
PAPERLESS_ATOMIC_TAGS     Change tags with paperless' bulk_edit "modify_tags",
                           which adds/removes single tags server-side, so a
                           tag edit made at the same moment isn't lost
                           ("true"/"false", default: true). "false" writes the
                           whole tag list with PATCH, as older releases did.
PAPERLESS_DOWNLOAD_ORIGINAL
                          OCR the originally uploaded file instead of
                           paperless' archived PDF ("true"/"false", default:
                           false). With "true", file types paperless only
                           converts to PDF (Office documents, e-mails) are
                           skipped as unsupported.

Tagging / workflow
-------------------
PAPERLESS_INPUT_TAG       Only process documents with this tag (default: all);
                           removed once processed so re-apply to OCR again
PAPERLESS_OUTPUT_TAG      Tag to apply after successful OCR (optional)
PAPERLESS_ERROR_TAG       Tag to apply if OCR fails (optional); the input
                           tag is removed too, so re-apply it to retry
PAPERLESS_MAX_CONTENT_BYTES
                          Largest content update to send, in bytes of the
                           JSON request (default: 0 = no limit). Longer text
                           is cut at a line break with a marker saying so,
                           and the full text is kept in OCR_CACHE_DIR/
                           truncated/<doc>.txt. 2500000 fits paperless'
                           default 2.5 MB limit (DATA_UPLOAD_MAX_MEMORY_SIZE)
PAPERLESS_TRUNCATED_TAG   Tag added to a document whose text was cut off
                           (optional); removed when a later OCR fits
PAPERLESS_PROCESSING_TAG  Temporary tag used while a document is being OCR'd
                           (default: paddle_processing)
PAPERLESS_PROCESSED_TAG   Tag used to mark docs as "already processed"
                           (default: paddle_processed). Set it to the same
                           value as PAPERLESS_OUTPUT_TAG to use one tag
PAPERLESS_USE_EMBEDDED_TEXT
                          Reuse the embedded text of born-digital PDF pages
                          instead of OCR'ing them, page by page ("true"/
                          "false", default: true). Scans are still OCR'd
PAPERLESS_SKIPPED_TAG     Tag for documents where every page had usable
                          embedded text, so content was left alone (default:
                          ocr_skipped). Re-apply the input tag to such a
                          document to force a full OCR
PAPERLESS_REPROCESS       Re-OCR documents that already have the tracking
                           tag ("true"/"false", default: false)
PAPERLESS_DRY_RUN         Log what would happen but don't write anything
                           ("true"/"false", default: false)
PAPERLESS_RECOVER_STALE_CLAIMS
                          At the start of every poll, release processing
                           tags left behind by an interrupted worker so the
                           document is retried ("true"/"false", default:
                           true). Assumes ONE worker per paperless instance.
PAPERLESS_MAX_RECOVERIES  Times a document's stale claim is released without
                           OCR progress in between before giving up: the
                           error tag is applied and the document leaves the
                           queue (default: 3)

Run behaviour
--------------
PAPERLESS_RUN_MODE          "daemon" (loop forever) or "oneshot" (run once
                             and exit; exit code 1 if the run failed).
                             Default: daemon
PAPERLESS_INTERVAL_SECONDS  Seconds between polling runs in daemon mode
                             (default: 3600). In webhook trigger mode this
                             is the fallback poll interval; 0 disables the
                             fallback (webhook-only), except that a run that
                             failed or left documents queued is retried
                             after an hour.
PAPERLESS_TRIGGER_MODE      What starts a run in daemon mode: "poll"
                             (timer only, default) or "webhook" (POST
                             /trigger on PAPERLESS_HEALTH_PORT starts a run
                             immediately, with the timer as a fallback)
PAPERLESS_WEBHOOK_TOKEN     Optional shared secret for POST /trigger. When
                             set, requests must send "Authorization: Bearer
                             <token>" or "X-Webhook-Token: <token>".
                             Required in webhook mode unless
                             PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED=true
PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED
                            Accept POST /trigger without a token
                             ("true"/"false", default: false)
PAPERLESS_WEBHOOK_COOLDOWN_SECONDS
                            Minimum seconds between the end of one run and
                             a webhook-triggered run (default: 60). Stops
                             the worker's own tag edits, which also fire
                             the paperless workflow, from causing a tight
                             retry loop. 0 disables the cooldown.
PAPERLESS_DELAY_SECONDS     Seconds to sleep between processing documents,
                             to avoid hammering the API (default: 1)
PAPERLESS_STARTUP_TIMEOUT   Seconds to wait for the paperless API to become
                             reachable before giving up (default: 60)
PAPERLESS_HEALTH_PORT       Port for the internal /health endpoint used by
                             the Docker HEALTHCHECK (default: 8080)
PAPERLESS_HEALTH_STALE_SECONDS
                            While a run is in progress, /health returns 503
                             if the worker has made no progress (no page
                             OCR'd, no API step finished) for this many
                             seconds (default: 1800). Idle time between
                             polls is always healthy. 0 disables the check.

OCR engine (PaddleOCR PP-OCRv6)
---------------------------------
OCR_LANG            PaddleOCR language code, e.g. en, ch, fr, de, japan, ru,
                     ar, ur, hi (default: en; ja/zh/ko are accepted as
                     aliases for japan/ch/korean). Languages the unified PP-OCRv6
                     model covers (Chinese, English, Japanese, Latin-script)
                     use PP-OCRv6 at OCR_TIER; any other language uses
                     PaddleOCR's PP-OCRv5 model for that script.
OCR_REC_MODEL       Optional explicit recognition model name, e.g.
                     arabic_PP-OCRv5_mobile_rec. Overrides OCR_LANG/OCR_TIER
                     model selection.
OCR_DET_MODEL       Optional explicit detection model name; only valid with
                     OCR_REC_MODEL (default: PP-OCRv6_<tier>_det for a v6
                     rec model, else PP-OCRv5_server_det)
OCR_TAG_MODELS      Optional per-document model choice by paperless tag:
                     comma-separated "tag=value" pairs, e.g.
                     "ppocr_ar=ar, ppocr_hi=devanagari_PP-OCRv5_mobile_rec".
                     A document queued by PAPERLESS_INPUT_TAG that also
                     carries one of these tags is OCR'd with that model
                     instead of the default above. value is a language code
                     (resolved like OCR_LANG), a recognition model name
                     ending in "_rec", or "rec_model:det_model". Model tags
                     are kept on the document after OCR. Two model tags
                     that resolve to different models are an error.
OCR_DPI           PDF render DPI — higher = better quality, slower
                     (default: 200)
OCR_TIER            Model tier: tiny | small | medium (default: small)
OCR_ENGINE          Inference backend: paddle | onnxruntime | openvino
                     (default: paddle). "onnxruntime" and "openvino" run
                     PaddleOCR's official ONNX models through ONNX Runtime,
                     "openvino" with Intel's OpenVINO provider (Intel CPU or
                     GPU). Both need the :latest-openvino image.
OCR_OPENVINO_DEVICE OpenVINO device for OCR_ENGINE=openvino: GPU (Intel
                     integrated/Arc GPU, needs /dev/dri), CPU, NPU, or e.g.
                     AUTO:GPU,CPU (default: GPU)
OCR_ENABLE_MKLDNN   Enable the oneDNN CPU backend ("true"/"false",
                     default: false — oneDNN can crash on some CPU/model
                     combinations)
OCR_THREADS         CPU threads PaddleOCR should use (default: 4)
OCR_DOC_ORIENTATION Classify and correct whole-page rotation (0/90/180/270)
                     before OCR ("true"/"false", default: true). Loads the
                     PP-LCNet_x1_0_doc_ori model.
OCR_DOC_UNWARPING   Straighten curved/warped pages (e.g. phone photos of
                     books) before OCR with the UVDoc model ("true"/"false",
                     default: true). Adds noticeable time per page and can
                     slightly degrade flat scans and digital PDFs.
OCR_PROGRESS_PERCENT
                    Log an INFO progress line (pages done, elapsed, ETA)
                     each time a multi-page PDF crosses this percentage
                     (default: 25 -> 25/50/75/100%). 0 disables it.
OCR_MAX_PAGE_PIXELS Largest page/image, in pixels, handed to PaddleOCR
                     (default: 50000000). Oversized PDF pages are rendered
                     at a lower DPI and oversized images are scaled down,
                     so one huge page can't exhaust memory. 0 disables it.
OCR_CACHE_DIR       Where PaddleOCR/PaddleX model weights are downloaded to
                     and cached (default: /app/.paddle_cache). Mount this
                     as a volume so models survive container restarts.
                     Extracted OCR text is also cached here (under
                     results/) before a paperless update, so a failed
                     update doesn't lose the OCR work, and per-page
                     checkpoints (*.pages) so an interrupted OCR resumes
                     at the next page instead of page 1 — see
                     docs/CONFIGURATION.md#troubleshooting.
OCR_RESULTS_CACHE_MAX_AGE_DAYS
                    Cached OCR text and checkpoints not used for this many
                     days are deleted after a run (default: 30), except those
                     of documents still queued. Reusing a cached result
                     resets its age. 0 keeps them forever.

AI OCR (vision LLM; see vision_llm.py and docs/CONFIGURATION.md)
-----------------------------------------------------------------
AI_OCR_PROVIDER     Enables AI OCR: ollama, litellm, openai-compatible,
                     openai, openrouter, huggingface, gemini, anthropic or
                     azure (ollama uses Ollama's native API)
                     (default: off). Documents carrying PAPERLESS_AI_INPUT_TAG
                     are transcribed by the model instead of PaddleOCR.
PAPERLESS_AI_INPUT_TAG
                    Tag that routes a document to the LLM (default:
                     to_ocr_ai). Removed once processed, like the input tag;
                     wins over the input tag and also re-OCRs documents
                     already marked processed
AI_OCR_MODEL        Model name, must accept images (required)
AI_OCR_TAG_MODELS   Extra AI tags that pick a different model on the same
                     backend: "tag=model, tag=model" (default: none), e.g.
                     to_ocr_ai_fast=qwen-3b,to_ocr_ai_hq=qwen-7b. Plain
                     PAPERLESS_AI_INPUT_TAG documents use AI_OCR_MODEL
AI_OCR_FALLBACK     Retry a page the LLM returned empty with PaddleOCR
                     (default: true)
AI_OCR_LOW_CONFIDENCE
                    0-1 (default: 0 = off). A PaddleOCR page (to_ocr) whose
                     average confidence is below this is re-read by the LLM
                     (AI_OCR_MODEL) and its answer used. Sends those pages of
                     to_ocr documents to the LLM server. If the LLM fails, the
                     PaddleOCR text is kept
AI_OCR_BASE_URL     Required for ollama/litellm/openai-compatible/azure; overrides
                     the default URL of the others
AI_OCR_API_KEY      Required for the hosted providers
AI_OCR_PROMPT       Transcription system prompt (default: built in)
AI_OCR_TIMEOUT      Seconds to wait for one page (default: 120)
AI_OCR_MAX_TOKENS   Answer length cap per page; a page that hits it fails
                     rather than saving a partial transcription (default: 4096)
AI_OCR_TEMPERATURE  0-2 (default: provider's; 0 for self-hosted presets)
AI_OCR_RETRIES      Retries for 429/5xx/dropped connections (default: 2)
AI_OCR_DPI          PDF render DPI for the LLM (default: 150)
AI_OCR_MAX_DIMENSION
                    Long edge in pixels of the JPEG sent; 0 = no scaling
                     (default: 2000)
AI_OCR_MAX_PAGES    Documents with more pages fail before any page is sent;
                     0 = no limit (default: 100)
AI_OCR_VERIFY_SSL   Verify the LLM server's TLS cert (default: true)
AI_OCR_NOTIFY_AFTER Seconds the LLM must stay unreachable before ONE note is posted on a
                    held AI document in Paperless (default: 120; 0 = never)
AI_OCR_STARTUP_CHECK Probe the LLM in the background at startup and log
                    "connected" / "NOT connected" until it answers (default: true)
AI_OCR_STARTUP_WAIT Seconds to hold the first scan so the startup check can answer first
                    (default: 60; 0 = don't wait). On timeout the scan runs anyway and
                    AI-tagged documents are held until the LLM answers
AI_OCR_NUM_CTX      Ollama only: context window per request, images need a
                     lot (default: 8192; 0 = the server's default)
AI_OCR_AZURE_API_VERSION
                    Azure only: api-version query parameter (default: 2024-10-21)

Logging
--------
LOG_LEVEL           Python logging level (default: INFO)
LOG_HEARTBEAT_SECONDS
                    Log a heartbeat line after this many seconds with no log
                    output; 0 = off (default: 3600)
TZ                  Time zone of log timestamps, which also show the UTC
                     offset (default: the container's, UTC unless the
                     Quadlet's Timezone=local or compose's TZ sets it)
"""

from __future__ import annotations

import contextlib
import contextvars
import fcntl
import hashlib
import hmac
import io
import itertools
import json
import logging
import math
import os
import re
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NoReturn
from urllib.parse import urlsplit

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageOps

import vision_llm

# ---------------------------------------------------------------------------
# Configuration (all via environment variables)
# ---------------------------------------------------------------------------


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
    OCR_DOC_ORIENTATION = _env_bool("OCR_DOC_ORIENTATION", True)
    OCR_DOC_UNWARPING = _env_bool("OCR_DOC_UNWARPING", True)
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

import pymupdf  # noqa: E402
from paddleocr import PaddleOCR  # noqa: E402  (import order: after cache env vars are set)

# Languages the unified PP-OCRv6 model covers (Chinese, English, Japanese and
# the Latin-script group). PaddleOCR keeps this list in a private module; it's
# pinned in requirements.txt, but fall back to the core set (and say so at
# startup) if a future release moves it. The fallback only means Latin-script
# languages other than English get PaddleOCR's v5 Latin model instead of v6.
try:
    from paddleocr._pipelines.ocr import _PPOCRV6_LANGS as PPOCRV6_LANGS  # noqa: E402
except ImportError:
    PPOCRV6_LANGS = frozenset({"ch", "chinese_cht", "en", "japan"})
    PPOCRV6_LANGS_FROM_PADDLEOCR = False
else:
    PPOCRV6_LANGS_FROM_PADDLEOCR = True

OCR_TIERS = ("tiny", "small", "medium")
# Detection model PaddleOCR itself pairs with every PP-OCRv5 recognition model.
PPOCRV5_DEFAULT_DET_MODEL = "PP-OCRv5_server_det"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
class OffsetFormatter(logging.Formatter):
    """Log timestamps in local time (``TZ``) with the UTC offset, e.g.
    ``2026-12-14 06:57:01,123 -0500``, so a line is unambiguous next to
    journald's or paperless' own timestamps whatever zone each uses."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: N802
        ct = self.converter(record.created)
        return f"{time.strftime('%Y-%m-%d %H:%M:%S', ct)},{int(record.msecs):03d} {time.strftime('%z', ct)}"


class LogActivity(logging.Filter):
    """Remembers when a log line was last written, for the log heartbeat.

    Attached to the root handlers, so lines from any logger count. It never
    drops a record.
    """

    def __init__(self, clock=time.monotonic) -> None:
        super().__init__()
        self._clock = clock
        self._last = clock()

    def filter(self, record: logging.LogRecord) -> bool:
        self._last = self._clock()
        return True

    def quiet_for(self) -> float:
        """Seconds since the last log line."""
        return self._clock() - self._last


LOG_ACTIVITY = LogActivity()

logging.basicConfig(level=getattr(logging, Config.LOG_LEVEL, logging.INFO))
for _handler in logging.getLogger().handlers:
    _handler.setFormatter(OffsetFormatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    _handler.addFilter(LOG_ACTIVITY)
logger = logging.getLogger("paperless-paddle-ocr")

# Name of the paperless user the worker thread is acting for ("" = single-user mode).
# A ContextVar, not a global: probe and health threads start with the default, so
# their lines (which name the user themselves where it matters) aren't mislabelled.
LOG_USER: contextvars.ContextVar[str] = contextvars.ContextVar("log_user", default="")


class UserPrefixFilter(logging.Filter):
    """Prefix log messages with ``[user]`` while a named user's documents are processed."""

    def filter(self, record: logging.LogRecord) -> bool:
        user = LOG_USER.get()
        if user:
            record.msg = f"[{user}] {record.msg}"
        return True


logger.addFilter(UserPrefixFilter())

OCR_MIME_TYPES = {
    "application/pdf",
    "image/jpeg",
    "image/png",
    "image/tiff",
    "image/bmp",
    "image/webp",
}

HTTP_CONNECT_TIMEOUT = 10.0


class TimeoutSession(requests.Session):
    """A requests.Session that applies a default timeout to every request.

    requests has no session-wide timeout setting, so any call made without
    an explicit ``timeout=`` can block forever on a stalled server. Callers
    can still pass their own ``timeout=`` to override the default.
    """

    def __init__(self, timeout: float | tuple[float, float]) -> None:
        super().__init__()
        self.default_timeout = timeout

    def request(self, method, url, *args, **kwargs):
        kwargs.setdefault("timeout", self.default_timeout)
        return super().request(method, url, *args, **kwargs)

    def rebuild_method(self, prepared_request, response):
        """Refuse a redirect that would turn a write into a no-op.

        After a 301/302/303 requests drops the body, and mostly switches to
        GET. paperless answers that empty request with 200, so the update
        looked saved and the cached OCR text was deleted. 307/308 keep the
        method and the body and are still followed.
        """
        if prepared_request.method not in ("GET", "HEAD", "OPTIONS") and response.status_code in (
            301,
            302,
            303,
        ):
            raise UnexpectedResponseError(
                f"{prepared_request.method} {response.url} was redirected (HTTP {response.status_code} -> "
                f"{response.headers.get('Location', '?')}) and nothing was written; set PAPERLESS_BASE_URL "
                "to the final address"
            )
        super().rebuild_method(prepared_request, response)


SESSION = TimeoutSession((HTTP_CONNECT_TIMEOUT, Config.PAPERLESS_HTTP_TIMEOUT))
SESSION.verify = Config.PAPERLESS_VERIFY_SSL
SESSION.headers.update(
    {
        "Authorization": f"Token {Config.PAPERLESS_API_TOKEN}",
        "Content-Type": "application/json",
    }
)

_TAG_ID_CACHE: dict[str, int] = {}


class UnexpectedResponseError(requests.RequestException):
    """paperless answered 2xx with a body that isn't what the API returns.

    Usually a reverse proxy, SSO login page or captive portal in front of
    paperless. It subclasses RequestException so every caller treats it like
    any other failed API call: log it and write nothing, rather than act on
    data it misread (e.g. PATCH a tag list that dropped the user's tags).
    """


class PaperlessAuthError(RuntimeError):
    """Paperless is up but rejected the current user's token (401/403)."""


class AIBackendUnavailableError(RuntimeError):
    """The vision LLM can't be reached; AI documents wait, everything else carries on."""


class AIModelUnavailableError(RuntimeError):
    """One AI_OCR_TAG_MODELS model can't be used; the backend and other models may be fine."""

    def __init__(self, model: str, tags: str, detail: str) -> None:
        super().__init__(f"AI OCR model {model!r} unavailable: {detail}")
        self.model = model
        self.tags = tags


class OCREngineUnavailableError(RuntimeError):
    """The OCR engine couldn't be built (model download failed, bad backend).

    That says nothing about the document, so the run stops with every
    document still queued instead of error-tagging the whole queue.
    """


class ImageTooLargeError(ValueError):
    """An image file is over Pillow's decompression-bomb limit.

    Pillow refuses to open images above 2 x Image.MAX_IMAGE_PIXELS (about
    179 MP) at all, so OCR_MAX_PAGE_PIXELS never gets the chance to scale
    them down. The document fails with the error tag.
    """


class AIPageLimitError(ValueError):
    """A document has more pages than AI_OCR_MAX_PAGES (each page is a paid or slow LLM call)."""


class ShutdownRequested(BaseException):
    """SIGTERM/SIGINT arrived; unwind to main() and exit cleanly.

    A BaseException so the per-document ``except Exception`` handlers can't
    swallow it and record a shutdown as an OCR failure.
    """


# Set by the SIGTERM/SIGINT handler (see install_signal_handlers). Checked
# between pages, documents and waits so `podman stop` ends the worker at a
# safe point instead of being SIGKILLed mid-document.
SHUTDOWN = threading.Event()


def _interruptible_sleep(seconds: float) -> None:
    """Sleep up to ``seconds``; raise ShutdownRequested if asked to stop."""
    if SHUTDOWN.wait(max(0.0, seconds)):
        raise ShutdownRequested


# ---------------------------------------------------------------------------
# Liveness heartbeat (read by the /health endpoint)
# ---------------------------------------------------------------------------
class Heartbeat:
    """Thread-safe record of whether the worker is still making progress.

    The main loop marks itself busy for the duration of a run and idle while
    it sleeps between polls. While busy, every unit of forward progress (a
    page OCR'd, an API step finished) calls ``beat()``. The /health handler
    then reports unhealthy only if a busy worker has gone quiet for longer
    than ``stale_after`` seconds -- i.e. it is hung, not merely slow.
    """

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._busy = False
        self._last_beat = clock()

    def beat(self) -> None:
        """Record forward progress."""
        with self._lock:
            self._last_beat = self._clock()

    def set_busy(self, busy: bool) -> None:
        """Mark the start (True) or end (False) of a run; also counts as a beat."""
        with self._lock:
            self._busy = busy
            self._last_beat = self._clock()

    def status(self, stale_after: float) -> tuple[bool, str]:
        """Return (healthy, detail) for a staleness threshold in seconds (<=0 disables)."""
        with self._lock:
            busy, last_beat = self._busy, self._last_beat
        if not busy:
            return True, "idle"
        idle_for = self._clock() - last_beat
        if stale_after > 0 and idle_for > stale_after:
            return False, f"no progress for {idle_for:.0f}s (threshold {stale_after:.0f}s)"
        return True, f"busy, last progress {idle_for:.0f}s ago"


HEARTBEAT = Heartbeat()


# ---------------------------------------------------------------------------
# OCR progress logging (GitHub issue #29)
# ---------------------------------------------------------------------------
def _format_duration(seconds: float) -> str:
    """Format seconds compactly, e.g. 42s, 3m05s, 2h07m09s."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class ProgressTracker:
    """Log INFO progress lines at fixed percentage milestones of a multi-page OCR.

    With ``percent=25`` a line is logged as the document crosses 25, 50, 75
    and 100% of its pages. Each line shows pages done/total, elapsed time and
    an ETA computed from the running average time per page -- a liveness
    signal rather than a precise estimate. If one page crosses several
    milestones at once (short documents) only one line is logged. Tracking
    is disabled when ``percent`` <= 0 or the document has fewer than two
    pages, since there is nothing to report part-way through.

    ``resumed_pages`` is how many pages a checkpoint already supplied; they
    don't count toward the ETA (they took no time in this run), and
    milestones they already passed aren't logged again.
    """

    def __init__(
        self,
        doc_id: int | None,
        total_pages: int,
        percent: int,
        clock=time.monotonic,
        resumed_pages: int = 0,
        detail: Callable[[], str] | None = None,
    ) -> None:
        self.detail = detail  # extra text for each line, e.g. the AI model and tokens so far
        self.doc_id = doc_id
        self.total_pages = total_pages
        self.percent = min(percent, 100)
        self.resumed_pages = resumed_pages
        self._clock = clock
        self._start = clock()
        self._next_milestone = float(self.percent)
        if self.enabled and resumed_pages > 0:
            resumed_pct = resumed_pages * 100 / total_pages
            while self._next_milestone <= resumed_pct:
                self._next_milestone += self.percent

    @property
    def enabled(self) -> bool:
        return self.percent > 0 and self.total_pages >= 2

    def page_done(self, pages_done: int) -> None:
        """Report that ``pages_done`` pages have been OCR'd so far."""
        if not self.enabled:
            return
        done_pct = pages_done * 100 / self.total_pages
        if done_pct < self._next_milestone:
            return
        while self._next_milestone <= done_pct:
            self._next_milestone += self.percent

        elapsed = self._clock() - self._start
        done_this_run = pages_done - self.resumed_pages
        remaining = elapsed / done_this_run * (self.total_pages - pages_done) if done_this_run > 0 else 0.0
        logger.info(
            "[DOC:%s] OCR progress: %d/%d pages (%d%%), elapsed %s, ETA %s%s",
            self.doc_id,
            pages_done,
            self.total_pages,
            int(done_pct),
            _format_duration(elapsed),
            _format_duration(remaining),
            self.detail() if self.detail else "",
        )


# ---------------------------------------------------------------------------
# PaddleOCR engine (lazy singleton)
# ---------------------------------------------------------------------------
# Resolved PaddleOCR model-selection kwargs: either {"lang": ...} alone, or
# both text_detection_model_name and text_recognition_model_name.
ModelKwargs = dict[str, str]
ModelKey = tuple[tuple[str, str], ...]

# One engine per distinct model choice, built on first use (or at startup by
# preload_custom_ocr_engine()) and kept for the life of the process.
_OCR_ENGINES: dict[ModelKey, PaddleOCR] = {}


class ModelTagConflictError(ValueError):
    """A document carries OCR_TAG_MODELS tags that pick different models."""

    def __init__(self, tags: list[str]) -> None:
        super().__init__(f"model tags pick different models: {', '.join(tags)}")
        self.tags = tags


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
    if lang in PPOCRV6_LANGS:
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
    return _resolve_model_kwargs(_normalize_ocr_lang(value), None, None)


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
    return Config.OCR_REC_MODEL is None and Config.OCR_LANG in PPOCRV6_LANGS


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


def select_model_for_doc(tag_ids: list[int]) -> tuple[ModelKwargs | None, list[str]]:
    """Pick the model for a document from its OCR_TAG_MODELS tags.

    Returns ``(model_kwargs, matched_tag_names)``; ``model_kwargs`` is None
    when the document has no model tag, meaning the default model. Several
    tags that resolve to the same model are fine; tags that resolve to
    different models raise ModelTagConflictError rather than guessing.
    """
    tag_models = get_tag_models()
    if not tag_models:
        return None, []
    doc_tags = set(tag_ids)
    matched = [name for name in tag_models if get_or_create_tag_id(name) in doc_tags]
    if not matched:
        return None, []
    if len({_model_key(tag_models[name]) for name in matched}) > 1:
        raise ModelTagConflictError(matched)
    return tag_models[matched[0]], matched


def get_ocr_engine(model_kwargs: ModelKwargs | None = None) -> PaddleOCR:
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
        engine = PaddleOCR(**kwargs)
        _OCR_ENGINES[key] = engine
    return engine


def ocr_engine_error(model_kwargs: ModelKwargs | None = None) -> Exception | None:
    """OCR a small test image; None if the engine works, else why it doesn't.

    Asked after a document failed, to tell a bad document from a dead
    runtime. A failing engine is rebuilt and tried once more, so a document
    that breaks the GPU context gets the error tag instead of blocking the
    queue on every run.
    """
    image = Image.new("RGB", (320, 64), "white")
    ImageDraw.Draw(image).text((10, 20), "OCR engine test 123", fill="black")
    error: Exception | None = None
    for _attempt in range(2):
        try:
            ocr_image(get_ocr_engine(model_kwargs), image)
            return None
        except Exception as exc:  # noqa: BLE001 - whatever it raises, it doesn't work
            error = exc
            _OCR_ENGINES.pop(_model_key(model_kwargs or resolve_ocr_model_kwargs()), None)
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


# PIL modes holding more than 8 bits per channel; scaled down to 8-bit "L".
# ---------------------------------------------------------------------------
# AI (vision LLM) OCR
# ---------------------------------------------------------------------------
def ai_enabled() -> bool:
    """AI OCR is on when AI_OCR_PROVIDER is set."""
    return bool(Config.AI_OCR_PROVIDER)


def ai_tag_name() -> str | None:
    """The tag that routes a document to the vision LLM, or None when AI OCR is off.

    Every AI-related branch keys off this, so with AI OCR off the worker
    behaves exactly as before.
    """
    return Config.PAPERLESS_AI_INPUT_TAG if ai_enabled() else None


def resolve_ai_tag_id() -> int | None:
    """The AI tag's paperless ID (created if missing); None when AI OCR is off."""
    ai_tag = ai_tag_name()
    return get_or_create_tag_id(ai_tag) if ai_tag else None


def parse_ai_tag_models(raw: str) -> dict[str, str]:
    """Parse AI_OCR_TAG_MODELS ("tag=model, tag=model") into {tag name: model}.

    Tag names must be unique case-insensitively (paperless matches names with
    ``name__iexact``). Raises ValueError describing the bad entry.
    """
    mapping: dict[str, str] = {}
    seen: set[str] = set()
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        tag, sep, model = entry.partition("=")
        tag, model = tag.strip(), model.strip()
        if not sep or not tag or not model:
            raise ValueError(f"AI_OCR_TAG_MODELS entry {entry!r} must look like 'tag=model'.")
        if tag.lower() in seen:
            raise ValueError(f"AI_OCR_TAG_MODELS lists tag {tag!r} more than once.")
        seen.add(tag.lower())
        mapping[tag] = model
    return mapping


def ai_tag_models() -> dict[str, str]:
    """Routed AI tag -> model name (empty when AI OCR is off or none are set)."""
    return parse_ai_tag_models(Config.AI_OCR_TAG_MODELS) if ai_enabled() else {}


def ai_tag_names() -> list[str]:
    """Every tag that sends a document to the LLM: the AI tag, then the routed ones."""
    base = ai_tag_name()
    return [base, *ai_tag_models()] if base else []


def resolve_ai_tag_ids() -> set[int]:
    """Paperless IDs of every AI tag (created if missing); empty when AI OCR is off."""
    return {i for i in (get_or_create_tag_id(name) for name in ai_tag_names()) if i}


class AITagConflictError(ValueError):
    """A document carries AI tags that pick different models."""

    def __init__(self, tags: list[str]) -> None:
        super().__init__(f"AI tags pick different models: {', '.join(tags)}")
        self.tags = tags


def select_ai_model_for_doc(tag_ids: list[int]) -> tuple[str | None, list[str]]:
    """Pick the LLM model for a document from its routed AI tags.

    Returns ``(model, matched_tag_names)``; ``model`` is None when only the
    plain AI tag matched (use AI_OCR_MODEL). Routed tags that name different
    models raise AITagConflictError rather than guessing.
    """
    routed = ai_tag_models()
    doc_tags = set(tag_ids)
    matched = [name for name in routed if get_or_create_tag_id(name) in doc_tags]
    if not matched:
        return None, []
    if len({routed[name] for name in matched}) > 1:
        raise AITagConflictError(matched)
    return routed[matched[0]], matched


def input_tag_names() -> list[str | None]:
    """Tags that queue a document: the input tag, plus the AI tags when AI OCR is on."""
    return [Config.PAPERLESS_INPUT_TAG, *ai_tag_names()]


def ai_api_key(user: PaperlessUser | None = None) -> str | None:
    """The LLM key for ``user`` (default: the current one): their own, else the shared one."""
    user = user or CURRENT_USER
    return (user.ai_key if user else None) or Config.AI_OCR_API_KEY


def ai_settings(user: PaperlessUser | None = None, model: str | None = None) -> vision_llm.VisionLLMSettings:
    """Vision-LLM settings from the environment (validated at startup).

    ``model`` overrides AI_OCR_MODEL for a document routed by AI_OCR_TAG_MODELS.
    """
    return vision_llm.build_settings(
        Config.AI_OCR_PROVIDER,
        Config.AI_OCR_BASE_URL,
        model or Config.AI_OCR_MODEL,
        ai_api_key(user),
        temperature=Config.AI_OCR_TEMPERATURE,
        prompt=Config.AI_OCR_PROMPT,
        timeout=Config.AI_OCR_TIMEOUT,
        max_tokens=Config.AI_OCR_MAX_TOKENS,
        retries=Config.AI_OCR_RETRIES,
        verify_ssl=Config.AI_OCR_VERIFY_SSL,
        max_dimension=Config.AI_OCR_MAX_DIMENSION,
        num_ctx=Config.AI_OCR_NUM_CTX,
        api_version=Config.AI_OCR_AZURE_API_VERSION,
    )


_AI_CLIENT: vision_llm.VisionLLMClient | None = None
_AI_MODEL_CLIENTS: dict[str, vision_llm.VisionLLMClient] = {}


def get_ai_client(model: str | None = None) -> vision_llm.VisionLLMClient:
    """The shared vision-LLM client for ``model`` (default: AI_OCR_MODEL).

    Its session is separate from SESSION on purpose: SESSION carries the
    paperless API token, which must never be sent to an LLM provider.
    """
    global _AI_CLIENT
    if model and model != Config.AI_OCR_MODEL:
        if model not in _AI_MODEL_CLIENTS:
            _AI_MODEL_CLIENTS[model] = vision_llm.VisionLLMClient(
                ai_settings(model=model), sleep=_interruptible_sleep
            )
        return _AI_MODEL_CLIENTS[model]
    if _AI_CLIENT is None:
        _AI_CLIENT = vision_llm.VisionLLMClient(ai_settings(), sleep=_interruptible_sleep)
    return _AI_CLIENT


def confirm_llm_answers(doc_id: int, model: str | None, timeout: vision_llm.LLMTimeoutError) -> None:
    """After a page timed out, check that the LLM still answers a blank page.

    If it does, the page was too slow and the document fails as before. If it
    doesn't, the server hangs: raise LLMUnavailableError so the documents
    are held rather than error-tagged one timeout at a time.
    """
    logger.warning("[DOC:%s] %s; checking whether the LLM still answers", doc_id, timeout)
    HEARTBEAT.beat()
    client = get_ai_client(model)
    try:
        _call_until_shutdown(client.probe)
    except (vision_llm.LLMTimeoutError, vision_llm.LLMUnavailableError) as exc:
        raise vision_llm.LLMUnavailableError(
            f"{timeout}; a blank test page failed too: {exc}", model_specific=True
        ) from exc
    except vision_llm.LLMError:
        pass  # it answered, just not usefully
    finally:
        HEARTBEAT.beat()


def describe_ai_backend(model: str | None = None) -> str:
    settings = ai_settings(model=model)
    return f"{settings.provider} / {settings.model} @ {settings.host}"


AI_PROBE_MAX_DELAY = 60.0


def ai_outage_marker(name: str = "") -> Path:
    """File recording that the current outage's note was posted for user ``name``."""
    return Config.OCR_CACHE_DIR / f"ai-outage-noted{'-' + name.lower() if name else ''}"


class AIHealth:
    """Thread-safe record of whether the vision LLM is reachable.

    Tracks one outage at a time: ``down_since`` is when it started and
    ``notified`` that its single Paperless note has been posted. Both reset
    when the backend answers again.

    With a ``marker`` path the "note posted" flag also lives on disk, so a
    container restart during a long outage doesn't post the note again on
    every start. The marker is removed once the backend answers.
    """

    def __init__(self, marker: Path | None = None) -> None:
        self._lock = threading.Lock()
        self.down_since: float | None = None
        self.notified = False
        self.marker = marker

    def _marker_exists(self) -> bool:
        return self.marker is not None and self.marker.exists()

    def _set_marker(self, on: bool) -> None:
        if self.marker is None:
            return
        try:
            if on:
                self.marker.touch()
            else:
                self.marker.unlink(missing_ok=True)
        except OSError as exc:  # best effort: worst case one extra note after a restart
            logger.warning("AI OCR: couldn't %s %s: %s", "write" if on else "remove", self.marker, exc)

    @property
    def down(self) -> bool:
        return self.down_since is not None

    def mark_down(self) -> None:
        with self._lock:
            if self.down_since is None:
                self.down_since = time.monotonic()

    def mark_up(self) -> None:
        with self._lock:
            if self.down_since is not None:
                logger.info("AI OCR: backend is reachable again; AI-tagged documents resume.")
            self.down_since = None
            self.notified = False
            if self._marker_exists():
                self._set_marker(False)

    def outage_seconds(self) -> float:
        with self._lock:
            return 0.0 if self.down_since is None else time.monotonic() - self.down_since

    def claim_notice(self) -> bool:
        """True exactly once per outage, after it has lasted AI_OCR_NOTIFY_AFTER seconds.

        The caller posts the note and then calls ``confirm_notice`` (or
        ``release_notice`` if posting failed).
        """
        with self._lock:
            after = Config.AI_OCR_NOTIFY_AFTER
            if self.down_since is None or self.notified or not after:
                return False
            if self._marker_exists():  # posted before a restart, same outage
                self.notified = True
                return False
            if time.monotonic() - self.down_since < after:
                return False
            self.notified = True
            return True

    def confirm_notice(self) -> None:
        """Record on disk that this outage's note was posted.

        Written only after the POST succeeded: a marker written first and a
        restart before the POST finished would suppress the note for the
        whole outage, so nobody would ever be told.
        """
        with self._lock:
            self._set_marker(True)

    def release_notice(self) -> None:
        """Allow another attempt when posting the note failed."""
        with self._lock:
            self.notified = False
            self._set_marker(False)


class HealthGroup:
    """Fans one probe result out to every user sharing the same LLM key."""

    def __init__(self, healths: list[AIHealth]) -> None:
        self.healths = healths

    def mark_down(self) -> None:
        for health in self.healths:
            health.mark_down()

    def mark_up(self) -> None:
        for health in self.healths:
            health.mark_up()


AI_HEALTH = AIHealth(ai_outage_marker())

# Outage state per (user, AI_OCR_TAG_MODELS model), see ai_model_health().
_MODEL_HEALTH: dict[tuple[str, str], AIHealth] = {}


def ai_model_health(model: str) -> AIHealth:
    """Outage state of one routed AI model for the current user.

    A routed model the server doesn't know (or that takes no images) is a
    problem with that model only. Tracking it apart from AI_HEALTH keeps it
    from holding the documents of every other AI tag, and gives it its own
    one-time outage note.
    """
    name = CURRENT_USER.name if CURRENT_USER else ""
    key = (name.lower(), model)
    if key not in _MODEL_HEALTH:
        digest = hashlib.sha256(model.encode()).hexdigest()[:8]
        _MODEL_HEALTH[key] = AIHealth(
            ai_outage_marker(f"{name}-model-{digest}" if name else f"model-{digest}")
        )
    return _MODEL_HEALTH[key]


@dataclass
class PaperlessUser:
    """One paperless account the worker OCRs documents for."""

    name: str  # "" in single-user mode
    token: str
    ai_key: str | None = None  # own LLM key; None = the shared AI_OCR_API_KEY
    health: AIHealth = field(default_factory=AIHealth)

    @property
    def label(self) -> str:
        return self.name or "default"


USERS: list[PaperlessUser] = []
CURRENT_USER: PaperlessUser | None = None
_USER_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


def build_users(environ: Mapping[str, str] | None = None) -> tuple[list[PaperlessUser], list[str]]:
    """Users from PAPERLESS_USERS (or the single PAPERLESS_API_TOKEN) plus config errors.

    Without PAPERLESS_USERS this is exactly the old single-token setup.
    Tokens and keys are read from ``PAPERLESS_API_TOKEN_<NAME>`` and
    ``AI_OCR_API_KEY_<NAME>`` (name upper-cased).
    """
    env = os.environ if environ is None else environ
    raw = env.get("PAPERLESS_USERS", "").strip()
    if not raw:
        stray = sorted(
            k for k in env if k.startswith(("PAPERLESS_API_TOKEN_", "AI_OCR_API_KEY_")) and env[k].strip()
        )
        stray_errors = [
            f"{k} is set but PAPERLESS_USERS isn't; list the user there to enable multi-user mode."
            for k in stray
        ]
        token = env.get("PAPERLESS_API_TOKEN", "").strip()
        return ([PaperlessUser("", token, None, AI_HEALTH)] if token else []), stray_errors

    errors: list[str] = []
    if env.get("PAPERLESS_API_TOKEN", "").strip():
        errors.append("Set either PAPERLESS_USERS or PAPERLESS_API_TOKEN, not both.")
    names = [n.strip() for n in raw.split(",") if n.strip()]
    seen: set[str] = set()
    users: list[PaperlessUser] = []
    for name in names:
        if not _USER_NAME_RE.match(name):
            errors.append(f"PAPERLESS_USERS: {name!r} may only contain letters, digits and underscores.")
            continue
        if name.upper() in seen:
            errors.append(f"PAPERLESS_USERS lists {name!r} more than once (names are case-insensitive).")
            continue
        seen.add(name.upper())
        token = env.get(f"PAPERLESS_API_TOKEN_{name.upper()}", "").strip()
        if not token:
            errors.append(f"PAPERLESS_API_TOKEN_{name.upper()} is required for user {name!r}.")
            continue
        users.append(
            PaperlessUser(
                name,
                token,
                env.get(f"AI_OCR_API_KEY_{name.upper()}", "").strip() or None,
                AIHealth(ai_outage_marker(name)),
            )
        )
    for key in sorted(env):
        for prefix in ("PAPERLESS_API_TOKEN_", "AI_OCR_API_KEY_"):
            if key.startswith(prefix) and env[key].strip() and key[len(prefix) :] not in seen:
                errors.append(f"{key} is set but {key[len(prefix) :]} isn't in PAPERLESS_USERS (typo?).")
    if not users and not errors:
        errors.append("PAPERLESS_USERS is set but lists no users.")
    return users, errors


def use_user(user: PaperlessUser) -> None:
    """Make ``user`` the account every paperless call and LLM call acts as.

    Swaps the SESSION token and clears everything that depends on who is
    asking: tag IDs (a different account may see different tags), the cached
    LLM client (own key) and the AI outage state.
    """
    global CURRENT_USER, AI_HEALTH, _AI_CLIENT
    CURRENT_USER = user
    LOG_USER.set(user.name)
    AI_HEALTH = user.health
    _AI_CLIENT = None
    _AI_MODEL_CLIENTS.clear()
    SESSION.headers["Authorization"] = f"Token {user.token}"
    _TAG_ID_CACHE.clear()


def notify_ai_down(
    doc_id: int, health: AIHealth | None = None, model: str | None = None, tags: str = ""
) -> None:
    """Post the one-time "AI backend unreachable" note on a held AI document.

    ``model`` (with its ``health`` and ``tags``) is set when only one
    AI_OCR_TAG_MODELS model is unusable rather than the whole backend.
    Paperless has no general notification API; a document note is the one
    user-visible message the REST API can create. Failure to post is logged
    and retried on the next run, never raised.
    """
    health = health or AI_HEALTH
    user = f", user {CURRENT_USER.name}" if CURRENT_USER and CURRENT_USER.name else ""
    minutes = max(1, round(health.outage_seconds() / 60))
    if model is None:
        regular = f"'{Config.PAPERLESS_INPUT_TAG}'" if Config.PAPERLESS_INPUT_TAG else "other"
        note = (
            f"paperless-paddle-ocr: cannot reach the AI OCR backend ({describe_ai_backend()}{user}) "
            f"for {minutes}+ minute(s). Documents tagged "
            f"{', '.join(repr(n) for n in ai_tag_names())} are on hold and stay tagged; {regular} documents are processed normally. "
            "The worker tests the backend again at the start of every run, but please check the AI "
            "server manually. This note is posted once per outage."
        )
    else:
        note = (
            f"paperless-paddle-ocr: cannot use the AI OCR model {model!r} ({describe_ai_backend(model)}{user}) "
            f"for {minutes}+ minute(s). Documents tagged {tags!r} are on hold and stay tagged; other "
            "documents, including other AI tags, are processed normally. The worker tries one of them "
            "again on every run, but please check that the AI server has this model and that it "
            "accepts images (AI_OCR_TAG_MODELS). This note is posted once per outage."
        )
    try:
        resp = SESSION.post(
            f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/notes/",
            json={"note": note},
            timeout=Config.PAPERLESS_HTTP_TIMEOUT,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        health.release_notice()
        logger.warning("AI OCR: couldn't post the outage note on document %s: %s", doc_id, exc)
        return
    health.confirm_notice()
    logger.warning("AI OCR: posted an outage note on document %s.", doc_id)


def ai_gate(docs: list[dict]) -> bool:
    """Decide whether AI documents may be processed this run; True = go ahead.

    While the backend is marked down, probe it once per run. Still down:
    post the single outage note (once it has lasted AI_OCR_NOTIFY_AFTER) on
    the first held document and hold every AI document for this run.
    """
    if not AI_HEALTH.down:
        return True
    try:
        vision_llm.VisionLLMClient(ai_settings(), sleep=_interruptible_sleep).probe()
    except vision_llm.LLMError as exc:
        logger.warning("AI OCR: backend still unreachable (%s); holding AI-tagged documents this run.", exc)
        if docs and AI_HEALTH.claim_notice() and not Config.PAPERLESS_DRY_RUN:
            notify_ai_down(docs[0]["id"])
        return False
    AI_HEALTH.mark_up()
    return True


def probe_ai_backend(
    client: vision_llm.VisionLLMClient | None = None,
    health: AIHealth | HealthGroup | None = None,
    label: str = "",
) -> bool:
    """Probe the vision LLM until it answers or the worker stops; True once connected.

    Retries forever with a 5s -> 60s backoff, logging every outcome. It never
    blocks or fails the worker: documents tagged for AI OCR simply stay queued
    while the backend is down (see process_document).
    """
    client = client or vision_llm.VisionLLMClient(ai_settings(), sleep=_interruptible_sleep)
    health = health or AI_HEALTH
    backend = describe_ai_backend() + (f" (user {label})" if label else "")
    delay = 5.0
    attempt = 0
    while not SHUTDOWN.is_set():
        attempt += 1
        try:
            took = client.probe()
        except ShutdownRequested:
            return False
        except vision_llm.LLMError as exc:
            health.mark_down()
            kind = (
                "unreachable" if isinstance(exc, vision_llm.LLMUnavailableError) else "rejected the test page"
            )
            logger.warning(
                "AI OCR: NOT connected to %s (%s, attempt %d): %s. Retrying in %gs; AI-tagged documents wait.",
                backend,
                kind,
                attempt,
                exc,
                delay,
            )
            if SHUTDOWN.wait(delay):
                return False
            delay = min(delay * 2, AI_PROBE_MAX_DELAY)
            continue
        health.mark_up()
        logger.info("AI OCR: connected to %s (test page answered in %.1fs)", backend, took)
        return True
    return False


def start_ai_probe(users: list[PaperlessUser] | None = None) -> list[threading.Thread]:
    """Probe the LLM in daemon threads, when AI OCR and its startup check are on.

    One probe per distinct effective key, not per user: users sharing
    AI_OCR_API_KEY would otherwise each send an identical (possibly billed)
    test page on every restart. The result is applied to each of them.
    """
    if not (ai_enabled() and Config.AI_OCR_STARTUP_CHECK):
        return []
    groups: dict[str | None, list[PaperlessUser]] = {}
    for user in users or USERS or [CURRENT_USER or PaperlessUser("", "", None, AI_HEALTH)]:
        groups.setdefault(ai_api_key(user), []).append(user)
    threads = []
    for members in groups.values():
        client = vision_llm.VisionLLMClient(ai_settings(members[0]), sleep=_interruptible_sleep)
        label = ", ".join(u.name for u in members if u.name)
        thread = threading.Thread(
            target=probe_ai_backend,
            args=(client, HealthGroup([u.health for u in members]), label),
            name=f"ai-probe-{members[0].label}",
            daemon=True,
        )
        thread.start()
        threads.append(thread)
    return threads


def wait_for_ai_probe(threads: list[threading.Thread], timeout: float | None = None) -> bool:
    """Hold the first scan until the startup probes finish or ``timeout`` runs out.

    ``timeout`` defaults to AI_OCR_STARTUP_WAIT. Returns True when every probe
    connected (or none was started), False on timeout or shutdown. A timeout is
    not an error: the scan proceeds, AI-tagged documents are held while the
    backend is down, and plain OCR documents are processed as usual.
    """
    wait = Config.AI_OCR_STARTUP_WAIT if timeout is None else timeout
    if not threads or wait <= 0:
        return True
    logger.info("AI OCR: waiting up to %gs for the LLM before the first scan...", wait)
    deadline = time.monotonic() + wait
    for thread in threads:
        while thread.is_alive() and not SHUTDOWN.is_set():
            left = deadline - time.monotonic()
            if left <= 0:
                logger.warning(
                    "AI OCR: LLM did not answer within %gs; starting the first scan anyway "
                    "(AI-tagged documents are held until it does).",
                    wait,
                )
                return False
            thread.join(min(left, 0.5))
    return not SHUTDOWN.is_set()


@dataclass
class AIDocStats:
    """What one document cost on the LLM during this run (resumed pages excluded)."""

    model: str = ""
    tag: str = ""  # the AI tag(s) that queued the document
    pages: int = 0  # pages sent to the LLM
    seconds: float = 0.0  # time spent waiting on the LLM
    scan_seconds: float = 0.0  # the whole scan: rendering pages plus the LLM and any fallback
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_reported: bool = False  # the backend sent usage numbers at least once
    fallback_pages: int = 0  # empty LLM pages retried with PaddleOCR
    fallback_found: int = 0  # ...of which PaddleOCR found text
    fallback_seconds: float = 0.0
    upgraded_pages: int = 0  # low-confidence PaddleOCR pages replaced by the LLM's text

    def describe(self) -> str:
        """One log line: pages, time, tokens and fallbacks."""
        per_page = f", {self.seconds / self.pages:.1f}s/page" if self.pages else ""
        tokens = f"{self.tokens_in:,}/{self.tokens_out:,}" if self.tokens_reported else "not reported"
        scan = f"scan {self.scan_seconds:.1f}s (LLM {self.seconds:.1f}s{per_page})"
        via = f"{self.model} (tag {self.tag})" if self.tag else self.model
        line = f"{self.pages} page(s) via {via}, {scan}, tokens in/out {tokens}"
        if self.fallback_pages:
            line += (
                f"; {self.fallback_pages} empty page(s) retried with PaddleOCR "
                f"({self.fallback_found} had text)"
            )
        return line


@dataclass
class RunStats:
    """Counters for one polling run, logged by ``log_run_summary``."""

    started: float = field(default_factory=time.monotonic)
    docs_found: int = 0  # queued documents the run's listings returned
    docs_paddle: int = 0
    docs_ai: int = 0
    docs_cached: int = 0  # finished from a cached result of an earlier failed update
    docs_skipped: int = 0  # every page had embedded text, so no OCR
    docs_failed: int = 0
    docs_held: int = 0  # AI documents left queued because the LLM was unreachable
    docs_retry: int = 0  # left queued by an error (download, claim, update...); a later run retries them
    queued_ids: set[int] = field(default_factory=set)  # every held or to-be-retried document
    paddle_seconds: float = 0.0
    ai_pages: int = 0
    ai_seconds: float = 0.0
    ai_tokens_in: int = 0
    ai_tokens_out: int = 0
    ai_tokens_reported: bool = False
    ai_fallback_pages: int = 0
    ai_errors: int = 0  # LLM requests that failed (unreachable or rejected)
    low_conf_pages: int = 0  # PaddleOCR pages replaced by the LLM (AI_OCR_LOW_CONFIDENCE)

    def hold(self, doc_id: int) -> None:
        """Count a document that waits for the LLM."""
        self.docs_held += 1
        self.queued_ids.add(doc_id)

    def retry_later(self, doc_id: int) -> None:
        """Count a document an error left queued (once per run)."""
        if doc_id not in self.queued_ids:
            self.docs_retry += 1
            self.queued_ids.add(doc_id)

    def add_ai(self, ai: AIDocStats) -> None:
        self.ai_pages += ai.pages
        self.ai_seconds += ai.seconds
        self.ai_tokens_in += ai.tokens_in
        self.ai_tokens_out += ai.tokens_out
        self.ai_tokens_reported = self.ai_tokens_reported or ai.tokens_reported
        self.ai_fallback_pages += ai.fallback_pages
        self.paddle_seconds += ai.fallback_seconds
        self.low_conf_pages += ai.upgraded_pages

    def idle(self) -> bool:
        return not (
            self.docs_paddle
            or self.docs_ai
            or self.docs_cached
            or self.docs_skipped
            or self.docs_failed
            or self.docs_held
            or self.docs_retry
        )


RUN_STATS = RunStats()


def _now_iso() -> str:
    """Local wall-clock time with its UTC offset, e.g. 2026-12-14T07:00:00-05:00."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


class WorkerStatus:
    """What GET /status reports: state, the document in progress, the last run.

    Written by the main thread, read by the HTTP thread, so every access
    holds the lock. Holds counts and document IDs only: no titles, text,
    tokens or keys.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started = _now_iso()
        self.state = "starting"
        self.current: dict[str, object] | None = None
        self.last_run: dict[str, object] | None = None
        self.run_started: str | None = None
        self.next_run: str | None = None
        self.next_run_at: float | None = None  # next_run as epoch seconds
        self.runs = 0

    def begin_run(self) -> None:
        with self._lock:
            self.state, self.run_started, self.next_run, self.current = "running", _now_iso(), None, None
            self.next_run_at = None

    def end_run(self, stats: RunStats, ok: bool) -> None:
        with self._lock:
            self.state, self.current, self.runs = "idle", None, self.runs + 1
            self.last_run = {
                "started": self.run_started,
                "finished": _now_iso(),
                "seconds": round(time.monotonic() - stats.started, 1),
                "ok": ok,
                "found": stats.docs_found,
                "ocrd": stats.docs_paddle + stats.docs_ai,
                "paddle": stats.docs_paddle,
                "ai": stats.docs_ai,
                "from_cache": stats.docs_cached,
                "skipped": stats.docs_skipped,
                "failed": stats.docs_failed,
                "held": stats.docs_held,
                "retry": stats.docs_retry,
                "ai_pages": stats.ai_pages,
                "ai_tokens_in": stats.ai_tokens_in if stats.ai_tokens_reported else None,
                "ai_tokens_out": stats.ai_tokens_out if stats.ai_tokens_reported else None,
                "llm_errors": stats.ai_errors,
            }

    def set_next_run(self, seconds: float | None) -> None:
        with self._lock:
            self.next_run_at = time.time() + seconds if seconds else None
            self.next_run = (
                datetime.fromtimestamp(self.next_run_at).astimezone().isoformat(timespec="seconds")
                if self.next_run_at
                else None
            )

    def describe_next_run(self) -> str:
        """The next scheduled check and the time left until it, for log lines."""
        with self._lock:
            due = self.next_run_at
        if due is None:
            return "no scheduled check, waiting for a webhook"
        when = datetime.fromtimestamp(due).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
        return f"next check {when} (in {_format_duration(due - time.time())})"

    def describe_activity(self) -> str:
        """What the worker is doing now and what comes next, for the heartbeat line."""
        with self._lock:
            state = self.state
            current = dict(self.current) if self.current else None
        if state == "idle":
            return f"idle, {self.describe_next_run()}"
        if current is None:
            return state
        pages = f", page {current['pages_done']}/{current['pages_total']}" if current["pages_total"] else ""
        return f"{state}, document {current['document']}{pages}"

    def set_state(self, state: str) -> None:
        with self._lock:
            self.state = state

    def start_document(self, doc_id: int, engine: str) -> None:
        with self._lock:
            self.current = {
                "document": doc_id,
                "user": CURRENT_USER.label if CURRENT_USER else "default",
                "engine": engine,
                "pages_done": 0,
                "pages_total": None,
                "started": _now_iso(),
            }

    def page(self, done: int, total: int) -> None:
        with self._lock:
            if self.current is not None:
                self.current["pages_done"], self.current["pages_total"] = done, total

    def end_document(self) -> None:
        with self._lock:
            self.current = None

    def snapshot(self) -> dict[str, object]:
        healthy, detail = HEARTBEAT.status(Config.PAPERLESS_HEALTH_STALE_SECONDS)
        with self._lock:
            data: dict[str, object] = {
                "state": self.state,
                "healthy": healthy,
                "health_detail": detail,
                "started": self.started,
                "runs": self.runs,
                "next_run": self.next_run,
                "current": dict(self.current) if self.current else None,
                "last_run": dict(self.last_run) if self.last_run else None,
            }
        users = USERS or ([CURRENT_USER] if CURRENT_USER else [])
        data["ai"] = {
            "enabled": ai_enabled(),
            "backend_down": any(u.health.down for u in users) or AI_HEALTH.down,
            "models_down": sorted({model for (_user, model), h in _MODEL_HEALTH.items() if h.down}),
        }
        return data


STATUS = WorkerStatus()


def log_run_summary(stats: RunStats | None = None) -> None:
    """Log what the run did: documents by engine, failures, held, time and AI usage."""
    stats = stats or RUN_STATS
    took = time.monotonic() - stats.started
    if stats.idle():
        logger.info("Run summary: nothing processed (%.1fs)", took)
        return
    extras = [
        f"{n} {label}"
        for n, label in (
            (stats.docs_cached, "from cache"),
            (stats.docs_skipped, "skipped (embedded text)"),
            (stats.docs_failed, "failed"),
            (stats.docs_held, "held (AI unreachable)"),
            (stats.docs_retry, "left queued after an error (see above)"),
        )
        if n
    ]
    done = stats.docs_paddle + stats.docs_ai
    logger.info(
        "Run summary (%.1fs): %d OCR'd (%d PaddleOCR, %d AI)%s",
        took,
        done,
        stats.docs_paddle,
        stats.docs_ai,
        "; " + ", ".join(extras) if extras else "",
    )
    if stats.paddle_seconds:
        logger.info("Run summary: PaddleOCR time %.1fs", stats.paddle_seconds)
    if ai_enabled() and (stats.docs_ai or stats.ai_errors or stats.ai_pages):
        tokens = (
            f"{stats.ai_tokens_in:,}/{stats.ai_tokens_out:,}" if stats.ai_tokens_reported else "not reported"
        )
        per_page = f" ({stats.ai_seconds / stats.ai_pages:.1f}s/page)" if stats.ai_pages else ""
        low_conf = (
            f", {stats.low_conf_pages} low-confidence PaddleOCR page(s) replaced"
            if low_confidence_enabled() or stats.low_conf_pages
            else ""
        )
        logger.info(
            "Run summary: AI %d page(s) in %.1fs%s, tokens in/out %s, %d empty page(s) retried with "
            "PaddleOCR%s, %d LLM error(s)",
            stats.ai_pages,
            stats.ai_seconds,
            per_page,
            tokens,
            stats.ai_fallback_pages,
            low_conf,
            stats.ai_errors,
        )


# A heartbeat this close to a scheduled run is skipped: the run logs anyway.
_HEARTBEAT_RUN_MARGIN = 60.0


def log_heartbeat_if_quiet(interval: float) -> float:
    """Log a heartbeat if nothing has been logged for ``interval`` seconds.

    Returns the seconds to wait before checking again. A busy worker that has
    stopped making progress is reported as a warning, with the same detail
    /health gives.
    """
    quiet = LOG_ACTIVITY.quiet_for()
    if quiet < interval:
        return interval - quiet
    due = STATUS.next_run_at
    if due is not None and 0 <= due - time.time() < _HEARTBEAT_RUN_MARGIN:
        return _HEARTBEAT_RUN_MARGIN
    healthy, detail = HEARTBEAT.status(Config.PAPERLESS_HEALTH_STALE_SECONDS)
    logger.log(
        logging.INFO if healthy else logging.WARNING,
        "Heartbeat: no log output for %s; %s%s",
        _format_duration(quiet),
        STATUS.describe_activity(),
        "" if healthy else f"; {detail}",
    )
    return interval


def start_log_heartbeat() -> threading.Thread | None:
    """Run the log heartbeat in a daemon thread; None if it is turned off."""
    interval = Config.LOG_HEARTBEAT_SECONDS
    if interval <= 0:
        return None

    def loop() -> None:
        delay = float(interval)
        while not SHUTDOWN.wait(delay):
            delay = log_heartbeat_if_quiet(interval)

    thread = threading.Thread(target=loop, name="log-heartbeat", daemon=True)
    thread.start()
    return thread


class AIPageRecognizer:
    """Page recognizer for _ocr_pages that transcribes with the vision LLM.

    A page the LLM answers with nothing (empty, or the prompt's no-text
    sentinel) is retried with PaddleOCR when AI_OCR_FALLBACK is on, because
    a blank answer is the usual way a weak model fails on a page that does
    have text. A request the LLM rejects is not retried this way: it raises,
    so a wrong model name can't quietly turn every page into PaddleOCR.
    """

    def __init__(self, client: vision_llm.VisionLLMClient, stats: AIDocStats, doc_id: int | None = None):
        self.client = client
        self.stats = stats
        self.doc_id = doc_id
        self.page = 0  # pages already done; extract_text sets it when resuming a checkpoint
        self._engine_failed = False

    def progress_detail(self) -> str:
        """Model and token totals so far, appended to the OCR progress lines."""
        s = self.stats
        tokens = f"{s.tokens_in:,}/{s.tokens_out:,}" if s.tokens_reported else "not reported"
        tag = f", tag {s.tag}" if s.tag else ""
        return f", model {s.model}{tag}, tokens in/out so far {tokens}"

    def __call__(self, image: Image.Image) -> tuple[str, float | None]:
        self.page += 1
        # to_bgr_array flattens transparency, 16-bit and CMYK images; flip it back to RGB.
        rgb = Image.fromarray(np.ascontiguousarray(to_bgr_array(image)[:, :, ::-1]))
        started = time.monotonic()
        try:
            text, usage = _call_until_shutdown(lambda: self.client.transcribe_with_usage(rgb))
        finally:
            self.stats.seconds += time.monotonic() - started
        self.stats.pages += 1
        if usage.tokens_in is not None or usage.tokens_out is not None:
            self.stats.tokens_reported = True
            self.stats.tokens_in += usage.tokens_in or 0
            self.stats.tokens_out += usage.tokens_out or 0
        if text.strip() or not Config.AI_OCR_FALLBACK or self._engine_failed:
            return text, None
        return self._fallback(image)

    def _fallback(self, image: Image.Image) -> tuple[str, float | None]:
        """Retry an empty page with PaddleOCR; an empty result stays empty."""
        logger.info(
            "[DOC:%s] Page %d: the LLM returned no text; retrying it with PaddleOCR", self.doc_id, self.page
        )
        started = time.monotonic()
        try:
            text, conf = ocr_image(get_ocr_engine(None), image)
        except Exception as exc:  # noqa: BLE001 - the fallback must never fail a document
            self._engine_failed = True
            logger.warning(
                "[DOC:%s] PaddleOCR fallback unavailable, keeping the LLM's empty page: %s", self.doc_id, exc
            )
            return "", None
        finally:
            self.stats.fallback_seconds += time.monotonic() - started
        self.stats.fallback_pages += 1
        if text.strip():
            self.stats.fallback_found += 1
            logger.info(
                "[DOC:%s] Page %d: PaddleOCR found %d word(s)", self.doc_id, self.page, len(text.split())
            )
        else:
            logger.info(
                "[DOC:%s] Page %d: PaddleOCR also found no text (blank page?)", self.doc_id, self.page
            )
        return text, conf


def _call_until_shutdown[T](fn: Callable[[], T]) -> T:
    """Run ``fn`` on a helper thread; raise ShutdownRequested as soon as a stop is requested.

    One LLM page can take AI_OCR_TIMEOUT (times the retries) to answer, which
    is longer than the container's stop timeout. Waiting it out got the worker
    SIGKILLed with the document still claimed, and that counted toward
    PAPERLESS_MAX_RECOVERIES. Now the request is abandoned (it ends with the
    process), the claim is released, and the page is redone on the next run;
    pages before it are already checkpointed.
    """
    done = threading.Event()
    box: dict[str, object] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - handed to the caller as-is
            box["error"] = exc
        finally:
            done.set()

    # copy_context keeps the [user] log prefix on lines logged by the helper.
    thread = threading.Thread(
        target=contextvars.copy_context().run, args=(target,), name="ai-page", daemon=True
    )
    thread.start()
    while not done.wait(0.2):
        if SHUTDOWN.is_set():
            raise ShutdownRequested
    if "error" in box:
        raise box["error"]  # type: ignore[misc]
    return box["value"]  # type: ignore[return-value]


class LowConfidenceRecognizer:
    """PaddleOCR page recognizer that hands low-confidence pages to the vision LLM.

    AI_OCR_LOW_CONFIDENCE: a page whose average recognition score is below it
    (typically handwriting or a poor scan) is re-read with AI_OCR_MODEL and
    the LLM's text replaces PaddleOCR's when it isn't empty. Anything going
    wrong on the LLM side keeps PaddleOCR's text: this is an upgrade, never
    a reason to fail or hold a to_ocr document. After one LLM failure the
    rest of the document stays with PaddleOCR.
    """

    def __init__(self, engine: PaddleOCR, stats: AIDocStats, doc_id: int | None = None) -> None:
        self.engine = engine
        self.stats = stats
        self.doc_id = doc_id
        self.threshold = Config.AI_OCR_LOW_CONFIDENCE
        self.page = 0
        self._llm_off = AI_HEALTH.down

    def __call__(self, image: Image.Image) -> tuple[str, float | None]:
        self.page += 1
        text, conf = ocr_image(self.engine, image)
        if conf is None or conf >= self.threshold or self._llm_off:
            return text, conf
        logger.info(
            "[DOC:%s] Page %d: PaddleOCR confidence %.2f is below AI_OCR_LOW_CONFIDENCE=%g; asking the LLM",
            self.doc_id,
            self.page,
            conf,
            self.threshold,
        )
        rgb = Image.fromarray(np.ascontiguousarray(to_bgr_array(image)[:, :, ::-1]))
        client = get_ai_client()
        started = time.monotonic()
        try:
            llm_text, usage = _call_until_shutdown(lambda: client.transcribe_with_usage(rgb))
        except vision_llm.LLMError as exc:
            self._llm_off = True
            RUN_STATS.ai_errors += 1
            logger.warning(
                "[DOC:%s] LLM unavailable for low-confidence pages (%s); keeping PaddleOCR's text for "
                "the rest of this document",
                self.doc_id,
                exc,
            )
            return text, conf
        finally:
            self.stats.seconds += time.monotonic() - started
        self.stats.pages += 1
        if usage.tokens_in is not None or usage.tokens_out is not None:
            self.stats.tokens_reported = True
            self.stats.tokens_in += usage.tokens_in or 0
            self.stats.tokens_out += usage.tokens_out or 0
        if not llm_text.strip():
            logger.info(
                "[DOC:%s] Page %d: the LLM found no text; keeping PaddleOCR's", self.doc_id, self.page
            )
            return text, conf
        self.stats.upgraded_pages += 1
        return llm_text, None


def low_confidence_enabled() -> bool:
    return ai_enabled() and Config.AI_OCR_LOW_CONFIDENCE > 0


def ai_recognizer(
    stats: AIDocStats | None = None, model: str | None = None, doc_id: int | None = None
) -> AIPageRecognizer:
    """Page recognizer for _ocr_pages that transcribes with the vision LLM."""
    client = get_ai_client(model)
    return AIPageRecognizer(client, stats or AIDocStats(model=client.settings.model), doc_id)


_HIGH_BIT_DEPTH_MODES = frozenset({"I", "I;16", "I;16B", "I;16L", "I;16N", "F"})


def to_bgr_array(image: Image.Image) -> np.ndarray:
    """Convert any PIL image to the 3-channel uint8 BGR array PaddleOCR expects.

    PaddleX passes a numpy array straight through as if it were already
    OpenCV-style BGR, and its preprocessing indexes ``shape[2]``. A
    grayscale or 1-bit scan (a 2-D array), a CMYK JPEG or an RGBA PNG would
    otherwise fail or be misread. Transparent areas are flattened onto
    white, since text is normally dark on a light page; 16-bit and float
    images are scaled to 8-bit.
    """
    if image.mode in _HIGH_BIT_DEPTH_MODES:
        arr = np.asarray(image, dtype=np.float64)
        peak = float(arr.max()) if arr.size else 0.0
        if peak > 255:
            arr = arr * (255.0 / peak)
        image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.getchannel("A"))
        image = flat
    elif image.mode != "RGB":
        image = image.convert("RGB")
    # RGB -> BGR, copied into a contiguous array for OpenCV.
    return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])


def ocr_image(ocr: PaddleOCR, image: Image.Image) -> tuple[str, float | None]:
    """Run OCR on a single PIL image. Returns (text, avg_confidence)."""
    results = ocr.predict(to_bgr_array(image))

    lines: list[str] = []
    scores: list[float] = []
    for result in results:
        for text in result.get("rec_texts", []):
            text = text.strip()
            if text:
                lines.append(text)
        scores.extend(result.get("rec_scores", []) or [])

    avg_conf = sum(scores) / len(scores) if scores else None
    return "\n".join(lines), avg_conf


def capped_scale(width: float, height: float, max_pixels: int) -> float:
    """Scale factor (<= 1) that brings a ``width`` x ``height`` page under
    ``max_pixels``. Returns 1.0 when it already fits or the cap is off (<= 0).
    """
    area = width * height
    if max_pixels <= 0 or area <= max_pixels:
        return 1.0
    return (max_pixels / area) ** 0.5


# Thresholds for trusting a page's embedded text. All of them err towards OCR.
EMBEDDED_MIN_CHARS = 50  # non-whitespace characters
EMBEDDED_MAX_IMAGE_COVERAGE = 0.15  # share of the page covered by images
EMBEDDED_MAX_BAD_CHAR_RATIO = 0.05  # unmapped glyphs from broken font encodings
EMBEDDED_MAX_CURVES = 200  # many curves usually means text drawn as outlines


def embedded_page_text(page) -> str | None:
    """Return a PDF page's embedded text if it can replace OCR, else None.

    Accepts only born-digital-looking pages: enough visible, decodable text
    and nothing that could hold more (images, outlined text, form fields,
    annotations). Invisible text is a scanner's or Tesseract's OCR layer.
    """
    text = page.get_text("text", sort=True).strip()
    chars = "".join(text.split())
    if len(chars) < EMBEDDED_MIN_CHARS:
        return None
    # isprintable() is False for control and private-use characters.
    bad = sum(1 for c in chars if c == "\ufffd" or not c.isprintable())
    if bad / len(chars) > EMBEDDED_MAX_BAD_CHAR_RATIO:
        return None
    if any(span["type"] == 3 or span["opacity"] == 0 for span in page.get_texttrace()):
        return None
    if page.first_widget or page.first_annot:
        return None
    # Image boxes and cropbox share unrotated coordinates. Overlaps are
    # counted twice, which only makes OCR more likely.
    width, height = page.cropbox.width, page.cropbox.height
    covered = 0.0
    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        covered += max(0.0, min(x1, width) - max(x0, 0.0)) * max(0.0, min(y1, height) - max(y0, 0.0))
    if covered > EMBEDDED_MAX_IMAGE_COVERAGE * width * height:
        return None
    curves = sum(1 for path in page.get_drawings() for item in path["items"] if item[0] == "c")
    if curves > EMBEDDED_MAX_CURVES:
        return None
    return text


def find_embedded_text(pdf_bytes: bytes, doc_id: int | None = None) -> tuple[dict[int, str], int]:
    """Return ({page_number: embedded text} for pages not needing OCR, page count).

    Any failure returns ({}, 0), so the whole document is OCR'd as before.
    """
    found: dict[int, str] = {}
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            total = doc.page_count
            # A repaired (damaged) file may have lost text or pages.
            if getattr(doc, "is_repaired", False):
                return {}, total
            for i in range(total):
                if SHUTDOWN.is_set():
                    raise ShutdownRequested
                text = embedded_page_text(doc[i])
                if text is not None:
                    found[i + 1] = text
                HEARTBEAT.beat()
        finally:
            doc.close()
    except Exception as exc:  # noqa: BLE001 - detection is optional, OCR is the fallback
        logger.warning("[DOC:%s] Couldn't check for embedded text, OCR'ing all pages: %s", doc_id, exc)
        return {}, 0
    return found, total


def iter_pdf_page_images(
    pdf_bytes: bytes,
    dpi: int,
    doc_id: int | None = None,
    start_page: int = 1,
    embedded: dict[int, str] | None = None,
):
    """Yield (page_number, PIL.Image) one page at a time to keep memory low.

    Pages that would exceed OCR_MAX_PAGE_PIXELS at ``dpi`` (a PDF page can be
    200 inches on a side) are rendered at a lower resolution instead. The
    pixmap's raw RGB samples are wrapped directly, with no PNG round-trip.
    Pages before ``start_page`` (already OCR'd, from a checkpoint) aren't
    rendered at all. Pages listed in ``embedded`` yield their text (a str)
    instead of an image.
    """
    base_zoom = dpi / 72
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        for i in range(max(0, start_page - 1), doc.page_count):
            if embedded and i + 1 in embedded:
                yield i + 1, embedded[i + 1]
                continue
            page = doc[i]
            zoom = base_zoom * capped_scale(
                page.rect.width * base_zoom, page.rect.height * base_zoom, Config.OCR_MAX_PAGE_PIXELS
            )
            if zoom < base_zoom:
                logger.info(
                    "[DOC:%s] Page %d is %.0fx%.0f pt; rendering at %.0f DPI instead of %d "
                    "to stay under OCR_MAX_PAGE_PIXELS",
                    doc_id,
                    i + 1,
                    page.rect.width,
                    page.rect.height,
                    zoom * 72,
                    dpi,
                )
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            mode = "RGB" if pix.n == 3 else "L"
            # frombytes copies the samples, so the pixmap can be freed now.
            img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
            del pix
            yield i + 1, img
    finally:
        doc.close()


def pdf_page_count(pdf_bytes: bytes, doc_id: int | None = None) -> int:
    """Return the number of pages in a PDF without rendering anything.

    PyMuPDF silently repairs a damaged PDF (e.g. a truncated archive file)
    when it opens it, which can drop pages; say so, so a short result
    written back to paperless isn't a silent loss.
    """
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        if getattr(doc, "is_repaired", False):
            logger.warning(
                "[DOC:%s] PDF is damaged and was repaired when opened (%d page(s) readable); "
                "check the OCR'd text is complete",
                doc_id,
                doc.page_count,
            )
        return doc.page_count
    finally:
        doc.close()


def fit_image(image: Image.Image, doc_id: int | None = None) -> Image.Image:
    """Apply the EXIF orientation and scale the image under OCR_MAX_PAGE_PIXELS.

    Phone photos are usually stored sideways with an EXIF rotation flag that
    viewers honour; PaddleOCR only sees the raw pixels. Returns a new image
    (the caller still owns and closes ``image``).
    """
    transposed = ImageOps.exif_transpose(image)
    # The caller closes each yielded page, so never hand back the source
    # image itself (it's still needed to seek to the next TIFF frame).
    image = transposed if transposed is not image else image.copy()
    scale = capped_scale(image.width, image.height, Config.OCR_MAX_PAGE_PIXELS)
    if scale < 1.0:
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        logger.info(
            "[DOC:%s] Image is %dx%d px; scaling to %dx%d to stay under OCR_MAX_PAGE_PIXELS",
            doc_id,
            image.width,
            image.height,
            *size,
        )
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def image_frame_count(image: Image.Image, mime_type: str) -> int:
    """Pages to OCR in an image file: every frame of a multi-page TIFF, else 1.

    Animated WebP/PNG/GIF frames are animation, not pages, so only the
    first one is read.
    """
    if mime_type == "image/tiff":
        return max(1, int(getattr(image, "n_frames", 1)))
    return 1


def iter_image_frames(image: Image.Image, mime_type: str, doc_id: int | None = None, start_page: int = 1):
    """Yield (page_number, PIL.Image) for each page of an image file,
    starting at ``start_page``."""
    for index in range(max(0, start_page - 1), image_frame_count(image, mime_type)):
        image.seek(index)
        yield index + 1, fit_image(image, doc_id)


_UNSTORABLE = re.compile("[\ud800-\udfff]")


def storable_text(text: str) -> str:
    """Remove characters that can't be written to the cache or to paperless.

    PostgreSQL has no NUL in text columns, so paperless would reject the
    update forever. A lone UTF-16 surrogate (an LLM's JSON can carry one)
    isn't encodable as UTF-8: the checkpoint write raised after the page was
    already paid for, and the document was OCR'd again from the start.
    """
    return _UNSTORABLE.sub("\ufffd", text.replace("\x00", ""))


def _ocr_pages(
    ocr: PaddleOCR | None,
    pages,
    total_pages: int,
    doc_id: int | None,
    done: list[str] | None = None,
    on_page=None,
    recognize=None,
) -> list[str]:
    """OCR an iterable of (page_number, PIL.Image), closing each image after use.

    ``done`` holds the text of pages a checkpoint already supplied (pages
    1..len(done)); ``pages`` must start right after them. ``on_page(page,
    text)`` is called after each page, before the next one starts, so a
    checkpoint is on disk before a shutdown is honoured. A requested
    shutdown is checked before every page and raises ShutdownRequested.

    ``recognize(image) -> (text, avg_confidence)`` replaces PaddleOCR (``ocr``
    may then be None); the AI route passes the vision-LLM recognizer.

    Beats the health heartbeat after every page and logs progress
    milestones for multi-page documents.
    """
    parts: list[str] = list(done or [])
    progress = ProgressTracker(
        doc_id,
        total_pages,
        Config.OCR_PROGRESS_PERCENT,
        resumed_pages=len(parts),
        detail=getattr(recognize, "progress_detail", None),
    )
    for page_num, image in pages:
        if isinstance(image, str):  # embedded text, nothing to recognise
            if SHUTDOWN.is_set():
                raise ShutdownRequested
            text, avg_conf = image, None
        else:
            try:
                if SHUTDOWN.is_set():
                    raise ShutdownRequested
                if recognize is not None:
                    # Keep its page number right when earlier pages were skipped.
                    recognize.page = page_num - 1
                    text, avg_conf = recognize(image)
                else:
                    text, avg_conf = ocr_image(ocr, image)
            finally:
                image.close()
        text = storable_text(text)
        conf_str = f", avg conf {avg_conf:.2f}" if avg_conf is not None else ""
        logger.debug("[DOC:%s] Page %d: %d word(s)%s", doc_id, page_num, len(text.split()), conf_str)
        parts.append(text)
        if on_page is not None:
            on_page(page_num, text)
        HEARTBEAT.beat()
        STATUS.page(page_num, total_pages)
        progress.page_done(page_num)
    return parts


def _resume_from_checkpoint(checkpoint: PageCheckpoint | None, total_pages: int, doc_id: int | None):
    """Return (done page texts, on_page callback) for a multi-page document.

    Single-page documents aren't checkpointed (nothing to resume). A
    checkpoint with more pages than the document has can't belong to it and
    is discarded.
    """
    if checkpoint is None or total_pages < 2:
        return [], None
    done = checkpoint.load()
    if len(done) > total_pages:
        logger.warning(
            "[DOC:%s] Ignoring OCR checkpoint with %d pages for a %d-page document",
            doc_id,
            len(done),
            total_pages,
        )
        checkpoint.discard()
        done = []
    if done:
        logger.info(
            "[DOC:%s] Resuming OCR at page %d/%d from a checkpoint", doc_id, len(done) + 1, total_pages
        )
    return done, checkpoint.append


def extract_text(
    file_content: bytes,
    mime_type: str,
    doc_id: int | None = None,
    model_kwargs: ModelKwargs | None = None,
    checkpoint: PageCheckpoint | None = None,
    ai: bool = False,
    ai_stats: AIDocStats | None = None,
    ai_model: str | None = None,
    embedded: dict[int, str] | None = None,
) -> str:
    """Extract text from a PDF or image using PaddleOCR, or a vision LLM with ``ai``.

    ``model_kwargs`` picks the model (see ``select_model_for_doc``); None
    means the default model. ``doc_id`` is only used to prefix log lines.
    PDFs and multi-page TIFFs are OCR'd page by page (see ``ProgressTracker``
    / ``OCR_PROGRESS_PERCENT``); every finished page also beats the health
    heartbeat. With a ``checkpoint``, each finished page is saved to it and
    pages it already holds are skipped, so an interrupted run resumes where
    it stopped instead of starting over.

    With ``ai`` the pages go to the vision LLM at AI_OCR_DPI instead (see
    vision_llm.py); a document over AI_OCR_MAX_PAGES raises AIPageLimitError
    before any page is sent. PDF pages listed in ``embedded`` use that text
    instead of OCR. ``ai_model`` overrides AI_OCR_MODEL (tag routing)
    and ``ai_stats`` collects the document's LLM usage for the log.
    """
    recognize: AIPageRecognizer | LowConfidenceRecognizer | None
    if ai:
        ocr, recognize, dpi = None, ai_recognizer(ai_stats, ai_model, doc_id), Config.AI_OCR_DPI
    else:
        ocr, recognize, dpi = get_ocr_engine(model_kwargs), None, Config.OCR_DPI
        if low_confidence_enabled() and ai_stats is not None:
            recognize = LowConfidenceRecognizer(ocr, ai_stats, doc_id)

    def check_page_limit(total_pages: int) -> None:
        limit = Config.AI_OCR_MAX_PAGES
        if ai and limit and total_pages > limit:
            raise AIPageLimitError(
                f"{total_pages} pages is over AI_OCR_MAX_PAGES={limit}; each page is a separate LLM "
                "call. Raise the limit, or use the regular OCR tag for this document"
            )

    if mime_type == "application/pdf":
        total_pages = pdf_page_count(file_content, doc_id)
        if total_pages == 0:
            # What repair leaves of a badly damaged file. No pages means no
            # text, which would mark the document done as if it were blank.
            raise ValueError("the PDF has no readable pages (damaged file?)")
        check_page_limit(total_pages)
        done, on_page = _resume_from_checkpoint(checkpoint, total_pages, doc_id)
        if recognize is not None:
            recognize.page = len(done)
        logger.info("[DOC:%s] OCR'ing %d page(s) at %d DPI", doc_id, total_pages, dpi)
        skip = {"embedded": embedded} if embedded else {}
        pages = iter_pdf_page_images(file_content, dpi, doc_id, start_page=len(done) + 1, **skip)
        parts = _ocr_pages(ocr, pages, total_pages, doc_id, done, on_page, recognize)
    else:
        try:
            opened = Image.open(io.BytesIO(file_content))
        except Image.DecompressionBombError as exc:
            raise ImageTooLargeError(
                f"image is too large to open ({str(exc).split(',')[0]}); Pillow refuses images over "
                f"{2 * (Image.MAX_IMAGE_PIXELS or 0):,} pixels, so OCR_MAX_PAGE_PIXELS can't scale it "
                "down. Upload a smaller image, or let paperless OCR its archived PDF "
                "(PAPERLESS_DOWNLOAD_ORIGINAL=false) if it kept one"
            ) from exc
        with opened as image:
            total_pages = image_frame_count(image, mime_type)
            check_page_limit(total_pages)
            done, on_page = _resume_from_checkpoint(checkpoint, total_pages, doc_id)
            if recognize is not None:
                recognize.page = len(done)
            if total_pages > 1:
                logger.info("[DOC:%s] OCR'ing %d image page(s)", doc_id, total_pages)
            frames = iter_image_frames(image, mime_type, doc_id, start_page=len(done) + 1)
            parts = _ocr_pages(ocr, frames, total_pages, doc_id, done, on_page, recognize)

    return "\n\n".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Paperless-ngx API helpers
# ---------------------------------------------------------------------------
def get_tag_ids_from_doc(doc: dict) -> list[int]:
    ids = []
    for t in doc.get("tags", []):
        if isinstance(t, dict) and "id" in t:
            ids.append(t["id"])
        elif isinstance(t, int):
            ids.append(t)
        elif isinstance(t, str) and t.isdigit():
            ids.append(int(t))
    return ids


def _is_id(value: object) -> bool:
    """True for a paperless object ID (an int, but not a bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _json_dict(resp: requests.Response, what: str) -> dict:
    """Decode a JSON object body, or raise UnexpectedResponseError.

    A non-JSON body already raises requests' JSONDecodeError (also a
    RequestException); this adds the "it's JSON, but not an object" case.
    """
    data = resp.json()
    if not isinstance(data, dict):
        raise UnexpectedResponseError(f"{what}: expected a JSON object, got {type(data).__name__}")
    return data


def parse_tag_ids_strict(doc: dict, what: str) -> list[int]:
    """Tag IDs from a document body that will be written back to paperless.

    Unlike ``get_tag_ids_from_doc`` this refuses to guess: a missing ``tags``
    key or an entry it can't read raises UnexpectedResponseError. Dropping
    one silently would make the next PATCH (which sends the whole tag list)
    delete the user's tags.
    """
    tags = doc.get("tags")
    if not isinstance(tags, list):
        raise UnexpectedResponseError(f"{what}: 'tags' is missing or not a list")
    ids: list[int] = []
    for tag in tags:
        if _is_id(tag):
            ids.append(tag)
        elif isinstance(tag, str) and tag.isdigit():
            ids.append(int(tag))
        elif isinstance(tag, dict) and _is_id(tag.get("id")):
            ids.append(tag["id"])
        else:
            raise UnexpectedResponseError(f"{what}: unreadable tag entry {tag!r}")
    return ids


def get_or_create_tag_id(tag_name: str | None) -> int | None:
    if not tag_name:
        return None
    if tag_name in _TAG_ID_CACHE:
        return _TAG_ID_CACHE[tag_name]

    resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/tags/", params={"name__iexact": tag_name})
    resp.raise_for_status()
    results = _json_dict(resp, f"tag lookup for {tag_name!r}").get("results")
    if not isinstance(results, list):
        raise UnexpectedResponseError(f"tag lookup for {tag_name!r}: 'results' is not a list")
    tag_id: object
    if results:
        tag_id = _pick_tag_id(tag_name, results)
    elif Config.PAPERLESS_DRY_RUN:
        if tag_name not in _DRY_RUN_TAGS_LOGGED:
            _DRY_RUN_TAGS_LOGGED.add(tag_name)
            logger.info("DRY RUN: tag %r doesn't exist; would create it", tag_name)
        return None
    else:
        # An explicit null owner: otherwise paperless makes the token's user the
        # owner and the tag can show as hidden to everyone else.
        create_resp = SESSION.post(
            f"{Config.PAPERLESS_BASE_URL}/api/tags/", json={"name": tag_name, "owner": None}
        )
        create_resp.raise_for_status()
        tag_id = _json_dict(create_resp, f"creating tag {tag_name!r}").get("id")
        if _is_id(tag_id):
            logger.info("Created new tag: %s (ID: %s)", tag_name, tag_id)
    if not isinstance(tag_id, int) or isinstance(tag_id, bool):
        raise UnexpectedResponseError(f"tag {tag_name!r}: response has no usable 'id'")

    _TAG_ID_CACHE[tag_name] = tag_id
    return tag_id


_DRY_RUN_TAGS_LOGGED: set[str] = set()
_DUPLICATE_TAGS_WARNED: set[tuple[str, str]] = set()


def _pick_tag_id(tag_name: str, results: list) -> object:
    """Choose one tag from a ``name__iexact`` lookup, the same one every run.

    Prefers exact spellings. Several exact matches happen when a user sees a
    shared tag and a private copy with the same name (paperless names are
    unique per owner). Taking whichever the API listed first could resolve
    the tag to a different ID on a later run, so a claim added under one ID
    would never be removed under the other. The lowest ID (normally the
    original, shared tag) is used, and the duplicate is reported once.
    """
    tags = [t for t in results if isinstance(t, dict) and _is_id(t.get("id"))]
    if not tags:
        return None
    exact = [t for t in tags if t.get("name") == tag_name] or tags
    chosen = min(exact, key=lambda t: t["id"])
    if len(exact) > 1:
        who = CURRENT_USER.label if CURRENT_USER else "default"
        if (who, tag_name) not in _DUPLICATE_TAGS_WARNED:
            _DUPLICATE_TAGS_WARNED.add((who, tag_name))
            logger.warning(
                "Tag %r exists %d times for this token (IDs %s); using ID %s. Delete or rename the "
                "extra copies so every user shares one tag.",
                tag_name,
                len(exact),
                ", ".join(str(t["id"]) for t in sorted(exact, key=lambda t: t["id"])),
                chosen["id"],
            )
    return chosen["id"]


class DocumentGoneError(Exception):
    """The document was deleted in paperless while the worker was handling it."""


def _is_api_error(resp: requests.Response) -> bool:
    """True if an error response was written by paperless' API, not by a proxy.

    paperless answers {"detail": ...}. Traefik, nginx and others send their
    own 404 page while paperless restarts, and taking that for "document
    deleted" threw away finished OCR.
    """
    try:
        data = resp.json()
    except ValueError:
        return False
    return isinstance(data, dict) and "detail" in data


def _raise_not_found(resp: requests.Response, doc_id: int) -> NoReturn:
    """Raise for a 404 about a document: gone, or only a proxy's answer."""
    if _is_api_error(resp):
        raise DocumentGoneError(doc_id)
    raise UnexpectedResponseError(
        f"document {doc_id}: HTTP 404 that didn't come from paperless (a proxy in front of it?)"
    )


def _fetch_document_fields(doc_id: int, fields: str) -> dict:
    """GET one document limited to ``fields``; DocumentGoneError on 404."""
    resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/", params={"fields": fields})
    if resp.status_code == 404:
        _raise_not_found(resp, doc_id)
    resp.raise_for_status()
    return _json_dict(resp, f"document {doc_id}")


def fetch_document_tags(doc_id: int) -> list[int]:
    """Return a document's current tag IDs, read fresh from paperless.

    The candidate list is fetched once at the start of a run, and a run can
    last hours (one large PDF ahead in the queue), so the tags in that list
    can be long out of date by the time a document is claimed or finished.
    Every tag write re-reads them first; see ``update_document``.
    Raises DocumentGoneError if the document no longer exists, and
    UnexpectedResponseError if the tags can't be read reliably.
    """
    return parse_tag_ids_strict(_fetch_document_fields(doc_id, "id,tags"), f"document {doc_id}")


def fetch_document_file_info(doc_id: int) -> tuple[str, bool]:
    """Return (original MIME type, has an archived PDF) as paperless records them.

    Used to tell a document the worker genuinely can't OCR from a download
    that came back as something other than the document (a proxy error or
    login page). Raises DocumentGoneError / RequestException.
    """
    data = _fetch_document_fields(doc_id, "id,mime_type,archived_file_name")
    mime_type = data.get("mime_type")
    if not isinstance(mime_type, str) or not mime_type:
        raise UnexpectedResponseError(f"document {doc_id}: 'mime_type' is missing")
    return mime_type, bool(data.get("archived_file_name"))


def _check_download_size(doc_id: int, resp: requests.Response) -> None:
    """Raise UnexpectedResponseError if a download is shorter than the stored file.

    With a Content-Length or chunked encoding, urllib3 already fails a body
    that ends early. A response with neither ends whenever the connection
    closes, so a dropped one looks complete, and PyMuPDF "repairs" the short
    PDF into one with blank pages. Only then is the size paperless has on
    record compared (its metadata call is slow, so it isn't made every time).
    If that size can't be read, the download is used, with a warning.
    """
    if "Content-Length" in resp.headers or "Transfer-Encoding" in resp.headers:
        return
    try:
        meta_resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/metadata/")
        meta_resp.raise_for_status()
        meta = _json_dict(meta_resp, f"metadata of document {doc_id}")
    except requests.RequestException as exc:
        logger.warning("[DOC:%s] Couldn't check that the download is complete: %s", doc_id, exc)
        return
    archived = bool(meta.get("has_archive_version")) and not Config.PAPERLESS_DOWNLOAD_ORIGINAL
    expected = meta.get("archive_size" if archived else "original_size")
    if _is_id(expected) and expected != len(resp.content):
        raise UnexpectedResponseError(
            f"document {doc_id}: downloaded {len(resp.content):,} bytes, but paperless stores {expected:,}"
        )


_PDF_HEADER = re.compile(rb"%PDF-\d")
# BITMAPCOREHEADER, OS/2 v2 (16/64), BITMAPINFOHEADER and its v2-v5 successors.
_BMP_DIB_SIZES = frozenset({12, 16, 40, 52, 56, 64, 108, 124})


def sniff_mime_type(content: bytes) -> str | None:
    """Identify the OCR-able formats from their leading bytes, else None.

    The download's Content-Type is only a label: a reverse proxy can serve a
    PDF as application/octet-stream, or answer with an HTML error/login page
    and a 200. Deciding from the bytes stops either from being mistaken for
    an unsupported document and dropped from the queue.
    """
    head = content[:1024]
    if _PDF_HEADER.search(head):  # the spec allows junk before the header
        return "application/pdf"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")):  # "+" is BigTIFF
        return "image/tiff"
    # "BM" alone is too weak: a plain-text document starting "BMW ..." would
    # be opened as a bitmap and error-tagged. Require a known DIB header size.
    if head.startswith(b"BM") and len(head) >= 18 and int.from_bytes(head[14:18], "little") in _BMP_DIB_SIZES:
        return "image/bmp"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image/webp"
    return None


def _resolve_tag_names(names: list[str | None]) -> set[int]:
    """Tag IDs for the configured (non-empty) tag names."""
    return {tag_id for name in names if (tag_id := get_or_create_tag_id(name))}


# Set when paperless (or a proxy in front of it) has no bulk_edit endpoint;
# tag changes then fall back to PATCHing the whole list.
_BULK_EDIT_UNAVAILABLE = False


def _patch_document(url: str, doc_id: int, body: Mapping[str, object]) -> requests.Response:
    """PATCH a document and require paperless' own answer to a success.

    It returns the document. Anything else with a 2xx (a login page) means
    nothing was stored, and the caller is about to delete its only copy of
    the OCR text. Error responses are returned for the caller to handle.
    """
    resp = SESSION.patch(url, json=body)
    if resp.ok and _json_dict(resp, f"updating document {doc_id}").get("id") != doc_id:
        raise UnexpectedResponseError(f"updating document {doc_id}: the answer isn't that document")
    return resp


def _write_document(
    doc_id: int, current: set[int], add_ids: set[int], remove_ids: set[int], content: str | None
) -> requests.Response:
    """Send one update: content (if any), then the tag changes.

    Atomic mode (PAPERLESS_ATOMIC_TAGS) PATCHes only ``content`` and changes
    tags with bulk_edit ``modify_tags``, which adds and removes single tags
    on the server instead of replacing the list, so a tag someone sets in
    paperless between the worker's read and write is kept. Content goes
    first: if the tag step then fails, the document is still queued and the
    retry rewrites the same (cached) text, whereas tags first could mark it
    done without its text. paperless runs "Document Updated" workflows for
    both requests, so notification workflows filtered on the done tag still
    fire.
    """
    global _BULK_EDIT_UNAVAILABLE
    url = f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/"
    if not Config.PAPERLESS_ATOMIC_TAGS or _BULK_EDIT_UNAVAILABLE:
        body: dict[str, str | list[int]] = {"tags": sorted((current - remove_ids) | add_ids)}
        if content is not None:
            body["content"] = content
        return _patch_document(url, doc_id, body)

    resp: requests.Response | None = None
    if content is not None:
        resp = _patch_document(url, doc_id, {"content": content})
        if not resp.ok:
            return resp
    to_add = sorted(add_ids - current)
    to_remove = sorted((remove_ids - add_ids) & current)
    if not to_add and not to_remove:
        assert resp is not None  # update_document returns early when nothing changes
        return resp
    bulk = SESSION.post(
        f"{Config.PAPERLESS_BASE_URL}/api/documents/bulk_edit/",
        json={
            "documents": [doc_id],
            "method": "modify_tags",
            "parameters": {"add_tags": to_add, "remove_tags": to_remove},
        },
    )
    if bulk.status_code in (404, 405) and not _is_api_error(bulk):
        # Not remembered: a proxy's error page says nothing about paperless.
        raise UnexpectedResponseError(f"bulk_edit: HTTP {bulk.status_code} that didn't come from paperless")
    if bulk.status_code in (404, 405):
        _BULK_EDIT_UNAVAILABLE = True
        logger.warning(
            "paperless has no usable bulk_edit endpoint (HTTP %s); changing tags by PATCHing the whole "
            "list instead (set PAPERLESS_ATOMIC_TAGS=false to silence this)",
            bulk.status_code,
        )
        return _patch_document(url, doc_id, {"tags": sorted((current - remove_ids) | add_ids)})
    if bulk.status_code == 400:
        # bulk_edit answers 400, not 404, for a document that no longer exists.
        fetch_document_tags(doc_id)  # raises DocumentGoneError if it's gone
    if bulk.ok and _json_dict(bulk, "bulk_edit").get("result") != "OK":
        raise UnexpectedResponseError(f"document {doc_id}: bulk_edit didn't confirm the tag change")
    return bulk


def update_document(
    doc_id: int,
    add: list[str | None] | None = None,
    remove: list[str | None] | None = None,
    content: str | None = None,
) -> list[int]:
    """Add/remove the named tags on a document, optionally replacing its content.

    The document's tags are re-read first and only the named tags change,
    so tags someone added or removed in paperless while the worker was busy
    are kept (see _write_document for how the write itself avoids losing a
    concurrent edit). ``None`` names (unset optional tags) are ignored; a
    tag in both lists ends up added. Nothing is sent when the tags wouldn't
    change and there's no content.

    Tags are passed by name so a 400 caused by a tag that was deleted (and
    perhaps recreated) in paperless since its ID was cached can be retried
    once with freshly resolved IDs. Returns the document's tag IDs as the
    worker expects them after the write. Raises DocumentGoneError if the
    document was deleted, and requests.RequestException for any other failure.
    """
    add, remove = add or [], remove or []
    for attempt in (1, 2):
        add_ids, remove_ids = _resolve_tag_names(add), _resolve_tag_names(remove)
        current = set(fetch_document_tags(doc_id))
        new_tags = (current - remove_ids) | add_ids
        if new_tags == current and content is None:
            return sorted(current)

        resp = _write_document(doc_id, current, add_ids, remove_ids, content)
        if resp.status_code == 404:
            _raise_not_found(resp, doc_id)
        if resp.status_code == 400 and attempt == 1:
            _TAG_ID_CACHE.clear()
            if (_resolve_tag_names(add), _resolve_tag_names(remove)) != (add_ids, remove_ids):
                logger.warning("[DOC:%s] Tag IDs changed in paperless; retrying the update once", doc_id)
                continue
        resp.raise_for_status()
        return sorted(new_tags)
    raise AssertionError("unreachable")  # pragma: no cover - the loop always returns or raises


def wait_for_paperless() -> None:
    """Block until GET /api/ answers 200, or fail.

    401/403 means paperless is up but rejected the token, which waiting
    won't fix, so that fails at once with the real cause instead of being
    reported as "did not become ready" after the full timeout.
    """
    logger.info("Waiting for Paperless API at %s ...", Config.PAPERLESS_BASE_URL)
    deadline = time.monotonic() + Config.PAPERLESS_STARTUP_TIMEOUT
    last = "no answer yet"
    while time.monotonic() < deadline:
        try:
            resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/", timeout=5)
            if resp.status_code == 200:
                logger.info("Paperless API is ready.")
                return
            if resp.status_code in (401, 403):
                who = (
                    f"the token for user {CURRENT_USER.name!r}"
                    if CURRENT_USER and CURRENT_USER.name
                    else "PAPERLESS_API_TOKEN"
                )
                raise PaperlessAuthError(
                    f"Paperless rejected {who} (HTTP {resp.status_code}). "
                    "Check the token (paperless: Settings -> My Profile -> API Token)."
                )
            last = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            last = str(exc)
        _interruptible_sleep(2)
    raise RuntimeError(
        f"Paperless API did not become ready within {Config.PAPERLESS_STARTUP_TIMEOUT}s (last: {last})"
    )


def _paginate_documents(params: dict) -> list[dict]:
    """GET /api/documents/ with ``params`` and follow pagination to the end.

    Ordered by ID: paperless' default ordering isn't unique, so page
    boundaries could shift between requests and a document fall between two
    pages. Duplicates are dropped for the same reason.
    """
    params = {"ordering": "id", **params}
    docs: list[dict] = []
    seen: set[object] = set()
    page = 1
    while True:
        params["page"] = page
        resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/documents/", params=params)
        if resp.status_code == 404 and page > 1 and _is_api_error(resp):
            break  # documents left the list since the last page, so this one no longer exists
        resp.raise_for_status()
        data = _json_dict(resp, "document list")
        results = data.get("results")
        if not isinstance(results, list):
            raise UnexpectedResponseError("document list: 'results' is not a list")
        added = 0
        for doc in results:
            if not isinstance(doc, dict) or doc.get("id") in seen:
                continue
            seen.add(doc.get("id"))
            docs.append(doc)
            added += 1
        HEARTBEAT.beat()
        if not data.get("next"):
            break
        if not added:
            # A proxy that drops the query string (or a broken paperless)
            # serves the same page forever; this loop would never end.
            raise UnexpectedResponseError(
                f"document list: page {page} added no new documents but says there are more"
            )
        page += 1
    return docs


def fetch_candidate_documents() -> list[dict]:
    params: dict = {"page_size": 100, "fields": "id,title,tags"}

    input_tag_id = None
    if Config.PAPERLESS_INPUT_TAG:
        input_tag_id = get_or_create_tag_id(Config.PAPERLESS_INPUT_TAG)
        if not input_tag_id:
            # Only in a dry run, which doesn't create it. Without this return
            # the unfiltered query below would list every document.
            logger.warning("Input tag '%s' doesn't exist, so no document has it.", Config.PAPERLESS_INPUT_TAG)
            return []
        params["tags__id"] = input_tag_id

    processing_tag_id = get_or_create_tag_id(Config.PAPERLESS_PROCESSING_TAG)
    excluded_tag_ids = [processing_tag_id] if processing_tag_id else []
    if not Config.PAPERLESS_REPROCESS:
        tracking_tag_id = get_or_create_tag_id(Config.PAPERLESS_PROCESSED_TAG)
        if tracking_tag_id:
            excluded_tag_ids.insert(0, tracking_tag_id)
        # With an input tag, re-applying it to a skipped document forces OCR.
        if Config.PAPERLESS_USE_EMBEDDED_TEXT and not Config.PAPERLESS_INPUT_TAG:
            skipped_tag_id = get_or_create_tag_id(Config.PAPERLESS_SKIPPED_TAG)
            if skipped_tag_id:
                excluded_tag_ids.append(skipped_tag_id)
    if excluded_tag_ids:
        params["tags__id__none"] = ",".join(map(str, excluded_tag_ids))

    docs = _paginate_documents(params)

    # Paperless' tag filter can be permissive depending on version; double
    # check membership explicitly when an input tag was requested.
    if input_tag_id:
        docs = [d for d in docs if input_tag_id in get_tag_ids_from_doc(d)]

    # The AI tag is an explicit request for the vision LLM, so unlike the
    # regular input tag it also picks up documents already marked processed
    # (e.g. one PaddleOCR read badly); the tag is removed once it's done.
    ai_tag_ids = sorted(resolve_ai_tag_ids())
    if ai_tag_ids:
        listed = {d.get("id") for d in docs}
        ai_docs = []
        for ai_tag_id in ai_tag_ids:
            ai_params: dict = {"page_size": 100, "fields": "id,title,tags", "tags__id": ai_tag_id}
            if processing_tag_id:
                ai_params["tags__id__none"] = str(processing_tag_id)
            for d in _paginate_documents(ai_params):
                # A document with two AI tags is listed under both; keep it once.
                if ai_tag_id in get_tag_ids_from_doc(d) and d.get("id") not in listed:
                    listed.add(d.get("id"))
                    ai_docs.append(d)
        docs = sorted(docs + ai_docs, key=lambda d: d.get("id") or 0)

    return docs


def _result_cache_key(
    checksum: str, model_kwargs: ModelKwargs, ai_signature: str | None = None, extra: str | None = None
) -> str:
    """Cache key for a document's OCR text: file checksum + model choice.

    Including the model means re-tagging a document with a different
    language after a failed update re-runs OCR instead of reusing text
    produced by the other model. For AI OCR ``ai_signature`` (backend, model,
    prompt, image size; see VisionLLMSettings.signature) takes the model's place.
    """
    identity = f"ai:{ai_signature}" if ai_signature is not None else repr(_model_key(model_kwargs))
    if extra:
        identity += f"|{extra}"
    model_hash = hashlib.sha256(identity.encode()).hexdigest()[:8]
    return f"{checksum}-{model_hash}"


def _render_signature(ai: bool) -> str:
    """Page-preparation settings that change the recognised text.

    Without them, raising OCR_DPI to rescue a failed document resumed from
    pages read at the old DPI. Defaults add nothing, so existing keys stay valid.
    """
    if ai:
        return f"dpi:{Config.AI_OCR_DPI}" if Config.AI_OCR_DPI != 150 else ""
    changed = []
    if Config.OCR_DPI != 200:
        changed.append(f"dpi:{Config.OCR_DPI}")
    if not Config.OCR_DOC_ORIENTATION:
        changed.append("no-orientation")
    if not Config.OCR_DOC_UNWARPING:
        changed.append("no-unwarping")
    return "|".join(changed)


def _result_cache_path(doc_id: int, cache_key: str) -> Path:
    return OCR_RESULTS_CACHE_DIR / f"{doc_id}-{cache_key}.txt"


def _checkpoint_path(doc_id: int, cache_key: str) -> Path:
    return OCR_RESULTS_CACHE_DIR / f"{doc_id}-{cache_key}.pages"


def _fsync_dir(directory: Path) -> None:
    """Flush a directory entry change (create/rename) to disk; best effort.

    Without it a rename can be lost on power failure even though the file's
    data was fsync'd, and the next run redoes work it had finished.
    """
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_text(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` atomically and durably, mode 0600.

    Temp file, fsync, rename, fsync the directory. An interrupted in-place
    write (OOM kill, container restart, power loss) would otherwise leave a
    truncated file that the next run trusts. Raises OSError; the temp file
    is removed on failure.
    """
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)


def _load_cached_text(doc_id: int, cache_key: str) -> str | None:
    """Return the cached OCR text for this document + model, or None.

    A hit refreshes the file's mtime, so a document whose update keeps
    failing isn't pruned (and re-OCR'd) OCR_RESULTS_CACHE_MAX_AGE_DAYS after
    the OCR first finished while it is still being retried. A file that
    can't be decoded is deleted and treated as a miss: raising here would
    hit the same file on every retry until the document was error-tagged.
    """
    cache_path = _result_cache_path(doc_id, cache_key)
    if not cache_path.is_file():
        return None
    try:
        text = cache_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        logger.warning("[DOC:%s] Discarding unreadable cached OCR result %s: %s", doc_id, cache_path, exc)
        _delete_cached_text(doc_id, cache_key)
        return None
    except OSError as exc:
        logger.warning("[DOC:%s] Failed to read cached OCR result %s: %s", doc_id, cache_path, exc)
        return None
    with contextlib.suppress(OSError):
        os.utime(cache_path)
    return text


def _save_cached_text(doc_id: int, cache_key: str, text: str) -> bool:
    """Cache the OCR text atomically, readable only by us. Returns True if saved."""
    cache_path = _result_cache_path(doc_id, cache_key)
    try:
        _atomic_write_text(cache_path, text)
    except OSError as exc:
        logger.warning("[DOC:%s] Failed to write cached OCR result %s: %s", doc_id, cache_path, exc)
        return False
    return True


class PageCheckpoint:
    """Per-page OCR progress for one document, so an interrupted OCR resumes.

    One JSON line per finished page in ``results/<doc>-<key>.pages`` (same
    key as the full-result cache: file checksum + model), fsync'd as it is
    written. ``load()`` keeps the longest run of valid, consecutive pages
    from page 1 and cuts the file back to it, so a line half-written when
    the worker was killed can't block later appends. Deleted once the full
    result is cached. Write failures are logged once and stop checkpointing
    for this document; OCR carries on.
    """

    def __init__(self, path: Path, doc_id: int | None = None) -> None:
        self.path = path
        self.doc_id = doc_id
        self._broken = False

    def load(self) -> list[str]:
        """Return the text of pages 1..N already OCR'd ([] if none)."""
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return []
        except OSError as exc:
            logger.warning("[DOC:%s] Can't read OCR checkpoint %s: %s", self.doc_id, self.path, exc)
            return []
        texts: list[str] = []
        good_len = 0
        for line in raw.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break
            try:
                entry = json.loads(line)
            except ValueError:
                break
            if (
                not isinstance(entry, dict)
                or entry.get("page") != len(texts) + 1
                or not isinstance(entry.get("text"), str)
            ):
                break
            texts.append(entry["text"])
            good_len += len(line)
        if good_len != len(raw):
            logger.warning(
                "[DOC:%s] OCR checkpoint had an incomplete tail; resuming from page %d",
                self.doc_id,
                len(texts) + 1,
            )
            try:
                os.truncate(self.path, good_len)
            except OSError as exc:
                logger.warning("[DOC:%s] Can't repair OCR checkpoint, starting over: %s", self.doc_id, exc)
                self.discard()
                return []
        return texts

    def append(self, page: int, text: str) -> None:
        """Durably record that ``page`` produced ``text``."""
        if self._broken:
            return
        data = (json.dumps({"page": page, "text": text}, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            created = not self.path.exists()
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                view = memoryview(data)
                while view:
                    view = view[os.write(fd, view) :]
                os.fsync(fd)
            finally:
                os.close(fd)
            if created:
                _fsync_dir(self.path.parent)
        except OSError as exc:
            self._broken = True
            logger.warning(
                "[DOC:%s] Can't write OCR checkpoint %s, continuing without it: %s",
                self.doc_id,
                self.path,
                exc,
            )

    def discard(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("[DOC:%s] Failed to remove OCR checkpoint %s: %s", self.doc_id, self.path, exc)


def _delete_cached_text(doc_id: int, cache_key: str) -> None:
    cache_path = _result_cache_path(doc_id, cache_key)
    try:
        cache_path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("[DOC:%s] Failed to remove cached OCR result %s: %s", doc_id, cache_path, exc)


def prune_results_cache(
    max_age_days: int | None = None, now: float | None = None, keep: Iterable[int] = ()
) -> int:
    """Delete stale files from the OCR results cache; returns how many were removed.

    Runs between runs, when this single worker is processing nothing: any
    leftover ``*.tmp`` file is an interrupted write, and cached text older
    than OCR_RESULTS_CACHE_MAX_AGE_DAYS (0 = keep forever) is for a document
    that was deleted, re-tagged with another model, or never retried. Files
    of the documents in ``keep`` (still queued) stay whatever their age.
    Surviving files are tightened to 0600 (older releases wrote them 0644).

    Startup passes 0: a worker that was off for longer than the limit (or
    booted with a wrong clock) would otherwise delete finished OCR just
    before the run that was going to use it.
    """
    if max_age_days is None:
        max_age_days = Config.OCR_RESULTS_CACHE_MAX_AGE_DAYS
    cutoff = (now if now is not None else time.time()) - max_age_days * 86400
    kept = {str(doc_id) for doc_id in keep}
    removed = 0
    try:
        OCR_RESULTS_CACHE_DIR.chmod(0o700)
        entries = list(OCR_RESULTS_CACHE_DIR.iterdir())
    except OSError as exc:
        logger.warning("Could not scan OCR results cache %s: %s", OCR_RESULTS_CACHE_DIR, exc)
        return 0
    for path in entries:
        try:
            if not path.is_file():
                continue
            expired = max_age_days > 0 and path.stat().st_mtime < cutoff
            if path.suffix == ".tmp" or (expired and path.name.split("-", 1)[0] not in kept):
                path.unlink()
                removed += 1
            else:
                path.chmod(0o600)
        except OSError as exc:
            logger.warning("Could not clean up cached OCR result %s: %s", path, exc)
    if removed:
        logger.info("Removed %d stale file(s) from the OCR results cache", removed)
    return removed


def remove_processing_tag(doc_id: int, after: str = "failed update") -> None:
    """Release this worker's claim on a document after something other than the document failed."""
    try:
        update_document(doc_id, remove=[Config.PAPERLESS_PROCESSING_TAG])
        logger.info("[DOC:%s] Removed processing tag after %s", doc_id, after)
    except (requests.RequestException, DocumentGoneError) as exc:
        logger.error("[DOC:%s] Failed to remove processing tag after %s: %s", doc_id, after, exc)
        if not isinstance(exc, DocumentGoneError):
            _note_released_claim(doc_id)


def release_claim_for_shutdown(doc_id: int, claimed: bool) -> None:
    """Hand a document back to the queue because the worker is stopping.

    Only the processing tag is removed: the input tag stays, no error tag is
    added and the recovery count isn't touched, because a requested stop
    (`podman stop`, an image update, a reboot) says nothing about the
    document. The page checkpoint is already on disk, so the next run
    resumes where this one stopped.
    """
    if not claimed:
        return
    try:
        update_document(doc_id, remove=[Config.PAPERLESS_PROCESSING_TAG])
        logger.info("[DOC:%s] Stopping: released the document; OCR resumes from its checkpoint", doc_id)
    except (requests.RequestException, DocumentGoneError) as exc:
        logger.warning(
            "[DOC:%s] Stopping: couldn't release the processing tag (%s); it will be released on the "
            "next start without counting as an interruption",
            doc_id,
            exc,
        )
        if not isinstance(exc, DocumentGoneError):
            _note_released_claim(doc_id)


def release_claim_backend_unavailable(doc_id: int, claimed: bool) -> None:
    """Hand a document back to the queue because the AI backend is unusable.

    Like release_claim_for_shutdown: only the processing tag is removed, no
    error tag and no recovery count, since the backend failing says nothing
    about the document. Pages already transcribed stay in the checkpoint.
    """
    if not claimed:
        return
    try:
        update_document(doc_id, remove=[Config.PAPERLESS_PROCESSING_TAG])
        logger.info("[DOC:%s] AI backend unavailable: released the document; it stays queued", doc_id)
    except (requests.RequestException, DocumentGoneError) as exc:
        logger.warning(
            "[DOC:%s] AI backend unavailable and the processing tag couldn't be released (%s); "
            "it will be released on the next run without counting as an interruption",
            doc_id,
            exc,
        )
        if not isinstance(exc, DocumentGoneError):
            _note_released_claim(doc_id)


def skip_non_ocr_download(doc_id: int, served_as: str, size: int, input_tag_id: int | None) -> None:
    """Handle a download that isn't a PDF or image the worker can read.

    The input tag is removed only when paperless itself says the document is
    a type the worker can't OCR (and there is no archived PDF to OCR
    instead). If paperless says it should be a PDF or image, the download
    was something else, usually a proxy error or login page served with a
    200, and the document stays queued for the next run rather than silently
    leaving the queue un-OCR'd.
    """
    try:
        original_mime, has_archive = fetch_document_file_info(doc_id)
    except DocumentGoneError:
        logger.info("[DOC:%s] Deleted from paperless while it was being downloaded; skipping", doc_id)
        return
    except requests.RequestException as exc:
        logger.error(
            "[DOC:%s] Download is not a PDF or image (served as %r, %d bytes) and paperless' record "
            "of the file couldn't be read (%s); keeping it queued",
            doc_id,
            served_as,
            size,
            exc,
        )
        RUN_STATS.retry_later(doc_id)
        return

    expect_pdf = has_archive and not Config.PAPERLESS_DOWNLOAD_ORIGINAL
    if expect_pdf or original_mime in OCR_MIME_TYPES:
        logger.error(
            "[DOC:%s] paperless has this document as %s but the download (served as %r, %d bytes) "
            "isn't one; a reverse proxy or login page in front of paperless? Keeping it queued",
            doc_id,
            "an archived PDF" if expect_pdf else original_mime,
            served_as,
            size,
        )
        RUN_STATS.retry_later(doc_id)
        return

    logger.info("[DOC:%s] Skipping unsupported file type: %s", doc_id, original_mime)
    if input_tag_id and not Config.PAPERLESS_DRY_RUN:
        try:
            update_document(doc_id, remove=input_tag_names())
            logger.info("[DOC:%s] Removed input tag after unsupported file type", doc_id)
        except (requests.RequestException, DocumentGoneError) as exc:
            logger.error("[DOC:%s] Failed to remove input tag: %s", doc_id, exc)
            RUN_STATS.retry_later(doc_id)


# ---------------------------------------------------------------------------
# Stale processing-claim recovery
# ---------------------------------------------------------------------------
# recoveries.json is {doc_id: count} plus two optional keys. Their values
# aren't integers, so a release that predates them reads the counts and
# ignores the rest.
_LEDGER_PROGRESS_KEY = "_progress"  # {doc_id: on-disk OCR progress at its last recovery}
_LEDGER_RELEASED_KEY = "_released"  # [doc_id]: claims given back on purpose whose PATCH failed
# A cached full result counts as more progress than any number of pages.
RESULT_CACHED_PROGRESS = 1_000_000_000


@dataclass
class RecoveryLedger:
    """Crash-loop guard state, stored in RECOVERY_LEDGER_PATH."""

    counts: dict[str, int] = field(default_factory=dict)  # stale claims released per document
    progress: dict[str, int] = field(default_factory=dict)  # _doc_progress() at the last release
    released: set[str] = field(default_factory=set)  # deliberate releases that didn't reach paperless
    readable: bool = True  # False: the file exists but couldn't be read, so it mustn't be replaced

    def forget(self, key: str) -> bool:
        """Drop everything about one document; True if anything was stored."""
        changed = key in self.counts or key in self.progress or key in self.released
        self.counts.pop(key, None)
        self.progress.pop(key, None)
        self.released.discard(key)
        return changed

    def to_json(self) -> dict[str, object]:
        data: dict[str, object] = dict(self.counts)
        if self.progress:
            data[_LEDGER_PROGRESS_KEY] = dict(self.progress)
        if self.released:
            data[_LEDGER_RELEASED_KEY] = sorted(self.released)
        return data


def _load_recovery_ledger() -> RecoveryLedger:
    """Return the recovery ledger; empty if missing or unreadable."""
    try:
        data = json.loads(RECOVERY_LEDGER_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return RecoveryLedger()
    except OSError as exc:
        logger.warning("Could not read recovery ledger %s: %s", RECOVERY_LEDGER_PATH, exc)
        return RecoveryLedger(readable=False)
    except ValueError as exc:
        logger.warning("Could not read recovery ledger %s, starting fresh: %s", RECOVERY_LEDGER_PATH, exc)
        return RecoveryLedger()
    if not isinstance(data, dict):
        return RecoveryLedger()
    ledger = RecoveryLedger(counts={str(k): v for k, v in data.items() if _is_id(v)})
    progress = data.get(_LEDGER_PROGRESS_KEY)
    if isinstance(progress, dict):
        ledger.progress = {str(k): v for k, v in progress.items() if _is_id(v)}
    released = data.get(_LEDGER_RELEASED_KEY)
    if isinstance(released, list):
        ledger.released = {str(k) for k in released}
    return ledger


def _save_recovery_ledger(ledger: RecoveryLedger) -> None:
    """Write the ledger atomically and durably so a crash or power loss can't
    empty it (which would reset the crash-loop guard's counts). A ledger that
    couldn't be read is left alone for the same reason."""
    if not ledger.readable:
        return
    try:
        _atomic_write_text(RECOVERY_LEDGER_PATH, json.dumps(ledger.to_json(), sort_keys=True))
    except OSError as exc:
        logger.warning("Could not write recovery ledger %s: %s", RECOVERY_LEDGER_PATH, exc)


def _clear_recovery_count(doc_id: int) -> None:
    """Forget a document's recovery count once it has finished (success or handled failure)."""
    ledger = _load_recovery_ledger()
    if ledger.forget(str(doc_id)):
        _save_recovery_ledger(ledger)


def _note_released_claim(doc_id: int) -> None:
    """Remember a claim the worker gave back on purpose but couldn't remove.

    A stop, an AI outage or a failed final update says nothing about the
    document, but if paperless was unreachable at that moment the processing
    tag stays and the next poll sees a stale claim. Recorded here, that claim
    is released without counting toward PAPERLESS_MAX_RECOVERIES.
    """
    ledger = _load_recovery_ledger()
    ledger.released.add(str(doc_id))
    _save_recovery_ledger(ledger)


def _count_lines(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 20), b""))


def _doc_progress(doc_id: int) -> int:
    """How far a document's OCR has got on disk: checkpointed pages, or
    RESULT_CACHED_PROGRESS once its full text is cached (any model)."""
    best = 0
    try:
        paths = list(OCR_RESULTS_CACHE_DIR.glob(f"{doc_id}-*"))
    except OSError:
        return 0
    for path in paths:
        try:
            if path.suffix == ".txt":
                best = max(best, RESULT_CACHED_PROGRESS)
            elif path.suffix == ".pages":
                best = max(best, _count_lines(path))
        except OSError:
            continue
    return best


def recover_stale_claims() -> None:
    """Release processing claims orphaned by an interrupted worker.

    A document keeps PAPERLESS_PROCESSING_TAG if the worker dies mid-document
    (OOM kill, crash, or a stop that outlasted the stop timeout; a normal
    stop releases its claim itself), and every later poll then
    skips it. This runs at the start of each poll, when this single-threaded,
    single-instance worker is by definition processing nothing, so any
    document still carrying the processing tag (and the input tag, if one is
    configured) is an orphaned claim. Not safe with multiple workers sharing
    one paperless instance.

    Each release is counted per document in RECOVERY_LEDGER_PATH. Below
    PAPERLESS_MAX_RECOVERIES the claim is released so the document is
    retried in this same run. Two kinds of release aren't counted: a claim
    the worker gave back on purpose whose PATCH failed (_note_released_claim),
    and, by resetting the count, an interruption after which the document's
    on-disk OCR progress (_doc_progress) had grown since the last release: a
    restart or kill during a long document, not one that kills the worker. At the limit, the worker gives up so a
    document that kills the worker every time can't crash-loop it: the error
    tag is applied and the processing and input tags are removed. Without an
    input tag ("process all" mode) the processing tag is kept instead, since
    removing it would put the document straight back in the queue.
    """
    if not Config.PAPERLESS_RECOVER_STALE_CLAIMS:
        return
    processing_tag_id = get_or_create_tag_id(Config.PAPERLESS_PROCESSING_TAG)
    if not processing_tag_id:
        return
    input_tag_id = get_or_create_tag_id(Config.PAPERLESS_INPUT_TAG)
    ai_tag_ids = resolve_ai_tag_ids()
    # A claimed document carries the processing tag plus whichever tag queued
    # it. With AI OCR on that may be either, so the input tag can't be required.
    queue_ids = {i for i in (input_tag_id, *ai_tag_ids) if i}
    required = [processing_tag_id] + ([input_tag_id] if input_tag_id and not ai_tag_ids else [])

    params = {"page_size": 100, "fields": "id,title,tags", "tags__id__all": ",".join(map(str, required))}
    stale = [
        d
        for d in _paginate_documents(params)
        if set(required) <= set(get_tag_ids_from_doc(d))
        and (not queue_ids or queue_ids & set(get_tag_ids_from_doc(d)))
    ]
    if not stale:
        return

    error_tag_id = get_or_create_tag_id(Config.PAPERLESS_ERROR_TAG)
    max_recoveries = max(0, Config.PAPERLESS_MAX_RECOVERIES)
    ledger = _load_recovery_ledger()

    for doc in stale:
        doc_id = doc.get("id")
        if not doc_id:
            continue
        key = str(doc_id)
        count = ledger.counts.get(key, 0)
        current_tags = get_tag_ids_from_doc(doc)

        if count > max_recoveries:
            # Already gave up on this one ("process all" mode keeps it parked).
            logger.debug("[DOC:%s] Stale claim already abandoned, leaving it parked", doc_id)
            continue

        progress = _doc_progress(doc_id)
        progressed = bool(count) and progress > ledger.progress.get(key, 0)
        if progressed:
            # OCR got further since the last interruption, so this is a
            # restart during a long document, not a crash loop.
            count = 0

        add: list[str | None] = []
        remove: list[str | None] = []
        new_count: int | None
        if key in ledger.released:
            remove = [Config.PAPERLESS_PROCESSING_TAG]
            action = "released a claim the worker had already given back (not counted); re-queued"
            level = logging.INFO
            new_count = count
        elif count < max_recoveries:
            remove = [Config.PAPERLESS_PROCESSING_TAG]
            action = (
                f"released stale processing claim (recovery {count + 1}/{max_recoveries}"
                f"{'; OCR had progressed since the last one' if progressed else ''}); re-queued"
            )
            level = logging.WARNING
            new_count = count + 1
        else:
            add = [Config.PAPERLESS_ERROR_TAG]
            if input_tag_id:
                remove = [Config.PAPERLESS_PROCESSING_TAG, *input_tag_names()]
                new_count = None  # left the queue; re-tagging starts fresh
                parked = "removed from the queue; re-apply the input tag to retry"
            else:
                new_count = max_recoveries + 1  # keep it parked under the processing tag
                parked = "left parked with the processing tag; remove it to retry"
            action = (
                f"interrupted {max_recoveries} time(s) already, giving up: "
                f"{'error tag applied, ' if error_tag_id else ''}{parked}"
            )
            level = logging.ERROR

        if Config.PAPERLESS_DRY_RUN:
            add_ids, remove_ids = _resolve_tag_names(add), _resolve_tag_names(remove)
            would_be = sorted((set(current_tags) - remove_ids) | add_ids)
            logger.info("[DOC:%s] DRY RUN: would have %s -> tags %s", doc_id, action, would_be)
            continue

        # update_document re-reads the tags right before the PATCH, so a tag
        # someone changed since the listing above isn't overwritten.
        try:
            update_document(doc_id, add=add, remove=remove)
        except DocumentGoneError:
            ledger.forget(key)
            _save_recovery_ledger(ledger)
            continue
        except requests.RequestException as exc:
            logger.error("[DOC:%s] Failed to release stale processing claim: %s", doc_id, exc)
            RUN_STATS.retry_later(doc_id)
            continue

        logger.log(level, "[DOC:%s] %s: %s", doc_id, doc.get("title", "untitled"), action)
        if new_count is None:
            ledger.forget(key)
        else:
            if new_count:
                ledger.counts[key] = new_count
            else:
                ledger.counts.pop(key, None)
            ledger.released.discard(key)
            if progress:
                ledger.progress[key] = progress
        _save_recovery_ledger(ledger)
        HEARTBEAT.beat()


def reject_model_tag_conflict(doc_id: int, model_tags: list[str]) -> None:
    """Take a document whose model tags disagree out of the queue without OCR.

    Removes the input tag and applies the error tag (when configured), so
    the person can keep one model tag and re-apply the input tag to retry.
    Without an input tag ("process all" mode) the document stays queued and
    is reported again on every run until a model tag is removed.
    """
    logger.error(
        "[DOC:%s] Model tags %s pick different OCR models; not OCR'ing it. "
        "Keep one model tag and re-apply the input tag to retry.",
        doc_id,
        ", ".join(model_tags),
    )
    if Config.PAPERLESS_DRY_RUN:
        return
    try:
        new_tags = update_document(doc_id, add=[Config.PAPERLESS_ERROR_TAG], remove=input_tag_names())
        logger.info("[DOC:%s] Updated tags after model tag conflict -> %s", doc_id, new_tags)
    except (requests.RequestException, DocumentGoneError) as exc:
        logger.error("[DOC:%s] Failed to update tags after model tag conflict: %s", doc_id, exc)
        RUN_STATS.retry_later(doc_id)


# Room for the rest of the request around the content: {"content": ...} plus,
# in whole-list tag mode, the tag IDs.
_CONTENT_ENVELOPE_BYTES = 4096
MIN_CONTENT_BYTES = 64 * 1024
TRUNCATED_TEXT_DIR = Config.OCR_CACHE_DIR / "truncated"


def json_size(text: str) -> int:
    """Bytes ``text`` takes in the request body (requests sends JSON with ASCII escapes)."""
    return len(json.dumps(text))


def fit_content(text: str, limit: int, doc_id: int | None = None) -> str:
    """Cut ``text`` so the content update stays under ``limit`` bytes, or return it unchanged.

    A cut ends at a line break where one is near and gets a marker line, so
    nobody mistakes the stored text for the whole document. Sizes are
    measured JSON-encoded: non-ASCII text takes up to 6 bytes a character.
    """
    size = json_size(text)
    if not limit or size + _CONTENT_ENVELOPE_BYTES <= limit:
        return text
    marker = (
        f"\n\n[paperless-paddle-ocr: text cut off here to stay under PAPERLESS_MAX_CONTENT_BYTES "
        f"({limit:,} bytes); the full text ({size:,} bytes) is in the worker's "
        f"OCR_CACHE_DIR/truncated/{doc_id}.txt]"
    )
    budget = limit - _CONTENT_ENVELOPE_BYTES - json_size(marker)
    lo, hi = 0, len(text)
    while lo < hi:  # longest prefix whose encoded size (minus its quotes) fits
        mid = (lo + hi + 1) // 2
        if json_size(text[:mid]) - 2 <= budget:
            lo = mid
        else:
            hi = mid - 1
    cut = text[:lo]
    line_end = cut.rfind("\n", max(0, lo - 4000))
    if line_end > 0:
        cut = cut[:line_end]
    return cut + marker


def save_full_text(doc_id: int, text: str) -> Path | None:
    """Keep the untruncated text in OCR_CACHE_DIR/truncated/ (not pruned); None if it can't be written."""
    path = TRUNCATED_TEXT_DIR / f"{doc_id}.txt"
    try:
        TRUNCATED_TEXT_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        _atomic_write_text(path, text)
    except OSError as exc:
        logger.error("[DOC:%s] Couldn't save the full text to %s: %s", doc_id, path, exc)
        return None
    return path


def _finish_skipped(doc_id: int, total_pages: int) -> None:
    """Retag a document whose pages all have embedded text; content is untouched."""
    add_tags: list[str | None] = [Config.PAPERLESS_SKIPPED_TAG]
    remove_tags = [
        Config.PAPERLESS_ERROR_TAG,
        Config.PAPERLESS_PROCESSED_TAG,
        Config.PAPERLESS_TRUNCATED_TAG,
        *input_tag_names(),
    ]
    logger.info("[DOC:%s] All %d page(s) have embedded text; OCR not needed", doc_id, total_pages)
    if Config.PAPERLESS_DRY_RUN:
        logger.info(
            "[DOC:%s] DRY RUN: would add tags %s and remove tags %s",
            doc_id,
            add_tags,
            [t for t in remove_tags if t],
        )
        return
    try:
        new_tags = update_document(doc_id, add=add_tags, remove=remove_tags)
    except DocumentGoneError:
        logger.info("[DOC:%s] Deleted from paperless before it could be tagged", doc_id)
        return
    except requests.RequestException as exc:
        logger.error("[DOC:%s] Failed to tag as skipped, will retry: %s", doc_id, exc)
        RUN_STATS.retry_later(doc_id)
        return
    logger.info("[DOC:%s] Updated (content unchanged, tags=%s)", doc_id, new_tags)
    RUN_STATS.docs_skipped += 1
    _clear_recovery_count(doc_id)


def process_document(doc: dict) -> None:
    doc_id = doc.get("id")
    if not doc_id:
        logger.error("Document missing 'id' field: %s", doc)
        return

    title = doc.get("title", "untitled")

    # The candidate list can be hours old by now (a large PDF earlier in the
    # run), so decide from the document's current tags, not the listed ones.
    try:
        doc_tags = fetch_document_tags(doc_id)
    except DocumentGoneError:
        logger.info("[DOC:%s] Skipping %s: deleted from paperless since this run started", doc_id, title)
        return
    except requests.RequestException as exc:
        logger.error("[DOC:%s] Couldn't read the document's current tags, skipping this run: %s", doc_id, exc)
        RUN_STATS.retry_later(doc_id)
        return

    processing_tag_id = get_or_create_tag_id(Config.PAPERLESS_PROCESSING_TAG)
    if processing_tag_id and processing_tag_id in doc_tags:
        logger.info("[DOC:%s] Skipping document already being processed: %s", doc_id, title)
        return
    input_tag_id = get_or_create_tag_id(Config.PAPERLESS_INPUT_TAG)
    # The AI tag wins over the input tag and any model tag: someone applied it
    # on purpose to get the vision LLM instead of PaddleOCR.
    use_ai = bool(resolve_ai_tag_ids() & set(doc_tags))
    if input_tag_id and input_tag_id not in doc_tags and not use_ai:
        logger.info("[DOC:%s] Skipping %s: input tag removed since this run started", doc_id, title)
        return
    if not Config.PAPERLESS_REPROCESS and not use_ai:
        tracking_tag_id = get_or_create_tag_id(Config.PAPERLESS_PROCESSED_TAG)
        if tracking_tag_id and tracking_tag_id in doc_tags:
            logger.info("[DOC:%s] Skipping %s: already processed since this run started", doc_id, title)
            return
    skipped_tag_id = get_or_create_tag_id(Config.PAPERLESS_SKIPPED_TAG)
    was_skipped = bool(skipped_tag_id and skipped_tag_id in doc_tags)
    if (
        was_skipped
        and Config.PAPERLESS_USE_EMBEDDED_TEXT
        and not input_tag_id
        and not use_ai
        and not Config.PAPERLESS_REPROCESS
    ):
        logger.info("[DOC:%s] Skipping %s: already has embedded text", doc_id, title)
        return

    logger.info("[DOC:%s] Starting processing: %s", doc_id, title)
    HEARTBEAT.beat()
    STATUS.start_document(doc_id, "ai" if use_ai else "paddle")

    # Pick the model before downloading: a conflict is decided by tags alone.
    model_kwargs: ModelKwargs | None = None
    model_tags: list[str] = []
    ai_model: str | None = None
    ai_tag_used = ""
    if use_ai:
        try:
            ai_model, routed_tags = select_ai_model_for_doc(doc_tags)
        except AITagConflictError as exc:
            reject_model_tag_conflict(doc_id, exc.tags)
            return
        logger.info(
            "[DOC:%s] Using AI OCR via %s (tag %s); page images are sent to that server",
            doc_id,
            describe_ai_backend(ai_model),
            ", ".join(routed_tags) or ai_tag_name(),
        )
        ai_tag_used = ", ".join(routed_tags) or ai_tag_name() or ""
    else:
        try:
            model_kwargs, model_tags = select_model_for_doc(doc_tags)
        except ModelTagConflictError as exc:
            reject_model_tag_conflict(doc_id, exc.tags)
            return
    if model_kwargs is not None:
        logger.info(
            "[DOC:%s] Using %s (tag %s)", doc_id, describe_model_kwargs(model_kwargs), ", ".join(model_tags)
        )

    download_url = f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/download/"
    download_params = {"original": "true"} if Config.PAPERLESS_DOWNLOAD_ORIGINAL else None
    try:
        # Uncompressed, so paperless sends a Content-Length to check against.
        resp = SESSION.get(download_url, params=download_params, headers={"Accept-Encoding": "identity"})
        resp.raise_for_status()
        _check_download_size(doc_id, resp)
    except requests.RequestException as exc:
        logger.error("[DOC:%s] Download failed, keeping it queued: %s", doc_id, exc)
        RUN_STATS.retry_later(doc_id)
        return

    file_content = resp.content
    HEARTBEAT.beat()
    served_as = resp.headers.get("Content-Type", "").split(";")[0].strip()
    mime_type = sniff_mime_type(file_content)
    if mime_type is None:
        skip_non_ocr_download(doc_id, served_as, len(file_content), input_tag_id)
        return
    if mime_type != served_as:
        logger.info(
            "[DOC:%s] Download served as %r is a %s; OCR'ing it as that", doc_id, served_as, mime_type
        )

    # Key for the OCR result cache. The document list is fetched with
    # fields=id,title,tags, so paperless never supplies a checksum here;
    # hash the downloaded bytes instead.
    checksum = hashlib.sha256(file_content).hexdigest()
    embedded: dict[int, str] = {}
    if Config.PAPERLESS_USE_EMBEDDED_TEXT and mime_type == "application/pdf" and not use_ai:
        if was_skipped and input_tag_id:
            logger.info("[DOC:%s] Input tag re-applied to a skipped document; OCR'ing every page", doc_id)
        else:
            embedded, total_pages = find_embedded_text(file_content, doc_id)
            if embedded and len(embedded) == total_pages:
                _finish_skipped(doc_id, total_pages)
                return
            if embedded:
                logger.info(
                    "[DOC:%s] Using embedded text for %d of %d page(s), OCR'ing the rest",
                    doc_id,
                    len(embedded),
                    total_pages,
                )

    cache_key = _result_cache_key(
        checksum,
        {} if use_ai else (model_kwargs or resolve_ocr_model_kwargs()),
        ai_signature=ai_settings(model=ai_model).signature() if use_ai else None,
        # Pages may come from the LLM too, so text from a run without it
        # (or with another threshold or model) isn't reused. Unchanged key
        # when the feature is off.
        extra="|".join(
            part
            for part in (
                f"lowconf:{Config.AI_OCR_LOW_CONFIDENCE}|{ai_settings().signature()}"
                if low_confidence_enabled() and not use_ai
                else "",
                f"embedded:{sorted(embedded)}" if embedded else "",
                _render_signature(use_ai),
            )
            if part
        )
        or None,
    )
    cached_text = _load_cached_text(doc_id, cache_key)

    # Build the OCR engine before claiming. If it can't be built (model
    # download failed, bad OCR_ENGINE), that isn't this document's fault and
    # every later document would fail the same way, so stop the run and
    # leave them all queued rather than error-tag the whole queue.
    if cached_text is None and not use_ai:
        try:
            get_ocr_engine(model_kwargs)
        except Exception as exc:  # noqa: BLE001 - any init failure means "engine unavailable"
            raise OCREngineUnavailableError(
                f"couldn't initialise PaddleOCR "
                f"({describe_model_kwargs(model_kwargs or resolve_ocr_model_kwargs())}): {exc}. If this "
                "repeats, a model download may be incomplete: delete "
                f"{Config.OCR_CACHE_DIR / 'paddlex' / 'official_models'} to fetch the models again"
            ) from exc

    if SHUTDOWN.is_set():
        raise ShutdownRequested

    # Claim the document with a temporary processing tag *before* running
    # OCR, not after. OCR on a large multi-hundred-page PDF can take a long
    # time. Claiming it first provides defense-in-depth against concurrent
    # workers or poll cycles (see GitHub issue #23, whose reported duplicate
    # execution was not conclusively reproduced). If OCR then fails, the
    # claim is rolled back below so the document is still retried later.
    claimed = False
    if processing_tag_id and not Config.PAPERLESS_DRY_RUN:
        try:
            update_document(doc_id, add=[Config.PAPERLESS_PROCESSING_TAG])
            claimed = True
        except DocumentGoneError:
            logger.info("[DOC:%s] Skipping %s: deleted from paperless before it was claimed", doc_id, title)
            return
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 403:
                # Multi-user: a document shared view-only with this user. Its
                # owner (or another listed user who may change it) does it.
                logger.info("[DOC:%s] Skipping %s: this token may view but not change it", doc_id, title)
                return
            logger.error(
                "[DOC:%s] Failed to claim document before OCR, skipping this run to avoid "
                "duplicate processing: %s",
                doc_id,
                exc,
            )
            RUN_STATS.retry_later(doc_id)
            if status is None or status >= 500:
                # A timeout or a gateway error: paperless may have added the
                # tag anyway. Left there, it would be taken for a crash.
                remove_processing_tag(doc_id, "unconfirmed claim")
            return

    if cached_text is not None:
        logger.info(
            "[DOC:%s] Reusing cached OCR result from a previous failed update (%d chars)",
            doc_id,
            len(cached_text),
        )
        extracted_text = cached_text
        RUN_STATS.docs_cached += 1
    else:
        checkpoint = PageCheckpoint(_checkpoint_path(doc_id, cache_key), doc_id)
        ai_stats = AIDocStats(model=ai_model or Config.AI_OCR_MODEL, tag=ai_tag_used)
        ocr_started = time.monotonic()
        try:
            try:
                extracted_text = extract_text(
                    file_content,
                    mime_type,
                    doc_id=doc_id,
                    model_kwargs=model_kwargs,
                    checkpoint=checkpoint,
                    ai=use_ai,
                    ai_stats=ai_stats,
                    ai_model=ai_model if use_ai else None,
                    **({"embedded": embedded} if embedded else {}),
                )
            except vision_llm.LLMTimeoutError as exc:
                confirm_llm_answers(doc_id, ai_model, exc)
                raise
            extracted_text = storable_text(extracted_text)
        except ShutdownRequested:
            release_claim_for_shutdown(doc_id, claimed)
            raise
        except vision_llm.LLMUnavailableError as exc:
            # Not this document's fault, and the next AI document would fail
            # the same way: leave it queued; run_once holds the rest.
            routed_only = exc.model_specific and bool(ai_model) and ai_model != Config.AI_OCR_MODEL
            logger.error(
                "[DOC:%s] AI OCR %s unavailable: %s",
                doc_id,
                f"model {ai_model!r}" if routed_only else "backend",
                exc,
            )
            RUN_STATS.ai_errors += 1
            RUN_STATS.hold(doc_id)
            RUN_STATS.add_ai(ai_stats)
            release_claim_backend_unavailable(doc_id, claimed)
            if routed_only and ai_model:
                # Only this routed model is unusable (unknown to the server,
                # takes no images). Marking the whole backend down would hold
                # every AI document, and the next run's test page (which uses
                # AI_OCR_MODEL) would pass, so the outage note never came.
                raise AIModelUnavailableError(ai_model, ai_tag_used, str(exc)) from exc
            AI_HEALTH.mark_down()
            raise AIBackendUnavailableError(f"AI OCR backend unavailable: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - one bad doc shouldn't kill the run
            explained = isinstance(exc, ImageTooLargeError | AIPageLimitError | vision_llm.LLMRequestError)
            if not (use_ai or explained) and (engine_error := ocr_engine_error(model_kwargs)) is not None:
                # The runtime died (a GPU reset, say), so the next document
                # would fail too. Stop and leave them queued, this one included.
                RUN_STATS.retry_later(doc_id)
                if claimed:
                    remove_processing_tag(doc_id, "OCR engine failure")
                raise OCREngineUnavailableError(
                    f"PaddleOCR stopped working on document {doc_id} ({exc}) and fails on a test image "
                    f"too: {engine_error}"
                ) from exc
            RUN_STATS.docs_failed += 1
            if isinstance(exc, vision_llm.LLMRequestError):
                RUN_STATS.ai_errors += 1
            RUN_STATS.add_ai(ai_stats)
            # A known, explained failure doesn't need a traceback.
            logger.error(
                "[DOC:%s] OCR failed: %s",
                doc_id,
                exc,
                exc_info=not explained,
            )
            if not Config.PAPERLESS_DRY_RUN:
                # Release the claim and take the document out of the queue,
                # like the stale-claim and model-conflict paths do. Keeping
                # the input tag would re-OCR a document that fails every
                # time (corrupt file, OOM on a huge PDF) on every poll.
                # Re-apply the input tag to retry it.
                remove = input_tag_names()
                if claimed:
                    remove.append(Config.PAPERLESS_PROCESSING_TAG)
                try:
                    new_tags = update_document(doc_id, add=[Config.PAPERLESS_ERROR_TAG], remove=remove)
                    logger.info("[DOC:%s] Updated tags after failure -> %s", doc_id, new_tags)
                    _clear_recovery_count(doc_id)
                except Exception as tag_exc:  # noqa: BLE001
                    logger.error("[DOC:%s] Failed to update tags after failure: %s", doc_id, tag_exc)
                    RUN_STATS.retry_later(doc_id)
            return
        if use_ai:
            # A real document went through, so the backend works: end any
            # outage (and its on-disk note marker) a test page reported.
            AI_HEALTH.mark_up()
            if ai_model and ai_model != Config.AI_OCR_MODEL:
                ai_model_health(ai_model).mark_up()
            RUN_STATS.docs_ai += 1
            ai_stats.scan_seconds = time.monotonic() - ocr_started
            RUN_STATS.add_ai(ai_stats)
            logger.info("[DOC:%s] AI OCR: %s", doc_id, ai_stats.describe())
        else:
            RUN_STATS.docs_paddle += 1
            RUN_STATS.paddle_seconds += time.monotonic() - ocr_started
            if ai_stats.pages:
                RUN_STATS.add_ai(ai_stats)
                logger.info(
                    "[DOC:%s] %d low-confidence page(s) sent to the LLM, %d replaced (%.1fs, tokens in/out %s)",
                    doc_id,
                    ai_stats.pages,
                    ai_stats.upgraded_pages,
                    ai_stats.seconds,
                    f"{ai_stats.tokens_in:,}/{ai_stats.tokens_out:,}"
                    if ai_stats.tokens_reported
                    else "not reported",
                )
        # Keep the page checkpoint if the full result couldn't be cached: it
        # still holds every page, so a retry needs no OCR either way.
        if _save_cached_text(doc_id, cache_key, extracted_text):
            checkpoint.discard()

    extracted_text = storable_text(extracted_text)  # also covers text cached by an older release

    # An empty result (blank page, unreadable photo) must not overwrite the
    # text paperless already has for the document; only the tags change.
    content = extracted_text if extracted_text.strip() else None
    if content is None:
        logger.warning("[DOC:%s] No text extracted; keeping the document's existing content", doc_id)

    # Over paperless' request-size limit the update fails on every retry
    # (GitHub issue #25). With PAPERLESS_MAX_CONTENT_BYTES set, store as much
    # as fits and keep the whole text on disk instead.
    truncated = False
    if content is not None and Config.PAPERLESS_MAX_CONTENT_BYTES:
        fitted = fit_content(content, Config.PAPERLESS_MAX_CONTENT_BYTES, doc_id)
        if fitted is not content:
            if Config.PAPERLESS_DRY_RUN or save_full_text(doc_id, content):
                logger.warning(
                    "[DOC:%s] Text is %s bytes, over PAPERLESS_MAX_CONTENT_BYTES=%s: %s the first %d of "
                    "%d characters; full text in %s",
                    doc_id,
                    f"{json_size(content):,}",
                    f"{Config.PAPERLESS_MAX_CONTENT_BYTES:,}",
                    "would store" if Config.PAPERLESS_DRY_RUN else "storing",
                    len(fitted),
                    len(content),
                    TRUNCATED_TEXT_DIR / f"{doc_id}.txt",
                )
                content, truncated = fitted, True
            else:
                logger.error(
                    "[DOC:%s] Not truncating: the full text couldn't be saved first; sending it whole", doc_id
                )

    add_tags = [Config.PAPERLESS_PROCESSED_TAG, Config.PAPERLESS_OUTPUT_TAG]
    remove_tags = [
        Config.PAPERLESS_ERROR_TAG,
        Config.PAPERLESS_PROCESSING_TAG,
        Config.PAPERLESS_SKIPPED_TAG,
        *input_tag_names(),
    ]
    # A later OCR whose text fits clears the mark from an earlier truncation.
    (add_tags if truncated else remove_tags).append(Config.PAPERLESS_TRUNCATED_TAG)

    if Config.PAPERLESS_DRY_RUN:
        logger.info(
            "[DOC:%s] DRY RUN: would %s, add tags %s and remove tags %s",
            doc_id,
            f"update content ({len(content or '')} chars)" if content is not None else "keep content",
            [t for t in add_tags if t],
            [t for t in remove_tags if t],
        )
        return

    payload_size = len(json.dumps(content).encode("utf-8")) if content is not None else 0
    if content is not None:
        logger.info("[DOC:%s] Updating content (%d bytes)", doc_id, payload_size)
    try:
        new_tags = update_document(doc_id, add=add_tags, remove=remove_tags, content=content)
        logger.info("[DOC:%s] Updated (chars=%d, tags=%s)", doc_id, len(content or ""), new_tags)
    except DocumentGoneError:
        logger.info("[DOC:%s] Deleted from paperless while it was being OCR'd; discarding result", doc_id)
    except requests.RequestException as exc:
        err_resp = getattr(exc, "response", None)
        detail = err_resp.text[:500] if err_resp is not None else ""
        logger.error(
            "[DOC:%s] Update failed: %s | payload=%d bytes | response=%r",
            doc_id,
            exc,
            payload_size,
            detail,
        )
        if err_resp is not None and err_resp.status_code in (400, 413) and payload_size > 2_500_000:
            logger.error(
                "[DOC:%s] paperless-ngx rejected the update, likely because it exceeds Django's "
                "default 2.5MB request body limit (DATA_UPLOAD_MAX_MEMORY_SIZE, configured on the "
                "paperless-ngx side). See docs/CONFIGURATION.md#troubleshooting to raise it, or set "
                "PAPERLESS_MAX_CONTENT_BYTES=2500000 to store a truncated text. The OCR result has "
                "been cached and will be retried automatically on the next run.",
                doc_id,
            )
        RUN_STATS.retry_later(doc_id)
        remove_processing_tag(doc_id)
        return
    _delete_cached_text(doc_id, cache_key)
    _clear_recovery_count(doc_id)


# ---------------------------------------------------------------------------
# Healthcheck HTTP server
# ---------------------------------------------------------------------------
TRIGGER_MODES = ("poll", "webhook")
# Largest webhook body we drain before answering 413. The payload is never
# used (the worker re-queries paperless by tag), so this only needs to fit
# a normal JSON/form body, not an attached document.
TRIGGER_MAX_BODY_BYTES = 1024 * 1024


class WakeSignal:
    """Wakes the daemon loop early when a webhook arrives.

    Wraps a ``threading.Event``. ``request()`` is called from the HTTP
    thread; ``wait()`` replaces the main loop's sleep between runs. Any
    number of requests that arrive during a run (or during one wait)
    coalesce into a single wake-up, so a burst of webhooks starts exactly
    one extra run rather than queueing one per request.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def request(self) -> None:
        """Ask the main loop to start a run as soon as it is idle."""
        self._event.set()

    def wait(self, timeout: float | None) -> bool:
        """Block until a run is requested or ``timeout`` seconds pass
        (``None`` waits indefinitely). Returns True if woken by a request.
        Clears the pending request so the next wait blocks again."""
        triggered = self._event.wait(timeout)
        self._event.clear()
        return triggered


WAKE = WakeSignal()


def _token_matches(handler: BaseHTTPRequestHandler, token: str) -> bool:
    """True if the request carries ``token`` as a Bearer token or in the
    X-Webhook-Token header. Uses a constant-time comparison."""
    candidates = []
    auth = handler.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        candidates.append(auth[7:].strip())
    header_token = handler.headers.get("X-Webhook-Token")
    if header_token is not None:
        candidates.append(header_token.strip())
    expected = token.encode()
    return any(hmac.compare_digest(c.encode(), expected) for c in candidates)


class HealthHandler(BaseHTTPRequestHandler):
    """Serves the worker's small HTTP API.

    ``GET /health``: 200 "OK" while the worker is idle or progressing,
    503 "STALE: ..." when a run has made no progress for longer than
    PAPERLESS_HEALTH_STALE_SECONDS (see ``Heartbeat``).

    ``GET /status``: JSON from ``WorkerStatus.snapshot()`` (state, document
    in progress with its page count, last run's counts, AI state), e.g. for
    a Homepage customapi widget.

    ``POST /trigger`` (only when PAPERLESS_TRIGGER_MODE=webhook): wakes the
    main loop so it polls paperless immediately. Answers 202 "queued";
    401 if PAPERLESS_WEBHOOK_TOKEN is set and not presented; 413 if the
    body exceeds TRIGGER_MAX_BODY_BYTES. In poll mode it is a 404.

    Each connection gets its own thread (see ``start_health_server``) and a
    socket timeout, so a client that connects and never sends a request
    can't block /health and get the container marked unhealthy.
    """

    # Seconds a connection may sit idle before it's dropped (applied by
    # StreamRequestHandler via socket.settimeout).
    timeout = 10

    def _reply(self, status: int, body: bytes = b"", content_type: str = "text/plain; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):  # noqa: N802 - required by BaseHTTPRequestHandler
        path = self.path.split("?", 1)[0]
        if path == "/health":
            healthy, detail = HEARTBEAT.status(Config.PAPERLESS_HEALTH_STALE_SECONDS)
            self._reply(200 if healthy else 503, b"OK" if healthy else f"STALE: {detail}".encode())
        elif path == "/status":
            body = json.dumps(STATUS.snapshot()).encode()
            self._reply(200, body, content_type="application/json")
        else:
            self._reply(404)

    def do_POST(self):  # noqa: N802 - required by BaseHTTPRequestHandler
        # Ignore any query string paperless adds from the webhook "params".
        if self.path.split("?", 1)[0] != "/trigger" or Config.PAPERLESS_TRIGGER_MODE != "webhook":
            self._reply(404)
            return

        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._reply(400, b"invalid Content-Length")
            return
        if length < 0 or length > TRIGGER_MAX_BODY_BYTES:
            self._reply(413, b"body too large (disable 'include document' on the webhook)")
            return
        # Drain the body even though it is unused: closing a socket with
        # unread data can make the client see a connection reset.
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)

        if Config.PAPERLESS_WEBHOOK_TOKEN and not _token_matches(self, Config.PAPERLESS_WEBHOOK_TOKEN):
            logger.warning("Rejected /trigger from %s: missing or wrong token", self.client_address[0])
            self._reply(401, b"unauthorized")
            return

        WAKE.request()
        logger.info("Run requested via webhook from %s", self.client_address[0])
        self._reply(202, b"queued")

    def log_message(self, format, *args):  # noqa: A002 - silence per-request logs
        pass


class DualStackHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server listening on IPv6 and IPv4 via one dual-stack socket."""

    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        # Explicitly allow IPv4-mapped connections on the IPv6 socket.
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def start_health_server() -> ThreadingHTTPServer:
    """Start the /health endpoint on a daemon thread.

    Prefers a dual-stack (IPv6 + IPv4) listener and falls back to IPv4-only
    when IPv6 is unavailable (e.g. kernel booted with ipv6.disable=1). Both
    are ThreadingHTTPServer (daemon threads, one per connection).
    """
    try:
        server: ThreadingHTTPServer = DualStackHTTPServer(("::", Config.PAPERLESS_HEALTH_PORT), HealthHandler)
        bind_desc = "[::] (dual-stack)"
    except OSError:
        server = ThreadingHTTPServer(("0.0.0.0", Config.PAPERLESS_HEALTH_PORT), HealthHandler)
        bind_desc = "0.0.0.0 (IPv4 only, IPv6 unavailable)"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Healthcheck server listening on %s port %d", bind_desc, server.server_address[1])
    return server


# ---------------------------------------------------------------------------
# Singleton guard
# ---------------------------------------------------------------------------
# Fixed path (not user-configurable): this is a defensive, in-container
# guard against *this* container ending up with two worker loops running
# at once -- e.g. a process supervisor or restart policy starting a
# replacement process before the previous one has fully exited. It is not
# meant to coordinate across multiple containers/hosts.
_SINGLETON_LOCK_PATH = "/tmp/paperless-paddle-ocr.lock"
_singleton_lock_fh = None  # kept open for the lifetime of the process
_cache_lock_fh = None  # the same, for OCR_CACHE_DIR/.worker.lock


def acquire_singleton_lock() -> None:
    """Make sure only one worker loop runs inside this container.

    Uses a non-blocking flock() on a fixed path. If a second instance of
    ocr_worker.py starts in the same container while the first is still
    running, it will fail to acquire the lock here and exit immediately
    instead of silently running a second, identical poll loop alongside
    the first. This is preventive concurrency hardening for GitHub issue #23;
    the reported duplicate execution was not conclusively reproduced.
    """
    global _singleton_lock_fh
    _singleton_lock_fh = open(_SINGLETON_LOCK_PATH, "a+")  # noqa: SIM115 - held for process lifetime
    try:
        fcntl.flock(_singleton_lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        logger.critical(
            "Another instance of the OCR worker already appears to be running "
            "in this container (lock held on %s). Refusing to start a second "
            "worker loop.",
            _SINGLETON_LOCK_PATH,
        )
        sys.exit(1)
    _singleton_lock_fh.seek(0)
    _singleton_lock_fh.truncate()
    _singleton_lock_fh.write(str(os.getpid()))
    _singleton_lock_fh.flush()


def acquire_cache_lock() -> None:
    """Refuse to share OCR_CACHE_DIR with a worker in another container.

    The /tmp lock can't see one (the same image started from Compose and a
    Quadlet, say). Two workers on one cache release each other's claims, OCR
    the same documents and mix up the recovery ledger, which is keyed by
    document ID. A file system without flock support only gets a warning.
    """
    global _cache_lock_fh
    path = Config.OCR_CACHE_DIR / ".worker.lock"
    try:
        _cache_lock_fh = open(path, "a+")  # noqa: SIM115 - held for process lifetime
        fcntl.flock(_cache_lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        logger.critical(
            "Another worker is using OCR_CACHE_DIR %s (lock held on %s). Run one worker per paperless "
            "instance, and give workers for different instances their own cache volume.",
            Config.OCR_CACHE_DIR,
            path,
        )
        sys.exit(1)
    except OSError as exc:
        logger.warning("Can't lock %s, so a second worker on this cache won't be noticed: %s", path, exc)


def use_cache_tmpdir() -> None:
    """Put temporary files on the cache volume, and clear what a killed worker left.

    PaddleX downloads a model to the temp dir and moves it into the cache.
    From /tmp, on another file system, that move is a file-by-file copy: a
    container stopped halfway left an incomplete model directory, which
    PaddleX trusts because it exists, so the engine never loaded again. On
    one file system the move is a single rename. Call with the cache lock held.
    """
    tmp = Config.OCR_CACHE_DIR / "tmp"
    try:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(mode=0o700, exist_ok=True)
    except OSError as exc:
        logger.warning("Can't use %s for temporary files: %s", tmp, exc)
        return
    tempfile.tempdir = str(tmp)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def validate_trigger_config() -> str | None:
    """Return an error message if the trigger settings can't work, else None.

    Only daemon mode is checked: oneshot runs once and never waits.
    """
    if Config.PAPERLESS_RUN_MODE == "oneshot":
        return None
    if Config.PAPERLESS_TRIGGER_MODE not in TRIGGER_MODES:
        return (
            f"PAPERLESS_TRIGGER_MODE must be one of {', '.join(TRIGGER_MODES)} "
            f"(got {Config.PAPERLESS_TRIGGER_MODE!r})."
        )
    if Config.PAPERLESS_INTERVAL_SECONDS < 0:
        return "PAPERLESS_INTERVAL_SECONDS must not be negative."
    if Config.PAPERLESS_WEBHOOK_COOLDOWN_SECONDS < 0:
        return "PAPERLESS_WEBHOOK_COOLDOWN_SECONDS must not be negative."
    if (
        Config.PAPERLESS_TRIGGER_MODE == "webhook"
        and not Config.PAPERLESS_WEBHOOK_TOKEN
        and not Config.PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED
    ):
        return (
            "PAPERLESS_TRIGGER_MODE=webhook needs PAPERLESS_WEBHOOK_TOKEN (e.g. `openssl rand -hex 32`), "
            "or set PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED=true to accept /trigger without one."
        )
    if Config.PAPERLESS_TRIGGER_MODE == "poll" and Config.PAPERLESS_INTERVAL_SECONDS == 0:
        return (
            "PAPERLESS_INTERVAL_SECONDS=0 disables polling, which is only valid with "
            "PAPERLESS_TRIGGER_MODE=webhook."
        )
    return None


RUN_MODES = ("daemon", "oneshot")
OCR_ENGINES = ("paddle", "onnxruntime", "openvino")
# Tag-role pairs allowed to share one tag (see "One done tag" in the docs).
_SHAREABLE_TAG_ROLES = {frozenset({"PAPERLESS_OUTPUT_TAG", "PAPERLESS_PROCESSED_TAG"})}


def validate_runtime_config() -> list[str]:
    """Return every problem with settings that would otherwise fail later,
    silently, or on every document.

    E.g. OCR_DPI=0 fails every document (error-tagging the whole queue), a
    negative PAPERLESS_DELAY_SECONDS aborts every run after one document, and
    PAPERLESS_PROCESSING_TAG equal to PAPERLESS_INPUT_TAG makes stale-claim
    recovery strip the input tag from every queued document.
    """
    errors: list[str] = []
    if Config.PAPERLESS_RUN_MODE not in RUN_MODES:
        errors.append(
            f"PAPERLESS_RUN_MODE must be one of {', '.join(RUN_MODES)} (got {Config.PAPERLESS_RUN_MODE!r})."
        )
    if Config.OCR_ENGINE not in OCR_ENGINES:
        errors.append(f"OCR_ENGINE must be one of {', '.join(OCR_ENGINES)} (got {Config.OCR_ENGINE!r}).")
    if Config.PAPERLESS_BASE_URL:
        parts = urlsplit(Config.PAPERLESS_BASE_URL)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            errors.append(
                f"PAPERLESS_BASE_URL must start with http:// or https:// (got {Config.PAPERLESS_BASE_URL!r})."
            )

    for name, value, minimum in (
        ("PAPERLESS_HTTP_TIMEOUT", Config.PAPERLESS_HTTP_TIMEOUT, None),
        ("OCR_DPI", Config.OCR_DPI, None),
        ("OCR_THREADS", Config.OCR_THREADS, None),
        ("PAPERLESS_DELAY_SECONDS", Config.PAPERLESS_DELAY_SECONDS, 0),
        ("PAPERLESS_STARTUP_TIMEOUT", Config.PAPERLESS_STARTUP_TIMEOUT, 0),
        ("PAPERLESS_MAX_CONTENT_BYTES", Config.PAPERLESS_MAX_CONTENT_BYTES, 0),
    ):
        if minimum is None and value <= 0:
            errors.append(f"{name} must be greater than 0 (got {value}).")
        elif minimum is not None and value < minimum:
            errors.append(f"{name} must not be negative (got {value}).")
    if 0 < Config.PAPERLESS_MAX_CONTENT_BYTES < MIN_CONTENT_BYTES:
        errors.append(
            f"PAPERLESS_MAX_CONTENT_BYTES must be 0 (no limit) or at least {MIN_CONTENT_BYTES:,} "
            f"(got {Config.PAPERLESS_MAX_CONTENT_BYTES:,}); paperless' default limit is 2,621,440."
        )
    if not 1 <= Config.PAPERLESS_HEALTH_PORT <= 65535:
        errors.append(f"PAPERLESS_HEALTH_PORT must be 1-65535 (got {Config.PAPERLESS_HEALTH_PORT}).")

    roles = {
        "PAPERLESS_INPUT_TAG": Config.PAPERLESS_INPUT_TAG,
        "PAPERLESS_OUTPUT_TAG": Config.PAPERLESS_OUTPUT_TAG,
        "PAPERLESS_ERROR_TAG": Config.PAPERLESS_ERROR_TAG,
        "PAPERLESS_TRUNCATED_TAG": Config.PAPERLESS_TRUNCATED_TAG,
        "PAPERLESS_PROCESSING_TAG": Config.PAPERLESS_PROCESSING_TAG,
        "PAPERLESS_PROCESSED_TAG": Config.PAPERLESS_PROCESSED_TAG,
        "PAPERLESS_SKIPPED_TAG": Config.PAPERLESS_SKIPPED_TAG,
        "PAPERLESS_AI_INPUT_TAG": ai_tag_name(),
    }
    for a, b in itertools.combinations(roles, 2):
        name_a, name_b = roles[a], roles[b]
        if name_a and name_b and name_a.lower() == name_b.lower() and {a, b} not in _SHAREABLE_TAG_ROLES:
            errors.append(f"{a} and {b} are both {name_a!r}; they must be different tags.")

    if Config.PAPERLESS_RUN_MODE == "daemon" and not Config.PAPERLESS_INPUT_TAG:
        if Config.PAPERLESS_REPROCESS:
            errors.append(
                "PAPERLESS_REPROCESS=true without PAPERLESS_INPUT_TAG would re-OCR every document on "
                "every poll; set an input tag, or use PAPERLESS_RUN_MODE=oneshot for a one-off pass."
            )
        elif not Config.PAPERLESS_PROCESSED_TAG:
            errors.append(
                "Without PAPERLESS_INPUT_TAG, PAPERLESS_PROCESSED_TAG must be set, or every document "
                "would be re-OCR'd on every poll."
            )
    return errors


def validate_ai_config() -> list[str]:
    """Every problem with the AI OCR settings (none when AI OCR is off).

    Settings given without AI_OCR_PROVIDER are an error rather than ignored,
    so a missing provider can't silently leave the AI tag unused.
    """
    if not ai_enabled():
        stray = [
            name
            for name in (
                "AI_OCR_MODEL",
                "AI_OCR_BASE_URL",
                "AI_OCR_API_KEY",
                "AI_OCR_TAG_MODELS",
                "AI_OCR_LOW_CONFIDENCE",
            )
            if getattr(Config, name)
        ]
        stray += [f"AI_OCR_API_KEY_{u.name.upper()}" for u in USERS if u.ai_key]
        if stray:
            return [f"{', '.join(stray)} set but AI_OCR_PROVIDER isn't; set it to enable AI OCR."]
        return []

    errors: list[str] = []
    for key in {ai_api_key(u) for u in USERS} or {Config.AI_OCR_API_KEY}:
        for problem in vision_llm.endpoint_problems(
            Config.AI_OCR_PROVIDER, Config.AI_OCR_BASE_URL, Config.AI_OCR_MODEL, key
        ):
            if problem not in errors:
                errors.append(problem)
    if not Config.PAPERLESS_AI_INPUT_TAG:
        errors.append("PAPERLESS_AI_INPUT_TAG must not be empty when AI OCR is enabled.")
    try:
        routed = parse_ai_tag_models(Config.AI_OCR_TAG_MODELS)
    except ValueError as exc:
        errors.append(str(exc))
        routed = {}
    if routed:
        try:
            paddle_tags = list(get_tag_models())
        except ValueError:  # reported by validate_ocr_model_config
            paddle_tags = []
        taken = {
            name.lower(): var
            for var, name in (
                ("PAPERLESS_INPUT_TAG", Config.PAPERLESS_INPUT_TAG),
                ("PAPERLESS_OUTPUT_TAG", Config.PAPERLESS_OUTPUT_TAG),
                ("PAPERLESS_ERROR_TAG", Config.PAPERLESS_ERROR_TAG),
                ("PAPERLESS_TRUNCATED_TAG", Config.PAPERLESS_TRUNCATED_TAG),
                ("PAPERLESS_PROCESSING_TAG", Config.PAPERLESS_PROCESSING_TAG),
                ("PAPERLESS_PROCESSED_TAG", Config.PAPERLESS_PROCESSED_TAG),
                ("PAPERLESS_SKIPPED_TAG", Config.PAPERLESS_SKIPPED_TAG),
                ("PAPERLESS_AI_INPUT_TAG", Config.PAPERLESS_AI_INPUT_TAG),
                *(("OCR_TAG_MODELS", tag) for tag in paddle_tags),
            )
            if name
        }
        for tag in routed:
            if tag.lower() in taken:
                errors.append(
                    f"AI_OCR_TAG_MODELS tag {tag!r} is also {taken[tag.lower()]}; use a separate tag."
                )
    if not Config.PAPERLESS_INPUT_TAG:
        errors.append("AI OCR needs PAPERLESS_INPUT_TAG so documents can be told apart from the AI queue.")
    for name, value in (
        ("AI_OCR_TIMEOUT", Config.AI_OCR_TIMEOUT),
        ("AI_OCR_MAX_TOKENS", Config.AI_OCR_MAX_TOKENS),
        ("AI_OCR_DPI", Config.AI_OCR_DPI),
    ):
        if value <= 0:
            errors.append(f"{name} must be greater than 0 (got {value}).")
    for name, value in (
        ("AI_OCR_RETRIES", Config.AI_OCR_RETRIES),
        ("AI_OCR_MAX_DIMENSION", Config.AI_OCR_MAX_DIMENSION),
        ("AI_OCR_MAX_PAGES", Config.AI_OCR_MAX_PAGES),
        ("AI_OCR_NUM_CTX", Config.AI_OCR_NUM_CTX),
    ):
        if value < 0:
            errors.append(f"{name} must not be negative (got {value}).")
    if not 0 <= Config.AI_OCR_LOW_CONFIDENCE < 1:
        errors.append(
            f"AI_OCR_LOW_CONFIDENCE must be from 0 (off) to below 1 (got {Config.AI_OCR_LOW_CONFIDENCE})."
        )
    temperature = Config.AI_OCR_TEMPERATURE
    if temperature is not None and not 0 <= temperature <= 2:
        errors.append(f"AI_OCR_TEMPERATURE must be between 0 and 2 (got {temperature}).")
    return errors


def install_signal_handlers() -> None:
    """Turn SIGTERM/SIGINT into a graceful stop.

    As PID 1 in a container, Python with no SIGTERM handler ignores it, so
    `podman stop` would wait out its timeout and SIGKILL the worker
    mid-document. The first signal sets SHUTDOWN: the current page finishes
    and is checkpointed, the document is released, and the worker exits 0.
    A second signal exits immediately.
    """

    def handler(signum, _frame):
        name = signal.Signals(signum).name
        if SHUTDOWN.is_set():
            logger.warning("Second %s received; exiting immediately", name)
            os._exit(128 + signum)
        SHUTDOWN.set()
        WAKE.request()
        logger.info("%s received; stopping after the current page (send again to force)", name)

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)


# How soon a webhook-only worker (PAPERLESS_INTERVAL_SECONDS=0) retries work
# that a run left queued. Nothing else would: the webhook already fired.
WEBHOOK_ONLY_RETRY_SECONDS = 3600


def wait_for_next_run(run_ended_at: float, retry: bool = False) -> bool:
    """Block the daemon loop until the next run should start.

    Returns on the fallback timer (``next_wait_timeout``, which ``retry`` is
    passed to) or on a webhook.
    A webhook-triggered run never starts sooner than
    PAPERLESS_WEBHOOK_COOLDOWN_SECONDS after the previous run ended
    (``run_ended_at``, a ``time.monotonic()`` value). This breaks the
    feedback loop where the worker's own tag edits fire the paperless
    workflow again: e.g. a document whose final update keeps failing gets
    its processing tag removed, which is a "Document Updated" event that
    would otherwise re-trigger an immediate retry, forever. Webhooks that
    arrive during the cooldown are folded into the run that follows it.

    Returns True if the run was triggered by a webhook. Raises
    ShutdownRequested if the worker was asked to stop while waiting (the
    signal handler wakes the wait).
    """
    timeout = next_wait_timeout(retry)
    logger.debug("Waiting %s ...", f"up to {timeout:g}s" if timeout else "for a webhook")
    # In poll mode only the signal handler calls WAKE.request(), so this is
    # a plain, interruptible sleep.
    triggered = WAKE.wait(timeout)
    if SHUTDOWN.is_set():
        raise ShutdownRequested
    if triggered and Config.PAPERLESS_WEBHOOK_COOLDOWN_SECONDS > 0:
        remaining = Config.PAPERLESS_WEBHOOK_COOLDOWN_SECONDS - (time.monotonic() - run_ended_at)
        if remaining > 0:
            logger.info("Webhook received; starting run after %.0fs cooldown", remaining)
            _interruptible_sleep(remaining)
            # Requests that arrived during the cooldown are served by this run.
            WAKE.wait(0)
    return triggered


def next_wait_timeout(retry: bool = False) -> float | None:
    """Seconds the daemon loop waits between runs; None means wait for a
    webhook only (webhook mode with the fallback poll disabled). ``retry``
    says the last run failed or left documents queued."""
    return Config.PAPERLESS_INTERVAL_SECONDS or (WEBHOOK_ONLY_RETRY_SECONDS if retry else None)


def preload_custom_ocr_engine() -> None:
    """Build non-default OCR engines at startup so bad model names fail fast.

    The default engine is normally built lazily on the first document. With
    a non-PP-OCRv6 language or an explicit OCR_REC_MODEL, a typo in a model
    name or an unknown language would make every document in the run fail
    and get the error tag, so build it up front and exit instead. Every
    model named in OCR_TAG_MODELS is built here too, for the same reason;
    engines are cached, so this also saves the load time on first use.
    """
    to_build: list[tuple[str, ModelKwargs | None]] = []
    # A non-paddle OCR_ENGINE can fail to load any model (missing ONNX
    # package, a GPU that won't compile it), so check it up front too.
    if not uses_default_ocr_models() or Config.OCR_ENGINE != "paddle":
        to_build.append(("default model", None))
    for tag, tag_kwargs in get_tag_models().items():
        to_build.append((f"tag {tag!r}", tag_kwargs))
    for source, model_kwargs in to_build:
        try:
            get_ocr_engine(model_kwargs)
        except Exception as exc:  # noqa: BLE001 - any init failure is a config error here
            described = (
                describe_model_kwargs(model_kwargs) if model_kwargs is not None else describe_ocr_models()
            )
            logger.error("Couldn't initialise PaddleOCR with %s (%s): %s", described, source, exc)
            sys.exit(1)


def ensure_model_tags_exist() -> None:
    """Create any missing OCR_TAG_MODELS tags in paperless.

    Done at startup so the tags appear in paperless' tag picker before
    anyone has to type them, and so a failure to resolve them shows up
    once instead of on every document.
    """
    for tag in get_tag_models():
        get_or_create_tag_id(tag)
    resolve_ai_tag_ids()


def required_tag_names() -> list[str]:
    """Every tag name the worker reads or writes (shared by all users)."""
    names = [
        *input_tag_names(),
        Config.PAPERLESS_PROCESSING_TAG,
        Config.PAPERLESS_PROCESSED_TAG,
        Config.PAPERLESS_SKIPPED_TAG,
        Config.PAPERLESS_OUTPUT_TAG,
        Config.PAPERLESS_ERROR_TAG,
        Config.PAPERLESS_TRUNCATED_TAG,
        *get_tag_models(),
    ]
    return sorted({n for n in names if n})


def warn_invisible_tags(user: PaperlessUser) -> list[str]:
    """Warn about shared tags the current user's token can't see; returns their names.

    Tags are meant to be created once by an admin and shared with every
    user. A tag a user can't see would be silently re-created under their own
    account by get_or_create_tag_id, splitting the queue, so say so at startup.
    """
    missing: list[str] = []
    for name in required_tag_names():
        try:
            resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/tags/", params={"name__iexact": name})
            resp.raise_for_status()
            found = _json_dict(resp, f"tag lookup for {name!r}").get("results")
        except requests.RequestException as exc:
            # Only a startup hint: never let it stop the worker.
            logger.warning("Couldn't check tag visibility for user %s: %s", user.label, exc)
            return missing
        if not found:
            missing.append(name)
    if missing:
        logger.warning(
            "User %s can't see tag(s) %s. Create them once as an admin and share them with every user "
            "(View/Change); otherwise each user ends up with a private copy.",
            user.label,
            ", ".join(missing),
        )
    return missing


def connect_users(users: list[PaperlessUser]) -> None:
    """Wait for paperless as every user and set up the shared tags.

    Single user: a rejected token stops the worker, as before. Several
    users: a rejected token is logged and that user is skipped here (each
    run still tries them and logs the failure), because exiting would make
    the restart policy loop forever and starve every other user. Startup
    fails only when every token is rejected. Missing tags are created by the
    first accepted user; later users only get the visibility warning.
    """
    tags_ready = False
    rejected: list[str] = []
    for user in users:
        use_user(user)
        try:
            wait_for_paperless()
        except PaperlessAuthError as exc:
            if len(users) <= 1:
                raise
            logger.error("%s User %s is skipped until it's fixed; other users carry on.", exc, user.label)
            rejected.append(user.label)
            continue
        try:
            if not tags_ready:
                ensure_model_tags_exist()
                tags_ready = True
            else:
                warn_invisible_tags(user)
        except requests.RequestException as exc:
            # Tags are created on demand during runs anyway.
            logger.warning("Startup tag setup as user %s failed, continuing: %s", user.label, exc)
    if users and len(rejected) == len(users):
        raise PaperlessAuthError(f"Paperless rejected the token of every user ({', '.join(rejected)}).")


def run_users(users: list[PaperlessUser] | None = None) -> None:
    """One polling run for every user, one after another.

    A single user behaves exactly like run_once(). With several, a failure
    for one user (revoked token, paperless error) is logged and the others
    still run; the run then fails so oneshot mode exits non-zero.
    OCREngineUnavailableError and ShutdownRequested stop everyone: they are
    about the shared engine or the process, not one account.
    """
    users = users or USERS
    global RUN_STATS
    RUN_STATS = RunStats()
    try:
        if len(users) <= 1:
            if users:
                use_user(users[0])
            run_once()
            return
        failed: list[str] = []
        for user in users:
            if SHUTDOWN.is_set():
                raise ShutdownRequested
            logger.info("--- User %s ---", user.label)
            use_user(user)
            try:
                run_once()
            except (OCREngineUnavailableError, ShutdownRequested):
                raise
            except Exception as exc:  # noqa: BLE001 - one user's failure must not starve the others
                logger.error("Run failed for user %s: %s", user.label, exc, exc_info=True)
                failed.append(user.label)
        if failed:
            raise RuntimeError(f"Run failed for user(s): {', '.join(failed)}")
    finally:
        log_run_summary()


def run_once() -> None:
    """One polling run: recover stale claims, then OCR every queued document.

    Tag IDs are re-resolved at the start of every run, so a tag deleted and
    recreated in paperless between runs is picked up without a restart. An
    unexpected error on one document is logged and the run moves on to the
    next; that document keeps its processing tag, so stale-claim recovery
    retries it next run and eventually gives up on it if it keeps failing.

    AIBackendUnavailableError holds only the AI-tagged documents for the rest
    of the run (others carry on). OCREngineUnavailableError ends the run with
    the remaining documents untouched, and ShutdownRequested propagates to main().
    """
    _TAG_ID_CACHE.clear()
    recover_stale_claims()
    docs = fetch_candidate_documents()
    logger.info("Found %d document(s) to process", len(docs))
    RUN_STATS.docs_found += len(docs)

    ai_tag_ids = resolve_ai_tag_ids()

    def is_ai_doc(doc: dict) -> bool:
        return bool(ai_tag_ids & set(get_tag_ids_from_doc(doc)))

    ai_docs = [d for d in docs if is_ai_doc(d)]
    hold_ai = bool(ai_docs) and not ai_gate(ai_docs)
    # Routed AI models found unusable this run; only their documents wait.
    held_models: set[str] = set()

    def routed_model(doc: dict) -> str | None:
        try:
            return select_ai_model_for_doc(get_tag_ids_from_doc(doc))[0]
        except AITagConflictError:
            return None  # process_document reports the conflict

    for doc in docs:
        if SHUTDOWN.is_set():
            raise ShutdownRequested
        if hold_ai and is_ai_doc(doc):
            logger.info("[DOC:%s] Held: AI OCR backend is unreachable", doc.get("id"))
            RUN_STATS.hold(doc["id"])
            continue
        if held_models and is_ai_doc(doc) and (model := routed_model(doc)) in held_models:
            logger.info("[DOC:%s] Held: AI OCR model %r is unavailable", doc.get("id"), model)
            RUN_STATS.hold(doc["id"])
            continue
        try:
            process_document(doc)
        except AIBackendUnavailableError:
            hold_ai = True
            # Note the document that was just held: earlier AI documents in
            # this run may already be done and no longer on hold.
            if AI_HEALTH.claim_notice() and not Config.PAPERLESS_DRY_RUN:
                notify_ai_down(doc["id"])
            continue
        except AIModelUnavailableError as exc:
            held_models.add(exc.model)
            health = ai_model_health(exc.model)
            health.mark_down()
            if health.claim_notice() and not Config.PAPERLESS_DRY_RUN:
                notify_ai_down(doc["id"], health=health, model=exc.model, tags=exc.tags)
            continue
        except OCREngineUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad doc shouldn't end the run
            logger.error(
                "[DOC:%s] Unexpected error, moving on to the next document: %s",
                doc.get("id"),
                exc,
                exc_info=True,
            )
            if doc.get("id"):
                RUN_STATS.retry_later(doc["id"])
        finally:
            STATUS.end_document()
        _interruptible_sleep(Config.PAPERLESS_DELAY_SECONDS)


def main() -> None:
    global USERS
    errors = list(CONFIG_ERRORS)
    USERS, user_errors = build_users()
    errors.extend(user_errors)
    if not Config.PAPERLESS_BASE_URL:
        errors.append("PAPERLESS_BASE_URL is required.")
    if not USERS and not user_errors:
        errors.append("PAPERLESS_API_TOKEN is required (or list users in PAPERLESS_USERS).")
    errors.extend(validate_runtime_config())
    errors.extend(validate_ai_config())
    if not errors:
        errors.extend(validate_ocr_engine_runtime())
    for check in (validate_trigger_config, validate_ocr_model_config):
        error = check()
        if error:
            errors.append(error)
    if errors:
        for error in errors:
            logger.error(error)
        sys.exit(1)

    logger.info("=== Configuration ===")
    logger.info("PAPERLESS_BASE_URL     : %s", Config.PAPERLESS_BASE_URL)
    if len(USERS) > 1 or (USERS and USERS[0].name):
        for user in USERS:
            logger.info(
                "PAPERLESS USER         : %s (token set, AI key %s)",
                user.label,
                "own" if user.ai_key else "shared" if Config.AI_OCR_API_KEY else "(none)",
            )
    logger.info("PAPERLESS_INPUT_TAG    : %s", Config.PAPERLESS_INPUT_TAG or "(none - process all)")
    logger.info("PAPERLESS_OUTPUT_TAG   : %s", Config.PAPERLESS_OUTPUT_TAG or "(none)")
    logger.info(
        "MAX CONTENT BYTES      : %s",
        f"{Config.PAPERLESS_MAX_CONTENT_BYTES:,} (longer text is truncated, tag "
        f"{Config.PAPERLESS_TRUNCATED_TAG or '(none)'})"
        if Config.PAPERLESS_MAX_CONTENT_BYTES
        else "(no limit)",
    )
    logger.info("PAPERLESS_PROCESSING_TAG: %s", Config.PAPERLESS_PROCESSING_TAG)
    logger.info("PAPERLESS_PROCESSED_TAG : %s", Config.PAPERLESS_PROCESSED_TAG)
    logger.info(
        "EMBEDDED PDF TEXT      : %s",
        f"reused (tag {Config.PAPERLESS_SKIPPED_TAG})" if Config.PAPERLESS_USE_EMBEDDED_TEXT else "ignored",
    )
    logger.info("PAPERLESS_REPROCESS    : %s", Config.PAPERLESS_REPROCESS)
    logger.info("PAPERLESS_DRY_RUN      : %s", Config.PAPERLESS_DRY_RUN)
    logger.info(
        "STALE CLAIM RECOVERY   : %s",
        f"on (max {Config.PAPERLESS_MAX_RECOVERIES})" if Config.PAPERLESS_RECOVER_STALE_CLAIMS else "off",
    )
    logger.info("PAPERLESS_RUN_MODE     : %s", Config.PAPERLESS_RUN_MODE)
    if Config.PAPERLESS_TRIGGER_MODE == "webhook":
        logger.info(
            "TRIGGER                : webhook (POST /trigger on :%d, token %s, cooldown %ds), fallback poll %s",
            Config.PAPERLESS_HEALTH_PORT,
            "required" if Config.PAPERLESS_WEBHOOK_TOKEN else "NOT required (unauthenticated)",
            Config.PAPERLESS_WEBHOOK_COOLDOWN_SECONDS,
            f"every {Config.PAPERLESS_INTERVAL_SECONDS}s" if Config.PAPERLESS_INTERVAL_SECONDS else "off",
        )
    else:
        logger.info("TRIGGER                : poll every %ds", Config.PAPERLESS_INTERVAL_SECONDS)
    logger.info(
        "OCR_LANG / TIER / ENGN : %s / %s / %s%s",
        Config.OCR_LANG,
        Config.OCR_TIER,
        Config.OCR_ENGINE,
        f" (OpenVINO device {Config.OCR_OPENVINO_DEVICE})" if Config.OCR_ENGINE == "openvino" else "",
    )
    logger.info("OCR MODELS             : %s", describe_ocr_models())
    tag_models = get_tag_models()
    if tag_models:
        for tag, model_kwargs in tag_models.items():
            logger.info("OCR TAG MODEL          : %s -> %s", tag, describe_model_kwargs(model_kwargs))
    else:
        logger.info("OCR TAG MODELS         : (none - every document uses the default model)")
    if not PPOCRV6_LANGS_FROM_PADDLEOCR:
        logger.warning(
            "Couldn't read PaddleOCR's PP-OCRv6 language list; only %s use PP-OCRv6, "
            "other languages use PaddleOCR's PP-OCRv5 models.",
            ", ".join(sorted(PPOCRV6_LANGS)),
        )
    if ai_enabled():
        ai = ai_settings()
        logger.info("AI OCR                 : on, tag %s (pages are sent to that server)", ai_tag_name())
        for tag, model in ai_tag_models().items():
            logger.info("AI_OCR TAG MODEL       : %s -> %s", tag, model)
        logger.info(
            "AI_OCR FALLBACK        : %s",
            "on (a page the LLM leaves empty is retried with PaddleOCR)" if Config.AI_OCR_FALLBACK else "off",
        )
        logger.info(
            "AI_OCR LOW_CONFIDENCE  : %s",
            f"below {Config.AI_OCR_LOW_CONFIDENCE:g}: PaddleOCR pages are re-read by the LLM (pages of "
            f"'{Config.PAPERLESS_INPUT_TAG}' documents are sent to that server)"
            if low_confidence_enabled()
            else "off",
        )
        logger.info("AI_OCR PROVIDER/MODEL  : %s (%s) / %s", ai.provider, ai.protocol, ai.model)
        logger.info("AI_OCR BASE_URL        : %s", ai.base_url)
        logger.info("AI_OCR API_KEY         : %s", "set" if ai.api_key else "(none)")
        logger.info(
            "AI_OCR DPI / MAX_DIM   : %s / %s px, max pages %s",
            Config.AI_OCR_DPI,
            ai.max_dimension,
            Config.AI_OCR_MAX_PAGES or "(no limit)",
        )
        logger.info(
            "AI_OCR TIMEOUT/RETRIES : %ss / %s, max tokens %s, temperature %s",
            ai.timeout,
            ai.retries,
            ai.max_tokens,
            "(provider default)" if ai.temperature is None else ai.temperature,
        )
        if ai.protocol == "ollama":
            logger.info("AI_OCR NUM_CTX         : %s", ai.num_ctx or "(server default)")
        if ai.protocol == "azure":
            logger.info("AI_OCR AZURE_API_VER   : %s", ai.api_version)
        logger.info(
            "AI_OCR PROMPT          : %s",
            "custom (AI_OCR_PROMPT)"
            if Config.AI_OCR_PROMPT != vision_llm.DEFAULT_PROMPT
            else "built-in default",
        )
        logger.info("AI_OCR PROMPT TEXT     : %s", " ".join(Config.AI_OCR_PROMPT.split()))
        logger.info(
            "AI_OCR STARTUP_CHECK   : %s",
            "on (test page sent in background)" if Config.AI_OCR_STARTUP_CHECK else "off",
        )
        if Config.AI_OCR_STARTUP_CHECK:
            logger.info(
                "AI_OCR STARTUP_WAIT    : %s",
                f"first scan waits up to {Config.AI_OCR_STARTUP_WAIT}s for the LLM"
                if Config.AI_OCR_STARTUP_WAIT > 0
                else "off (first scan does not wait)",
            )
    else:
        logger.info("AI OCR                 : off (set AI_OCR_PROVIDER to enable)")
    logger.info("OCR_DPI / THREADS      : %s / %s", Config.OCR_DPI, Config.OCR_THREADS)
    logger.info("DOC ORIENT / UNWARP    : %s / %s", Config.OCR_DOC_ORIENTATION, Config.OCR_DOC_UNWARPING)
    logger.info("OCR_PROGRESS_PERCENT   : %s", Config.OCR_PROGRESS_PERCENT or "(disabled)")
    logger.info("OCR_MAX_PAGE_PIXELS    : %s", Config.OCR_MAX_PAGE_PIXELS or "(no limit)")
    logger.info("DOWNLOAD ORIGINAL      : %s", Config.PAPERLESS_DOWNLOAD_ORIGINAL)
    logger.info(
        "TAG WRITES             : %s",
        "atomic (bulk_edit modify_tags)" if Config.PAPERLESS_ATOMIC_TAGS else "whole list (PATCH)",
    )
    logger.info(
        "HTTP timeout / stale   : %ss / %ss",
        Config.PAPERLESS_HTTP_TIMEOUT,
        Config.PAPERLESS_HEALTH_STALE_SECONDS or "(disabled)",
    )
    logger.info(
        "LOG HEARTBEAT          : %s",
        f"after {_format_duration(Config.LOG_HEARTBEAT_SECONDS)} without log output"
        if Config.LOG_HEARTBEAT_SECONDS > 0
        else "off",
    )
    logger.info("======================")

    acquire_singleton_lock()
    acquire_cache_lock()
    use_cache_tmpdir()
    install_signal_handlers()
    try:
        # Serve /health before the slow startup steps (model downloads, waiting
        # for paperless), so the container healthcheck has something to hit.
        start_health_server()
        start_log_heartbeat()
        prune_results_cache(max_age_days=0)  # half-written files only; by age after each run
        preload_custom_ocr_engine()
        probes = start_ai_probe(USERS)
        connect_users(USERS)
        wait_for_ai_probe(probes)

        while True:
            # A stop requested during the slow startup steps (model
            # downloads) must not start a run, which begins with tag writes.
            if SHUTDOWN.is_set():
                raise ShutdownRequested
            HEARTBEAT.set_busy(True)
            STATUS.begin_run()
            run_failed = False
            try:
                logger.info("=== Starting OCR run ===")
                run_users()
                logger.info("=== Run completed ===")
            except Exception as exc:  # noqa: BLE001 - keep the daemon alive
                logger.error("Run failed: %s", exc, exc_info=True)
                run_failed = True
            finally:
                HEARTBEAT.set_busy(False)
                STATUS.end_run(RUN_STATS, ok=not run_failed)
            if not run_failed:
                prune_results_cache(keep=RUN_STATS.queued_ids)

            if Config.PAPERLESS_RUN_MODE == "oneshot":
                if run_failed:
                    # A systemd timer or cron job must see the failure.
                    logger.error("Oneshot mode - exiting with an error because the run failed.")
                    sys.exit(1)
                logger.info("Oneshot mode - exiting.")
                break

            retry = run_failed or bool(RUN_STATS.queued_ids)
            STATUS.set_next_run(next_wait_timeout(retry))
            logger.info("Idle: %s", STATUS.describe_next_run())
            wait_for_next_run(run_ended_at=time.monotonic(), retry=retry)
    except ShutdownRequested:
        STATUS.set_state("stopping")
        logger.info("Worker stopped.")


if __name__ == "__main__":
    main()
