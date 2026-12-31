#!/usr/bin/env python3
"""
Paperless-ngx PaddleOCR Worker
===============================
Polls a paperless-ngx instance for documents tagged for OCR, runs PaddleOCR
(PP-OCRv6) against the PDF/image content, and writes the extracted text back
to the document via the paperless-ngx API.

PDF pages are rendered with PDFium (no poppler / system OCR binaries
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
                           tag edit made at the same moment isn't lost;
                           paperless 3.5+ only queues it, so PATCH is used there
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
PAPERLESS_PARTIAL_TAG     Tag added to a document finished with pages that
                           couldn't be read, each marked in the text (default:
                           ocr_partial); removed when a later OCR reads them all
PAPERLESS_REVIEW_TAG      Tag added to a document PaddleOCR was unsure about,
                           see OCR_REVIEW_CONFIDENCE (optional); removed when
                           a later OCR is surer or the LLM has read it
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
OCR_PAGE_TIMEOUT    Seconds PaddleOCR may take for one page before its process
                     is killed and the page tried once more (default: 600;
                     0 = no limit)
OCR_MAX_FAILED_PAGES
                    Pages that may stay unreadable after that second try, by
                     PaddleOCR or the LLM. Up to this many are marked in the
                     text; one more fails the document (default: 5; 0 = any
                     unreadable page fails it)
OCR_DOC_ORIENTATION Classify and correct whole-page rotation (0/90/180/270)
                     before OCR ("true"/"false", default: true). Loads the
                     PP-LCNet_x1_0_doc_ori model.
OCR_DOC_UNWARPING   Straighten curved/warped pages (e.g. phone photos of
                     books) before OCR with the UVDoc model ("true"/"false",
                     default: true). Adds noticeable time per page and can
                     slightly degrade flat scans and digital PDFs.
OCR_JOIN_ROWS       Keep text that stands side by side, such as a table row, on one line
                     ("true"/"false", default: true). "false" puts every piece of
                     text on its own line
OCR_REVIEW_CONFIDENCE
                    0-1 (default: 0.8; 0 = off). A document with a page whose
                     average confidence is below this is listed by /status and
                     gets PAPERLESS_REVIEW_TAG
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
AI_OCR_MAX_PAGES_PER_DAY
                    Pages sent to the LLM per calendar day (TZ), all users
                     together; AI documents beyond it wait until tomorrow
                     (default: 0 = no limit)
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

import os
import signal
import sys
import threading
import time

import vision_llm
from worker import (
    accounts,
    configuration,
    http_api,
    ledgers,
    ocr_cache,
    paddle_engine,
    pipeline,
    runtime,
    startup,
    tag_config,
    vision,
    worker_status,
)
from worker.configuration import Config
from worker.ocr_process import OCR_PROCESS
from worker.runtime import SHUTDOWN, ShutdownRequested, logger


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
        http_api.WAKE.request()
        logger.info("%s received; stopping after the current page (send again to force)", name)

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)


# How soon a webhook-only worker (PAPERLESS_INTERVAL_SECONDS=0) retries work
# that a run left queued. Nothing else would: the webhook already fired.
WEBHOOK_ONLY_RETRY_SECONDS = 3600

# How soon to look once more after a run that a webhook started. paperless
# sends "Document Added" webhooks before it commits the document (it copies
# the files in between), so that run can be too early to see it. With polling
# off nothing would come back for it.
WEBHOOK_RECHECK_SECONDS = 60


def wait_for_next_run(run_ended_at: float, retry: bool = False, recheck: bool = False) -> bool:
    """Block the daemon loop until the next run should start.

    Returns on the fallback timer (``next_wait_timeout``, which ``retry`` and
    ``recheck`` are passed to) or on a webhook.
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
    timeout = next_wait_timeout(retry, recheck)
    logger.debug("Waiting %s ...", f"up to {timeout:g}s" if timeout else "for a webhook")
    # In poll mode only the signal handler calls WAKE.request(), so this is
    # a plain, interruptible sleep.
    triggered = http_api.WAKE.wait(timeout)
    if SHUTDOWN.is_set():
        raise ShutdownRequested
    if triggered and Config.PAPERLESS_WEBHOOK_COOLDOWN_SECONDS > 0:
        remaining = Config.PAPERLESS_WEBHOOK_COOLDOWN_SECONDS - (time.monotonic() - run_ended_at)
        if remaining > 0:
            logger.info("Webhook received; starting run after %.0fs cooldown", remaining)
            runtime._interruptible_sleep(remaining)
            # Requests that arrived during the cooldown are served by this run.
            http_api.WAKE.wait(0)
    return triggered


def next_wait_timeout(retry: bool = False, recheck: bool = False) -> float | None:
    """Seconds the daemon loop waits between runs; None means wait for a
    webhook only (webhook mode with the fallback poll disabled). ``retry``
    says the last run failed or left documents queued, ``recheck`` that a
    webhook started it."""
    timeout = Config.PAPERLESS_INTERVAL_SECONDS or (WEBHOOK_ONLY_RETRY_SECONDS if retry else None)
    return min(timeout or WEBHOOK_RECHECK_SECONDS, WEBHOOK_RECHECK_SECONDS) if recheck else timeout


def main() -> None:
    errors = list(configuration.CONFIG_ERRORS)
    accounts.USERS, user_errors = accounts.build_users()
    errors.extend(user_errors)
    if not Config.PAPERLESS_BASE_URL:
        errors.append("PAPERLESS_BASE_URL is required.")
    if not accounts.USERS and not user_errors:
        errors.append("PAPERLESS_API_TOKEN is required (or list users in PAPERLESS_USERS).")
    errors.extend(startup.validate_runtime_config())
    errors.extend(startup.validate_ai_config())
    if not errors:
        errors.extend(paddle_engine.validate_ocr_engine_runtime())
    for check in (startup.validate_trigger_config, paddle_engine.validate_ocr_model_config):
        error = check()
        if error:
            errors.append(error)
    if errors:
        for error in errors:
            logger.error(error)
        sys.exit(1)

    logger.info("=== Configuration ===")
    logger.info("PAPERLESS_BASE_URL     : %s", Config.PAPERLESS_BASE_URL)
    if len(accounts.USERS) > 1 or (accounts.USERS and accounts.USERS[0].name):
        for user in accounts.USERS:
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
    logger.info("OCR MODELS             : %s", paddle_engine.describe_ocr_models())
    tag_models = paddle_engine.get_tag_models()
    if tag_models:
        for tag, model_kwargs in tag_models.items():
            logger.info(
                "OCR TAG MODEL          : %s -> %s", tag, paddle_engine.describe_model_kwargs(model_kwargs)
            )
    else:
        logger.info("OCR TAG MODELS         : (none - every document uses the default model)")
    if not paddle_engine.PPOCRV6_LANGS_FROM_PADDLEOCR:
        logger.warning(
            "Couldn't read PaddleOCR's PP-OCRv6 language list; only %s use PP-OCRv6, "
            "other languages use PaddleOCR's PP-OCRv5 models.",
            ", ".join(sorted(paddle_engine.v6_languages())),
        )
    if tag_config.ai_enabled():
        ai = vision.ai_settings()
        logger.info(
            "AI OCR                 : on, tag %s (pages are sent to that server)", tag_config.ai_tag_name()
        )
        for tag, model in tag_config.ai_tag_models().items():
            logger.info("AI_OCR TAG MODEL       : %s -> %s", tag, model)
        logger.info(
            "AI_OCR FALLBACK        : %s",
            "on (a page the LLM leaves empty is retried with PaddleOCR)" if Config.AI_OCR_FALLBACK else "off",
        )
        logger.info(
            "AI_OCR LOW_CONFIDENCE  : %s",
            f"below {Config.AI_OCR_LOW_CONFIDENCE:g}: PaddleOCR pages are re-read by the LLM (pages of "
            f"'{Config.PAPERLESS_INPUT_TAG}' documents are sent to that server)"
            if tag_config.low_confidence_enabled()
            else "off",
        )
        logger.info("AI_OCR PROVIDER/MODEL  : %s (%s) / %s", ai.provider, ai.protocol, ai.model)
        logger.info("AI_OCR BASE_URL        : %s", ai.base_url)
        logger.info("AI_OCR API_KEY         : %s", "set" if ai.api_key else "(none)")
        logger.info(
            "AI_OCR DPI / MAX_DIM   : %s / %s px, max pages %s per document, %s per day",
            Config.AI_OCR_DPI,
            ai.max_dimension,
            Config.AI_OCR_MAX_PAGES or "(no limit)",
            f"{Config.AI_OCR_MAX_PAGES_PER_DAY} ({ledgers.ai_pages_today()} used today)"
            if Config.AI_OCR_MAX_PAGES_PER_DAY
            else "(no limit)",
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
    logger.info(
        "PAGE TIMEOUT / FAILED  : %s / up to %s unreadable page(s) marked, tag %s",
        f"{Config.OCR_PAGE_TIMEOUT:g}s" if Config.OCR_PAGE_TIMEOUT else "none",
        Config.OCR_MAX_FAILED_PAGES,
        Config.PAPERLESS_PARTIAL_TAG,
    )
    logger.info("DOC ORIENT / UNWARP    : %s / %s", Config.OCR_DOC_ORIENTATION, Config.OCR_DOC_UNWARPING)
    logger.info("OCR_JOIN_ROWS          : %s", Config.OCR_JOIN_ROWS)
    logger.info(
        "OCR_REVIEW_CONFIDENCE  : %s",
        f"below {Config.OCR_REVIEW_CONFIDENCE:g}: listed by /status, tag {Config.PAPERLESS_REVIEW_TAG or '(none)'}"
        if Config.OCR_REVIEW_CONFIDENCE
        else "off",
    )
    logger.info("OCR_PROGRESS_PERCENT   : %s", Config.OCR_PROGRESS_PERCENT or "(disabled)")
    logger.info("OCR_MAX_PAGE_PIXELS    : %s", Config.OCR_MAX_PAGE_PIXELS or "(no limit)")
    logger.info("DOWNLOAD ORIGINAL      : %s", Config.PAPERLESS_DOWNLOAD_ORIGINAL)
    logger.info(
        "TAG WRITES             : %s",
        "atomic (bulk_edit modify_tags; PATCH on paperless 3.5+)"
        if Config.PAPERLESS_ATOMIC_TAGS
        else "whole list (PATCH)",
    )
    logger.info(
        "HTTP timeout / stale   : %ss / %ss",
        Config.PAPERLESS_HTTP_TIMEOUT,
        Config.PAPERLESS_HEALTH_STALE_SECONDS or "(disabled)",
    )
    logger.info(
        "LOG HEARTBEAT          : %s",
        f"after {runtime._format_duration(Config.LOG_HEARTBEAT_SECONDS)} without log output"
        if Config.LOG_HEARTBEAT_SECONDS > 0
        else "off",
    )
    logger.info("======================")
    for warning in startup.health_threshold_warnings():
        logger.warning(warning)

    startup.acquire_singleton_lock()
    startup.acquire_cache_lock()
    startup.clear_ocr_tmpdir()
    install_signal_handlers()
    try:
        # Serve /health before the slow startup steps (model downloads, waiting
        # for paperless), so the container healthcheck has something to hit.
        http_api.start_health_server()
        worker_status.start_log_heartbeat()
        ocr_cache.prune_results_cache(max_age_days=0)  # half-written files only; by age after each run
        startup.preload_custom_ocr_engine()
        probes = vision.start_ai_probe(accounts.USERS)
        startup.connect_users(accounts.USERS)
        vision.wait_for_ai_probe(probes)

        triggered = False  # the first run sees everything there is
        while True:
            # A stop requested during the slow startup steps (model
            # downloads) must not start a run, which begins with tag writes.
            if SHUTDOWN.is_set():
                raise ShutdownRequested
            runtime.HEARTBEAT.set_busy(True)
            worker_status.STATUS.begin_run()
            run_failed = False
            try:
                logger.info("=== Starting OCR run ===")
                pipeline.run_users()
                logger.info("=== Run completed ===")
            except Exception as exc:  # noqa: BLE001 - keep the daemon alive
                logger.error("Run failed: %s", exc, exc_info=True)
                run_failed = True
            finally:
                runtime.HEARTBEAT.set_busy(False)
                worker_status.STATUS.end_run(runtime.RUN_STATS, ok=not run_failed)
            if not run_failed:
                ocr_cache.prune_results_cache(keep=runtime.RUN_STATS.queued_ids)

            if Config.PAPERLESS_RUN_MODE == "oneshot":
                if run_failed:
                    # A systemd timer or cron job must see the failure.
                    logger.error("Oneshot mode - exiting with an error because the run failed.")
                    sys.exit(1)
                logger.info("Oneshot mode - exiting.")
                break

            retry = run_failed or bool(runtime.RUN_STATS.queued_ids)
            worker_status.STATUS.set_next_run(next_wait_timeout(retry, recheck=triggered))
            logger.info("Idle: %s", worker_status.STATUS.describe_next_run())
            triggered = wait_for_next_run(run_ended_at=time.monotonic(), retry=retry, recheck=triggered)
    except ShutdownRequested:
        worker_status.STATUS.set_state("stopping")
        logger.info("Worker stopped.")
    finally:
        OCR_PROCESS.stop()


if __name__ == "__main__":
    main()
