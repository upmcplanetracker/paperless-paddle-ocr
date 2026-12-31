"""Checks and setup before the first run: locks, validation, model preload, user connections."""

from __future__ import annotations

import contextlib
import fcntl
import itertools
import os
import shutil
import sys
from urllib.parse import urlsplit

import requests

import vision_llm
from worker import accounts, configuration, paddle_engine, paperless_api, tag_config, vision
from worker.accounts import PaperlessUser
from worker.configuration import Config
from worker.http_api import TRIGGER_MODES
from worker.ocr_cache import MIN_CONTENT_BYTES
from worker.paddle_engine import ModelKwargs
from worker.paperless_api import SESSION
from worker.runtime import PaperlessAuthError, logger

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


def clear_ocr_tmpdir() -> None:
    """Delete what an OCR process killed mid-download left. Call with the cache lock held."""
    shutil.rmtree(configuration.OCR_TMP_DIR, ignore_errors=True)
    with contextlib.suppress(OSError):  # the OCR process falls back to /tmp
        configuration.OCR_TMP_DIR.mkdir(mode=0o700, exist_ok=True)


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
    secrets = {
        "PAPERLESS_WEBHOOK_TOKEN": Config.PAPERLESS_WEBHOOK_TOKEN,
        "AI_OCR_API_KEY": Config.AI_OCR_API_KEY,
    }
    for user in accounts.USERS:
        suffix = f"_{user.name.upper()}" if user.name else ""
        secrets[f"PAPERLESS_API_TOKEN{suffix}"] = user.token
        if user.ai_key:
            secrets[f"AI_OCR_API_KEY{suffix}"] = user.ai_key
    errors += [p for name, value in secrets.items() if (p := configuration.secret_problem(name, value))]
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
        elif "@" in parts.netloc:
            # requests would send the login instead of the token, so every call would fail.
            errors.append(
                "PAPERLESS_BASE_URL must not contain a user name or password; the token is the login."
            )

    for name, value, minimum in (
        ("PAPERLESS_HTTP_TIMEOUT", Config.PAPERLESS_HTTP_TIMEOUT, None),
        ("OCR_DPI", Config.OCR_DPI, None),
        ("OCR_THREADS", Config.OCR_THREADS, None),
        ("PAPERLESS_DELAY_SECONDS", Config.PAPERLESS_DELAY_SECONDS, 0),
        ("PAPERLESS_STARTUP_TIMEOUT", Config.PAPERLESS_STARTUP_TIMEOUT, 0),
        ("PAPERLESS_MAX_CONTENT_BYTES", Config.PAPERLESS_MAX_CONTENT_BYTES, 0),
        ("OCR_PAGE_TIMEOUT", Config.OCR_PAGE_TIMEOUT, 0),
        ("OCR_MAX_FAILED_PAGES", Config.OCR_MAX_FAILED_PAGES, 0),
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
    if not 0 <= Config.OCR_REVIEW_CONFIDENCE < 1:
        errors.append(
            f"OCR_REVIEW_CONFIDENCE must be from 0 (off) to below 1 (got {Config.OCR_REVIEW_CONFIDENCE})."
        )
    elif Config.PAPERLESS_REVIEW_TAG and not Config.OCR_REVIEW_CONFIDENCE:
        errors.append("PAPERLESS_REVIEW_TAG is set, but OCR_REVIEW_CONFIDENCE=0 turns it off.")
    if not 1 <= Config.PAPERLESS_HEALTH_PORT <= 65535:
        errors.append(f"PAPERLESS_HEALTH_PORT must be 1-65535 (got {Config.PAPERLESS_HEALTH_PORT}).")

    roles = {
        "PAPERLESS_INPUT_TAG": Config.PAPERLESS_INPUT_TAG,
        "PAPERLESS_OUTPUT_TAG": Config.PAPERLESS_OUTPUT_TAG,
        "PAPERLESS_ERROR_TAG": Config.PAPERLESS_ERROR_TAG,
        "PAPERLESS_TRUNCATED_TAG": Config.PAPERLESS_TRUNCATED_TAG,
        "PAPERLESS_PARTIAL_TAG": Config.PAPERLESS_PARTIAL_TAG,
        "PAPERLESS_REVIEW_TAG": Config.PAPERLESS_REVIEW_TAG,
        "PAPERLESS_PROCESSING_TAG": Config.PAPERLESS_PROCESSING_TAG,
        "PAPERLESS_PROCESSED_TAG": Config.PAPERLESS_PROCESSED_TAG,
        "PAPERLESS_SKIPPED_TAG": Config.PAPERLESS_SKIPPED_TAG,
        "PAPERLESS_AI_INPUT_TAG": tag_config.ai_tag_name(),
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


def health_threshold_warnings() -> list[str]:
    """Page time limits that /health would report as a hang.

    With HealthOnFailure=kill such a page gets the container killed every
    time, until the document is error-tagged.
    """
    stale = Config.PAPERLESS_HEALTH_STALE_SECONDS
    if stale <= 0:
        return []
    limits = {"OCR_PAGE_TIMEOUT": Config.OCR_PAGE_TIMEOUT or float("inf")}
    if tag_config.ai_enabled():
        limits["AI_OCR_TIMEOUT"] = Config.AI_OCR_TIMEOUT
    return [
        f"{name} allows a page {'any time' if limit == float('inf') else f'{limit:g}s'}, but /health reports "
        f"the worker as hung after PAPERLESS_HEALTH_STALE_SECONDS={stale}; raise that above it."
        for name, limit in limits.items()
        if limit >= stale
    ]


def validate_ai_config() -> list[str]:
    """Every problem with the AI OCR settings (none when AI OCR is off).

    Settings given without AI_OCR_PROVIDER are an error rather than ignored,
    so a missing provider can't silently leave the AI tag unused.
    """
    if not tag_config.ai_enabled():
        stray = [
            name
            for name in (
                "AI_OCR_MODEL",
                "AI_OCR_BASE_URL",
                "AI_OCR_API_KEY",
                "AI_OCR_TAG_MODELS",
                "AI_OCR_LOW_CONFIDENCE",
                "AI_OCR_MAX_PAGES_PER_DAY",
            )
            if getattr(Config, name)
        ]
        stray += [f"AI_OCR_API_KEY_{u.name.upper()}" for u in accounts.USERS if u.ai_key]
        if stray:
            return [f"{', '.join(stray)} set but AI_OCR_PROVIDER isn't; set it to enable AI OCR."]
        return []

    errors: list[str] = []
    for key in {vision.ai_api_key(u) for u in accounts.USERS} or {Config.AI_OCR_API_KEY}:
        for problem in vision_llm.endpoint_problems(
            Config.AI_OCR_PROVIDER, Config.AI_OCR_BASE_URL, Config.AI_OCR_MODEL, key
        ):
            if problem not in errors:
                errors.append(problem)
    if not Config.PAPERLESS_AI_INPUT_TAG:
        errors.append("PAPERLESS_AI_INPUT_TAG must not be empty when AI OCR is enabled.")
    try:
        routed = tag_config.parse_ai_tag_models(Config.AI_OCR_TAG_MODELS)
    except ValueError as exc:
        errors.append(str(exc))
        routed = {}
    if routed:
        try:
            paddle_tags = list(paddle_engine.get_tag_models())
        except ValueError:  # reported by validate_ocr_model_config
            paddle_tags = []
        taken = {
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
        ("AI_OCR_MAX_PAGES_PER_DAY", Config.AI_OCR_MAX_PAGES_PER_DAY),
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
    if not paddle_engine.uses_default_ocr_models() or Config.OCR_ENGINE != "paddle":
        to_build.append(("default model", None))
    for tag, tag_kwargs in paddle_engine.get_tag_models().items():
        to_build.append((f"tag {tag!r}", tag_kwargs))
    for source, model_kwargs in to_build:
        try:
            paddle_engine.get_ocr_engine(model_kwargs)
        except Exception as exc:  # noqa: BLE001 - any init failure is a config error here
            described = (
                paddle_engine.describe_model_kwargs(model_kwargs)
                if model_kwargs is not None
                else paddle_engine.describe_ocr_models()
            )
            logger.error("Couldn't initialise PaddleOCR with %s (%s): %s", described, source, exc)
            sys.exit(1)


def ensure_model_tags_exist() -> None:
    """Create any missing OCR_TAG_MODELS tags in paperless.

    Done at startup so the tags appear in paperless' tag picker before
    anyone has to type them, and so a failure to resolve them shows up
    once instead of on every document.
    """
    for tag in paddle_engine.get_tag_models():
        paperless_api.get_or_create_tag_id(tag)
    paperless_api.resolve_ai_tag_ids()


def required_tag_names() -> list[str]:
    """Every tag name the worker reads or writes (shared by all users)."""
    names = [
        *tag_config.input_tag_names(),
        Config.PAPERLESS_PROCESSING_TAG,
        Config.PAPERLESS_PROCESSED_TAG,
        Config.PAPERLESS_SKIPPED_TAG,
        Config.PAPERLESS_OUTPUT_TAG,
        Config.PAPERLESS_ERROR_TAG,
        Config.PAPERLESS_TRUNCATED_TAG,
        Config.PAPERLESS_PARTIAL_TAG,
        Config.PAPERLESS_REVIEW_TAG,
        *paddle_engine.get_tag_models(),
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
            found = paperless_api._json_dict(resp, f"tag lookup for {name!r}").get("results")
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
        vision.use_user(user)
        try:
            paperless_api.wait_for_paperless()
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
