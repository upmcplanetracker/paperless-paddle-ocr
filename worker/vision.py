"""The vision LLM as the worker uses it: clients, outage notes and probes (the protocol is in vision_llm.py)."""

from __future__ import annotations

import contextvars
import threading
import time
from collections.abc import Callable

import requests

import vision_llm
from worker import accounts, paperless_api, runtime, tag_config
from worker.accounts import AIHealth, HealthGroup, PaperlessUser
from worker.configuration import Config
from worker.paperless_api import _TAG_ID_CACHE, SESSION
from worker.runtime import LOG_USER, SHUTDOWN, ShutdownRequested, UnexpectedResponseError, logger


def ai_api_key(user: PaperlessUser | None = None) -> str | None:
    """The LLM key for ``user`` (default: the current one): their own, else the shared one."""
    user = user or accounts.CURRENT_USER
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
                ai_settings(model=model), sleep=runtime._interruptible_sleep
            )
        return _AI_MODEL_CLIENTS[model]
    if _AI_CLIENT is None:
        _AI_CLIENT = vision_llm.VisionLLMClient(ai_settings(), sleep=runtime._interruptible_sleep)
    return _AI_CLIENT


def confirm_llm_answers(doc_id: int | None, model: str | None, failure: vision_llm.LLMUnclearError) -> None:
    """After a page timed out or got a 403/5xx, check that the LLM still answers a blank page.

    If it does, the page is to blame and fails as before. If it doesn't, the
    server is: raise LLMUnavailableError so the documents are held rather
    than error-tagged one by one.
    """
    logger.warning("[DOC:%s] %s; checking whether the LLM still answers", doc_id, failure)
    runtime.HEARTBEAT.beat()
    client = get_ai_client(model)
    try:
        _call_until_shutdown(client.probe)
    except (vision_llm.LLMUnclearError, vision_llm.LLMUnavailableError) as exc:
        raise vision_llm.LLMUnavailableError(
            f"{failure}; a blank test page failed too: {exc}", model_specific=True
        ) from exc
    except vision_llm.LLMError:
        pass  # it answered, just not usefully
    finally:
        runtime.HEARTBEAT.beat()


def describe_ai_backend(model: str | None = None) -> str:
    settings = ai_settings(model=model)
    return f"{settings.provider} / {settings.model} @ {settings.host}"


AI_PROBE_MAX_DELAY = 60.0


def use_user(user: PaperlessUser) -> None:
    """Make ``user`` the account every paperless call and LLM call acts as.

    Swaps the SESSION token and clears everything that depends on who is
    asking: tag IDs (a different account may see different tags), the cached
    LLM client (own key) and the AI outage state.
    """
    global _AI_CLIENT
    accounts.CURRENT_USER = user
    LOG_USER.set(user.name)
    accounts.AI_HEALTH = user.health
    _AI_CLIENT = None
    _AI_MODEL_CLIENTS.clear()
    SESSION.headers["Authorization"] = f"Token {user.token}"
    _TAG_ID_CACHE.clear()


def _note_exists(doc_id: int, note: str) -> bool:
    resp = SESSION.get(f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/notes/")
    resp.raise_for_status()
    notes = resp.json()
    return isinstance(notes, list) and any(isinstance(n, dict) and n.get("note") == note for n in notes)


def _post_note(doc_id: int, note: str) -> None:
    """Add a note to a document; raises RequestException unless paperless has it.

    paperless answers with the document's notes, but reports a failed save as
    a 200 too. After no answer (timeout, gateway error) the notes are read, so
    one that did arrive isn't posted again on every run.
    """
    try:
        resp = SESSION.post(f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/notes/", json={"note": note})
        resp.raise_for_status()
    except requests.RequestException as exc:
        if paperless_api.maybe_applied(exc) and _note_exists(doc_id, note):
            return
        raise
    if not isinstance(resp.json(), list):
        raise UnexpectedResponseError("paperless didn't confirm the note")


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
    health = health or accounts.AI_HEALTH
    user = (
        f", user {accounts.CURRENT_USER.name}" if accounts.CURRENT_USER and accounts.CURRENT_USER.name else ""
    )
    minutes = max(1, round(health.outage_seconds() / 60))
    if model is None:
        regular = f"'{Config.PAPERLESS_INPUT_TAG}'" if Config.PAPERLESS_INPUT_TAG else "other"
        note = (
            f"paperless-paddle-ocr: cannot reach the AI OCR backend ({describe_ai_backend()}{user}) "
            f"for {minutes}+ minute(s). Documents tagged "
            f"{', '.join(repr(n) for n in tag_config.ai_tag_names())} are on hold and stay tagged; {regular} documents are processed normally. "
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
        _post_note(doc_id, note)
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
    if not accounts.AI_HEALTH.down:
        return True
    try:
        vision_llm.VisionLLMClient(ai_settings(), sleep=runtime._interruptible_sleep).probe()
    except vision_llm.LLMError as exc:
        logger.warning("AI OCR: backend still unreachable (%s); holding AI-tagged documents this run.", exc)
        if docs and accounts.AI_HEALTH.claim_notice() and not Config.PAPERLESS_DRY_RUN:
            notify_ai_down(docs[0]["id"])
        return False
    accounts.AI_HEALTH.mark_up()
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
    client = client or vision_llm.VisionLLMClient(ai_settings(), sleep=runtime._interruptible_sleep)
    health = health or accounts.AI_HEALTH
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
                "unreachable"
                if isinstance(exc, vision_llm.LLMUnavailableError | vision_llm.LLMUnclearError)
                else "rejected the test page"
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
    if not (tag_config.ai_enabled() and Config.AI_OCR_STARTUP_CHECK):
        return []
    groups: dict[str | None, list[PaperlessUser]] = {}
    for user in (
        users or accounts.USERS or [accounts.CURRENT_USER or PaperlessUser("", "", None, accounts.AI_HEALTH)]
    ):
        groups.setdefault(ai_api_key(user), []).append(user)
    threads = []
    for members in groups.values():
        client = vision_llm.VisionLLMClient(ai_settings(members[0]), sleep=runtime._interruptible_sleep)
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
