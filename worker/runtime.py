"""Shared by every module: logging, exceptions, shutdown, heartbeat, progress and run counters."""

from __future__ import annotations

import contextvars
import logging
import os
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import requests

from worker.configuration import Config

_URL_LOGIN = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s\"'<>]+@")
_SECRET_NAMES = ("PAPERLESS_API_TOKEN", "PAPERLESS_WEBHOOK_TOKEN", "AI_OCR_API_KEY")
# Shorter values would mask ordinary words; real tokens are far longer.
_MIN_SECRET_LENGTH = 8


def configured_secrets(environ: Mapping[str, str] | None = None) -> list[str]:
    """Every configured token and key, per-user ones included, longest first."""
    env = os.environ if environ is None else environ
    values = {value.strip() for name, value in env.items() if name.startswith(_SECRET_NAMES)}
    return sorted((v for v in values if len(v) >= _MIN_SECRET_LENGTH), key=len, reverse=True)


def redact(text: str, secrets: Iterable[str]) -> str:
    """``text`` without ``secrets`` and without the login of any URL in it."""
    for secret in secrets:
        text = text.replace(secret, "[redacted]")
    return _URL_LOGIN.sub(r"\1[redacted]@", text)


# Invisible characters that spell words in some scripts and join emoji.
_JOINERS = "\u200c\u200d"


def printable(text: str, keep: str = "") -> str:
    """``text`` as harmless text on one line; characters in ``keep`` stay.

    Paperless can take a document's title from the subject of an e-mail, so
    anyone may have written it. A line break in one could fake a log line, and
    a terminal escape clear or rewrite the screen of whoever reads the log.
    """
    if text.isprintable():
        return text
    out = []
    for char in text:
        kind = unicodedata.category(char)
        if char in keep or char in _JOINERS:
            out.append(char)
        elif kind in ("Cc", "Zl", "Zp", "Cs"):  # control, line and paragraph separators, half a character
            out.append(" ")
        elif kind != "Cf":  # direction marks and other invisible formatting
            out.append(char)
    return "".join(out)


class OffsetFormatter(logging.Formatter):
    """Log timestamps in local time (``TZ``) with the UTC offset, e.g.
    ``2026-12-14 06:57:01,123 -0500``, so a line is unambiguous next to
    journald's or paperless' own timestamps whatever zone each uses.

    Tokens, API keys and logins in URLs are masked, tracebacks included:
    requests puts the full URL into its errors, and an LLM gateway may quote
    the key it rejected.

    A message takes one line whatever is in it (see ``printable``); only a
    traceback has more."""

    def __init__(self, fmt: str, secrets: Iterable[str] = ()) -> None:
        super().__init__(fmt)
        self._secrets = tuple(secrets)

    def format(self, record: logging.LogRecord) -> str:
        return printable(redact(super().format(record), self._secrets), keep="\n")

    def formatMessage(self, record: logging.LogRecord) -> str:  # noqa: N802
        record.message = printable(record.message)
        return super().formatMessage(record)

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
    _handler.setFormatter(
        OffsetFormatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", configured_secrets())
    )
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


class TooManyFailedPagesError(ValueError):
    """More pages of a document couldn't be read than OCR_MAX_FAILED_PAGES allows."""


class AIPageLimitError(ValueError):
    """A document has more pages than AI_OCR_MAX_PAGES (each page is a paid or slow LLM call)."""


class AIDailyLimitError(RuntimeError):
    """AI_OCR_MAX_PAGES_PER_DAY pages went to the LLM today; the rest waits until tomorrow."""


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
    docs_partial: int = 0  # finished with unreadable pages marked in the text
    docs_held: int = 0  # AI documents left queued: LLM unreachable, or the daily limit reached
    docs_poor: int = 0  # finished, but PaddleOCR was unsure about a page (OCR_REVIEW_CONFIDENCE)
    docs_retry: int = 0  # left queued by an error (download, claim, update...); a later run retries them
    queued_ids: set[int] = field(default_factory=set)  # every held or to-be-retried document
    already_done: set[int] = field(default_factory=set)  # input tag on a finished document, so ignored
    view_only: set[int] = field(default_factory=set)  # some user's token may not change it...
    changeable: set[int] = field(default_factory=set)  # ...but another user's may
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
        """Count a document that waits for the LLM, or for tomorrow's pages."""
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
