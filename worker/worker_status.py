"""What GET /status, the run summary and the log heartbeat report."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime

from worker import accounts, ledgers, runtime, tag_config
from worker.configuration import Config
from worker.runtime import SHUTDOWN, RunStats, logger


def _now_iso() -> str:
    """Local wall-clock time with its UTC offset, e.g. 2026-12-14T07:00:00-05:00."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


# How many document IDs /status lists per reason; the counts are complete.
MAX_IDS = 20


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
        view_only = stats.view_only - stats.changeable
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
                "partial": stats.docs_partial,
                "low_confidence": stats.docs_poor,
                "already_done": len(stats.already_done),
                "already_done_ids": sorted(stats.already_done)[:MAX_IDS],
                "view_only": len(view_only),
                "view_only_ids": sorted(view_only)[:MAX_IDS],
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
        return f"next check {when} (in {runtime._format_duration(due - time.time())})"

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
                "user": accounts.CURRENT_USER.label if accounts.CURRENT_USER else "default",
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
        healthy, detail = runtime.HEARTBEAT.status(Config.PAPERLESS_HEALTH_STALE_SECONDS)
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
        users = accounts.USERS or ([accounts.CURRENT_USER] if accounts.CURRENT_USER else [])
        data["ai"] = {
            "enabled": tag_config.ai_enabled(),
            "backend_down": any(u.health.down for u in users) or accounts.AI_HEALTH.down,
            "models_down": sorted(
                {model for (_user, model), h in list(accounts._MODEL_HEALTH.items()) if h.down}
            ),
            "pages_today": ledgers.ai_pages_today(),
            "max_pages_per_day": Config.AI_OCR_MAX_PAGES_PER_DAY or None,
            "limit_reached": ledgers.ai_limit_reached(),
        }
        data["low_confidence"] = ledgers.poor_documents()
        return data


STATUS = WorkerStatus()


def log_run_summary(stats: RunStats | None = None) -> None:
    """Log what the run did: documents by engine, failures, held, time and AI usage."""
    stats = stats or runtime.RUN_STATS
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
            (stats.docs_partial, "with unreadable pages"),
            (stats.docs_poor, "read with low confidence"),
            (
                stats.docs_held,
                "held (daily AI page limit reached)"
                if ledgers.ai_limit_reached()
                else "held (AI unreachable)",
            ),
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
    if tag_config.ai_enabled() and (stats.docs_ai or stats.ai_errors or stats.ai_pages):
        tokens = (
            f"{stats.ai_tokens_in:,}/{stats.ai_tokens_out:,}" if stats.ai_tokens_reported else "not reported"
        )
        per_page = f" ({stats.ai_seconds / stats.ai_pages:.1f}s/page)" if stats.ai_pages else ""
        low_conf = (
            f", {stats.low_conf_pages} low-confidence PaddleOCR page(s) replaced"
            if tag_config.low_confidence_enabled() or stats.low_conf_pages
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
    quiet = runtime.LOG_ACTIVITY.quiet_for()
    if quiet < interval:
        return interval - quiet
    due = STATUS.next_run_at
    if due is not None and 0 <= due - time.time() < _HEARTBEAT_RUN_MARGIN:
        return _HEARTBEAT_RUN_MARGIN
    healthy, detail = runtime.HEARTBEAT.status(Config.PAPERLESS_HEALTH_STALE_SECONDS)
    logger.log(
        logging.INFO if healthy else logging.WARNING,
        "Heartbeat: no log output for %s; %s%s",
        runtime._format_duration(quiet),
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
