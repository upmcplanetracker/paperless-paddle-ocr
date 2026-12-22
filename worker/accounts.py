"""Paperless users, and whether the vision LLM is reachable for each of them."""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from worker.configuration import Config
from worker.runtime import logger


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
