"""Two small records kept next to the caches: LLM pages sent today, and documents read poorly.

Both are written by the main thread and read by the HTTP thread for /status.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from worker import ocr_cache
from worker.configuration import Config
from worker.runtime import AIDailyLimitError, logger


class _JsonFile:
    """A dict on disk, loaded on first use and replaced atomically.

    If it can't be written (full disk), the copy in memory goes on until the
    next restart, and that is logged once.
    """

    def __init__(self, name: str, usable: Callable[[Any], bool] = lambda _value: True) -> None:
        self.name = name
        self._usable = usable
        self.lock = threading.RLock()
        self._loaded: Path | None = None
        self._data: dict[str, Any] = {}
        self._write_failed = False

    @property
    def path(self) -> Path:
        return Config.OCR_CACHE_DIR / self.name

    def data(self) -> dict[str, Any]:
        """The current content; hold ``lock`` while using it."""
        if self._loaded != self.path:
            self._loaded = self.path
            self._data = {}
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = {key: value for key, value in loaded.items() if self._usable(value)}
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as exc:
                logger.warning("Can't read %s, starting it over: %s", self.path, exc)
        return self._data

    def save(self) -> None:
        try:
            ocr_cache._atomic_write_text(self.path, json.dumps(self._data))
            self._write_failed = False
        except OSError as exc:
            if not self._write_failed:
                logger.warning("Can't write %s; it is lost at the next restart: %s", self.path, exc)
            self._write_failed = True


# --- pages sent to the LLM today -------------------------------------------------

_AI_PAGES = _JsonFile("ai-pages-today.json")


def _today() -> str:
    """The calendar day in the container's time zone (TZ)."""
    return datetime.now().astimezone().date().isoformat()


def ai_pages_today() -> int:
    """Pages sent to the LLM since midnight, by all users together."""
    with _AI_PAGES.lock:
        data = _AI_PAGES.data()
        pages = data.get("pages")
        return pages if data.get("day") == _today() and isinstance(pages, int) else 0


def ai_limit_reached() -> bool:
    limit = Config.AI_OCR_MAX_PAGES_PER_DAY
    return limit > 0 and ai_pages_today() >= limit


def spend_ai_page() -> None:
    """Count a page about to be sent to the LLM; raise AIDailyLimitError if today's are used up.

    Counted, and on disk, before it is sent: a worker killed in the middle
    of a page would otherwise start with the same count again every time.
    """
    with _AI_PAGES.lock:
        if ai_limit_reached():
            raise AIDailyLimitError(
                f"AI_OCR_MAX_PAGES_PER_DAY={Config.AI_OCR_MAX_PAGES_PER_DAY} page(s) reached"
            )
        pages = ai_pages_today() + 1
        _AI_PAGES.data().update(day=_today(), pages=pages)
        _AI_PAGES.save()


# --- documents PaddleOCR read poorly ---------------------------------------------


def _is_entry(value: Any) -> bool:
    try:
        datetime.fromisoformat(value["at"]).utctimetuple()
        return isinstance(value["confidence"], float | int) and isinstance(value["page"], int)
    except (TypeError, KeyError, ValueError):
        return False


_POOR = _JsonFile("low-confidence.json", _is_entry)

# A page with less text than this says nothing: specks on a blank page and a
# logo on a photo get low scores too.
MIN_CHARS = 20

# An entry nobody acted on is dropped, also because deleted documents are
# never seen again.
MAX_AGE_DAYS = 30

# How many documents /status lists, the worst first; the count is complete.
MAX_LISTED = 20


def review_enabled() -> bool:
    return Config.OCR_REVIEW_CONFIDENCE > 0 and not Config.PAPERLESS_DRY_RUN


def note_page(doc_id: int, page: int, text: str, confidence: float | None) -> None:
    """Remember a document's worst page if PaddleOCR was unsure about it.

    Saved page by page, so a document that is interrupted and resumed later
    is still judged by all of its pages.
    """
    if not review_enabled() or confidence is None or confidence >= Config.OCR_REVIEW_CONFIDENCE:
        return
    if len("".join(text.split())) < MIN_CHARS:
        return
    with _POOR.lock:
        data = _POOR.data()
        known = data.get(str(doc_id))
        if known is None or confidence < known["confidence"]:
            data[str(doc_id)] = {
                "confidence": round(confidence, 3),
                "page": page,
                "at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            _POOR.save()


def forget(doc_id: int) -> None:
    """Drop a document: it is being read again, or the LLM has read it."""
    if Config.PAPERLESS_DRY_RUN:
        return
    with _POOR.lock:
        if _POOR.data().pop(str(doc_id), None) is not None:
            _POOR.save()


def poor_page(doc_id: int) -> tuple[int, float] | None:
    """(page, confidence) of the worst page of a document that is on the list."""
    if not review_enabled():
        return None
    with _POOR.lock:
        entry = _POOR.data().get(str(doc_id))
        return (entry["page"], entry["confidence"]) if entry else None


def drop_old_entries() -> None:
    oldest = datetime.now().astimezone() - timedelta(days=MAX_AGE_DAYS)
    with _POOR.lock:
        data = _POOR.data()
        old = [key for key, entry in data.items() if datetime.fromisoformat(entry["at"]) < oldest]
        for key in old:
            del data[key]
        if old:
            _POOR.save()


def poor_documents() -> dict[str, object]:
    """What /status says about the list: a count and the worst documents."""
    entries: list[dict[str, Any]] = []
    if Config.OCR_REVIEW_CONFIDENCE:
        with _POOR.lock:
            entries = [{"document": int(key), **entry} for key, entry in _POOR.data().items()]
    entries.sort(key=lambda entry: entry["confidence"])
    return {
        "below": Config.OCR_REVIEW_CONFIDENCE,
        "count": len(entries),
        "documents": entries[:MAX_LISTED],
    }
