"""What outlives a restart: cached text, page checkpoints, the recovery ledger, truncated texts."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from worker import configuration, paddle_engine, paperless_api
from worker.configuration import Config
from worker.paddle_engine import ModelKwargs
from worker.runtime import logger


def _result_cache_key(
    checksum: str, model_kwargs: ModelKwargs, ai_signature: str | None = None, extra: str | None = None
) -> str:
    """Cache key for a document's OCR text: file checksum + model choice.

    Including the model means re-tagging a document with a different
    language after a failed update re-runs OCR instead of reusing text
    produced by the other model. For AI OCR ``ai_signature`` (backend, model,
    prompt, image size; see VisionLLMSettings.signature) takes the model's place.
    """
    identity = (
        f"ai:{ai_signature}" if ai_signature is not None else repr(paddle_engine._model_key(model_kwargs))
    )
    if extra:
        identity += f"|{extra}"
    model_hash = hashlib.sha256(identity.encode()).hexdigest()[:8]
    return f"{checksum}-{model_hash}"


def _render_signature(ai: bool) -> str:
    """Page-preparation settings that change the recognised text.

    Without them, raising OCR_DPI to rescue a failed document resumed from
    pages read at the old DPI. Defaults add nothing, so existing keys stay valid.
    """
    changed = []
    if Config.OCR_MAX_PAGE_PIXELS != 50_000_000:
        changed.append(f"max-pixels:{Config.OCR_MAX_PAGE_PIXELS}")
    if ai:
        if Config.AI_OCR_DPI != 150:
            changed.append(f"dpi:{Config.AI_OCR_DPI}")
        return "|".join(changed)
    if Config.OCR_DPI != 200:
        changed.append(f"dpi:{Config.OCR_DPI}")
    if not Config.OCR_DOC_ORIENTATION:
        changed.append("no-orientation")
    if not Config.OCR_DOC_UNWARPING:
        changed.append("no-unwarping")
    if not Config.OCR_JOIN_ROWS:
        changed.append("no-rows")
    return "|".join(changed)


def _result_cache_path(doc_id: int, cache_key: str) -> Path:
    return configuration.OCR_RESULTS_CACHE_DIR / f"{doc_id}-{cache_key}.txt"


def _checkpoint_path(doc_id: int, cache_key: str) -> Path:
    return configuration.OCR_RESULTS_CACHE_DIR / f"{doc_id}-{cache_key}.pages"


def open_checkpoint(doc_id: int, cache_key: str, retry: bool) -> PageCheckpoint:
    """The page checkpoint to OCR a document with.

    With ``retry`` (it still has the partial tag) that is the one kept from
    the run that left pages unreadable, if any. Otherwise that one is
    dropped, so removing the tag asks for every page to be read again.
    """
    path = _checkpoint_path(doc_id, cache_key)
    kept = PageCheckpoint(path.with_suffix(".partial"), doc_id, finished=True)
    if retry and kept.path.is_file():
        return kept
    kept.discard()
    return PageCheckpoint(path, doc_id)


def settle_checkpoint(doc_id: int, cache_key: str, partial: bool) -> None:
    """Drop a finished document's checkpoint, or keep it if pages were unreadable.

    Kept as ``.partial``, so that it can't be taken for an interrupted run.
    """
    path = _checkpoint_path(doc_id, cache_key)
    kept = path.with_suffix(".partial")
    if not partial:
        PageCheckpoint(path, doc_id).discard()
        PageCheckpoint(kept, doc_id).discard()
        return
    try:
        if path.is_file():
            os.replace(path, kept)
        os.utime(kept)  # its age counts from now
    except FileNotFoundError:
        pass  # a single page, or the checkpoint couldn't be written
    except OSError as exc:
        logger.warning("[DOC:%s] Can't keep the page checkpoint; a retry reads every page: %s", doc_id, exc)
        PageCheckpoint(path, doc_id).discard()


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

    ``finished`` marks the checkpoint of a document that was completed with
    unreadable pages: those are read again (see settle_checkpoint()).
    """

    def __init__(self, path: Path, doc_id: int | None = None, finished: bool = False) -> None:
        self.path = path
        self.finished = finished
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
        data = self._line(page, text).encode("utf-8")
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

    @staticmethod
    def _line(page: int, text: str) -> str:
        return json.dumps({"page": page, "text": text}, ensure_ascii=False) + "\n"

    def rewrite(self, texts: list[str]) -> None:
        """Replace the whole checkpoint, atomically: a page in the middle was read after all."""
        try:
            _atomic_write_text(self.path, "".join(self._line(n, t) for n, t in enumerate(texts, 1)))
        except OSError as exc:
            logger.warning("[DOC:%s] Can't update OCR checkpoint %s: %s", self.doc_id, self.path, exc)

    def truncate_to(self, pages: int) -> None:
        """Keep only the first ``pages`` pages, so the rest is read again."""
        try:
            lines = self.path.read_bytes().splitlines(keepends=True)
            os.truncate(self.path, sum(map(len, lines[:pages])))
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("[DOC:%s] Can't shorten OCR checkpoint, removing it: %s", self.doc_id, exc)
            self.discard()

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
        configuration.OCR_RESULTS_CACHE_DIR.chmod(0o700)
        entries = list(configuration.OCR_RESULTS_CACHE_DIR.iterdir())
    except OSError as exc:
        logger.warning("Could not scan OCR results cache %s: %s", configuration.OCR_RESULTS_CACHE_DIR, exc)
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
        data = json.loads(configuration.RECOVERY_LEDGER_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return RecoveryLedger()
    except OSError as exc:
        logger.warning("Could not read recovery ledger %s: %s", configuration.RECOVERY_LEDGER_PATH, exc)
        return RecoveryLedger(readable=False)
    except ValueError as exc:
        logger.warning(
            "Could not read recovery ledger %s, starting fresh: %s", configuration.RECOVERY_LEDGER_PATH, exc
        )
        return RecoveryLedger()
    if not isinstance(data, dict):
        return RecoveryLedger()
    ledger = RecoveryLedger(counts={str(k): v for k, v in data.items() if paperless_api._is_id(v)})
    progress = data.get(_LEDGER_PROGRESS_KEY)
    if isinstance(progress, dict):
        ledger.progress = {str(k): v for k, v in progress.items() if paperless_api._is_id(v)}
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
        _atomic_write_text(configuration.RECOVERY_LEDGER_PATH, json.dumps(ledger.to_json(), sort_keys=True))
    except OSError as exc:
        logger.warning("Could not write recovery ledger %s: %s", configuration.RECOVERY_LEDGER_PATH, exc)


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
        paths = list(configuration.OCR_RESULTS_CACHE_DIR.glob(f"{doc_id}-*"))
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
