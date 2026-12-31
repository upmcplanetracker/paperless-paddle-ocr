"""One polling run: recover stale claims, claim, OCR and update each document."""

from __future__ import annotations

import hashlib
import json
import logging
import time

import requests

import vision_llm
from worker import (
    accounts,
    imaging,
    ledgers,
    ocr_cache,
    paddle_engine,
    paperless_api,
    recognition,
    runtime,
    tag_config,
    vision,
    worker_status,
)
from worker.accounts import PaperlessUser
from worker.configuration import Config
from worker.imaging import OCR_MIME_TYPES
from worker.ocr_process import OCRProcessError
from worker.paddle_engine import ModelKwargs, ModelTagConflictError
from worker.paperless_api import _TAG_ID_CACHE, SESSION, AITagConflictError, DocumentGoneError
from worker.runtime import (
    SHUTDOWN,
    AIBackendUnavailableError,
    AIDailyLimitError,
    AIDocStats,
    AIModelUnavailableError,
    AIPageLimitError,
    ImageTooLargeError,
    OCREngineUnavailableError,
    RunStats,
    ShutdownRequested,
    TooManyFailedPagesError,
    logger,
)


def remove_processing_tag(doc_id: int, after: str = "failed update") -> None:
    """Release this worker's claim on a document after something other than the document failed."""
    try:
        paperless_api.update_document(doc_id, remove=[Config.PAPERLESS_PROCESSING_TAG])
        logger.info("[DOC:%s] Removed processing tag after %s", doc_id, after)
    except (requests.RequestException, DocumentGoneError) as exc:
        logger.error("[DOC:%s] Failed to remove processing tag after %s: %s", doc_id, after, exc)
        if not isinstance(exc, DocumentGoneError):
            ocr_cache._note_released_claim(doc_id)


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
        paperless_api.update_document(doc_id, remove=[Config.PAPERLESS_PROCESSING_TAG])
        logger.info("[DOC:%s] Stopping: released the document; OCR resumes from its checkpoint", doc_id)
    except (requests.RequestException, DocumentGoneError) as exc:
        logger.warning(
            "[DOC:%s] Stopping: couldn't release the processing tag (%s); it will be released on the "
            "next start without counting as an interruption",
            doc_id,
            exc,
        )
        if not isinstance(exc, DocumentGoneError):
            ocr_cache._note_released_claim(doc_id)


def release_claim_backend_unavailable(
    doc_id: int, claimed: bool, reason: str = "AI backend unavailable"
) -> None:
    """Hand a document back to the queue because the AI backend is unusable.

    Like release_claim_for_shutdown: only the processing tag is removed, no
    error tag and no recovery count, since the backend failing says nothing
    about the document. Pages already transcribed stay in the checkpoint.
    The same goes for a daily limit that is reached (``reason``).
    """
    if not claimed:
        return
    try:
        paperless_api.update_document(doc_id, remove=[Config.PAPERLESS_PROCESSING_TAG])
        logger.info("[DOC:%s] %s: released the document; it stays queued", doc_id, reason)
    except (requests.RequestException, DocumentGoneError) as exc:
        logger.warning(
            "[DOC:%s] %s and the processing tag couldn't be released (%s); "
            "it will be released on the next run without counting as an interruption",
            doc_id,
            reason,
            exc,
        )
        if not isinstance(exc, DocumentGoneError):
            ocr_cache._note_released_claim(doc_id)


def skip_view_only(doc_id: int, title: str) -> None:
    """Report a document this token may view but not change.

    With several users its owner (or another listed user who may change it)
    does it. With one, nobody will, so that is a warning.
    """
    runtime.RUN_STATS.view_only.add(doc_id)
    logger.log(
        logging.INFO if len(accounts.USERS) > 1 else logging.WARNING,
        "[DOC:%s] Skipping %s: this token may view but not change it",
        doc_id,
        title,
    )


# Documents of a type the worker can't read, in "process all" mode. No tag
# keeps them out of the next listing, so each would be downloaded every poll.
_UNSUPPORTED: set[int] = set()

# Documents whose LLM pages ended an earlier run's AI work. They go last, so
# one that takes the server down can't keep the others waiting forever.
_BROKE_AI: set[int] = set()


def download_document(doc_id: int, input_tag_id: int | None, original: bool) -> tuple[bytes, str] | None:
    """Return (file, MIME type) of the document's original or archived file.

    Returns None if there is nothing to OCR; that is logged, and the document
    was taken out of the queue or kept in it.
    """
    url = f"{Config.PAPERLESS_BASE_URL}/api/documents/{doc_id}/download/"
    params = {"original": "true"} if original else None
    try:
        # Uncompressed, so paperless sends a Content-Length to check against.
        resp = SESSION.get(url, params=params, headers={"Accept-Encoding": "identity"})
        resp.raise_for_status()
        paperless_api._check_download_size(doc_id, resp, original)
    except requests.RequestException as exc:
        logger.error("[DOC:%s] Download failed, keeping it queued: %s", doc_id, exc)
        runtime.RUN_STATS.retry_later(doc_id)
        return None

    content = resp.content
    runtime.HEARTBEAT.beat()
    served_as = resp.headers.get("Content-Type", "").split(";")[0].strip()
    mime_type = imaging.sniff_mime_type(content)
    if mime_type is None:
        if skip_non_ocr_download(doc_id, served_as, len(content), input_tag_id, original):
            return download_document(doc_id, input_tag_id, original=False)
        return None
    if mime_type != served_as:
        logger.info(
            "[DOC:%s] Download served as %r is a %s; OCR'ing it as that", doc_id, served_as, mime_type
        )
    return content, mime_type


def skip_non_ocr_download(
    doc_id: int, served_as: str, size: int, input_tag_id: int | None, original: bool
) -> bool:
    """Handle a download that isn't a PDF or image the worker can read.

    Returns True if the archived PDF should be OCR'd instead: the original
    was asked for and is an image of a type only paperless can read, such as
    HEIC. Other types (Office documents, e-mails) are skipped, because their
    archived PDF was made from the text paperless already has.

    The input tag is removed only when paperless itself says the document is
    a type the worker can't OCR (and there is no archived PDF to OCR
    instead). If paperless says it should be a PDF or image, the download
    was something else, usually a proxy error or login page served with a
    200, and the document stays queued for the next run rather than silently
    leaving the queue un-OCR'd.
    """
    try:
        original_mime, has_archive = paperless_api.fetch_document_file_info(doc_id)
    except DocumentGoneError:
        logger.info("[DOC:%s] Deleted from paperless while it was being downloaded; skipping", doc_id)
        return False
    except requests.RequestException as exc:
        logger.error(
            "[DOC:%s] Download is not a PDF or image (served as %r, %d bytes) and paperless' record "
            "of the file couldn't be read (%s); keeping it queued",
            doc_id,
            served_as,
            size,
            exc,
        )
        runtime.RUN_STATS.retry_later(doc_id)
        return False

    expect_pdf = has_archive and not original
    if expect_pdf or original_mime in OCR_MIME_TYPES:
        logger.error(
            "[DOC:%s] paperless has this document as %s but the download (served as %r, %d bytes) "
            "isn't one; a reverse proxy or login page in front of paperless? Keeping it queued",
            doc_id,
            "an archived PDF" if expect_pdf else original_mime,
            served_as,
            size,
        )
        runtime.RUN_STATS.retry_later(doc_id)
        return False

    if has_archive and original_mime.startswith("image/"):
        logger.info("[DOC:%s] Can't read %s; OCR'ing paperless' archived PDF instead", doc_id, original_mime)
        return True

    logger.info("[DOC:%s] Skipping unsupported file type: %s", doc_id, original_mime)
    if not input_tag_id:
        _UNSUPPORTED.add(doc_id)
    if input_tag_id and not Config.PAPERLESS_DRY_RUN:
        try:
            paperless_api.update_document(doc_id, remove=tag_config.input_tag_names())
            logger.info("[DOC:%s] Removed input tag after unsupported file type", doc_id)
        except (requests.RequestException, DocumentGoneError) as exc:
            logger.error("[DOC:%s] Failed to remove input tag: %s", doc_id, exc)
            runtime.RUN_STATS.retry_later(doc_id)
    return False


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
    processing_tag_id = paperless_api.get_or_create_tag_id(Config.PAPERLESS_PROCESSING_TAG)
    if not processing_tag_id:
        return
    input_tag_id = paperless_api.get_or_create_tag_id(Config.PAPERLESS_INPUT_TAG)
    ai_tag_ids = paperless_api.resolve_ai_tag_ids()
    # A claimed document carries the processing tag plus whichever tag queued
    # it. With AI OCR on that may be either, so the input tag can't be required.
    queue_ids = {i for i in (input_tag_id, *ai_tag_ids) if i}
    required = [processing_tag_id] + ([input_tag_id] if input_tag_id and not ai_tag_ids else [])

    params = {"page_size": 100, "fields": "id,title,tags", "tags__id__all": ",".join(map(str, required))}
    stale = [
        d
        for d in paperless_api._paginate_documents(params)
        if set(required) <= set(paperless_api.get_tag_ids_from_doc(d))
        and (not queue_ids or queue_ids & set(paperless_api.get_tag_ids_from_doc(d)))
    ]
    if not stale:
        return

    error_tag_id = paperless_api.get_or_create_tag_id(Config.PAPERLESS_ERROR_TAG)
    max_recoveries = max(0, Config.PAPERLESS_MAX_RECOVERIES)
    ledger = ocr_cache._load_recovery_ledger()

    for doc in stale:
        doc_id = doc.get("id")
        if not doc_id:
            continue
        key = str(doc_id)
        count = ledger.counts.get(key, 0)
        current_tags = paperless_api.get_tag_ids_from_doc(doc)

        if count > max_recoveries:
            # Already gave up on this one ("process all" mode keeps it parked).
            logger.debug("[DOC:%s] Stale claim already abandoned, leaving it parked", doc_id)
            continue

        progress = ocr_cache._doc_progress(doc_id)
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
                remove = [Config.PAPERLESS_PROCESSING_TAG, *tag_config.input_tag_names()]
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
            add_ids, remove_ids = (
                paperless_api._resolve_tag_names(add),
                paperless_api._resolve_tag_names(remove),
            )
            would_be = sorted((set(current_tags) - remove_ids) | add_ids)
            logger.info("[DOC:%s] DRY RUN: would have %s -> tags %s", doc_id, action, would_be)
            continue

        # update_document re-reads the tags right before the PATCH, so a tag
        # someone changed since the listing above isn't overwritten.
        try:
            paperless_api.update_document(doc_id, add=add, remove=remove)
        except DocumentGoneError:
            ledger.forget(key)
            ocr_cache._save_recovery_ledger(ledger)
            continue
        except requests.RequestException as exc:
            logger.error("[DOC:%s] Failed to release stale processing claim: %s", doc_id, exc)
            runtime.RUN_STATS.retry_later(doc_id)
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
        ocr_cache._save_recovery_ledger(ledger)
        runtime.HEARTBEAT.beat()


def reject_model_tag_conflict(doc_id: int, model_tags: list[str]) -> None:
    """Take a document whose model tags disagree out of the queue without OCR.

    Removes the input tag and applies the error tag (when configured), so
    the person can keep one model tag and re-apply the input tag to retry.
    Without an input tag ("process all" mode) the error tag keeps it out of
    the queue; without either it is reported again on every run.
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
        new_tags = paperless_api.update_document(
            doc_id, add=[Config.PAPERLESS_ERROR_TAG], remove=tag_config.input_tag_names()
        )
        logger.info("[DOC:%s] Updated tags after model tag conflict -> %s", doc_id, new_tags)
    except (requests.RequestException, DocumentGoneError) as exc:
        logger.error("[DOC:%s] Failed to update tags after model tag conflict: %s", doc_id, exc)
        runtime.RUN_STATS.retry_later(doc_id)


def _finish_skipped(doc_id: int, total_pages: int) -> None:
    """Retag a document whose pages all have embedded text; content is untouched."""
    add_tags: list[str | None] = [Config.PAPERLESS_SKIPPED_TAG]
    remove_tags = [
        Config.PAPERLESS_ERROR_TAG,
        Config.PAPERLESS_PROCESSED_TAG,
        Config.PAPERLESS_TRUNCATED_TAG,
        Config.PAPERLESS_PARTIAL_TAG,
        *tag_config.input_tag_names(),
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
        new_tags = paperless_api.update_document(doc_id, add=add_tags, remove=remove_tags)
    except DocumentGoneError:
        logger.info("[DOC:%s] Deleted from paperless before it could be tagged", doc_id)
        return
    except requests.RequestException as exc:
        logger.error("[DOC:%s] Failed to tag as skipped, will retry: %s", doc_id, exc)
        runtime.RUN_STATS.retry_later(doc_id)
        return
    logger.info("[DOC:%s] Updated (content unchanged, tags=%s)", doc_id, new_tags)
    runtime.RUN_STATS.docs_skipped += 1
    ocr_cache._clear_recovery_count(doc_id)


def process_document(doc: dict) -> None:
    doc_id = doc.get("id")
    if not doc_id:
        logger.error("Document missing 'id' field: %s", doc)
        return

    title = doc.get("title", "untitled")
    if doc.get("user_can_change") is False:
        skip_view_only(doc_id, title)
        return
    runtime.RUN_STATS.changeable.add(doc_id)

    # The candidate list can be hours old by now (a large PDF earlier in the
    # run), so decide from the document's current tags, not the listed ones.
    try:
        doc_tags = paperless_api.fetch_document_tags(doc_id)
    except DocumentGoneError:
        logger.info("[DOC:%s] Skipping %s: deleted from paperless since this run started", doc_id, title)
        return
    except requests.RequestException as exc:
        logger.error("[DOC:%s] Couldn't read the document's current tags, skipping this run: %s", doc_id, exc)
        runtime.RUN_STATS.retry_later(doc_id)
        return

    processing_tag_id = paperless_api.get_or_create_tag_id(Config.PAPERLESS_PROCESSING_TAG)
    if processing_tag_id and processing_tag_id in doc_tags:
        logger.info("[DOC:%s] Skipping document already being processed: %s", doc_id, title)
        return
    input_tag_id = paperless_api.get_or_create_tag_id(Config.PAPERLESS_INPUT_TAG)
    # The AI tag wins over the input tag and any model tag: someone applied it
    # on purpose to get the vision LLM instead of PaddleOCR.
    use_ai = bool(paperless_api.resolve_ai_tag_ids() & set(doc_tags))
    if input_tag_id and input_tag_id not in doc_tags and not use_ai:
        logger.info("[DOC:%s] Skipping %s: input tag removed since this run started", doc_id, title)
        return
    if not Config.PAPERLESS_REPROCESS and not use_ai and paperless_api.already_done(doc_tags):
        logger.info("[DOC:%s] Skipping %s: already processed since this run started", doc_id, title)
        return
    skipped_tag_id = paperless_api.get_or_create_tag_id(Config.PAPERLESS_SKIPPED_TAG)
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
    runtime.HEARTBEAT.beat()
    worker_status.STATUS.start_document(doc_id, "ai" if use_ai else "paddle")

    # Pick the model before downloading: a conflict is decided by tags alone.
    model_kwargs: ModelKwargs | None = None
    model_tags: list[str] = []
    ai_model: str | None = None
    ai_tag_used = ""
    if use_ai:
        try:
            ai_model, routed_tags = paperless_api.select_ai_model_for_doc(doc_tags)
        except AITagConflictError as exc:
            reject_model_tag_conflict(doc_id, exc.tags)
            return
        logger.info(
            "[DOC:%s] Using AI OCR via %s (tag %s); page images are sent to that server",
            doc_id,
            vision.describe_ai_backend(ai_model),
            ", ".join(routed_tags) or tag_config.ai_tag_name(),
        )
        ai_tag_used = ", ".join(routed_tags) or tag_config.ai_tag_name() or ""
    else:
        try:
            model_kwargs, model_tags = paperless_api.select_model_for_doc(doc_tags)
        except ModelTagConflictError as exc:
            reject_model_tag_conflict(doc_id, exc.tags)
            return
    if model_kwargs is not None:
        logger.info(
            "[DOC:%s] Using %s (tag %s)",
            doc_id,
            paddle_engine.describe_model_kwargs(model_kwargs),
            ", ".join(model_tags),
        )

    download = download_document(doc_id, input_tag_id, Config.PAPERLESS_DOWNLOAD_ORIGINAL)
    if download is None:
        return
    file_content, mime_type = download

    # Key for the OCR result cache. The document list is fetched with
    # fields=id,title,tags, so paperless never supplies a checksum here;
    # hash the downloaded bytes instead.
    checksum = hashlib.sha256(file_content).hexdigest()
    embedded: dict[int, str] = {}
    if Config.PAPERLESS_USE_EMBEDDED_TEXT and mime_type == "application/pdf" and not use_ai:
        if was_skipped and input_tag_id:
            logger.info("[DOC:%s] Input tag re-applied to a skipped document; OCR'ing every page", doc_id)
        else:
            embedded, total_pages = imaging.find_embedded_text(file_content, doc_id)
            if embedded and len(embedded) == total_pages:
                try:
                    blank = paperless_api.has_no_content(doc_id)
                except DocumentGoneError:
                    logger.info("[DOC:%s] Deleted from paperless before it could be tagged", doc_id)
                    return
                except requests.RequestException as exc:
                    logger.error("[DOC:%s] Couldn't read the document's content, will retry: %s", doc_id, exc)
                    runtime.RUN_STATS.retry_later(doc_id)
                    return
                if not blank:
                    _finish_skipped(doc_id, total_pages)
                    return
                logger.info("[DOC:%s] paperless has no text for it; storing the embedded text", doc_id)
            elif embedded:
                logger.info(
                    "[DOC:%s] Using embedded text for %d of %d page(s), OCR'ing the rest",
                    doc_id,
                    len(embedded),
                    total_pages,
                )

    cache_key = ocr_cache._result_cache_key(
        checksum,
        {} if use_ai else (model_kwargs or paddle_engine.resolve_ocr_model_kwargs()),
        ai_signature=vision.ai_settings(model=ai_model).signature() if use_ai else None,
        # Pages may come from the LLM too, so text from a run without it
        # (or with another threshold or model) isn't reused. Unchanged key
        # when the feature is off.
        extra="|".join(
            part
            for part in (
                f"lowconf:{Config.AI_OCR_LOW_CONFIDENCE}|{vision.ai_settings().signature()}"
                if tag_config.low_confidence_enabled() and not use_ai
                else "",
                f"embedded:{sorted(embedded)}" if embedded else "",
                ocr_cache._render_signature(use_ai),
            )
            if part
        )
        or None,
    )
    cached_text = ocr_cache._load_cached_text(doc_id, cache_key)

    # Build the OCR engine before claiming. If it can't be built (model
    # download failed, bad OCR_ENGINE), that isn't this document's fault and
    # every later document would fail the same way, so stop the run and
    # leave them all queued rather than error-tag the whole queue.
    if cached_text is None and not use_ai:
        try:
            paddle_engine.get_ocr_engine(model_kwargs)
        except Exception as exc:  # noqa: BLE001 - any init failure means "engine unavailable"
            raise OCREngineUnavailableError(
                f"couldn't initialise PaddleOCR "
                f"({paddle_engine.describe_model_kwargs(model_kwargs or paddle_engine.resolve_ocr_model_kwargs())}): {exc}. If this "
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
            paperless_api.update_document(doc_id, add=[Config.PAPERLESS_PROCESSING_TAG])
            claimed = True
        except DocumentGoneError:
            logger.info("[DOC:%s] Skipping %s: deleted from paperless before it was claimed", doc_id, title)
            return
        except requests.RequestException as exc:
            if getattr(getattr(exc, "response", None), "status_code", None) == 403:
                runtime.RUN_STATS.changeable.discard(doc_id)
                skip_view_only(doc_id, title)
                return
            logger.error(
                "[DOC:%s] Failed to claim document before OCR, skipping this run to avoid "
                "duplicate processing: %s",
                doc_id,
                exc,
            )
            runtime.RUN_STATS.retry_later(doc_id)
            if paperless_api.maybe_applied(exc):
                # paperless may have added the tag anyway, or still be about
                # to. Left there, it would be taken for a crash.
                if paperless_api.tags_match(doc_id, add=[], remove=[Config.PAPERLESS_PROCESSING_TAG]):
                    ocr_cache._note_released_claim(doc_id)
                else:
                    remove_processing_tag(doc_id, "unconfirmed claim")
            return

    if cached_text is not None:
        logger.info(
            "[DOC:%s] Reusing cached OCR result from a previous failed update (%d chars)",
            doc_id,
            len(cached_text),
        )
        extracted_text = cached_text
        runtime.RUN_STATS.docs_cached += 1
    else:
        partial_tag_id = paperless_api.get_or_create_tag_id(Config.PAPERLESS_PARTIAL_TAG)
        checkpoint = ocr_cache.open_checkpoint(doc_id, cache_key, retry=partial_tag_id in doc_tags)
        ai_stats = AIDocStats(model=ai_model or Config.AI_OCR_MODEL, tag=ai_tag_used)
        ocr_started = time.monotonic()
        try:
            extracted_text = recognition.extract_text(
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
            extracted_text = recognition.storable_text(extracted_text)
        except ShutdownRequested:
            release_claim_for_shutdown(doc_id, claimed)
            raise
        except OCREngineUnavailableError:
            # The runtime died (a GPU reset, say), so the next document would
            # fail too. End the run with them queued, this one included.
            runtime.RUN_STATS.retry_later(doc_id)
            if claimed:
                remove_processing_tag(doc_id, "OCR engine failure")
            raise
        except AIDailyLimitError as exc:
            # Pages already read are checkpointed; tomorrow goes on from there.
            logger.info(
                "[DOC:%s] %s; %d page(s) of it were sent in this run and the rest waits until tomorrow",
                doc_id,
                exc,
                ai_stats.pages,
            )
            runtime.RUN_STATS.hold(doc_id)
            runtime.RUN_STATS.add_ai(ai_stats)
            release_claim_backend_unavailable(doc_id, claimed, "Daily AI page limit reached")
            return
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
            runtime.RUN_STATS.ai_errors += 1
            runtime.RUN_STATS.hold(doc_id)
            runtime.RUN_STATS.add_ai(ai_stats)
            release_claim_backend_unavailable(doc_id, claimed)
            if routed_only and ai_model:
                # Only this routed model is unusable (unknown to the server,
                # takes no images). Marking the whole backend down would hold
                # every AI document, and the next run's test page (which uses
                # AI_OCR_MODEL) would pass, so the outage note never came.
                raise AIModelUnavailableError(ai_model, ai_tag_used, str(exc)) from exc
            accounts.AI_HEALTH.mark_down()
            raise AIBackendUnavailableError(f"AI OCR backend unavailable: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - one bad doc shouldn't kill the run
            explained = isinstance(
                exc,
                ImageTooLargeError
                | AIPageLimitError
                | TooManyFailedPagesError
                | OCRProcessError
                | vision_llm.LLMRequestError,
            )
            runtime.RUN_STATS.docs_failed += 1
            runtime.RUN_STATS.add_ai(ai_stats)
            if not use_ai:  # after a failed AI pass, PaddleOCR's poor text is still there
                ledgers.forget(doc_id)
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
                remove = tag_config.input_tag_names()
                if claimed:
                    remove.append(Config.PAPERLESS_PROCESSING_TAG)
                try:
                    new_tags = paperless_api.update_document(
                        doc_id, add=[Config.PAPERLESS_ERROR_TAG], remove=remove
                    )
                    logger.info("[DOC:%s] Updated tags after failure -> %s", doc_id, new_tags)
                    ocr_cache._clear_recovery_count(doc_id)
                except Exception as tag_exc:  # noqa: BLE001
                    logger.error("[DOC:%s] Failed to update tags after failure: %s", doc_id, tag_exc)
                    runtime.RUN_STATS.retry_later(doc_id)
            return
        if use_ai:
            # A real document went through, so the backend works: end any
            # outage (and its on-disk note marker) a test page reported.
            accounts.AI_HEALTH.mark_up()
            if ai_model and ai_model != Config.AI_OCR_MODEL:
                accounts.ai_model_health(ai_model).mark_up()
            runtime.RUN_STATS.docs_ai += 1
            ledgers.forget(doc_id)
            ai_stats.scan_seconds = time.monotonic() - ocr_started
            runtime.RUN_STATS.add_ai(ai_stats)
            logger.info("[DOC:%s] AI OCR: %s", doc_id, ai_stats.describe())
        else:
            runtime.RUN_STATS.docs_paddle += 1
            runtime.RUN_STATS.paddle_seconds += time.monotonic() - ocr_started
            if ai_stats.pages:
                runtime.RUN_STATS.add_ai(ai_stats)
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
        if ocr_cache._save_cached_text(doc_id, cache_key, extracted_text):
            ocr_cache.settle_checkpoint(doc_id, cache_key, bool(recognition.failed_pages(extracted_text)))

    extracted_text = recognition.storable_text(extracted_text)  # also covers text cached by an older release

    unreadable = recognition.failed_pages(extracted_text)
    if unreadable:
        runtime.RUN_STATS.docs_partial += 1
        logger.warning(
            "[DOC:%s] Page(s) %s could not be read and are marked in the text; apply the input tag "
            "again to retry them",
            doc_id,
            ", ".join(map(str, unreadable)),
        )

    poor = ledgers.poor_page(doc_id)
    if poor:
        runtime.RUN_STATS.docs_poor += 1
        logger.info(
            "[DOC:%s] PaddleOCR was unsure about this document (page %d: confidence %.2f)%s",
            doc_id,
            *poor,
            f"; add '{tag_config.ai_tag_name()}' to have the LLM read it" if tag_config.ai_enabled() else "",
        )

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
        fitted = ocr_cache.fit_content(content, Config.PAPERLESS_MAX_CONTENT_BYTES, doc_id)
        if fitted is not content:
            if Config.PAPERLESS_DRY_RUN or ocr_cache.save_full_text(doc_id, content):
                logger.warning(
                    "[DOC:%s] Text is %s bytes, over PAPERLESS_MAX_CONTENT_BYTES=%s: %s the first %d of "
                    "%d characters; full text in %s",
                    doc_id,
                    f"{ocr_cache.json_size(content):,}",
                    f"{Config.PAPERLESS_MAX_CONTENT_BYTES:,}",
                    "would store" if Config.PAPERLESS_DRY_RUN else "storing",
                    len(fitted),
                    len(content),
                    ocr_cache.TRUNCATED_TEXT_DIR / f"{doc_id}.txt",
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
        *tag_config.input_tag_names(),
    ]
    # A later OCR whose text fits clears the mark from an earlier truncation.
    (add_tags if truncated else remove_tags).append(Config.PAPERLESS_TRUNCATED_TAG)
    (add_tags if unreadable else remove_tags).append(Config.PAPERLESS_PARTIAL_TAG)
    (add_tags if poor else remove_tags).append(Config.PAPERLESS_REVIEW_TAG)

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
        new_tags = paperless_api.update_document(doc_id, add=add_tags, remove=remove_tags, content=content)
        logger.info("[DOC:%s] Updated (chars=%d, tags=%s)", doc_id, len(content or ""), new_tags)
    except DocumentGoneError:
        # Often only moved to paperless' trash. Restored, it is still queued,
        # so its text is kept until OCR_RESULTS_CACHE_MAX_AGE_DAYS.
        logger.info("[DOC:%s] Deleted from paperless while it was being OCR'd", doc_id)
        if Config.OCR_RESULTS_CACHE_MAX_AGE_DAYS > 0:
            return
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
        if paperless_api.maybe_applied(exc) and paperless_api.tags_match(doc_id, add_tags, remove_tags):
            # Kept, the cached text would answer the next request to OCR it again.
            logger.info("[DOC:%s] paperless saved the update all the same", doc_id)
            ocr_cache._delete_cached_text(doc_id, cache_key)
            ocr_cache.settle_checkpoint(doc_id, cache_key, bool(unreadable))
            ocr_cache._clear_recovery_count(doc_id)
            return
        if err_resp is not None and err_resp.status_code in (400, 413) and payload_size > 2_500_000:
            logger.error(
                "[DOC:%s] paperless-ngx rejected the update, likely because it exceeds Django's "
                "default 2.5MB request body limit (DATA_UPLOAD_MAX_MEMORY_SIZE, configured on the "
                "paperless-ngx side). See docs/CONFIGURATION.md#troubleshooting to raise it, or set "
                "PAPERLESS_MAX_CONTENT_BYTES=2500000 to store a truncated text. The OCR result has "
                "been cached and will be retried automatically on the next run.",
                doc_id,
            )
        runtime.RUN_STATS.retry_later(doc_id)
        remove_processing_tag(doc_id)
        return
    ocr_cache._delete_cached_text(doc_id, cache_key)
    # Again: a restart since the text was cached may have left the checkpoint.
    ocr_cache.settle_checkpoint(doc_id, cache_key, bool(unreadable))
    ocr_cache._clear_recovery_count(doc_id)


def run_users(users: list[PaperlessUser] | None = None) -> None:
    """One polling run for every user, one after another.

    A single user behaves exactly like run_once(). With several, a failure
    for one user (revoked token, paperless error) is logged and the others
    still run; the run then fails so oneshot mode exits non-zero.
    OCREngineUnavailableError and ShutdownRequested stop everyone: they are
    about the shared engine or the process, not one account.
    """
    users = users or accounts.USERS
    runtime.RUN_STATS = RunStats()
    try:
        if len(users) <= 1:
            if users:
                vision.use_user(users[0])
            run_once()
            return
        failed: list[str] = []
        for user in users:
            if SHUTDOWN.is_set():
                raise ShutdownRequested
            logger.info("--- User %s ---", user.label)
            vision.use_user(user)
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
        worker_status.log_run_summary()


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
    ledgers.drop_old_entries()
    recover_stale_claims()
    docs = [d for d in paperless_api.fetch_candidate_documents() if d.get("id") not in _UNSUPPORTED]
    logger.info("Found %d document(s) to process", len(docs))
    runtime.RUN_STATS.docs_found += len(docs)

    ai_tag_ids = paperless_api.resolve_ai_tag_ids()

    def is_ai_doc(doc: dict) -> bool:
        return bool(ai_tag_ids & set(paperless_api.get_tag_ids_from_doc(doc)))

    ai_docs = [d for d in docs if is_ai_doc(d)]
    hold_ai = bool(ai_docs) and not vision.ai_gate(ai_docs)
    docs.sort(key=lambda d: d.get("id") in _BROKE_AI)
    # Routed AI models found unusable this run; only their documents wait.
    held_models: set[str] = set()

    def routed_model(doc: dict) -> str | None:
        try:
            return paperless_api.select_ai_model_for_doc(paperless_api.get_tag_ids_from_doc(doc))[0]
        except AITagConflictError:
            return None  # process_document reports the conflict

    for doc in docs:
        if SHUTDOWN.is_set():
            raise ShutdownRequested
        if is_ai_doc(doc) and ledgers.ai_limit_reached():
            logger.info(
                "[DOC:%s] Held until tomorrow: AI_OCR_MAX_PAGES_PER_DAY=%d page(s) reached",
                doc.get("id"),
                Config.AI_OCR_MAX_PAGES_PER_DAY,
            )
            runtime.RUN_STATS.hold(doc["id"])
            continue
        if hold_ai and is_ai_doc(doc):
            logger.info("[DOC:%s] Held: AI OCR backend is unreachable", doc.get("id"))
            runtime.RUN_STATS.hold(doc["id"])
            continue
        if held_models and is_ai_doc(doc) and (model := routed_model(doc)) in held_models:
            logger.info("[DOC:%s] Held: AI OCR model %r is unavailable", doc.get("id"), model)
            runtime.RUN_STATS.hold(doc["id"])
            continue
        try:
            process_document(doc)
            _BROKE_AI.discard(doc.get("id", 0))
        except AIBackendUnavailableError:
            _BROKE_AI.add(doc["id"])
            hold_ai = True
            # Note the document that was just held: earlier AI documents in
            # this run may already be done and no longer on hold.
            if accounts.AI_HEALTH.claim_notice() and not Config.PAPERLESS_DRY_RUN:
                vision.notify_ai_down(doc["id"])
            continue
        except AIModelUnavailableError as exc:
            _BROKE_AI.add(doc["id"])
            held_models.add(exc.model)
            health = accounts.ai_model_health(exc.model)
            health.mark_down()
            if health.claim_notice() and not Config.PAPERLESS_DRY_RUN:
                vision.notify_ai_down(doc["id"], health=health, model=exc.model, tags=exc.tags)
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
                runtime.RUN_STATS.retry_later(doc["id"])
        finally:
            worker_status.STATUS.end_document()
        runtime._interruptible_sleep(Config.PAPERLESS_DELAY_SECONDS)
