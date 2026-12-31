"""Turning a file into text page by page, with PaddleOCR or the vision LLM."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

import vision_llm
from worker import accounts, imaging, ledgers, paddle_engine, runtime, tag_config, vision, worker_status
from worker.configuration import Config
from worker.ocr_cache import PageCheckpoint
from worker.ocr_process import OcrEngine
from worker.paddle_engine import ModelKwargs
from worker.runtime import (
    SHUTDOWN,
    AIDailyLimitError,
    AIDocStats,
    AIPageLimitError,
    ImageTooLargeError,
    OCREngineUnavailableError,
    ProgressTracker,
    ShutdownRequested,
    TooManyFailedPagesError,
    logger,
)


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
        ledgers.spend_ai_page()
        # to_bgr_array flattens transparency, 16-bit and CMYK images; flip it back to RGB.
        rgb = Image.fromarray(np.ascontiguousarray(imaging.to_bgr_array(image)[:, :, ::-1]))
        started = time.monotonic()
        try:
            text, usage = vision._call_until_shutdown(lambda: self.client.transcribe_with_usage(rgb))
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
            text, conf = paddle_engine.ocr_image(paddle_engine.get_ocr_engine(None), image)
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


class LowConfidenceRecognizer:
    """PaddleOCR page recognizer that hands low-confidence pages to the vision LLM.

    AI_OCR_LOW_CONFIDENCE: a page whose average recognition score is below it
    (typically handwriting or a poor scan) is re-read with AI_OCR_MODEL and
    the LLM's text replaces PaddleOCR's when it isn't empty. Anything going
    wrong on the LLM side keeps PaddleOCR's text: this is an upgrade, never
    a reason to fail or hold a to_ocr document. After one LLM failure the
    rest of the document stays with PaddleOCR.
    """

    def __init__(self, engine: OcrEngine, stats: AIDocStats, doc_id: int | None = None) -> None:
        self.engine = engine
        self.stats = stats
        self.doc_id = doc_id
        self.threshold = Config.AI_OCR_LOW_CONFIDENCE
        self.page = 0
        self._llm_off = accounts.AI_HEALTH.down

    def __call__(self, image: Image.Image) -> tuple[str, float | None]:
        self.page += 1
        text, conf = paddle_engine.ocr_image(self.engine, image)
        if conf is None or conf >= self.threshold or self._llm_off:
            return text, conf
        if ledgers.ai_limit_reached():
            self._llm_off = True
            logger.info(
                "[DOC:%s] Page %d: confidence %.2f, but AI_OCR_MAX_PAGES_PER_DAY=%d is reached; keeping "
                "PaddleOCR's text",
                self.doc_id,
                self.page,
                conf,
                Config.AI_OCR_MAX_PAGES_PER_DAY,
            )
            return text, conf
        logger.info(
            "[DOC:%s] Page %d: PaddleOCR confidence %.2f is below AI_OCR_LOW_CONFIDENCE=%g; asking the LLM",
            self.doc_id,
            self.page,
            conf,
            self.threshold,
        )
        rgb = Image.fromarray(np.ascontiguousarray(imaging.to_bgr_array(image)[:, :, ::-1]))
        client = vision.get_ai_client()
        ledgers.spend_ai_page()
        started = time.monotonic()
        try:
            llm_text, usage = vision._call_until_shutdown(lambda: client.transcribe_with_usage(rgb))
        except vision_llm.LLMError as exc:
            self._llm_off = True
            runtime.RUN_STATS.ai_errors += 1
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


def ai_recognizer(
    stats: AIDocStats | None = None, model: str | None = None, doc_id: int | None = None
) -> AIPageRecognizer:
    """Page recognizer for _ocr_pages that transcribes with the vision LLM."""
    client = vision.get_ai_client(model)
    return AIPageRecognizer(client, stats or AIDocStats(model=client.settings.model), doc_id)


_UNSTORABLE = re.compile("[\ud800-\udfff]")


def storable_text(text: str) -> str:
    """Remove characters that can't be written to the cache or to paperless.

    PostgreSQL has no NUL in text columns, so paperless would reject the
    update forever. A lone UTF-16 surrogate (an LLM's JSON can carry one)
    isn't encodable as UTF-8: the checkpoint write raised after the page was
    already paid for, and the document was OCR'd again from the start.
    """
    return _UNSTORABLE.sub("\ufffd", text.replace("\x00", ""))


_FAILED_PAGE = re.compile(r"^\[paperless-paddle-ocr: page (\d+) could not be read\]$", re.MULTILINE)


def failed_page_marker(page_num: int) -> str:
    """What stands in the document's text for a page that couldn't be read."""
    return f"[paperless-paddle-ocr: page {page_num} could not be read]"


def failed_pages(text: str) -> list[int]:
    """Page numbers marked unreadable in ``text``.

    The text is the only record, so checkpoints, cached results and a
    restart in between need nothing extra to keep track of them.
    """
    return [int(n) for n in _FAILED_PAGE.findall(text)]


def _ocr_pages(
    ocr: OcrEngine | None,
    pages,
    total_pages: int,
    doc_id: int | None,
    done: list[str] | None = None,
    on_page=None,
    recognize=None,
    check_backend: Callable[[Exception], None] | None = None,
    on_confidence: Callable[[int, str, float | None], None] | None = None,
) -> list[str]:
    """OCR an iterable of (page_number, PIL.Image), closing each image after use.

    ``done`` holds the text of pages a checkpoint already supplied (pages
    1..len(done)); ``pages`` must start right after them, except for pages
    marked unreadable in ``done``, which may come first and are replaced.
    ``on_page(page,
    text)`` is called after each page, before the next one starts, so a
    checkpoint is on disk before a shutdown is honoured. A requested
    shutdown is checked before every page and raises ShutdownRequested.

    ``recognize(image) -> (text, avg_confidence)`` replaces PaddleOCR (``ocr``
    may then be None); the AI route passes the vision-LLM recognizer.
    ``on_confidence(page, text, avg_confidence)`` is told how sure PaddleOCR
    was of the text that is kept.

    A page that fails is tried once more, after ``check_backend(exc)`` had the
    chance to raise because the engine or the LLM, not the page, is broken.
    If it fails again, a marker (failed_page_marker()) takes its place. More
    than OCR_MAX_FAILED_PAGES of those, or no readable page at all, fail the
    document.

    Beats the health heartbeat after every page and logs progress
    milestones for multi-page documents.
    """

    def read(page_num: int, image: Image.Image) -> tuple[str, float | None]:
        if recognize is None:
            return paddle_engine.ocr_image(ocr, image)  # type: ignore[arg-type]
        # Keep its page number right when earlier pages were skipped.
        recognize.page = page_num - 1
        return recognize(image)

    def read_twice(page_num: int, image: Image.Image) -> tuple[str, float | None]:
        try:
            return read(page_num, image)
        except (vision_llm.LLMUnavailableError, AIDailyLimitError):
            raise
        except Exception as exc:  # noqa: BLE001 - any failure is worth one more try
            if check_backend is not None:
                check_backend(exc)
            logger.warning("[DOC:%s] Page %d failed, trying it once more: %s", doc_id, page_num, exc)
            runtime.HEARTBEAT.beat()
            return read(page_num, image)

    parts: list[str] = list(done or [])
    failed = len(failed_pages("\n".join(parts)))
    first_error: Exception | None = None
    progress = ProgressTracker(
        doc_id,
        total_pages,
        Config.OCR_PROGRESS_PERCENT,
        resumed_pages=len(parts),
        detail=getattr(recognize, "progress_detail", None),
    )
    for page_num, image in pages:
        again = page_num <= len(parts)
        failed -= again  # counted above; it gets a new chance
        if isinstance(image, str):  # embedded text, nothing to recognise
            if SHUTDOWN.is_set():
                raise ShutdownRequested
            text, avg_conf = image, None
        else:
            try:
                if SHUTDOWN.is_set():
                    raise ShutdownRequested
                if isinstance(image, Exception):  # couldn't be rendered; a second try wouldn't differ
                    raise image
                text, avg_conf = read_twice(page_num, image)
            except (vision_llm.LLMUnavailableError, OCREngineUnavailableError, AIDailyLimitError):
                raise
            except Exception as exc:  # noqa: BLE001 - one bad page shouldn't fail the document
                failed += 1
                first_error = first_error or exc
                if isinstance(exc, vision_llm.LLMRequestError):
                    runtime.RUN_STATS.ai_errors += 1
                logger.error("[DOC:%s] Page %d could not be read: %s", doc_id, page_num, exc)
                if failed > Config.OCR_MAX_FAILED_PAGES:
                    if failed == 1:
                        raise
                    raise TooManyFailedPagesError(
                        f"{failed} pages could not be read, more than OCR_MAX_FAILED_PAGES="
                        f"{Config.OCR_MAX_FAILED_PAGES}; the last one (page {page_num}): {exc}"
                    ) from exc
                text, avg_conf = failed_page_marker(page_num), None
            finally:
                if not isinstance(image, Exception):
                    image.close()
        text = storable_text(text)
        conf_str = f", avg conf {avg_conf:.2f}" if avg_conf is not None else ""
        logger.debug("[DOC:%s] Page %d: %d word(s)%s", doc_id, page_num, len(text.split()), conf_str)
        if again:
            parts[page_num - 1] = text
        else:
            parts.append(text)
        if on_confidence is not None:
            on_confidence(page_num, text, avg_conf)
        if on_page is not None:
            on_page(page_num, text)
        runtime.HEARTBEAT.beat()
        worker_status.STATUS.page(page_num, total_pages)
        progress.page_done(page_num)
    if first_error is not None and failed == len(parts):
        raise first_error
    return parts


def _resume_from_checkpoint(checkpoint: PageCheckpoint | None, total_pages: int, doc_id: int | None):
    """Return (done page texts, on_page callback, pages to read) for a multi-page document.

    The last is None for "all after the done ones". For a document finished
    with unreadable pages it lists those, so that adding the input tag again
    doesn't mean reading 1,600 pages for the sake of one.

    Single-page documents aren't checkpointed (nothing to resume). A
    checkpoint with more pages than the document has can't belong to it and
    is discarded.
    """
    if checkpoint is None or total_pages < 2:
        return [], None, None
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
    marked = [n for n, text in enumerate(done, 1) if text == failed_page_marker(n)]
    if checkpoint.finished and marked:

        def on_page(page: int, text: str) -> None:
            if page > len(done):
                checkpoint.append(page, text)
            elif text != failed_page_marker(page):
                done[page - 1] = text
                checkpoint.rewrite(done)

        logger.info(
            "[DOC:%s] Reading only page(s) %s again; %d page(s) kept from the last OCR",
            doc_id,
            ", ".join(map(str, marked)),
            len(done) - len(marked),
        )
        return done, on_page, [*marked, *range(len(done) + 1, total_pages + 1)]
    if done:
        logger.info(
            "[DOC:%s] Resuming OCR at page %d/%d from a checkpoint", doc_id, len(done) + 1, total_pages
        )
    return done, checkpoint.append, None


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
        ocr, recognize, dpi = paddle_engine.get_ocr_engine(model_kwargs), None, Config.OCR_DPI
        if tag_config.low_confidence_enabled() and ai_stats is not None:
            recognize = LowConfidenceRecognizer(ocr, ai_stats, doc_id)

    def check_backend(exc: Exception) -> None:
        if ai:
            if isinstance(exc, vision_llm.LLMUnclearError):
                vision.confirm_llm_answers(doc_id, ai_model, exc)
        elif (engine_error := paddle_engine.ocr_engine_error(model_kwargs)) is not None:
            raise OCREngineUnavailableError(
                f"PaddleOCR stopped working on document {doc_id} ({exc}) and fails on a test image "
                f"too: {engine_error}"
            ) from exc

    def on_confidence(page: int, text: str, confidence: float | None) -> None:
        if doc_id is not None and not ai:
            ledgers.note_page(doc_id, page, text, confidence)

    def ocr_pages(pages, total_pages: int, done: list[str], on_page) -> list[str]:
        if doc_id is not None and not ai and not done:
            ledgers.forget(doc_id)  # read from the start, so judged afresh
        try:
            return _ocr_pages(
                ocr, pages, total_pages, doc_id, done, on_page, recognize, check_backend, on_confidence
            )
        except (vision_llm.LLMUnavailableError, OCREngineUnavailableError, AIDailyLimitError):
            raise
        except Exception:
            # The document fails. Keep its good pages up to the first bad one,
            # so applying the input tag again tries that page again. A finished
            # one is kept whole: its bad pages are read again anyway.
            if checkpoint is not None and not checkpoint.finished:
                texts = checkpoint.load()
                good = next((i for i, text in enumerate(texts) if failed_pages(text)), len(texts))
                checkpoint.truncate_to(good)
            raise

    def check_page_limit(total_pages: int) -> None:
        limit = Config.AI_OCR_MAX_PAGES
        if ai and limit and total_pages > limit:
            raise AIPageLimitError(
                f"{total_pages} pages is over AI_OCR_MAX_PAGES={limit}; each page is a separate LLM "
                "call. Raise the limit, or use the regular OCR tag for this document"
            )

    if mime_type == "application/pdf":
        total_pages = imaging.pdf_page_count(file_content, doc_id)
        if total_pages == 0:
            # What repair leaves of a badly damaged file. No pages means no
            # text, which would mark the document done as if it were blank.
            raise ValueError("the PDF has no readable pages (damaged file?)")
        check_page_limit(total_pages)
        done, on_page, only = _resume_from_checkpoint(checkpoint, total_pages, doc_id)
        if recognize is not None:
            recognize.page = len(done)
        if only is None:
            logger.info("[DOC:%s] OCR'ing %d page(s) at %d DPI", doc_id, total_pages, dpi)
        extra: dict[str, Any] = {"embedded": embedded} if embedded else {}
        if only is not None:
            extra["only"] = only
        pages = imaging.iter_pdf_page_images(file_content, dpi, doc_id, start_page=len(done) + 1, **extra)
        parts = ocr_pages(pages, total_pages, done, on_page)
    else:
        try:
            opened = imaging.open_image(file_content, mime_type)
        except Image.DecompressionBombError as exc:
            raise ImageTooLargeError(
                f"image is too large to open ({str(exc).split(',')[0]}); Pillow refuses images over "
                f"{2 * (Image.MAX_IMAGE_PIXELS or 0):,} pixels, so OCR_MAX_PAGE_PIXELS can't scale it "
                "down. Upload a smaller image, or let paperless OCR its archived PDF "
                "(PAPERLESS_DOWNLOAD_ORIGINAL=false) if it kept one"
            ) from exc
        with opened as image:
            total_pages = imaging.image_frame_count(image, mime_type)
            check_page_limit(total_pages)
            done, on_page, only = _resume_from_checkpoint(checkpoint, total_pages, doc_id)
            if recognize is not None:
                recognize.page = len(done)
            if total_pages > 1:
                logger.info("[DOC:%s] OCR'ing %d image page(s)", doc_id, total_pages)
            frames = imaging.iter_image_frames(image, mime_type, doc_id, start_page=len(done) + 1, only=only)
            parts = ocr_pages(frames, total_pages, done, on_page)

    return "\n\n".join(p for p in parts if p)
