"""Turning a file into text page by page, with PaddleOCR or the vision LLM."""

from __future__ import annotations

import io
import re
import time

import numpy as np
from paddleocr import PaddleOCR
from PIL import Image

import vision_llm
from worker import accounts, imaging, paddle_engine, runtime, tag_config, vision, worker_status
from worker.configuration import Config
from worker.ocr_cache import PageCheckpoint
from worker.paddle_engine import ModelKwargs
from worker.runtime import (
    SHUTDOWN,
    AIDocStats,
    AIPageLimitError,
    ImageTooLargeError,
    ProgressTracker,
    ShutdownRequested,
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

    def __init__(self, engine: PaddleOCR, stats: AIDocStats, doc_id: int | None = None) -> None:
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
        logger.info(
            "[DOC:%s] Page %d: PaddleOCR confidence %.2f is below AI_OCR_LOW_CONFIDENCE=%g; asking the LLM",
            self.doc_id,
            self.page,
            conf,
            self.threshold,
        )
        rgb = Image.fromarray(np.ascontiguousarray(imaging.to_bgr_array(image)[:, :, ::-1]))
        client = vision.get_ai_client()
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


def _ocr_pages(
    ocr: PaddleOCR | None,
    pages,
    total_pages: int,
    doc_id: int | None,
    done: list[str] | None = None,
    on_page=None,
    recognize=None,
) -> list[str]:
    """OCR an iterable of (page_number, PIL.Image), closing each image after use.

    ``done`` holds the text of pages a checkpoint already supplied (pages
    1..len(done)); ``pages`` must start right after them. ``on_page(page,
    text)`` is called after each page, before the next one starts, so a
    checkpoint is on disk before a shutdown is honoured. A requested
    shutdown is checked before every page and raises ShutdownRequested.

    ``recognize(image) -> (text, avg_confidence)`` replaces PaddleOCR (``ocr``
    may then be None); the AI route passes the vision-LLM recognizer.

    Beats the health heartbeat after every page and logs progress
    milestones for multi-page documents.
    """
    parts: list[str] = list(done or [])
    progress = ProgressTracker(
        doc_id,
        total_pages,
        Config.OCR_PROGRESS_PERCENT,
        resumed_pages=len(parts),
        detail=getattr(recognize, "progress_detail", None),
    )
    for page_num, image in pages:
        if isinstance(image, str):  # embedded text, nothing to recognise
            if SHUTDOWN.is_set():
                raise ShutdownRequested
            text, avg_conf = image, None
        else:
            try:
                if SHUTDOWN.is_set():
                    raise ShutdownRequested
                if recognize is not None:
                    # Keep its page number right when earlier pages were skipped.
                    recognize.page = page_num - 1
                    text, avg_conf = recognize(image)
                else:
                    text, avg_conf = paddle_engine.ocr_image(ocr, image)
            finally:
                image.close()
        text = storable_text(text)
        conf_str = f", avg conf {avg_conf:.2f}" if avg_conf is not None else ""
        logger.debug("[DOC:%s] Page %d: %d word(s)%s", doc_id, page_num, len(text.split()), conf_str)
        parts.append(text)
        if on_page is not None:
            on_page(page_num, text)
        runtime.HEARTBEAT.beat()
        worker_status.STATUS.page(page_num, total_pages)
        progress.page_done(page_num)
    return parts


def _resume_from_checkpoint(checkpoint: PageCheckpoint | None, total_pages: int, doc_id: int | None):
    """Return (done page texts, on_page callback) for a multi-page document.

    Single-page documents aren't checkpointed (nothing to resume). A
    checkpoint with more pages than the document has can't belong to it and
    is discarded.
    """
    if checkpoint is None or total_pages < 2:
        return [], None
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
    if done:
        logger.info(
            "[DOC:%s] Resuming OCR at page %d/%d from a checkpoint", doc_id, len(done) + 1, total_pages
        )
    return done, checkpoint.append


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
        done, on_page = _resume_from_checkpoint(checkpoint, total_pages, doc_id)
        if recognize is not None:
            recognize.page = len(done)
        logger.info("[DOC:%s] OCR'ing %d page(s) at %d DPI", doc_id, total_pages, dpi)
        skip = {"embedded": embedded} if embedded else {}
        pages = imaging.iter_pdf_page_images(file_content, dpi, doc_id, start_page=len(done) + 1, **skip)
        parts = _ocr_pages(ocr, pages, total_pages, doc_id, done, on_page, recognize)
    else:
        try:
            opened = Image.open(io.BytesIO(file_content))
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
            done, on_page = _resume_from_checkpoint(checkpoint, total_pages, doc_id)
            if recognize is not None:
                recognize.page = len(done)
            if total_pages > 1:
                logger.info("[DOC:%s] OCR'ing %d image page(s)", doc_id, total_pages)
            frames = imaging.iter_image_frames(image, mime_type, doc_id, start_page=len(done) + 1)
            parts = _ocr_pages(ocr, frames, total_pages, doc_id, done, on_page, recognize)

    return "\n\n".join(p for p in parts if p)
