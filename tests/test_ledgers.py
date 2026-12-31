"""The daily AI page limit, and the list of documents PaddleOCR was unsure about."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest
from PIL import Image

import vision_llm
from worker import (
    accounts,
    configuration,
    ledgers,
    ocr_cache,
    paddle_engine,
    paperless_api,
    pipeline,
    recognition,
    runtime,
    startup,
    vision,
    worker_status,
)
from worker.runtime import AIDailyLimitError

LONG = "A line of text that is long enough to be judged."


def restart():
    """What a new process knows: only the files."""
    for record in (ledgers._AI_PAGES, ledgers._POOR):
        record._loaded = None


@pytest.fixture
def limit(monkeypatch):
    def set_limit(pages: int) -> None:
        monkeypatch.setattr(configuration.Config, "AI_OCR_MAX_PAGES_PER_DAY", pages)

    set_limit(3)
    return set_limit


# --- daily limit -----------------------------------------------------------------


def test_the_limit_holds_across_restarts_until_the_next_day(limit, monkeypatch):
    for _ in range(3):
        assert not ledgers.ai_limit_reached()
        ledgers.spend_ai_page()
        restart()
    assert ledgers.ai_pages_today() == 3 and ledgers.ai_limit_reached()
    with pytest.raises(AIDailyLimitError, match="AI_OCR_MAX_PAGES_PER_DAY=3"):
        ledgers.spend_ai_page()
    assert ledgers.ai_pages_today() == 3

    tomorrow = (datetime.now() + timedelta(days=1)).date().isoformat()
    monkeypatch.setattr(ledgers, "_today", lambda: tomorrow)
    assert ledgers.ai_pages_today() == 0 and not ledgers.ai_limit_reached()
    ledgers.spend_ai_page()
    assert ledgers.ai_pages_today() == 1


def test_without_a_limit_pages_are_only_counted(limit):
    limit(0)
    for _ in range(5):
        ledgers.spend_ai_page()
    assert ledgers.ai_pages_today() == 5 and not ledgers.ai_limit_reached()


@pytest.mark.parametrize("content", ["", "nonsense", "[]", '{"day": 1}', '{"day": "x", "pages": "y"}'])
def test_a_damaged_count_starts_over(limit, content):
    ledgers._AI_PAGES.path.write_text(content)
    assert ledgers.ai_pages_today() == 0
    ledgers.spend_ai_page()
    restart()
    assert ledgers.ai_pages_today() == 1


def test_a_count_that_cannot_be_saved_still_limits(limit, monkeypatch, caplog):
    monkeypatch.setattr(ocr_cache, "_atomic_write_text", MagicMock(side_effect=OSError("disk full")))
    for _ in range(3):
        ledgers.spend_ai_page()
    assert ledgers.ai_limit_reached()
    assert caplog.text.count("disk full") == 1


class _Client:
    """An LLM that reads every page."""

    def __init__(self) -> None:
        self.settings = MagicMock(model="m")
        self.calls = 0

    def transcribe_with_usage(self, _image):
        self.calls += 1
        return f"page text {self.calls}", vision_llm.Usage(10, 1)


@pytest.fixture
def llm(monkeypatch):
    client = _Client()
    monkeypatch.setattr(vision, "get_ai_client", lambda model=None: client)
    return client


def _tiff(pages: int) -> bytes:
    import io

    frames = [Image.new("RGB", (40, 20), (i, 0, 0)) for i in range(pages)]
    out = io.BytesIO()
    frames[0].save(out, format="TIFF", save_all=True, append_images=frames[1:])
    return out.getvalue()


def test_a_long_document_goes_on_the_next_day(limit, llm, monkeypatch):
    def read():
        checkpoint = ocr_cache.open_checkpoint(7, "key", retry=False)
        stats = runtime.AIDocStats()
        return recognition.extract_text(
            _tiff(5), "image/tiff", 7, checkpoint=checkpoint, ai=True, ai_stats=stats
        )

    with pytest.raises(AIDailyLimitError):
        read()
    assert llm.calls == 3
    monkeypatch.setattr(ledgers, "_today", lambda: "2999-01-01")
    text = read()
    assert llm.calls == 5  # no page twice
    assert text.split("\n\n") == [f"page text {n}" for n in range(1, 6)]


def test_low_confidence_pages_keep_paddles_text_at_the_limit(limit, llm, monkeypatch):
    monkeypatch.setattr(configuration.Config, "AI_OCR_LOW_CONFIDENCE", 0.8)
    monkeypatch.setattr(paddle_engine, "ocr_image", lambda engine, image: ("paddle", 0.5))
    limit(1)
    recognizer = recognition.LowConfidenceRecognizer(None, runtime.AIDocStats(), 1)
    page = Image.new("RGB", (40, 20), "white")
    assert [recognizer(page)[0] for _ in range(3)] == ["page text 1", "paddle", "paddle"]
    assert llm.calls == 1


@pytest.fixture
def queue(monkeypatch):
    """A paperless with one AI document (1) and one regular one (2)."""
    config = configuration.Config
    monkeypatch.setattr(config, "AI_OCR_PROVIDER", "ollama")
    monkeypatch.setattr(config, "AI_OCR_BASE_URL", "http://ollama:11434")
    monkeypatch.setattr(config, "AI_OCR_MODEL", "m")
    monkeypatch.setattr(config, "PAPERLESS_INPUT_TAG", "to_ocr")
    monkeypatch.setattr(config, "PAPERLESS_DELAY_SECONDS", 0)
    monkeypatch.setattr(runtime, "RUN_STATS", runtime.RunStats())
    monkeypatch.setattr(accounts, "AI_HEALTH", accounts.AIHealth())
    ids = {
        name: number
        for number, name in enumerate(
            (
                "to_ocr",
                "to_ocr_ai",
                "paddle_processing",
                "paddle_processed",
                "ocr_partial",
                "ocr_skipped",
                "ocr_review",
            ),
            10,
        )
    }
    tags = {1: {ids["to_ocr_ai"]}, 2: {ids["to_ocr"]}}
    updates: list[tuple[int, set[str], set[str], str | None]] = []

    def update(doc_id, add=(), remove=(), content=None):
        added, removed = {t for t in add if t}, {t for t in remove if t}
        tags[doc_id] = (tags[doc_id] - {ids[t] for t in removed}) | {ids[t] for t in added}
        updates.append((doc_id, added, removed, content))
        return sorted(tags[doc_id])

    monkeypatch.setattr(pipeline, "recover_stale_claims", lambda: None)
    monkeypatch.setattr(paperless_api, "get_or_create_tag_id", ids.get)
    monkeypatch.setattr(paperless_api, "resolve_ai_tag_ids", lambda: {ids["to_ocr_ai"]})
    monkeypatch.setattr(paperless_api, "select_ai_model_for_doc", lambda _tags: (None, []))
    monkeypatch.setattr(paperless_api, "select_model_for_doc", lambda _tags: (None, []))
    monkeypatch.setattr(paperless_api, "fetch_document_tags", lambda doc_id: sorted(tags[doc_id]))
    monkeypatch.setattr(paperless_api, "update_document", update)
    monkeypatch.setattr(
        paperless_api,
        "fetch_candidate_documents",
        lambda: [
            {"id": doc_id, "title": "t", "tags": sorted(own)}
            for doc_id, own in tags.items()
            if own & {ids["to_ocr"], ids["to_ocr_ai"]}
        ],
    )
    monkeypatch.setattr(pipeline, "download_document", lambda *_a: (_tiff(2), "image/tiff"))
    reads = {"text": LONG, "confidence": 0.95}
    monkeypatch.setattr(
        paddle_engine, "ocr_image", lambda engine, image: (reads["text"], reads["confidence"])
    )
    return MagicMock(ids=ids, tags=tags, updates=updates, reads=reads)


def test_at_the_limit_ai_documents_wait_and_the_others_do_not(queue, llm, limit, caplog):
    limit(1)
    caplog.set_level("INFO")
    pipeline.run_once()
    ids, stats = queue.ids, runtime.RUN_STATS
    # Stopped after its first page: claim released, still queued, no error tag.
    assert queue.tags[1] == {ids["to_ocr_ai"]}
    assert ids["paddle_processed"] in queue.tags[2]
    assert (stats.docs_held, stats.docs_failed, stats.docs_paddle, stats.queued_ids) == (1, 0, 1, {1})
    assert "1 page(s) of it were sent in this run and the rest waits until tomorrow" in caplog.text

    # The next runs of the day don't even download it.
    runtime.RUN_STATS = runtime.RunStats()
    queue.updates.clear()
    pipeline.run_once()
    assert queue.updates == [] and llm.calls == 1
    assert "[DOC:1] Held until tomorrow: AI_OCR_MAX_PAGES_PER_DAY=1 page(s) reached" in caplog.text
    worker_status.log_run_summary()
    assert "1 held (daily AI page limit reached)" in caplog.text
    ai = worker_status.WorkerStatus().snapshot()["ai"]
    assert (ai["pages_today"], ai["max_pages_per_day"], ai["limit_reached"]) == (1, 1, True)

    limit(0)
    pipeline.run_once()
    assert ids["paddle_processed"] in queue.tags[1] and llm.calls == 2


# --- low-confidence list ------------------------------------------------------------


def listed() -> list[int]:
    return [entry["document"] for entry in ledgers.poor_documents()["documents"]]


def test_a_poorly_read_document_is_listed_and_tagged_until_the_llm_reads_it(queue, llm, monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_REVIEW_TAG", "ocr_review")
    ids = queue.ids
    del queue.tags[1]
    queue.reads["confidence"] = 0.61
    pipeline.run_once()
    assert {ids["ocr_review"], ids["paddle_processed"]} <= queue.tags[2]
    assert "unsure about this document (page 1: confidence 0.61); add 'to_ocr_ai'" in caplog.text
    restart()
    status = worker_status.WorkerStatus().snapshot()["low_confidence"]
    assert (status["below"], status["count"]) == (0.8, 1)
    assert status["documents"][0]["document"] == 2 and status["documents"][0]["confidence"] == 0.61

    queue.tags[2].add(ids["to_ocr_ai"])
    pipeline.run_once()
    assert ids["ocr_review"] not in queue.tags[2] and listed() == []


def test_a_better_second_read_takes_it_off_the_list(queue):
    del queue.tags[1]
    queue.reads["confidence"] = 0.5
    pipeline.run_once()
    assert listed() == [2]
    ids = queue.ids
    queue.tags[2] = {ids["to_ocr"]}
    queue.reads["confidence"] = 0.97
    pipeline.run_once()
    assert listed() == []


def test_an_update_that_fails_still_tags_it_on_the_retry(queue, monkeypatch):
    """The text then comes from the cache, without any confidence."""
    monkeypatch.setattr(configuration.Config, "PAPERLESS_REVIEW_TAG", "ocr_review")
    del queue.tags[1]
    queue.reads["confidence"] = 0.5
    working = paperless_api.update_document

    def fail(doc_id, add=(), remove=(), content=None):
        if content is not None:
            raise paperless_api.requests.ConnectionError("down")
        return working(doc_id, add=add, remove=remove)

    monkeypatch.setattr(paperless_api, "update_document", fail)
    monkeypatch.setattr(paperless_api, "tags_match", lambda *_a: False)
    pipeline.run_once()
    assert queue.ids["to_ocr"] in queue.tags[2]
    monkeypatch.setattr(paperless_api, "update_document", working)
    pipeline.run_once()
    assert queue.ids["ocr_review"] in queue.tags[2]


def test_only_pages_with_text_count_and_the_worst_one_is_kept(monkeypatch):
    ledgers.note_page(1, 1, "a . 1", 0.1)  # specks
    ledgers.note_page(1, 2, LONG, None)  # embedded text, or the LLM's
    ledgers.note_page(1, 3, LONG, 0.8)
    assert ledgers.poor_page(1) is None
    for page, confidence in ((4, 0.7), (5, 0.42), (6, 0.6)):
        ledgers.note_page(1, page, LONG, confidence)
    assert ledgers.poor_page(1) == (5, 0.42)
    ledgers.note_page(2, 1, LONG, 0.3)
    assert listed() == [2, 1]  # the worst first

    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", True)
    ledgers.note_page(3, 1, LONG, 0.3)
    ledgers.forget(1)
    assert listed() == [2, 1]
    monkeypatch.setattr(configuration.Config, "PAPERLESS_DRY_RUN", False)
    monkeypatch.setattr(configuration.Config, "OCR_REVIEW_CONFIDENCE", 0.0)
    ledgers.note_page(3, 1, LONG, 0.3)
    assert ledgers.poor_page(2) is None and ledgers.poor_documents()["count"] == 0


def test_a_failed_ai_pass_leaves_it_on_the_list(queue, monkeypatch):
    ledgers.note_page(1, 1, LONG, 0.3)
    monkeypatch.setattr(
        recognition, "extract_text", MagicMock(side_effect=vision_llm.LLMRequestError("refused"))
    )
    del queue.tags[2]
    pipeline.run_once()
    assert runtime.RUN_STATS.docs_failed == 1 and listed() == [1]


def test_old_and_damaged_entries_go():
    now = datetime.now().astimezone()
    good = {"confidence": 0.5, "page": 1, "at": now.isoformat()}
    entries = {
        "1": good,
        "2": {**good, "at": (now - timedelta(days=ledgers.MAX_AGE_DAYS + 1)).isoformat()},
        "3": {**good, "at": "yesterday"},
        "4": {"page": 1},
        "5": None,
    }
    ledgers._POOR.path.write_text(json.dumps(entries))
    ledgers.drop_old_entries()
    assert listed() == [1]


def test_settings_are_checked(monkeypatch):
    config = configuration.Config
    monkeypatch.setattr(config, "OCR_REVIEW_CONFIDENCE", 1.0)
    assert any("OCR_REVIEW_CONFIDENCE" in e for e in startup.validate_runtime_config())
    monkeypatch.setattr(config, "OCR_REVIEW_CONFIDENCE", 0.0)
    assert not any("OCR_REVIEW" in e for e in startup.validate_runtime_config())
    monkeypatch.setattr(config, "PAPERLESS_REVIEW_TAG", "ocr_review")
    assert any("PAPERLESS_REVIEW_TAG" in e for e in startup.validate_runtime_config())
    monkeypatch.setattr(config, "OCR_REVIEW_CONFIDENCE", 0.8)
    monkeypatch.setattr(config, "PAPERLESS_REVIEW_TAG", config.PAPERLESS_PARTIAL_TAG)
    assert any("must be different tags" in e for e in startup.validate_runtime_config())
    monkeypatch.setattr(config, "AI_OCR_PROVIDER", "")
    monkeypatch.setattr(config, "AI_OCR_MAX_PAGES_PER_DAY", 50)
    assert any("AI_OCR_MAX_PAGES_PER_DAY" in e for e in startup.validate_ai_config())
