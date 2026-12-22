"""A page that can't be read is tried twice, then marked, instead of failing the document."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest
from PIL import Image

import vision_llm
from worker import imaging, paddle_engine, paperless_api, pipeline, recognition, runtime, startup, vision
from worker.configuration import Config
from worker.ocr_cache import PageCheckpoint
from worker.runtime import OCREngineUnavailableError, TooManyFailedPagesError

TAG_IDS = {"to_ocr": 7, "paddle_processing": 11, "paddle_processed": 10, "ocr_failed": 30, "ocr_partial": 40}


@pytest.fixture
def ocr(monkeypatch):
    """A PDF of ``pages`` pages; ``plan[n]`` lists what each try at page n does (default: works)."""
    monkeypatch.setattr(paddle_engine, "ocr_engine_error", lambda _m=None: None)
    monkeypatch.setattr(Config, "OCR_MAX_FAILED_PAGES", 5)
    state = {"pages": 4, "plan": {}, "tries": [], "render": {}}

    def pages(_b, _dpi, _doc=None, start_page=1, embedded=None):
        for n in range(start_page, state["pages"] + 1):
            yield n, state["render"].get(n) or Image.new("RGB", (n, 1))

    def read(_ocr, image):
        n = image.width
        state["tries"].append(n)
        step = state["plan"].get(n, [])
        outcome = step.pop(0) if step else None
        if isinstance(outcome, BaseException):
            raise outcome
        return f"text {n}", 0.9

    monkeypatch.setattr(imaging, "pdf_page_count", lambda *_a: state["pages"])
    monkeypatch.setattr(imaging, "iter_pdf_page_images", pages)
    monkeypatch.setattr(paddle_engine, "ocr_image", read)
    return state


def _bad(times=2):
    return [RuntimeError("boom") for _ in range(times)]


def _extract(checkpoint=None):
    return recognition.extract_text(b"x", "application/pdf", 1, checkpoint=checkpoint)


def test_second_try_succeeds_without_a_trace(ocr):
    ocr["plan"] = {2: _bad(1)}
    assert _extract() == "text 1\n\ntext 2\n\ntext 3\n\ntext 4"
    assert ocr["tries"] == [1, 2, 2, 3, 4]


def test_page_failing_twice_is_marked_and_the_rest_is_kept(ocr):
    ocr["plan"] = {2: _bad()}
    text = _extract()
    assert recognition.failed_pages(text) == [2]
    assert "text 1" in text and "text 4" in text


def test_page_that_cannot_be_rendered_is_marked_too(ocr):
    ocr["render"] = {3: ValueError("damaged page")}
    assert recognition.failed_pages(_extract()) == [3]


def test_more_than_the_limit_fails_the_document(ocr, monkeypatch):
    monkeypatch.setattr(Config, "OCR_MAX_FAILED_PAGES", 1)
    ocr["plan"] = {2: _bad(), 3: _bad()}
    with pytest.raises(TooManyFailedPagesError, match="OCR_MAX_FAILED_PAGES=1"):
        _extract()
    assert 4 not in ocr["tries"]


def test_zero_keeps_the_old_all_or_nothing_behaviour(ocr, monkeypatch):
    monkeypatch.setattr(Config, "OCR_MAX_FAILED_PAGES", 0)
    ocr["plan"] = {2: _bad()}
    with pytest.raises(RuntimeError, match="boom"):
        _extract()


def test_document_without_a_single_readable_page_fails(ocr):
    ocr["pages"], ocr["plan"] = 2, {1: _bad(), 2: _bad()}
    with pytest.raises(RuntimeError, match="boom"):
        _extract()


def test_failed_document_retries_its_bad_page_next_time(ocr, monkeypatch, tmp_path):
    """The marker must not come back out of the checkpoint."""
    monkeypatch.setattr(Config, "OCR_MAX_FAILED_PAGES", 1)
    checkpoint = PageCheckpoint(tmp_path / "1-k.pages", 1)
    ocr["plan"] = {2: _bad(), 3: _bad()}
    with pytest.raises(TooManyFailedPagesError):
        _extract(checkpoint)
    assert checkpoint.load() == ["text 1"]
    assert recognition.failed_pages(_extract(checkpoint)) == []


def test_marks_survive_an_interruption(ocr, tmp_path):
    checkpoint = PageCheckpoint(tmp_path / "1-k.pages", 1)
    ocr["plan"] = {2: _bad(), 3: [runtime.ShutdownRequested()]}
    with pytest.raises(runtime.ShutdownRequested):
        _extract(checkpoint)
    ocr["tries"].clear()
    assert recognition.failed_pages(_extract(checkpoint)) == [2]
    assert ocr["tries"] == [3, 4]


def test_dead_engine_is_not_blamed_on_the_page(ocr, monkeypatch, tmp_path):
    checkpoint = PageCheckpoint(tmp_path / "1-k.pages", 1)
    monkeypatch.setattr(paddle_engine, "ocr_engine_error", lambda _m=None: RuntimeError("no GPU"))
    ocr["plan"] = {2: _bad()}
    with pytest.raises(OCREngineUnavailableError, match="no GPU"):
        _extract(checkpoint)
    assert checkpoint.load() == ["text 1"]  # finished pages are kept


def _llm(monkeypatch, outcomes):
    client = MagicMock()
    client.settings.model = "m"
    client.transcribe_with_usage.side_effect = [
        o if isinstance(o, Exception) else (o, vision_llm.Usage()) for o in outcomes
    ]
    monkeypatch.setattr(vision, "get_ai_client", lambda _m=None: client)
    return client


def test_llm_page_is_retried_then_marked(ocr, monkeypatch):
    ocr["pages"] = 2
    client = _llm(
        monkeypatch, ["one", vision_llm.LLMRequestError("cut off"), vision_llm.LLMRequestError("cut off")]
    )
    text = recognition.extract_text(b"x", "application/pdf", 1, ai=True)
    assert text.startswith("one")
    assert recognition.failed_pages(text) == [2]
    assert client.transcribe_with_usage.call_count == 3
    assert runtime.RUN_STATS.ai_errors == 1


def test_hanging_llm_holds_the_document_after_one_try(ocr, monkeypatch):
    client = _llm(monkeypatch, [vision_llm.LLMTimeoutError("no answer")])
    client.probe.side_effect = vision_llm.LLMTimeoutError("no answer")
    with pytest.raises(vision_llm.LLMUnavailableError):
        recognition.extract_text(b"x", "application/pdf", 1, ai=True)
    assert client.transcribe_with_usage.call_count == 1


@pytest.mark.parametrize("bad,expected", [({}, [10]), ({2: _bad()}, [10, 40])])
def test_partial_tag_follows_the_result(ocr, monkeypatch, tmp_path, caplog, bad, expected):
    from worker import configuration

    for name, value in {
        "PAPERLESS_INPUT_TAG": "to_ocr",
        "PAPERLESS_OUTPUT_TAG": None,
        "PAPERLESS_ERROR_TAG": "ocr_failed",
        "PAPERLESS_USE_EMBEDDED_TEXT": False,
        "PAPERLESS_DRY_RUN": False,
    }.items():
        monkeypatch.setattr(Config, name, value)
    monkeypatch.setattr(configuration, "RECOVERY_LEDGER_PATH", tmp_path / "recoveries.json")
    monkeypatch.setattr(
        paperless_api, "get_or_create_tag_id", lambda name: TAG_IDS.get(name) if name else None
    )
    current = {"tags": [7, 40]}  # the partial tag of an earlier run

    def get(url, **_k):
        resp = MagicMock(status_code=200, content=b"%PDF-1.7", headers={"Content-Length": "8"})
        resp.json.return_value = {"id": 1, "tags": list(current["tags"])}
        return resp

    monkeypatch.setattr(paperless_api.SESSION, "get", get)
    monkeypatch.setattr(
        paperless_api.SESSION, "patch", lambda _u, json: current.update(json) or MagicMock(status_code=200)
    )
    ocr["plan"] = {k: list(v) for k, v in bad.items()}
    caplog.set_level(logging.INFO)

    pipeline.process_document({"id": 1, "title": "x", "tags": [7]})

    assert current["tags"] == expected
    assert runtime.RUN_STATS.docs_partial == (1 if bad else 0)
    assert ("Page(s) 2 could not be read" in caplog.text) is bool(bad)


@pytest.mark.parametrize("name", ["OCR_PAGE_TIMEOUT", "OCR_MAX_FAILED_PAGES"])
def test_negative_limits_are_config_errors(monkeypatch, name):
    monkeypatch.setattr(Config, name, -1)
    assert any(name in e for e in startup.validate_runtime_config())
