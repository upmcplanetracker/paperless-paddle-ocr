"""Log heartbeat: a line after a long silence, with the next scheduled check."""

from __future__ import annotations

import logging

import pytest

import ocr_worker


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    """Fresh status, liveness and log-activity state driven by a fake clock."""
    fake = _Clock()
    monkeypatch.setattr(ocr_worker, "LOG_ACTIVITY", ocr_worker.LogActivity(clock=fake))
    monkeypatch.setattr(ocr_worker, "HEARTBEAT", ocr_worker.Heartbeat(clock=fake))
    monkeypatch.setattr(ocr_worker, "STATUS", ocr_worker.WorkerStatus())
    return fake


def _idle(seconds_to_next_run):
    ocr_worker.STATUS.set_state("idle")
    ocr_worker.STATUS.set_next_run(seconds_to_next_run)


def test_silent_until_the_interval_passes(clock, caplog):
    clock.now = 3000
    with caplog.at_level(logging.INFO):
        assert ocr_worker.log_heartbeat_if_quiet(3600) == 600
    assert "Heartbeat" not in caplog.text


def test_idle_line_shows_next_check_and_countdown(clock, caplog):
    _idle(7200)
    clock.now = 3600
    with caplog.at_level(logging.INFO):
        ocr_worker.log_heartbeat_if_quiet(3600)
    assert "Heartbeat: no log output for 1h00m00s; idle, next check " in caplog.text
    assert "(in 2h00m00s)" in caplog.text


def test_webhook_only_mode_has_no_scheduled_check(clock, caplog):
    _idle(None)
    clock.now = 3600
    with caplog.at_level(logging.INFO):
        ocr_worker.log_heartbeat_if_quiet(3600)
    assert "no scheduled check, waiting for a webhook" in caplog.text


def test_skipped_when_a_run_is_about_to_start(clock, caplog):
    _idle(5)
    clock.now = 3600
    with caplog.at_level(logging.INFO):
        ocr_worker.log_heartbeat_if_quiet(3600)
    assert "Heartbeat" not in caplog.text


def test_stalled_run_warns_with_document_and_page(clock, caplog, monkeypatch):
    monkeypatch.setattr(ocr_worker.Config, "PAPERLESS_HEALTH_STALE_SECONDS", 1800)
    ocr_worker.HEARTBEAT.set_busy(True)
    ocr_worker.STATUS.begin_run()
    ocr_worker.STATUS.start_document(42, "paddle")
    ocr_worker.STATUS.page(10, 1600)
    clock.now = 3600
    with caplog.at_level(logging.INFO):
        ocr_worker.log_heartbeat_if_quiet(3600)
    record = caplog.records[-1]
    assert record.levelno == logging.WARNING
    assert "running, document 42, page 10/1600; no progress for 3600s" in record.getMessage()


def test_any_log_record_resets_the_quiet_time(clock):
    clock.now = 100
    assert ocr_worker.LOG_ACTIVITY.filter(logging.makeLogRecord({})) is True
    clock.now = 130
    assert ocr_worker.LOG_ACTIVITY.quiet_for() == 30


def test_zero_disables_the_thread(monkeypatch):
    monkeypatch.setattr(ocr_worker.Config, "LOG_HEARTBEAT_SECONDS", 0)
    assert ocr_worker.start_log_heartbeat() is None
