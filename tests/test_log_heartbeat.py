"""Log heartbeat: a line after a long silence, with the next scheduled check."""

from __future__ import annotations

import logging

import pytest

from worker import configuration, runtime, worker_status


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    """Fresh status, liveness and log-activity state driven by a fake clock."""
    fake = _Clock()
    monkeypatch.setattr(runtime, "LOG_ACTIVITY", runtime.LogActivity(clock=fake))
    monkeypatch.setattr(runtime, "HEARTBEAT", runtime.Heartbeat(clock=fake))
    monkeypatch.setattr(worker_status, "STATUS", worker_status.WorkerStatus())
    return fake


def _idle(seconds_to_next_run):
    worker_status.STATUS.set_state("idle")
    worker_status.STATUS.set_next_run(seconds_to_next_run)


def test_silent_until_the_interval_passes(clock, caplog):
    clock.now = 3000
    with caplog.at_level(logging.INFO):
        assert worker_status.log_heartbeat_if_quiet(3600) == 600
    assert "Heartbeat" not in caplog.text


def test_idle_line_shows_next_check_and_countdown(clock, caplog):
    _idle(7200)
    clock.now = 3600
    with caplog.at_level(logging.INFO):
        worker_status.log_heartbeat_if_quiet(3600)
    assert "Heartbeat: no log output for 1h00m00s; idle, next check " in caplog.text
    assert "(in 2h00m00s)" in caplog.text


def test_webhook_only_mode_has_no_scheduled_check(clock, caplog):
    _idle(None)
    clock.now = 3600
    with caplog.at_level(logging.INFO):
        worker_status.log_heartbeat_if_quiet(3600)
    assert "no scheduled check, waiting for a webhook" in caplog.text


def test_skipped_when_a_run_is_about_to_start(clock, caplog):
    _idle(5)
    clock.now = 3600
    with caplog.at_level(logging.INFO):
        worker_status.log_heartbeat_if_quiet(3600)
    assert "Heartbeat" not in caplog.text


def test_stalled_run_warns_with_document_and_page(clock, caplog, monkeypatch):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_HEALTH_STALE_SECONDS", 1800)
    runtime.HEARTBEAT.set_busy(True)
    worker_status.STATUS.begin_run()
    worker_status.STATUS.start_document(42, "paddle")
    worker_status.STATUS.page(10, 1600)
    clock.now = 3600
    with caplog.at_level(logging.INFO):
        worker_status.log_heartbeat_if_quiet(3600)
    record = caplog.records[-1]
    assert record.levelno == logging.WARNING
    assert "running, document 42, page 10/1600; no progress for 3600s" in record.getMessage()


def test_any_log_record_resets_the_quiet_time(clock):
    clock.now = 100
    assert runtime.LOG_ACTIVITY.filter(logging.makeLogRecord({})) is True
    clock.now = 130
    assert runtime.LOG_ACTIVITY.quiet_for() == 30


def test_zero_disables_the_thread(monkeypatch):
    monkeypatch.setattr(configuration.Config, "LOG_HEARTBEAT_SECONDS", 0)
    assert worker_status.start_log_heartbeat() is None
