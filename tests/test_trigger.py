"""Optional webhook trigger: POST /trigger, WakeSignal and config validation."""

import threading
import time
import urllib.error
import urllib.request
from http.server import HTTPServer

import pytest

import ocr_worker
from worker import configuration, http_api, runtime, startup


@pytest.fixture
def wake(monkeypatch):
    """Fresh WakeSignal so tests don't share pending requests."""
    signal = http_api.WakeSignal()
    monkeypatch.setattr(http_api, "WAKE", signal)
    return signal


@pytest.fixture
def server_url():
    server = HTTPServer(("127.0.0.1", 0), http_api.HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def webhook_mode(monkeypatch):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_TRIGGER_MODE", "webhook")
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_TOKEN", None)


def _post(url, body=b"{}", headers=None):
    req = urllib.request.Request(url, data=body, method="POST", headers=headers or {})
    return urllib.request.urlopen(req, timeout=5)


# --- WakeSignal --------------------------------------------------------------


def test_wait_times_out_without_request(wake):
    assert wake.wait(0.01) is False


def test_request_wakes_wait_and_is_consumed(wake):
    wake.request()
    assert wake.wait(5) is True
    # consumed: the next wait blocks for the full timeout again
    assert wake.wait(0.01) is False


def test_requests_during_a_run_coalesce_into_one_wake(wake):
    for _ in range(5):
        wake.request()
    assert wake.wait(5) is True
    assert wake.wait(0.01) is False


def test_request_from_another_thread_ends_wait_early(wake):
    threading.Timer(0.05, wake.request).start()
    start = time.monotonic()
    assert wake.wait(10) is True
    assert time.monotonic() - start < 5


# --- POST /trigger -----------------------------------------------------------


def test_trigger_is_404_in_default_poll_mode(monkeypatch, wake, server_url):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_TRIGGER_MODE", "poll")
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        _post(f"{server_url}/trigger")
    assert excinfo.value.code == 404
    assert wake.wait(0.01) is False


def test_trigger_queues_run_in_webhook_mode(webhook_mode, wake, server_url):
    with _post(f"{server_url}/trigger", body=b'{"doc_url": "x"}') as resp:
        assert resp.status == 202
        assert resp.read() == b"queued"
    assert wake.wait(0.01) is True


def test_trigger_ignores_query_string(webhook_mode, wake, server_url):
    with _post(f"{server_url}/trigger?title=foo&doc_url=bar") as resp:
        assert resp.status == 202
    assert wake.wait(0.01) is True


def test_other_post_paths_are_404(webhook_mode, wake, server_url):
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        _post(f"{server_url}/health")
    assert excinfo.value.code == 404
    assert wake.wait(0.01) is False


def test_oversized_body_is_rejected(monkeypatch, webhook_mode, wake, server_url, caplog):
    monkeypatch.setattr(http_api, "TRIGGER_MAX_BODY_BYTES", 10)
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        _post(f"{server_url}/trigger", body=b"x" * 11)
    assert excinfo.value.code == 413
    assert "include document" in caplog.text
    assert wake.wait(0.01) is False


@pytest.mark.parametrize(
    "headers",
    [{"Authorization": "Bearer s3cret"}, {"X-Webhook-Token": "s3cret"}, {"authorization": "bearer s3cret"}],
)
def test_token_accepted_in_either_header(monkeypatch, webhook_mode, wake, server_url, headers):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_TOKEN", "s3cret")
    with _post(f"{server_url}/trigger", headers=headers) as resp:
        assert resp.status == 202
    assert wake.wait(0.01) is True


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"X-Webhook-Token": "wrong"}, {"Authorization": "s3cret"}],
)
def test_missing_or_wrong_token_is_401(monkeypatch, webhook_mode, wake, server_url, headers):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_TOKEN", "s3cret")
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        _post(f"{server_url}/trigger", headers=headers)
    assert excinfo.value.code == 401
    assert wake.wait(0.01) is False


def test_health_still_works_in_webhook_mode(webhook_mode, monkeypatch, server_url):
    monkeypatch.setattr(runtime, "HEARTBEAT", runtime.Heartbeat())
    with urllib.request.urlopen(f"{server_url}/health", timeout=5) as resp:
        assert resp.status == 200
        assert resp.read() == b"OK"


# --- config validation / wait timeout ---------------------------------------


def _cfg(monkeypatch, mode, interval, run_mode="daemon", token="s3cret"):
    monkeypatch.setattr(configuration.Config, "PAPERLESS_TRIGGER_MODE", mode)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_INTERVAL_SECONDS", interval)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_RUN_MODE", run_mode)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_TOKEN", token)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED", False)


def test_default_trigger_mode_is_poll():
    assert configuration.Config.PAPERLESS_TRIGGER_MODE == "poll"


@pytest.mark.parametrize(("mode", "interval"), [("poll", 3600), ("webhook", 3600), ("webhook", 0)])
def test_valid_trigger_configs(monkeypatch, mode, interval):
    _cfg(monkeypatch, mode, interval)
    assert startup.validate_trigger_config() is None


def test_webhook_mode_without_token_is_rejected(monkeypatch):
    _cfg(monkeypatch, "webhook", 3600, token=None)
    error = startup.validate_trigger_config()
    assert error is not None
    assert "PAPERLESS_WEBHOOK_TOKEN" in error


def test_webhook_mode_without_token_allowed_when_opted_in(monkeypatch):
    _cfg(monkeypatch, "webhook", 3600, token=None)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED", True)
    assert startup.validate_trigger_config() is None


def test_poll_mode_does_not_need_a_token(monkeypatch):
    _cfg(monkeypatch, "poll", 3600, token=None)
    assert startup.validate_trigger_config() is None


def test_unknown_trigger_mode_is_rejected(monkeypatch):
    _cfg(monkeypatch, "push", 3600)
    assert "PAPERLESS_TRIGGER_MODE" in startup.validate_trigger_config()


def test_poll_mode_with_zero_interval_is_rejected(monkeypatch):
    _cfg(monkeypatch, "poll", 0)
    assert "only valid with" in startup.validate_trigger_config()


def test_negative_interval_is_rejected(monkeypatch):
    _cfg(monkeypatch, "webhook", -1)
    assert "negative" in startup.validate_trigger_config()


def test_oneshot_skips_trigger_validation(monkeypatch):
    _cfg(monkeypatch, "bogus", 0, run_mode="oneshot")
    assert startup.validate_trigger_config() is None


def test_negative_cooldown_is_rejected(monkeypatch):
    _cfg(monkeypatch, "webhook", 3600)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_COOLDOWN_SECONDS", -5)
    assert "COOLDOWN" in startup.validate_trigger_config()


# --- wait_for_next_run / cooldown -------------------------------------------


@pytest.fixture
def fake_time(monkeypatch):
    """Freeze time.monotonic and record the (interruptible) sleeps."""
    state = {"now": 1000.0, "sleeps": []}
    monkeypatch.setattr(time, "monotonic", lambda: state["now"])
    monkeypatch.setattr(runtime, "_interruptible_sleep", lambda s: state["sleeps"].append(s))
    return state


def test_webhook_right_after_run_waits_out_cooldown(monkeypatch, wake, fake_time):
    _cfg(monkeypatch, "webhook", 3600)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_COOLDOWN_SECONDS", 60)
    wake.request()  # e.g. fired by the worker's own tag edit
    fake_time["now"] += 15  # 15s after the run ended
    assert ocr_worker.wait_for_next_run(run_ended_at=1000.0) is True
    assert fake_time["sleeps"] == [45]


def test_webhook_after_cooldown_runs_immediately(monkeypatch, wake, fake_time):
    _cfg(monkeypatch, "webhook", 3600)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_COOLDOWN_SECONDS", 60)
    wake.request()
    fake_time["now"] += 120
    assert ocr_worker.wait_for_next_run(run_ended_at=1000.0) is True
    assert fake_time["sleeps"] == []


def test_zero_cooldown_disables_it(monkeypatch, wake, fake_time):
    _cfg(monkeypatch, "webhook", 3600)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_COOLDOWN_SECONDS", 0)
    wake.request()
    assert ocr_worker.wait_for_next_run(run_ended_at=1000.0) is True
    assert fake_time["sleeps"] == []


def test_requests_during_cooldown_fold_into_the_next_run(monkeypatch, wake, fake_time):
    _cfg(monkeypatch, "webhook", 3600)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_WEBHOOK_COOLDOWN_SECONDS", 60)

    def sleep_and_receive_more_webhooks(seconds):
        fake_time["sleeps"].append(seconds)
        wake.request()
        wake.request()

    monkeypatch.setattr(runtime, "_interruptible_sleep", sleep_and_receive_more_webhooks)
    wake.request()
    ocr_worker.wait_for_next_run(run_ended_at=1000.0)
    # nothing left pending: the run about to start covers those requests
    assert wake.wait(0.01) is False


def test_timer_expiry_skips_cooldown(monkeypatch, wake, fake_time):
    _cfg(monkeypatch, "webhook", 3600)
    monkeypatch.setattr(ocr_worker, "next_wait_timeout", lambda _retry, _recheck: 0.01)
    assert ocr_worker.wait_for_next_run(run_ended_at=1000.0) is False
    assert fake_time["sleeps"] == []


def test_next_wait_timeout(monkeypatch):
    _cfg(monkeypatch, "webhook", 0)
    assert ocr_worker.next_wait_timeout() is None
    _cfg(monkeypatch, "webhook", 900)
    assert ocr_worker.next_wait_timeout() == 900
