"""Heartbeat-backed /health endpoint."""

import threading
import urllib.error
import urllib.request
from http.server import HTTPServer

import pytest

from worker import configuration, http_api, runtime


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_idle_worker_is_healthy_however_long_it_sleeps():
    clock = FakeClock()
    hb = runtime.Heartbeat(clock=clock)
    hb.set_busy(False)
    clock.now += 100_000
    assert hb.status(stale_after=60) == (True, "idle")


def test_busy_worker_goes_stale_without_beats():
    clock = FakeClock()
    hb = runtime.Heartbeat(clock=clock)
    hb.set_busy(True)
    clock.now += 61
    healthy, detail = hb.status(stale_after=60)
    assert not healthy
    assert "no progress for 61s" in detail


def test_beat_keeps_busy_worker_healthy():
    clock = FakeClock()
    hb = runtime.Heartbeat(clock=clock)
    hb.set_busy(True)
    for _ in range(10):
        clock.now += 50
        hb.beat()
    assert hb.status(stale_after=60)[0]


def test_zero_threshold_disables_staleness():
    clock = FakeClock()
    hb = runtime.Heartbeat(clock=clock)
    hb.set_busy(True)
    clock.now += 100_000
    assert hb.status(stale_after=0)[0]


@pytest.fixture
def health_url():
    server = HTTPServer(("127.0.0.1", 0), http_api.HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/health"
    server.shutdown()
    server.server_close()


def test_health_endpoint_ok(monkeypatch, health_url):
    monkeypatch.setattr(runtime, "HEARTBEAT", runtime.Heartbeat())
    with urllib.request.urlopen(health_url, timeout=5) as resp:
        assert resp.status == 200
        assert resp.read() == b"OK"


def test_health_endpoint_returns_503_when_stale(monkeypatch, health_url):
    clock = FakeClock()
    hb = runtime.Heartbeat(clock=clock)
    hb.set_busy(True)
    clock.now += 3600
    monkeypatch.setattr(runtime, "HEARTBEAT", hb)
    monkeypatch.setattr(configuration.Config, "PAPERLESS_HEALTH_STALE_SECONDS", 1800)

    with pytest.raises(urllib.error.HTTPError) as excinfo:
        urllib.request.urlopen(health_url, timeout=5)
    assert excinfo.value.code == 503
    assert excinfo.value.read().startswith(b"STALE: no progress for 3600s")


def test_idle_connection_does_not_block_health(monkeypatch):
    """A client that connects and never sends a request used to hang the
    single-threaded server, failing every later healthcheck."""
    import socket

    monkeypatch.setattr(runtime, "HEARTBEAT", runtime.Heartbeat())
    monkeypatch.setattr(configuration.Config, "PAPERLESS_HEALTH_PORT", 0)
    server = http_api.start_health_server()
    try:
        port = server.server_address[1]
        with (
            socket.create_connection(("127.0.0.1", port)),
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp,
        ):
            assert resp.status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_handler_has_a_socket_timeout():
    assert http_api.HealthHandler.timeout and http_api.HealthHandler.timeout <= 30
