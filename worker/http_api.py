"""The /health, /status and /trigger HTTP server."""

from __future__ import annotations

import hmac
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from worker import runtime, worker_status
from worker.configuration import Config
from worker.runtime import logger

TRIGGER_MODES = ("poll", "webhook")

# Largest webhook body we drain before answering 413. The payload is never
# used (the worker re-queries paperless by tag), so this only needs to fit
# a normal JSON/form body, not an attached document.
TRIGGER_MAX_BODY_BYTES = 1024 * 1024


class WakeSignal:
    """Wakes the daemon loop early when a webhook arrives.

    Wraps a ``threading.Event``. ``request()`` is called from the HTTP
    thread; ``wait()`` replaces the main loop's sleep between runs. Any
    number of requests that arrive during a run (or during one wait)
    coalesce into a single wake-up, so a burst of webhooks starts exactly
    one extra run rather than queueing one per request.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def request(self) -> None:
        """Ask the main loop to start a run as soon as it is idle."""
        self._event.set()

    def wait(self, timeout: float | None) -> bool:
        """Block until a run is requested or ``timeout`` seconds pass
        (``None`` waits indefinitely). Returns True if woken by a request.
        Clears the pending request so the next wait blocks again."""
        triggered = self._event.wait(timeout)
        self._event.clear()
        return triggered


WAKE = WakeSignal()


def _token_matches(handler: BaseHTTPRequestHandler, token: str) -> bool:
    """True if the request carries ``token`` as a Bearer token or in the
    X-Webhook-Token header. Uses a constant-time comparison."""
    candidates = []
    auth = handler.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        candidates.append(auth[7:].strip())
    header_token = handler.headers.get("X-Webhook-Token")
    if header_token is not None:
        candidates.append(header_token.strip())
    expected = token.encode()
    return any(hmac.compare_digest(c.encode(), expected) for c in candidates)


class HealthHandler(BaseHTTPRequestHandler):
    """Serves the worker's small HTTP API.

    ``GET /health``: 200 "OK" while the worker is idle or progressing,
    503 "STALE: ..." when a run has made no progress for longer than
    PAPERLESS_HEALTH_STALE_SECONDS (see ``Heartbeat``).

    ``GET /status``: JSON from ``WorkerStatus.snapshot()`` (state, document
    in progress with its page count, last run's counts, AI state), e.g. for
    a Homepage customapi widget.

    ``POST /trigger`` (only when PAPERLESS_TRIGGER_MODE=webhook): wakes the
    main loop so it polls paperless immediately. Answers 202 "queued";
    401 if PAPERLESS_WEBHOOK_TOKEN is set and not presented; 413 if the
    body exceeds TRIGGER_MAX_BODY_BYTES. In poll mode it is a 404.

    Each connection gets its own thread (see ``start_health_server``) and a
    socket timeout, so a client that connects and never sends a request
    can't block /health and get the container marked unhealthy.
    """

    # Seconds a connection may sit idle before it's dropped (applied by
    # StreamRequestHandler via socket.settimeout).
    timeout = 10

    def _reply(self, status: int, body: bytes = b"", content_type: str = "text/plain; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):  # noqa: N802 - required by BaseHTTPRequestHandler
        path = self.path.split("?", 1)[0]
        if path == "/health":
            healthy, detail = runtime.HEARTBEAT.status(Config.PAPERLESS_HEALTH_STALE_SECONDS)
            self._reply(200 if healthy else 503, b"OK" if healthy else f"STALE: {detail}".encode())
        elif path == "/status":
            body = json.dumps(worker_status.STATUS.snapshot()).encode()
            self._reply(200, body, content_type="application/json")
        else:
            self._reply(404)

    def do_POST(self):  # noqa: N802 - required by BaseHTTPRequestHandler
        # Ignore any query string paperless adds from the webhook "params".
        if self.path.split("?", 1)[0] != "/trigger" or Config.PAPERLESS_TRIGGER_MODE != "webhook":
            self._reply(404)
            return

        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._reply(400, b"invalid Content-Length")
            return
        if length < 0 or length > TRIGGER_MAX_BODY_BYTES:
            # Said here too: with polling off, the document just never gets OCR'd.
            logger.warning(
                "Ignored /trigger from %s: its body is %d bytes; turn off 'include document' on the "
                "paperless webhook",
                self.client_address[0],
                length,
            )
            self._reply(413, b"body too large (disable 'include document' on the webhook)")
            return
        # Drain the body even though it is unused: closing a socket with
        # unread data can make the client see a connection reset.
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)

        if Config.PAPERLESS_WEBHOOK_TOKEN and not _token_matches(self, Config.PAPERLESS_WEBHOOK_TOKEN):
            logger.warning("Rejected /trigger from %s: missing or wrong token", self.client_address[0])
            self._reply(401, b"unauthorized")
            return

        WAKE.request()
        logger.info("Run requested via webhook from %s", self.client_address[0])
        self._reply(202, b"queued")

    def log_message(self, format, *args):  # noqa: A002 - silence per-request logs
        pass


class DualStackHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server listening on IPv6 and IPv4 via one dual-stack socket."""

    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        # Explicitly allow IPv4-mapped connections on the IPv6 socket.
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def start_health_server() -> ThreadingHTTPServer:
    """Start the /health endpoint on a daemon thread.

    Prefers a dual-stack (IPv6 + IPv4) listener and falls back to IPv4-only
    when IPv6 is unavailable (e.g. kernel booted with ipv6.disable=1). Both
    are ThreadingHTTPServer (daemon threads, one per connection).
    """
    try:
        server: ThreadingHTTPServer = DualStackHTTPServer(("::", Config.PAPERLESS_HEALTH_PORT), HealthHandler)
        bind_desc = "[::] (dual-stack)"
    except OSError:
        server = ThreadingHTTPServer(("0.0.0.0", Config.PAPERLESS_HEALTH_PORT), HealthHandler)
        bind_desc = "0.0.0.0 (IPv4 only, IPv6 unavailable)"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Healthcheck server listening on %s port %d", bind_desc, server.server_address[1])
    return server
