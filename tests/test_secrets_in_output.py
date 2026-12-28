"""Tokens, keys and URL logins must not reach the log or a document note."""

import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

import vision_llm
from worker import paperless_api, runtime, startup, vision
from worker.configuration import Config
from worker.runtime import UnexpectedResponseError

TOKEN = "paperless-token-Zq7X"


def test_every_configured_secret_is_found():
    env = {
        "PAPERLESS_API_TOKEN_ANNA": "token-of-anna",
        "AI_OCR_API_KEY": "shared-llm-key",
        "AI_OCR_API_KEY_BOB": "llm-key-of-bob\n",
        "PAPERLESS_WEBHOOK_TOKEN": "webhook-token",
        "PAPERLESS_API_TOKEN": "",
        "PAPERLESS_INPUT_TAG": "not-a-secret",
    }
    assert set(runtime.configured_secrets(env)) == {
        "token-of-anna",
        "shared-llm-key",
        "llm-key-of-bob",
        "webhook-token",
    }


def test_log_lines_and_tracebacks_are_redacted():
    formatter = runtime.OffsetFormatter("%(message)s", [TOKEN])
    try:
        raise ValueError(f"for url: http://me:hu@nter2@ollama:11434/api {TOKEN}")
    except ValueError:
        record = logging.LogRecord("x", logging.ERROR, "", 0, "bad %s", (TOKEN,), sys.exc_info())
    out = formatter.format(record)
    assert "ValueError" in out
    assert "@ollama:11434/api" in out
    assert TOKEN not in out
    assert "nter2" not in out


@pytest.mark.parametrize("text", ["http://ollama:11434/a@b", "mail me@example.com", "Rechnung a://b c@d"])
def test_ordinary_text_is_left_alone(text):
    assert runtime.redact(text, []) == text


def test_outage_note_names_the_host_without_its_login(monkeypatch):
    monkeypatch.setattr(Config, "AI_OCR_PROVIDER", "ollama")
    monkeypatch.setattr(Config, "AI_OCR_BASE_URL", "http://me:hunter2@ollama:11434")
    monkeypatch.setattr(Config, "AI_OCR_MODEL", "m")
    assert vision.describe_ai_backend() == "ollama / m @ ollama:11434"


def test_login_in_the_llm_url_still_reaches_the_server():
    """Masking is for output only: Ollama behind a proxy with a login keeps working."""
    settings = vision_llm.build_settings("ollama", "http://me:hunter2@ollama:11434", "m", None)
    assert settings.base_url == "http://me:hunter2@ollama:11434"


def test_login_in_the_paperless_url_is_a_config_error(monkeypatch):
    monkeypatch.setattr(Config, "PAPERLESS_BASE_URL", "http://me:hunter2@paperless:8000")
    errors = [e for e in startup.validate_runtime_config() if "PAPERLESS_BASE_URL" in e]
    assert len(errors) == 1
    assert "hunter2" not in errors[0]


def test_document_text_does_not_follow_a_redirect_to_another_host():
    received: list[str] = []

    def serve(redirect_to: str | None) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_PATCH(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                received.append("elsewhere" if redirect_to is None else "paperless")
                self.send_response(200 if redirect_to is None else 307)
                if redirect_to:
                    self.send_header("Location", redirect_to)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f":{server.server_port}/api/documents/1/"

    servers: list[ThreadingHTTPServer] = []
    try:
        paperless = "http://127.0.0.1" + serve("http://localhost" + serve(None))
        with pytest.raises(UnexpectedResponseError, match="redirected"):
            paperless_api.TimeoutSession(5).patch(paperless, json={"content": "text"})
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
    assert received == ["paperless"]


@pytest.mark.parametrize(
    ("location", "allowed"),
    [
        ("https://paperless.lan/new/", True),
        ("http://paperless.lan/new/", False),  # no longer encrypted
        ("https://paperless.lan:8443/new/", False),  # something else on that machine
        ("https://elsewhere.lan/new/", False),
    ],
)
def test_document_text_only_follows_a_redirect_that_keeps_the_token(location, allowed):
    session = paperless_api.TimeoutSession(5)
    answer = requests.Response()
    answer.status_code, answer.url = 308, "https://paperless.lan/api/documents/1/"
    answer.headers["Location"] = location
    request = requests.Request("PATCH", location, json={"content": "text"}).prepare()
    if allowed:
        session.rebuild_method(request, answer)
        assert request.method == "PATCH"
    else:
        with pytest.raises(UnexpectedResponseError, match="redirected"):
            session.rebuild_method(request, answer)


def test_a_title_cannot_break_out_of_its_log_line():
    formatter = runtime.OffsetFormatter("%(levelname)s - %(message)s")
    title = "Invoice\x1b[2J\x1b]0;x\x07\r\n2026-01-01 - ERROR - forged\u2028\u202egpj\x9b31m\ud83d"
    line = formatter.format(
        logging.LogRecord("x", logging.INFO, "f", 1, "[DOC:%s] %s: skipped", (7, title), None)
    )
    assert line.isprintable()
    assert line.startswith("INFO - [DOC:7] Invoice") and line.endswith(": skipped")


def test_tracebacks_keep_their_lines_but_not_terminal_codes():
    try:
        raise ValueError("bad\x1b[2J")
    except ValueError:
        record = logging.LogRecord("x", logging.ERROR, "f", 1, "failed", (), sys.exc_info())
    text = runtime.OffsetFormatter("%(message)s").format(record)
    assert text.count("\n") >= 3 and "\x1b" not in text


@pytest.mark.parametrize(
    "text", ["Rechnung für Müller", "請求書", "👩\u200d🚀", "می\u200cخواهم", "", " a  b "]
)
def test_ordinary_text_is_logged_as_it_is(text):
    assert runtime.printable(text) == text
