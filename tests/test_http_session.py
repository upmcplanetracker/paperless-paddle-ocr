"""TimeoutSession applies a default timeout to every paperless API call."""

from unittest.mock import patch

import requests

from worker import configuration, paperless_api


def test_session_injects_default_timeout():
    session = paperless_api.TimeoutSession((10.0, 300.0))
    with patch.object(requests.Session, "request", return_value="ok") as base_request:
        session.get("http://paperless.test/api/")
    assert base_request.call_args.kwargs["timeout"] == (10.0, 300.0)


def test_session_respects_explicit_timeout():
    session = paperless_api.TimeoutSession((10.0, 300.0))
    with patch.object(requests.Session, "request", return_value="ok") as base_request:
        session.get("http://paperless.test/api/", timeout=5)
    assert base_request.call_args.kwargs["timeout"] == 5


def test_module_session_uses_configured_timeout():
    assert isinstance(paperless_api.SESSION, paperless_api.TimeoutSession)
    assert paperless_api.SESSION.default_timeout == (
        paperless_api.HTTP_CONNECT_TIMEOUT,
        configuration.Config.PAPERLESS_HTTP_TIMEOUT,
    )
