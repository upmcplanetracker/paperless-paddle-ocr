"""The vision-LLM client: request shapes, response parsing, error classes."""

from __future__ import annotations

import base64
import io
import json
from unittest.mock import MagicMock

import pytest
import requests
from PIL import Image

import vision_llm
from vision_llm import LLMRequestError, LLMUnavailableError, VisionLLMClient

KEY = "sk-secret-key-123"


def _settings(provider="openrouter", **kw):
    defaults = {"base_url": "", "model": "some/model", "api_key": KEY, "retries": 2}
    defaults.update(kw)
    return vision_llm.build_settings(
        provider,
        defaults.pop("base_url"),
        defaults.pop("model"),
        defaults.pop("api_key"),
        **defaults,
    )


def _resp(body=None, status=200, headers=None, text=None):
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status
    resp.headers = headers or {}
    resp.text = text if text is not None else json.dumps(body)
    if body is None and text is not None:
        resp.json.side_effect = ValueError("not json")
    else:
        resp.json.return_value = body
    return resp


def _openai_ok(content="hello", finish="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}]}


def _client(settings, *responses):
    session = MagicMock()
    session.post.side_effect = list(responses)
    sleeps: list[float] = []
    return VisionLLMClient(settings, session=session, sleep=sleeps.append), session, sleeps


def _page(size=(40, 30), mode="RGB"):
    return Image.new(mode, size, "white")


# --- request shapes -------------------------------------------------------------


def test_openai_request_shape():
    client, session, _ = _client(_settings("openrouter"), _resp(_openai_ok("page text")))

    assert client.transcribe(_page()) == "page text"

    call = session.post.call_args
    assert call.args[0] == "https://openrouter.ai/api/v1/chat/completions"
    assert call.kwargs["headers"]["authorization"] == f"Bearer {KEY}"
    body = call.kwargs["json"]
    assert body["model"] == "some/model"
    assert body["max_tokens"] == 4096
    assert "temperature" not in body
    assert body["messages"][0] == {"role": "system", "content": vision_llm.DEFAULT_PROMPT}
    image_part = body["messages"][1]["content"][1]
    url = image_part["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    jpeg = base64.b64decode(url.split(",", 1)[1])
    assert Image.open(io.BytesIO(jpeg)).format == "JPEG"


def test_openai_provider_uses_max_completion_tokens():
    client, session, _ = _client(_settings("openai"), _resp(_openai_ok()))
    client.transcribe(_page())
    body = session.post.call_args.kwargs["json"]
    assert body["max_completion_tokens"] == 4096
    assert "max_tokens" not in body


def test_self_hosted_default_temperature_is_zero_and_key_is_optional():
    settings = _settings("ollama", base_url="http://ollama:11434/v1/", api_key=None, model="qwen2.5vl")
    client, session, _ = _client(settings, _resp(_openai_ok()))
    client.transcribe(_page())
    call = session.post.call_args
    assert call.args[0] == "http://ollama:11434/v1/chat/completions"
    assert "authorization" not in call.kwargs["headers"]
    assert call.kwargs["json"]["temperature"] == 0.0


def test_explicit_temperature_beats_the_preset():
    settings = _settings("ollama", base_url="http://x/v1", temperature=0.3)
    client, session, _ = _client(settings, _resp(_openai_ok()))
    client.transcribe(_page())
    assert session.post.call_args.kwargs["json"]["temperature"] == 0.3


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("", "https://api.anthropic.com/v1/messages"),
        ("https://gateway.local/v1", "https://gateway.local/v1/messages"),
        ("https://gateway.local", "https://gateway.local/v1/messages"),
    ],
)
def test_anthropic_request_shape(base_url, expected):
    ok = {"content": [{"type": "text", "text": "claude text"}], "stop_reason": "end_turn"}
    client, session, _ = _client(_settings("anthropic", base_url=base_url, model="claude-x"), _resp(ok))

    assert client.transcribe(_page()) == "claude text"

    call = session.post.call_args
    assert call.args[0] == expected
    assert call.kwargs["headers"]["x-api-key"] == KEY
    assert call.kwargs["headers"]["anthropic-version"] == vision_llm.ANTHROPIC_VERSION
    body = call.kwargs["json"]
    assert body["system"] == vision_llm.DEFAULT_PROMPT
    block = body["messages"][0]["content"][0]
    assert block["type"] == "image"
    assert block["source"]["media_type"] == "image/jpeg"
    assert "temperature" not in body


def test_session_verify_follows_the_setting():
    session = MagicMock()
    VisionLLMClient(_settings(verify_ssl=False), session=session)
    assert session.verify is False


# --- response parsing ------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("plain", "plain"),
        ("  padded \n", "padded"),
        ("<think>hmm</think>\nreal text", "real text"),
        ("```\nfenced text\n```", "fenced text"),
        ("```text\nline1\nline2\n```", "line1\nline2"),
        ("[[NO_TEXT]]", ""),
        ("", ""),
        ("keep ``` inline fences", "keep ``` inline fences"),
    ],
)
def test_clean_transcription(raw, expected):
    assert vision_llm.clean_transcription(raw) == expected


def test_openai_multipart_content_is_joined():
    body = _openai_ok([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])
    client, _, _ = _client(_settings(), _resp(body))
    assert client.transcribe(_page()) == "ab"


def test_null_content_is_an_empty_page():
    client, _, _ = _client(
        _settings(), _resp({"choices": [{"message": {"content": None}, "finish_reason": "stop"}]})
    )
    assert client.transcribe(_page()) == ""


def test_openai_refusal_fails_the_page():
    body = {"choices": [{"message": {"content": None, "refusal": "no"}, "finish_reason": "stop"}]}
    client, _, _ = _client(_settings(), _resp(body))
    with pytest.raises(LLMRequestError, match="refused"):
        client.transcribe(_page())


@pytest.mark.parametrize("finish", ["length", "content_filter"])
def test_truncated_or_filtered_openai_output_fails_instead_of_saving_a_partial_page(finish):
    client, _, _ = _client(_settings(), _resp(_openai_ok("partial", finish)))
    with pytest.raises(LLMRequestError):
        client.transcribe(_page())


def test_truncation_message_names_the_setting():
    client, _, _ = _client(_settings(), _resp(_openai_ok("partial", "length")))
    with pytest.raises(LLMRequestError, match="AI_OCR_MAX_TOKENS"):
        client.transcribe(_page())


def test_gateway_error_inside_a_200_fails_the_page():
    client, _, _ = _client(_settings(), _resp({"error": {"message": "upstream exploded"}}))
    with pytest.raises(LLMRequestError, match="upstream exploded"):
        client.transcribe(_page())


@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
def test_anthropic_stop_reasons_fail_the_page(stop):
    body = {"content": [{"type": "text", "text": "x"}], "stop_reason": stop}
    client, _, _ = _client(_settings("anthropic"), _resp(body))
    with pytest.raises(LLMRequestError):
        client.transcribe(_page())


def test_anthropic_ignores_non_text_blocks():
    body = {"content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "ab"}]}
    client, _, _ = _client(_settings("anthropic"), _resp(body))
    assert client.transcribe(_page()) == "ab"


# --- error classification ---------------------------------------------------------


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_auth_credit_and_unknown_model_errors_mean_the_backend_is_unusable(status):
    client, session, _ = _client(_settings(), _resp({"error": {"message": "nope"}}, status=status))
    with pytest.raises(LLMUnavailableError, match=f"HTTP {status}"):
        client.transcribe(_page())
    assert session.post.call_count == 1


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_rejected_page_fails_only_that_document(status):
    client, _, _ = _client(_settings(), _resp({"error": {"message": "bad image"}}, status=status))
    with pytest.raises(LLMRequestError, match="bad image"):
        client.transcribe(_page())


@pytest.mark.parametrize(
    "message",
    [
        "this model does not support image input",
        "model is not multimodal: images unsupported",
        "No endpoints found that support image input",
        "unsupported content type: image_url is not supported by this model",
    ],
)
def test_a_text_only_model_is_a_config_problem_not_a_bad_document(message):
    client, _, _ = _client(_settings(), _resp({"error": {"message": message}}, status=400))
    with pytest.raises(LLMUnavailableError, match="accept images"):
        client.transcribe(_page())


def test_rate_limit_is_retried_honouring_retry_after():
    ok = _resp(_openai_ok("done"))
    client, session, sleeps = _client(_settings(), _resp({}, 429, {"Retry-After": "7"}), ok)
    assert client.transcribe(_page()) == "done"
    assert sleeps == [7.0]
    assert session.post.call_count == 2


def test_retry_after_is_capped_and_http_dates_fall_back_to_backoff():
    client, _, sleeps = _client(
        _settings(retries=2),
        _resp({}, 503, {"Retry-After": "86400"}),
        _resp({}, 503, {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
        _resp(_openai_ok("ok")),
    )
    client.transcribe(_page())
    assert sleeps == [vision_llm.MAX_RETRY_AFTER_SECONDS, 4.0]


def test_persistent_overload_means_the_backend_is_unavailable():
    client, session, sleeps = _client(_settings(retries=2), *[_resp({}, 529) for _ in range(3)])
    with pytest.raises(LLMUnavailableError, match="HTTP 529"):
        client.transcribe(_page())
    assert session.post.call_count == 3
    assert len(sleeps) == 2


def test_connection_errors_are_retried_then_unavailable():
    err = requests.exceptions.ConnectionError("refused")
    client, session, sleeps = _client(_settings(retries=1), err, err)
    with pytest.raises(LLMUnavailableError, match="can't connect"):
        client.transcribe(_page())
    assert session.post.call_count == 2
    assert len(sleeps) == 1


def test_a_connection_blip_recovers():
    client, _, _ = _client(_settings(), requests.exceptions.ConnectionError("blip"), _resp(_openai_ok("ok")))
    assert client.transcribe(_page()) == "ok"


def test_read_timeout_fails_the_page_without_retrying():
    client, session, sleeps = _client(_settings(timeout=30), requests.exceptions.ReadTimeout("slow"))
    with pytest.raises(LLMRequestError, match="AI_OCR_TIMEOUT"):
        client.transcribe(_page())
    assert session.post.call_count == 1
    assert sleeps == []


def test_tls_errors_are_not_retried():
    client, session, _ = _client(_settings(), requests.exceptions.SSLError("bad cert"))
    with pytest.raises(LLMUnavailableError, match="TLS"):
        client.transcribe(_page())
    assert session.post.call_count == 1


def test_html_instead_of_json_means_wrong_url_or_login_page():
    client, _, _ = _client(_settings(), _resp(text="<html>Sign in</html>"))
    with pytest.raises(LLMUnavailableError, match="isn't JSON"):
        client.transcribe(_page())


def test_errors_never_contain_the_api_key():
    client, _, _ = _client(_settings(), _resp({"error": {"message": "bad key"}}, status=401))
    with pytest.raises(LLMUnavailableError) as info:
        client.transcribe(_page())
    assert KEY not in str(info.value)


# --- image encoding ---------------------------------------------------------------


def test_large_pages_are_scaled_to_the_max_dimension():
    jpeg = vision_llm.encode_image(_page((4000, 2000)), 1000)
    assert Image.open(io.BytesIO(jpeg)).size == (1000, 500)


def test_small_pages_and_disabled_scaling_keep_their_size():
    assert Image.open(io.BytesIO(vision_llm.encode_image(_page((300, 200)), 1000))).size == (300, 200)
    assert Image.open(io.BytesIO(vision_llm.encode_image(_page((3000, 2000)), 0))).size == (3000, 2000)


def test_non_rgb_modes_are_encodable():
    for mode in ("L", "RGBA", "CMYK", "P"):
        assert vision_llm.encode_image(Image.new(mode, (10, 10)), 100).startswith(b"\xff\xd8")


# --- endpoint validation ----------------------------------------------------------


def test_endpoint_problems():
    ok = vision_llm.endpoint_problems
    assert ok("ollama", "http://ollama:11434/v1", "qwen", None) == []
    assert ok("anthropic", "", "claude", "key") == []
    assert any("AI_OCR_PROVIDER" in p for p in ok("nope", "", "m", "k"))
    assert any("AI_OCR_BASE_URL is required" in p for p in ok("ollama", "", "m", None))
    assert any("http://" in p for p in ok("ollama", "ollama:11434", "m", None))
    assert any("AI_OCR_MODEL" in p for p in ok("ollama", "http://x/v1", "", None))
    assert any("AI_OCR_API_KEY" in p for p in ok("openrouter", "", "m", None))


def test_signature_changes_with_everything_that_changes_the_text():
    base = _settings()
    assert base.signature() == _settings().signature()
    for changed in (
        _settings(model="other"),
        _settings(prompt="different prompt"),
        _settings(max_dimension=800),
        _settings(base_url="https://elsewhere/v1"),
        _settings(temperature=0.5),
    ):
        assert changed.signature() != base.signature()
    # The key and timeouts don't change what comes back.
    assert _settings(api_key="other", timeout=5).signature() == base.signature()
