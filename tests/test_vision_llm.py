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
    settings = _settings("litellm", base_url="http://litellm:4000/v1/", api_key=None, model="qwen2.5vl")
    client, session, _ = _client(settings, _resp(_openai_ok()))
    client.transcribe(_page())
    call = session.post.call_args
    assert call.args[0] == "http://litellm:4000/v1/chat/completions"
    assert "authorization" not in call.kwargs["headers"]
    assert call.kwargs["json"]["temperature"] == 0.0


def test_explicit_temperature_beats_the_preset():
    settings = _settings("litellm", base_url="http://x/v1", temperature=0.3)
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


def _ollama_ok(content="hello", done_reason="stop"):
    return {"message": {"role": "assistant", "content": content}, "done": True, "done_reason": done_reason}


@pytest.mark.parametrize(
    "base_url",
    ["http://ollama:11434", "http://ollama:11434/", "http://ollama:11434/v1", "http://ollama:11434/api"],
)
def test_ollama_native_request_shape(base_url):
    settings = _settings("ollama", base_url=base_url, api_key=None, model="qwen2.5vl:7b")
    client, session, _ = _client(settings, _resp(_ollama_ok("page text")))

    assert client.transcribe(_page()) == "page text"

    call = session.post.call_args
    assert call.args[0] == "http://ollama:11434/api/chat"
    assert "authorization" not in call.kwargs["headers"]
    body = call.kwargs["json"]
    assert body["model"] == "qwen2.5vl:7b"
    assert body["stream"] is False
    assert body["options"] == {"num_predict": 4096, "temperature": 0.0}  # num_ctx unset: server default
    system, user = body["messages"]
    assert system == {"role": "system", "content": vision_llm.DEFAULT_PROMPT}
    (image_b64,) = user["images"]
    assert Image.open(io.BytesIO(base64.b64decode(image_b64))).format == "JPEG"


def test_ollama_sets_the_context_window_per_request():
    settings = _settings("ollama", base_url="http://o:11434", api_key=None, num_ctx=8192)
    client, session, _ = _client(settings, _resp(_ollama_ok()))
    client.transcribe(_page())
    assert session.post.call_args.kwargs["json"]["options"]["num_ctx"] == 8192


def test_ollama_length_error_and_missing_message_fail_the_page():
    settings = _settings("ollama", base_url="http://o:11434", api_key=None)
    client, _, _ = _client(settings, _resp(_ollama_ok("partial", "length")))
    with pytest.raises(LLMRequestError, match="AI_OCR_MAX_TOKENS"):
        client.transcribe(_page())
    client, _, _ = _client(settings, _resp({"done": True, "error": "boom"}))
    with pytest.raises(LLMRequestError, match="boom"):
        client.transcribe(_page())
    # No message and no error: this URL serves some other API, so the whole
    # backend is unusable and the documents stay queued.
    client, _, _ = _client(settings, _resp({"done": True}))
    with pytest.raises(LLMUnavailableError, match="no message"):
        client.transcribe(_page())


def test_ollama_incomplete_answer_fails_the_page():
    settings = _settings("ollama", base_url="http://o:11434", api_key=None)
    client, _, _ = _client(settings, _resp({"done": False, "message": {"content": "half a pa"}}))
    with pytest.raises(LLMRequestError, match="incomplete"):
        client.transcribe(_page())


def test_ollama_unknown_model_means_the_backend_is_unusable():
    settings = _settings("ollama", base_url="http://o:11434", api_key=None)
    client, _, _ = _client(settings, _resp({"error": "model 'x' not found"}, status=404))
    with pytest.raises(LLMUnavailableError, match="not found"):
        client.transcribe(_page())


def test_azure_request_shape():
    settings = _settings(
        "azure", base_url="https://res.openai.azure.com/", model="my deploy", api_version="2025-01-01-preview"
    )
    client, session, _ = _client(settings, _resp(_openai_ok("azure text")))

    assert client.transcribe(_page()) == "azure text"

    call = session.post.call_args
    assert call.args[0] == (
        "https://res.openai.azure.com/openai/deployments/my%20deploy/chat/completions"
        "?api-version=2025-01-01-preview"
    )
    assert call.kwargs["headers"]["api-key"] == KEY
    assert "authorization" not in call.kwargs["headers"]
    body = call.kwargs["json"]
    assert "model" not in body  # the deployment in the URL picks the model
    assert body["max_completion_tokens"] == 4096
    assert "temperature" not in body


def test_azure_default_api_version_and_deployment_not_found():
    settings = _settings("azure", base_url="https://res.openai.azure.com")
    assert settings.api_version == vision_llm.DEFAULT_AZURE_API_VERSION
    client, session, _ = _client(settings, _resp({"error": {"message": "DeploymentNotFound"}}, status=404))
    with pytest.raises(LLMUnavailableError, match="DeploymentNotFound"):
        client.transcribe(_page())
    assert f"api-version={vision_llm.DEFAULT_AZURE_API_VERSION}" in session.post.call_args.args[0]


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


def test_null_content_fails_the_page_instead_of_saving_it_blank():
    # A missing answer is not a blank page (that's the [[NO_TEXT]] sentinel);
    # returning "" would mark the document done with its text lost.
    for finish in ("stop", "tool_calls", None):
        client, _, _ = _client(
            _settings(), _resp({"choices": [{"message": {"content": None}, "finish_reason": finish}]})
        )
        with pytest.raises(LLMRequestError, match="no text"):
            client.transcribe(_page())


def test_empty_string_content_is_still_a_blank_page():
    client, _, _ = _client(_settings(), _resp(_openai_ok("")))
    assert client.transcribe(_page()) == ""


def test_anthropic_answer_without_a_text_block_fails_the_page():
    settings = _settings("anthropic")
    client, _, _ = _client(settings, _resp({"content": [], "stop_reason": "end_turn"}))
    with pytest.raises(LLMRequestError, match="no text"):
        client.transcribe(_page())


def test_200_with_an_unknown_body_means_wrong_endpoint_not_a_bad_page():
    # e.g. AI_OCR_PROVIDER=openai pointed at something that answers JSON but
    # isn't chat completions: every page would fail, so hold the queue.
    client, _, _ = _client(_settings(), _resp({"models": []}))
    with pytest.raises(LLMUnavailableError, match="AI_OCR_PROVIDER"):
        client.transcribe(_page())
    client, _, _ = _client(_settings("anthropic"), _resp({"id": "x"}))
    with pytest.raises(LLMUnavailableError):
        client.transcribe(_page())


def test_200_with_an_embedded_error_is_still_a_page_failure():
    client, _, _ = _client(_settings(), _resp({"error": {"message": "upstream said no"}}))
    with pytest.raises(LLMRequestError, match="upstream said no"):
        client.transcribe(_page())


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_redirects_are_not_followed_and_hold_the_queue(status):
    client, session, _ = _client(
        _settings("anthropic"), _resp(status=status, headers={"Location": "https://elsewhere/v1"}, text="")
    )
    with pytest.raises(LLMUnavailableError, match="redirected.*elsewhere"):
        client.transcribe(_page())
    # Following would re-send x-api-key to the new host and turn POST into GET.
    assert session.post.call_args.kwargs["allow_redirects"] is False


def test_405_means_wrong_endpoint():
    client, _, _ = _client(_settings(), _resp({"detail": "Method Not Allowed"}, status=405))
    with pytest.raises(LLMUnavailableError):
        client.transcribe(_page())


def test_connection_dropped_mid_answer_is_retried():
    session_resps = [requests.exceptions.ChunkedEncodingError("reset"), _resp(_openai_ok("ok"))]
    client, _, sleeps = _client(_settings(), *session_resps)
    assert client.transcribe(_page()) == "ok"
    assert len(sleeps) == 1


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
    with pytest.raises(LLMUnavailableError, match=f"HTTP {status}") as info:
        client.transcribe(_page())
    assert session.post.call_count == 1
    # Only "unknown model" is about the model; auth and credit are about the account.
    assert info.value.model_specific is (status == 404)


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
    with pytest.raises(LLMUnavailableError, match="accept images") as info:
        client.transcribe(_page())
    assert info.value.model_specific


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
    assert ok("ollama", "http://ollama:11434", "qwen", None) == []
    assert any("AI_OCR_BASE_URL is required" in p for p in ok("azure", "", "dep", "key"))
    assert any("AI_OCR_API_KEY" in p for p in ok("azure", "https://r.openai.azure.com", "dep", None))
    assert ok("azure", "https://r.openai.azure.com", "dep", "key") == []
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
        _settings(num_ctx=4096),
    ):
        assert changed.signature() != base.signature()
    # The key and timeouts don't change what comes back.
    assert _settings(api_key="other", timeout=5).signature() == base.signature()


# --- token usage -----------------------------------------------------------------


def test_usage_is_read_from_an_openai_style_response():
    body = _openai_ok("text") | {"usage": {"prompt_tokens": 1200, "completion_tokens": 85}}
    client, _, _ = _client(_settings("openrouter"), _resp(body))
    text, usage = client.transcribe_with_usage(_page())
    assert text == "text"
    assert usage == vision_llm.Usage(1200, 85)


def test_usage_is_read_from_ollama_counts():
    body = {"message": {"content": "hi"}, "done": True, "prompt_eval_count": 640, "eval_count": 12}
    client, _, _ = _client(_settings("ollama", base_url="http://ollama:11434"), _resp(body))
    assert client.transcribe_with_usage(_page())[1] == vision_llm.Usage(640, 12)


def test_usage_is_read_from_anthropic_counts():
    body = {
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 900, "output_tokens": 40},
    }
    client, _, _ = _client(_settings("anthropic"), _resp(body))
    assert client.transcribe_with_usage(_page())[1] == vision_llm.Usage(900, 40)


@pytest.mark.parametrize(
    "usage",
    [None, "lots", {}, {"prompt_tokens": "9", "completion_tokens": True}, {"prompt_tokens": -1}],
)
def test_unusable_usage_is_not_reported(usage):
    body = _openai_ok("text") | ({"usage": usage} if usage is not None else {})
    client, _, _ = _client(_settings("openrouter"), _resp(body))
    assert client.transcribe_with_usage(_page())[1] == vision_llm.Usage(None, None)


def test_transcribe_still_returns_just_the_text():
    client, _, _ = _client(_settings("openrouter"), _resp(_openai_ok("only text")))
    assert client.transcribe(_page()) == "only text"
