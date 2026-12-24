"""
Vision-LLM page transcription client
====================================
Sends one page image to a vision-capable LLM and returns its transcription.
Used by ocr_worker.py for documents tagged for AI OCR (handwriting, forms,
anything PaddleOCR reads badly).

Four wire protocols cover practically every provider:

``openai``     ``POST {base}/chat/completions`` with ``image_url`` data URIs.
               LiteLLM, OpenRouter, OpenAI, vLLM, LM Studio, the Hugging Face
               router, Gemini's compatibility endpoint, Groq...
``anthropic``  Claude's native ``POST {base}/v1/messages``.
``ollama``     Ollama's native ``POST {base}/api/chat``, which (unlike its
               OpenAI-compatible ``/v1``) can set the context window per request.
``azure``      Azure OpenAI deployments: the OpenAI format with the deployment
               in the path, an ``api-version`` and an ``api-key`` header.

Nothing here knows about paperless or the worker's configuration: callers
build a ``VisionLLMSettings`` and call ``VisionLLMClient.transcribe()``.
The client uses its own ``requests.Session``; never hand it the paperless
session, which carries the paperless API token.

Failures are split in two so the worker can react correctly:

``LLMUnavailableError``  the backend as a whole can't serve requests (can't
                         connect, bad key, unknown model, a redirect, an
                         endpoint that serves some other API, still
                         overloaded after the retries).
                         Not the document's fault: keep it queued.
``LLMRequestError``      this page can't be transcribed (rejected input,
                         timeout, refusal, output cut off). Error-tag the
                         document rather than retry it forever.

``LLMUnclearError`` (a timeout, a 403 or a server error) can be either. The
worker sends a blank page (``probe()``) to find out which.
"""

from __future__ import annotations

import base64
import contextlib
import io
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NoReturn
from urllib.parse import quote, urlsplit

import requests
from PIL import Image
from urllib3.exceptions import ReadTimeoutError

logger = logging.getLogger("paperless-paddle-ocr.vision_llm")

DEFAULT_PROMPT = (
    "You are an OCR engine. Transcribe all text on this page image exactly as written, "
    "including handwriting, in natural reading order. Keep line breaks and paragraphs; "
    "render tables as plain rows with cells separated by ' | '. Do not summarize, translate, "
    "correct, explain or add commentary, and do not wrap the output in code fences. Write "
    "[illegible] for a word you cannot read. If the page has no readable text, output exactly "
    "[[NO_TEXT]]."
)
USER_TURN = "Transcribe this page."
NO_TEXT_SENTINEL = "[[NO_TEXT]]"
# The sentinel as models really send it: the prompt's own full stop, quotes,
# markdown escapes. Taken for text, it would replace the document's content.
_NO_TEXT = re.compile(r"[\s`\"'*]*\[\[\s*NO\\?_TEXT\s*\]\][\s`\"'*.]*", re.IGNORECASE)

ANTHROPIC_VERSION = "2023-06-01"
JPEG_QUALITY = 90
# Rate limiting and overload (529 is Anthropic's): about the server, never
# about the page. Retried, and so is every other 5xx.
OVERLOAD_STATUSES = frozenset({429, 503, 529})
# Statuses meaning the backend as a whole is unusable, not just this page:
# bad or missing key, no credit, unknown model, wrong URL or a path that
# exists but doesn't take POST (405).
UNAVAILABLE_STATUSES = frozenset({401, 402, 404, 405})
# Cloudflare's "the origin didn't answer in time".
CLOUDFLARE_TIMEOUT = 524
MAX_BACKOFF_SECONDS = 30.0
MAX_RETRY_AFTER_SECONDS = 60.0
ERROR_BODY_CHARS = 300


@dataclass(frozen=True)
class Usage:
    """Token counts a backend reported for one request (None = not reported)."""

    tokens_in: int | None = None
    tokens_out: int | None = None


class LLMError(Exception):
    """Base class for vision-LLM failures."""


class LLMUnavailableError(LLMError):
    """The backend can't serve requests; documents should stay queued.

    ``model_specific`` marks a failure about the model name rather than the
    server (404: unknown model or deployment; a model that takes no images).
    Another model on the same server may still work.
    """

    def __init__(self, message: str = "", *, model_specific: bool = False) -> None:
        super().__init__(message)
        self.model_specific = model_specific


class LLMRequestError(LLMError):
    """This page couldn't be transcribed; the document should be error-tagged."""


class LLMUnclearError(LLMRequestError):
    """The page's fault or the server's; one request can't tell which.

    The worker checks with ``probe()``. Guessing "server" would hold every
    AI document behind one bad page forever, guessing "page" would error-tag
    the whole queue during an outage.
    """


class LLMTimeoutError(LLMUnclearError):
    """No complete answer within the timeout: a slow page, or a server that hangs."""


class LLMServerError(LLMUnclearError):
    """HTTP 403 or 5xx: the server is down, or this page crashes it or is moderated."""


@dataclass(frozen=True)
class Preset:
    """Defaults for a named provider."""

    protocol: str  # "openai" | "anthropic" | "ollama" | "azure"
    base_url: str | None  # None: the person must supply one (self-hosted)
    key_required: bool
    default_temperature: float | None = None  # None: leave to the provider
    max_tokens_field: str = "max_tokens"


PROVIDERS: dict[str, Preset] = {
    # Self-hosted / gateways: no sensible default address from inside a container.
    "ollama": Preset("ollama", None, False, default_temperature=0.0),
    "litellm": Preset("openai", None, False, default_temperature=0.0),
    "openai-compatible": Preset("openai", None, False, default_temperature=0.0),
    # Hosted.
    "openai": Preset("openai", "https://api.openai.com/v1", True, max_tokens_field="max_completion_tokens"),
    "openrouter": Preset("openai", "https://openrouter.ai/api/v1", True),
    "huggingface": Preset("openai", "https://router.huggingface.co/v1", True, default_temperature=0.0),
    "gemini": Preset("openai", "https://generativelanguage.googleapis.com/v1beta/openai", True),
    "anthropic": Preset("anthropic", "https://api.anthropic.com", True),
    # The resource endpoint (https://<name>.openai.azure.com) is yours; AI_OCR_MODEL is the deployment name.
    "azure": Preset("azure", None, True, max_tokens_field="max_completion_tokens"),
}
DEFAULT_AZURE_API_VERSION = "2024-10-21"
DEFAULT_OLLAMA_NUM_CTX = 8192


def endpoint_problems(provider: str, base_url: str, model: str, api_key: str | None) -> list[str]:
    """Everything wrong with an endpoint configuration, for startup validation."""
    preset = PROVIDERS.get(provider)
    if preset is None:
        return [f"AI_OCR_PROVIDER must be one of {', '.join(PROVIDERS)} (got {provider!r})."]
    problems: list[str] = []
    url = base_url or preset.base_url or ""
    if not url:
        problems.append(f"AI_OCR_BASE_URL is required for AI_OCR_PROVIDER={provider}.")
    else:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            problems.append(f"AI_OCR_BASE_URL must start with http:// or https:// (got {url!r}).")
    if not model:
        problems.append("AI_OCR_MODEL is required when AI OCR is enabled.")
    if preset.key_required and not api_key:
        problems.append(f"AI_OCR_API_KEY is required for AI_OCR_PROVIDER={provider}.")
    return problems


@dataclass(frozen=True)
class VisionLLMSettings:
    provider: str
    base_url: str
    model: str
    api_key: str | None
    prompt: str = DEFAULT_PROMPT
    timeout: float = 120.0
    max_tokens: int = 4096
    temperature: float | None = None
    retries: int = 2
    verify_ssl: bool = True
    max_dimension: int = 2000
    num_ctx: int = 0  # Ollama only: context window per request; 0 = server default
    api_version: str = DEFAULT_AZURE_API_VERSION  # Azure only

    @property
    def preset(self) -> Preset:
        return PROVIDERS[self.provider]

    @property
    def protocol(self) -> str:
        return self.preset.protocol

    @property
    def host(self) -> str:
        """host[:port], without the login a base URL may carry: it is used in document notes."""
        return urlsplit(self.base_url).netloc.rpartition("@")[2]

    def signature(self) -> str:
        """Identity of everything that changes the transcription, so a cached
        result is only reused for the same backend, model, prompt and image size."""
        return "|".join(
            (
                self.provider,
                self.base_url,
                self.model,
                self.prompt,
                str(self.max_dimension),
                str(self.temperature),
                str(self.num_ctx),
            )
        )


def build_settings(
    provider: str,
    base_url: str,
    model: str,
    api_key: str | None,
    temperature: float | None = None,
    **kwargs: Any,
) -> VisionLLMSettings:
    """Fill in the preset's defaults; ``endpoint_problems`` must have passed."""
    preset = PROVIDERS[provider]
    url = (base_url or preset.base_url or "").rstrip("/")
    if preset.protocol == "ollama":
        # Accept the OpenAI-style address people copy from other tools too.
        for suffix in ("/v1", "/api"):
            url = url.removesuffix(suffix)
    return VisionLLMSettings(
        provider=provider,
        base_url=url,
        model=model,
        api_key=api_key or None,
        temperature=temperature if temperature is not None else preset.default_temperature,
        **kwargs,
    )


def encode_image(image: Image.Image, max_dimension: int) -> bytes:
    """Return the page as JPEG bytes, scaled so its long edge is <= ``max_dimension``.

    Vision models downscale large inputs themselves, so sending more only
    costs upload time and tokens. ``max_dimension <= 0`` disables scaling.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    longest = max(image.size)
    if max_dimension > 0 and longest > max_dimension:
        scale = max_dimension / longest
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# Chat templates that open the block in the prompt (Qwen, DeepSeek) return only its end.
_THINK_TAIL = re.compile(r"\A.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^```[\w-]*\n(.*?)\n?```$", re.DOTALL)
_NO_VISION = re.compile(
    r"(not support|unsupported|does ?n[o']t support|missing data required|no endpoints found|cannot read)"
    r".{0,60}(image|vision|multimodal)|(image|vision|multimodal).{0,60}(not supported|unsupported)",
    re.IGNORECASE | re.DOTALL,
)


def clean_transcription(text: str) -> str:
    """Strip what chat models wrap around a transcription.

    Reasoning models emit ``<think>`` blocks, many models fence their output
    despite being told not to, and the prompt's sentinel means "blank page".
    """
    text = _THINK_TAIL.sub("", _THINK_BLOCK.sub("", text)).strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    if _NO_TEXT.fullmatch(text):
        return ""
    return text


def _error_text(resp: requests.Response) -> str:
    """The provider's error message (truncated), never the request."""
    try:
        data = resp.json()
    except ValueError:
        return resp.text[:ERROR_BODY_CHARS].strip()
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        err = err.get("message") or err
    return str(err if err else data)[:ERROR_BODY_CHARS]


def _embedded_error_code(data: dict[str, Any]) -> int | None:
    """The status code of an ``error`` inside a 200 body (top level or first choice)."""
    choices = data.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    for holder in (data, first):
        err = holder.get("error") if isinstance(holder, dict) else None
        code = err.get("code") if isinstance(err, dict) else None
        if isinstance(code, str) and code.isascii() and code.isdigit():
            code = int(code)
        if isinstance(code, int) and not isinstance(code, bool):
            return code
    return None


class VisionLLMClient:
    def __init__(
        self,
        settings: VisionLLMSettings,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._session = session or requests.Session()
        self._session.verify = settings.verify_ssl
        self._sleep = sleep

    # -- public ---------------------------------------------------------
    def transcribe(self, image: Image.Image) -> str:
        """Transcribe one page image; returns "" for a page with no text."""
        return self.transcribe_with_usage(image)[0]

    def transcribe_with_usage(self, image: Image.Image) -> tuple[str, Usage]:
        """Like ``transcribe``, plus the token counts the backend reported."""
        payload = base64.b64encode(encode_image(image, self.settings.max_dimension)).decode("ascii")
        url, headers, body = self._build_request(payload)
        data = self._post(url, headers, body)
        return clean_transcription(self._extract_text(data)), self._extract_usage(data)

    def probe(self) -> float:
        """Send a blank 224x224 page through the normal request path; returns seconds taken.

        Raises the same LLMUnavailableError / LLMRequestError a real page would, so
        a pass proves URL, credentials, model name and vision support together.
        """
        started = time.monotonic()
        self.transcribe(Image.new("RGB", (224, 224), "white"))
        return time.monotonic() - started

    # -- request building -------------------------------------------------
    def _build_request(self, b64_jpeg: str) -> tuple[str, dict[str, str], dict[str, Any]]:
        s = self.settings
        if s.protocol == "anthropic":
            base = s.base_url
            url = f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"
            headers = {"content-type": "application/json", "anthropic-version": ANTHROPIC_VERSION}
            if s.api_key:
                headers["x-api-key"] = s.api_key
            body: dict[str, Any] = {
                "model": s.model,
                "max_tokens": s.max_tokens,
                "system": s.prompt,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_jpeg},
                            },
                            {"type": "text", "text": USER_TURN},
                        ],
                    }
                ],
            }
        elif s.protocol == "ollama":
            url = f"{s.base_url}/api/chat"
            headers = {"content-type": "application/json"}
            if s.api_key:  # a reverse proxy in front of Ollama
                headers["authorization"] = f"Bearer {s.api_key}"
            options: dict[str, Any] = {"num_predict": s.max_tokens}
            if s.num_ctx:
                options["num_ctx"] = s.num_ctx
            if s.temperature is not None:
                options["temperature"] = s.temperature
            return (
                url,
                headers,
                {
                    "model": s.model,
                    "stream": False,
                    "options": options,
                    "messages": [
                        {"role": "system", "content": s.prompt},
                        {"role": "user", "content": USER_TURN, "images": [b64_jpeg]},
                    ],
                },
            )
        else:  # "openai" and "azure" share the body; only the address and auth differ
            headers = {"content-type": "application/json"}
            if s.protocol == "azure":
                url = (
                    f"{s.base_url}/openai/deployments/{quote(s.model, safe='')}/chat/completions"
                    f"?api-version={quote(s.api_version, safe='')}"
                )
                if s.api_key:
                    headers["api-key"] = s.api_key
            else:
                url = f"{s.base_url}/chat/completions"
                if s.api_key:
                    headers["authorization"] = f"Bearer {s.api_key}"
            body = {
                s.preset.max_tokens_field: s.max_tokens,
                "messages": [
                    {"role": "system", "content": s.prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": USER_TURN},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}"}},
                        ],
                    },
                ],
            }
            if s.protocol != "azure":  # Azure picks the model by deployment in the URL
                body["model"] = s.model
        if s.temperature is not None:
            body["temperature"] = s.temperature
        return url, headers, body

    # -- transport --------------------------------------------------------
    def _post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        s = self.settings
        for attempt in range(s.retries + 1):
            last = attempt == s.retries
            deadline = time.monotonic() + s.timeout
            try:
                # Redirects are not followed: requests would turn the POST into
                # a GET (a confusing per-page 405) and forward x-api-key /
                # api-key headers to the new host (it only strips Authorization).
                resp = self._session.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=(10.0, s.timeout),
                    allow_redirects=False,
                    stream=True,
                )
                self._read_body(resp, deadline)
            except requests.exceptions.ReadTimeout as exc:
                # Retrying a request that already ran for the full timeout
                # would only repeat it; slow models need a bigger timeout.
                raise LLMTimeoutError(
                    f"{s.host} didn't answer within {s.timeout:.0f}s; raise AI_OCR_TIMEOUT for slow models"
                ) from exc
            except requests.exceptions.SSLError as exc:
                raise LLMUnavailableError(f"TLS error talking to {s.host}: {exc}") from exc
            except LLMTimeoutError:
                resp.close()
                raise
            except (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError) as exc:
                # ChunkedEncodingError: the connection dropped mid-answer; as
                # transient as a refused connection, so retry it the same way.
                if last:
                    raise LLMUnavailableError(f"can't connect to {s.host}: {exc}") from exc
                self._backoff(attempt, None, f"can't connect to {s.host}")
                continue
            except requests.exceptions.RequestException as exc:
                raise LLMUnavailableError(f"request to {s.host} failed: {exc}") from exc

            status = resp.status_code
            if 300 <= status < 400:
                where = resp.headers.get("Location", "?")
                raise LLMUnavailableError(
                    f"{s.host} redirected the request (HTTP {status} -> {where}); "
                    "set AI_OCR_BASE_URL to the final address"
                )
            if status == CLOUDFLARE_TIMEOUT:
                raise LLMTimeoutError(f"{s.host}: Cloudflare gave up waiting for the server (HTTP 524)")
            if status in OVERLOAD_STATUSES or status >= 500:
                if last:
                    message = f"{s.host} still answering HTTP {status} after retries: {_error_text(resp)}"
                    raise (
                        LLMUnavailableError(message)
                        if status in OVERLOAD_STATUSES
                        else LLMServerError(message)
                    )
                self._backoff(attempt, resp.headers.get("Retry-After"), f"{s.host} answered HTTP {status}")
                continue
            if status in UNAVAILABLE_STATUSES:
                raise LLMUnavailableError(
                    f"{s.host} refused the request (HTTP {status}): {_error_text(resp)}",
                    model_specific=status == 404,
                )
            if status == 403:
                # A key without access, or a page the provider's moderation flagged.
                raise LLMServerError(f"{s.host} refused the page (HTTP 403): {_error_text(resp)}")
            if status >= 400:
                message = _error_text(resp)
                if _NO_VISION.search(message):
                    raise LLMUnavailableError(
                        f"model {s.model!r} doesn't accept images (HTTP {status}): {message}",
                        model_specific=True,
                    )
                raise LLMRequestError(f"{s.host} rejected the page (HTTP {status}): {message}")
            try:
                data = resp.json()
            except ValueError as exc:
                raise LLMUnavailableError(
                    f"{s.host} answered HTTP {status} with something that isn't JSON "
                    f"(wrong AI_OCR_BASE_URL, or a proxy/login page in front?): {resp.text[:100]!r}"
                ) from exc
            if not isinstance(data, dict):
                raise LLMUnavailableError(f"{s.host} answered with unexpected JSON ({type(data).__name__})")
            code = _embedded_error_code(data)
            if code is not None and (code in OVERLOAD_STATUSES or 500 <= code < 600 or code in (401, 402)):
                # A gateway relaying upstream trouble inside a 200. The same
                # codes as an HTTP status would hold the document, not fail it.
                # 403 isn't included: OpenRouter uses it for a page its
                # moderation flagged, which is about that page only.
                detail = f"{s.host} relayed error {code}: {_error_text(resp)}"
                if code in (401, 402) or (last and code in OVERLOAD_STATUSES):
                    raise LLMUnavailableError(detail)
                if last:
                    raise LLMServerError(detail)
                self._backoff(attempt, resp.headers.get("Retry-After"), detail)
                continue
            return data
        raise AssertionError("unreachable")  # pragma: no cover - the loop returns or raises

    def _read_body(self, resp: requests.Response, deadline: float) -> None:
        """Load the answer, giving up at ``deadline``.

        requests' own timeout restarts with every byte, and gateways send
        whitespace while a model works, so a page could take forever. A body
        that stalls is a ConnectionError to requests, which would be retried
        (and billed) as if the server had been unreachable.
        """
        too_slow = LLMTimeoutError(
            f"{self.settings.host} didn't finish its answer within {self.settings.timeout:.0f}s; "
            "raise AI_OCR_TIMEOUT for slow models"
        )
        chunks = []
        try:
            for chunk in resp.iter_content(8192):
                chunks.append(chunk)
                if time.monotonic() > deadline:
                    raise too_slow
        except requests.exceptions.ConnectionError as exc:
            if exc.args and isinstance(exc.args[0], ReadTimeoutError):
                raise too_slow from exc
            raise
        resp._content = b"".join(chunks)  # what Response.content does without stream=True

    def _backoff(self, attempt: int, retry_after: str | None, why: str) -> None:
        delay = min(MAX_BACKOFF_SECONDS, 2.0 * 2**attempt)
        if retry_after:
            with contextlib.suppress(ValueError):  # an HTTP-date: keep the computed backoff
                delay = min(MAX_RETRY_AFTER_SECONDS, max(0.0, float(retry_after)))
        logger.warning(
            "%s; retrying in %.0fs (attempt %d/%d)", why, delay, attempt + 1, self.settings.retries
        )
        self._sleep(delay)

    # -- response parsing ---------------------------------------------------
    def _extract_text(self, data: dict[str, Any]) -> str:
        parsers = {"anthropic": self._parse_anthropic, "ollama": self._parse_ollama}
        return parsers.get(self.settings.protocol, self._parse_openai)(data)

    def _extract_usage(self, data: dict[str, Any]) -> Usage:
        """Token counts from the response; fields a backend omits stay None."""

        def count(value: Any) -> int | None:
            return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

        protocol = self.settings.protocol
        if protocol == "ollama":
            return Usage(count(data.get("prompt_eval_count")), count(data.get("eval_count")))
        usage = data.get("usage")
        if not isinstance(usage, dict):
            return Usage()
        if protocol == "anthropic":
            return Usage(count(usage.get("input_tokens")), count(usage.get("output_tokens")))
        return Usage(count(usage.get("prompt_tokens")), count(usage.get("completion_tokens")))

    def _parse_openai(self, data: dict[str, Any]) -> str:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            # Some gateways (OpenRouter) report upstream errors inside a 200.
            self._raise_embedded_error(data, "no choices in the response")
        choice = choices[0]
        finish = choice.get("finish_reason")
        if finish == "length":
            raise LLMRequestError(self._truncated())
        if finish == "content_filter":
            raise LLMRequestError(f"{self.settings.host} filtered the response (content_filter)")
        if finish == "error" or choice.get("error"):
            # The provider failed mid-answer; what arrived is part of the page.
            raise LLMRequestError(f"{self.settings.host}: the provider failed before finishing the page")
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):  # multi-part content
            content = "".join(p.get("text") or "" for p in content if isinstance(p, dict))
        if content is None:
            refusal = message.get("refusal") if isinstance(message, dict) else None
            if refusal:
                raise LLMRequestError(f"model refused: {str(refusal)[:ERROR_BODY_CHARS]}")
            # Not a blank page (the prompt asks for a sentinel for that): treating
            # a missing answer as "" would mark the document done with no text.
            raise LLMRequestError(f"{self.settings.host}: the answer has no text (finish_reason={finish!r})")
        if not isinstance(content, str):
            raise LLMRequestError("unexpected response content type")
        return content

    def _parse_ollama(self, data: dict[str, Any]) -> str:
        if data.get("error"):
            raise LLMRequestError(f"{self.settings.host}: {str(data['error'])[:ERROR_BODY_CHARS]}")
        if data.get("done_reason") == "length":
            raise LLMRequestError(self._truncated())
        message = data.get("message")
        if not isinstance(message, dict):
            self._raise_embedded_error(data, "no message in the response")
        if data.get("done") is False:
            raise LLMRequestError(f"{self.settings.host}: the answer is incomplete (done=false)")
        content = message.get("content")
        if content is None:
            raise LLMRequestError(f"{self.settings.host}: no message content in the response")
        if not isinstance(content, str):
            raise LLMRequestError("unexpected response content type")
        return content

    def _parse_anthropic(self, data: dict[str, Any]) -> str:
        stop = data.get("stop_reason")
        if stop == "max_tokens":
            raise LLMRequestError(self._truncated())
        if stop == "model_context_window_exceeded":
            raise LLMRequestError("the model's answer was cut off by its context window")
        if stop == "refusal":
            raise LLMRequestError("model refused to transcribe the page (stop_reason=refusal)")
        blocks = data.get("content")
        if not isinstance(blocks, list):
            self._raise_embedded_error(data, "no content in the response")
        raw = [b.get("text") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        texts = [t for t in raw if isinstance(t, str)]
        if not texts or len(texts) != len(raw):
            # No text block at all is a missing answer, not a blank page.
            raise LLMRequestError(f"{self.settings.host}: the answer has no text (stop_reason={stop!r})")
        return "".join(texts)

    def _raise_embedded_error(self, data: dict[str, Any], missing: str) -> NoReturn:
        """Raise for a 200 whose body has no answer.

        An ``error`` in the body is the provider failing this request (OpenRouter
        relays upstream errors that way): a per-page LLMRequestError. No error
        and no answer means the URL serves some other API (wrong provider or
        base URL), which would fail every page the same way: LLMUnavailableError,
        so the documents stay queued instead of all being error-tagged.
        """
        err = data.get("error")
        detail = err.get("message") if isinstance(err, dict) else err
        if detail:
            raise LLMRequestError(f"{self.settings.host}: {str(detail)[:ERROR_BODY_CHARS]}")
        raise LLMUnavailableError(
            f"{self.settings.host}: {missing}; is AI_OCR_PROVIDER right for this AI_OCR_BASE_URL? "
            f"(response keys: {', '.join(sorted(map(str, data))[:10]) or 'none'})"
        )

    def _truncated(self) -> str:
        return (
            f"the model's answer was cut off at AI_OCR_MAX_TOKENS={self.settings.max_tokens}; "
            "raise it (a dense page needs more) rather than keep a partial transcription"
        )
