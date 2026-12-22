"""Which tags queue a document, from the settings alone (no API calls)."""

from __future__ import annotations

from worker.configuration import Config


# PIL modes holding more than 8 bits per channel; scaled down to 8-bit "L".
def ai_enabled() -> bool:
    """AI OCR is on when AI_OCR_PROVIDER is set."""
    return bool(Config.AI_OCR_PROVIDER)


def ai_tag_name() -> str | None:
    """The tag that routes a document to the vision LLM, or None when AI OCR is off.

    Every AI-related branch keys off this, so with AI OCR off the worker
    behaves exactly as before.
    """
    return Config.PAPERLESS_AI_INPUT_TAG if ai_enabled() else None


def parse_ai_tag_models(raw: str) -> dict[str, str]:
    """Parse AI_OCR_TAG_MODELS ("tag=model, tag=model") into {tag name: model}.

    Tag names must be unique case-insensitively (paperless matches names with
    ``name__iexact``). Raises ValueError describing the bad entry.
    """
    mapping: dict[str, str] = {}
    seen: set[str] = set()
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        tag, sep, model = entry.partition("=")
        tag, model = tag.strip(), model.strip()
        if not sep or not tag or not model:
            raise ValueError(f"AI_OCR_TAG_MODELS entry {entry!r} must look like 'tag=model'.")
        if tag.lower() in seen:
            raise ValueError(f"AI_OCR_TAG_MODELS lists tag {tag!r} more than once.")
        seen.add(tag.lower())
        mapping[tag] = model
    return mapping


def ai_tag_models() -> dict[str, str]:
    """Routed AI tag -> model name (empty when AI OCR is off or none are set)."""
    return parse_ai_tag_models(Config.AI_OCR_TAG_MODELS) if ai_enabled() else {}


def ai_tag_names() -> list[str]:
    """Every tag that sends a document to the LLM: the AI tag, then the routed ones."""
    base = ai_tag_name()
    return [base, *ai_tag_models()] if base else []


def input_tag_names() -> list[str | None]:
    """Tags that queue a document: the input tag, plus the AI tags when AI OCR is on."""
    return [Config.PAPERLESS_INPUT_TAG, *ai_tag_names()]


def low_confidence_enabled() -> bool:
    return ai_enabled() and Config.AI_OCR_LOW_CONFIDENCE > 0
