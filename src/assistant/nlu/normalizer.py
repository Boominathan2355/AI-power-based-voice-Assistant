"""Text normalization and Thanglish-to-English token mapping."""

from __future__ import annotations

import re

THANGLISH_MAP: dict[str, str] = {
    "naalai": "tomorrow",
    "neram": "time",
    "mani": "time",
    "pannu": "do",
    "sollu": "tell",
    "eppo": "when",
    "enna": "what",
    "irukku": "is there",
    "thedi": "date",
    "innaiku": "today",
    "thira": "open",
    "kattunga": "show",
}

TAMIL_TOKEN_MAP: dict[str, str] = {
    "என்ன": "what",
}

_STRIP_PUNCT_RE = re.compile(r"^[.,!?;:'\"()\-_]+|[.,!?;:'\"()\-_]+$")


def normalize(text: str) -> str:
    """Lowercase text, strip boundary punctuation, and map Thanglish/Tamil helper tokens."""
    if not text:
        return ""
    tokens: list[str] = []
    for raw_token in text.lower().split():
        cleaned = _STRIP_PUNCT_RE.sub("", raw_token)
        if not cleaned:
            continue
        mapped = THANGLISH_MAP.get(cleaned) or TAMIL_TOKEN_MAP.get(cleaned, cleaned)
        tokens.append(mapped)
    return " ".join(tokens)
