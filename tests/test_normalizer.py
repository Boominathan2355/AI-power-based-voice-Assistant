"""Unit tests for text normalization and Thanglish mapping."""

from __future__ import annotations

from assistant.nlu.normalizer import THANGLISH_MAP, normalize


def test_normalize_empty_and_whitespace() -> None:
    """Empty or whitespace-only input normalizes to an empty string."""
    assert normalize("") == ""
    assert normalize("   \t\n  ") == ""


def test_normalize_lowercases_and_strips_punctuation() -> None:
    """Punctuation at token boundaries is stripped and text is lowercased."""
    assert normalize("What TIME, is it?!") == "what time is it"
    assert normalize("Open Chrome...") == "open chrome"


def test_normalize_substitutes_thanglish_tokens() -> None:
    """Known Thanglish words are mapped to English equivalents."""
    assert "neram" in THANGLISH_MAP
    assert normalize("Neram sollu!") == "time tell"
    assert normalize("Innaiku thedi enna?") == "today date what"
    assert normalize("Naalai eppo?") == "tomorrow when"


def test_normalize_preserves_tamil_script() -> None:
    """Tamil Unicode characters and vowel signs are preserved intact."""
    assert normalize("மணி என்ன?") == "மணி what"
    assert normalize("இன்று தேதி") == "இன்று தேதி"
    assert normalize("குரோம்") == "குரோம்"
