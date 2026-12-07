"""Unit tests for rule-based regex CommandMatcher."""

from __future__ import annotations

import re
from pathlib import Path

from assistant.nlu.matcher import Command, CommandMatcher, load_command_patterns


def _build_test_matcher() -> CommandMatcher:
    commands = [
        Command(
            name="time",
            patterns=(
                re.compile(
                    r"(?:\b(?:what(?:'s|\s+is)?\s+(?:the\s+)?time|current\s+time|tell\s+(?:me\s+)?(?:the\s+)?time|time\s+tell|neram)\b|^\s*time\s*$|(?:^|(?<=\s))மணி(?=\s|$|[.,!?;:]))",
                    re.IGNORECASE,
                ),
            ),
            handler=lambda _text: "It is 10:00 AM",
        ),
        Command(
            name="date",
            patterns=(
                re.compile(
                    r"(?:\b(?:today(?:'s)?\s+date|today\s+date|what(?:'s|\s+is)?\s+(?:the\s+)?date|current\s+date|thedi)\b|^\s*(?:date|today)\s*$|(?:^|(?<=\s))தேதி(?=\s|$|[.,!?;:]))",
                    re.IGNORECASE,
                ),
            ),
            handler=lambda _text: "Today is Thursday",
        ),
        Command(
            name="open_chrome",
            patterns=(
                re.compile(
                    r"(?:\bopen\s+(?:google\s+)?chrome\b|^\s*chrome\s*$|(?:^|(?<=\s))குரோம்(?=\s|$|[.,!?;:]))",
                    re.IGNORECASE,
                ),
            ),
            handler=lambda _text: "Opening Chrome",
        ),
        Command(
            name="open_editor",
            patterns=(
                re.compile(
                    r"\b(?:open\s+(?:notepad|text\s+editor|editor)|launch\s+(?:notepad|editor))\b|^\s*notepad\s*$",
                    re.IGNORECASE,
                ),
            ),
            handler=lambda _text: "Opening text editor",
        ),
        Command(
            name="system_status",
            patterns=(
                re.compile(
                    r"\b(?:system\s+status|check\s+(?:system|cpu|ram)|(?:cpu|ram|disk|battery)\s+(?:usage|status))\b|^\s*(?:system\s+status|status)\s*$",
                    re.IGNORECASE,
                ),
            ),
            handler=lambda _text: "CPU 10 percent",
        ),
        Command(
            name="ocr_screen",
            patterns=(
                re.compile(
                    r"\b(?:read\s+(?:the\s+)?screen|screen\s+text|what.?s\s+on\s+(?:the\s+)?screen)\b",
                    re.IGNORECASE,
                ),
            ),
            handler=lambda _text: "Hello world",
        ),
    ]
    return CommandMatcher(commands)


def test_matcher_english_commands() -> None:
    """English phrases match their expected commands."""
    matcher = _build_test_matcher()
    assert matcher.match("What time is it?") == ("time", "It is 10:00 AM")
    assert matcher.match("What is today's date") == ("date", "Today is Thursday")
    assert matcher.match("Open Chrome please") == ("open_chrome", "Opening Chrome")
    assert matcher.match("Open notepad") == ("open_editor", "Opening text editor")
    assert matcher.match("Check system status") == ("system_status", "CPU 10 percent")
    assert matcher.match("Read screen") == ("ocr_screen", "Hello world")


def test_matcher_thanglish_and_tamil() -> None:
    """Thanglish and Tamil script utterances match after normalization."""
    matcher = _build_test_matcher()
    assert matcher.match("Neram sollu") == ("time", "It is 10:00 AM")
    assert matcher.match("மணி") == ("time", "It is 10:00 AM")
    assert matcher.match("தேதி") == ("date", "Today is Thursday")
    assert matcher.match("குரோம்") == ("open_chrome", "Opening Chrome")


def test_matcher_returns_none_for_unknown() -> None:
    """Unmatched or empty utterances return None."""
    matcher = _build_test_matcher()
    assert matcher.match("") is None
    assert matcher.match("play some jazz music") is None


def test_load_command_patterns_from_yaml() -> None:
    """Patterns load cleanly from config/commands.yaml."""
    yaml_path = Path("config/commands.yaml")
    patterns = load_command_patterns(yaml_path)
    assert "time" in patterns
    assert "ocr_screen" in patterns
