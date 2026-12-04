"""Unit tests for rule-based regex CommandMatcher."""

from __future__ import annotations

import re
from pathlib import Path

from assistant.nlu.matcher import Command, CommandMatcher, load_command_patterns


def _build_test_matcher() -> CommandMatcher:
    commands = [
        Command(
            name="time",
            patterns=(re.compile(r"\b(time|what time|neram|மணி)\b", re.IGNORECASE),),
            handler=lambda _text: "It is 10:00 AM",
        ),
        Command(
            name="date",
            patterns=(re.compile(r"\b(date|today|தேதி)\b", re.IGNORECASE),),
            handler=lambda _text: "Today is Thursday",
        ),
        Command(
            name="open_chrome",
            patterns=(re.compile(r"\b(open\s+chrome|chrome|குரோம்)\b", re.IGNORECASE),),
            handler=lambda _text: "Opening Chrome",
        ),
        Command(
            name="open_editor",
            patterns=(re.compile(r"\b(open\s+(notepad|editor)|notepad)\b", re.IGNORECASE),),
            handler=lambda _text: "Opening text editor",
        ),
        Command(
            name="system_status",
            patterns=(re.compile(r"\b(system|status|cpu|ram)\b", re.IGNORECASE),),
            handler=lambda _text: "CPU 10 percent",
        ),
        Command(
            name="ocr_screen",
            patterns=(
                re.compile(
                    r"\b(read\s+screen|screen\s+text|what.?s\s+on\s+screen)\b",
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
