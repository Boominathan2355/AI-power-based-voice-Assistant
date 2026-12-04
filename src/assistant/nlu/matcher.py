"""Rule-based regex command matcher (no LLM)."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from assistant.nlu.normalizer import normalize


@dataclass(frozen=True, slots=True)
class Command:
    """A voice command definition with compiled regex patterns and a handler."""

    name: str
    patterns: tuple[re.Pattern[str], ...]
    handler: Callable[[str], str]


class CommandMatcher:
    """Matches normalized utterances against ordered regex commands."""

    def __init__(self, commands: Sequence[Command]) -> None:
        self._commands = tuple(commands)

    def match(self, raw_text: str) -> tuple[str, str] | None:
        """Normalize raw_text and return (command_name, reply) for the first match."""
        normalized = normalize(raw_text)
        if not normalized:
            return None

        for cmd in self._commands:
            for pattern in cmd.patterns:
                if pattern.search(normalized):
                    return cmd.name, cmd.handler(normalized)
        return None


def load_command_patterns(yaml_path: Path) -> dict[str, tuple[str, ...]]:
    """Load command regex pattern strings from a YAML configuration file."""
    if not yaml_path.exists():
        return {}
    raw_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        return {}
    commands_section = raw_data.get("commands")
    if not isinstance(commands_section, dict):
        return {}

    parsed: dict[str, tuple[str, ...]] = {}
    for name, entry in commands_section.items():
        if isinstance(entry, dict) and isinstance(entry.get("patterns"), list):
            patterns = tuple(str(p) for p in entry["patterns"] if p)
            if patterns:
                parsed[str(name)] = patterns
    return parsed
