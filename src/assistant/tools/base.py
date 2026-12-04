"""Base Tool protocol for voice-triggered assistant actions."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Tool(Protocol):
    """Protocol implemented by all assistant command tools."""

    name: str

    def run(self, args: str = "") -> str:
        """Execute the tool and return a short spoken response (< 15 words)."""
        ...
