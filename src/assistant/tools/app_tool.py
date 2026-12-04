"""Desktop application launcher tools."""

from __future__ import annotations

from assistant.platform.base import AppLauncher
from assistant.platform.factory import get_app_launcher


class ChromeTool:
    """Open Google Chrome (or platform browser fallback)."""

    name = "open_chrome"

    def __init__(self, launcher: AppLauncher | None = None) -> None:
        self._launcher = launcher or get_app_launcher()

    def run(self, args: str = "") -> str:
        """Launch the browser and return a short confirmation."""
        if self._launcher.launch("chrome"):
            return "Opening Chrome"
        return "Could not open Chrome"


class EditorTool:
    """Open the platform text editor."""

    name = "open_editor"

    def __init__(self, launcher: AppLauncher | None = None) -> None:
        self._launcher = launcher or get_app_launcher()

    def run(self, args: str = "") -> str:
        """Launch the text editor and return a short confirmation."""
        if self._launcher.launch("editor"):
            return "Opening text editor"
        return "Could not open editor"
