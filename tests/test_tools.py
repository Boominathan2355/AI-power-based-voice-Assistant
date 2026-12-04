"""Unit tests for assistant tools (no audio hardware or models required)."""

from __future__ import annotations

from unittest.mock import patch

from PIL import Image

from assistant.tools.app_tool import ChromeTool, EditorTool
from assistant.tools.ocr_tool import OcrScreenTool
from assistant.tools.system_tool import SystemTool
from assistant.tools.time_tool import DateTool, TimeTool


class _FakeLauncher:
    def __init__(self, succeed: bool = True) -> None:
        self.launched: list[str] = []
        self._succeed = succeed

    def launch(self, app_key: str) -> bool:
        self.launched.append(app_key)
        return self._succeed


class _FakeGrabber:
    def grab_screen(self) -> Image.Image:
        return Image.new("RGB", (64, 64), color=(255, 255, 255))


def test_time_and_date_tools() -> None:
    """TimeTool and DateTool return short, non-empty spoken strings."""
    time_reply = TimeTool().run()
    date_reply = DateTool().run()
    assert time_reply.startswith("It is ")
    assert date_reply.startswith("Today is ")
    assert len(time_reply.split()) < 15
    assert len(date_reply.split()) < 15


def test_app_tools_delegate_to_launcher() -> None:
    """ChromeTool and EditorTool delegate to the injected AppLauncher."""
    launcher = _FakeLauncher(succeed=True)
    assert ChromeTool(launcher=launcher).run() == "Opening Chrome"
    assert EditorTool(launcher=launcher).run() == "Opening text editor"
    assert launcher.launched == ["chrome", "editor"]

    failing_launcher = _FakeLauncher(succeed=False)
    assert ChromeTool(launcher=failing_launcher).run() == "Could not open Chrome"


def test_system_tool_formats_usage() -> None:
    """SystemTool returns a short CPU/RAM/disk summary."""
    reply = SystemTool().run()
    assert "CPU" in reply
    assert "RAM" in reply
    assert "disk" in reply


def test_ocr_screen_tool_with_mock_tesseract() -> None:
    """OcrScreenTool reads text from ScreenGrabber and truncates to 12 words."""
    tool = OcrScreenTool(grabber=_FakeGrabber())
    with (
        patch("assistant.tools.ocr_tool._configure_tesseract", return_value=True),
        patch(
            "assistant.tools.ocr_tool.pytesseract.image_to_string",
            return_value="one two three four five six seven eight nine ten eleven twelve thirteen",
        ),
    ):
        reply = tool.run()
    assert reply == "one two three four five six seven eight nine ten eleven twelve"
