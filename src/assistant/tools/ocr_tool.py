"""Screen OCR tool using the platform ScreenGrabber and pytesseract."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytesseract
import structlog

from assistant.platform.base import ScreenGrabber
from assistant.platform.factory import get_screen_grabber

logger = structlog.get_logger(__name__)

_WINDOWS_TESSERACT_PATHS: tuple[Path, ...] = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


def _configure_tesseract(tesseract_cmd: str | None = None) -> bool:
    """Locate and configure the Tesseract executable path."""
    if tesseract_cmd:
        cmd_path = Path(tesseract_cmd)
        if cmd_path.exists():
            pytesseract.pytesseract.tesseract_cmd = str(cmd_path)
            return True

    which_path = shutil.which("tesseract")
    if which_path:
        pytesseract.pytesseract.tesseract_cmd = which_path
        return True

    for candidate in _WINDOWS_TESSERACT_PATHS:
        if candidate.exists():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            return True

    return False


class OcrScreenTool:
    """Capture the primary screen and read visible text with Tesseract."""

    name = "ocr_screen"

    def __init__(
        self,
        grabber: ScreenGrabber | None = None,
        tesseract_cmd: str | None = None,
    ) -> None:
        self._grabber = grabber or get_screen_grabber()
        self._tesseract_cmd = tesseract_cmd

    def run(self, args: str = "") -> str:
        """Grab screen, run fast OCR, and return a short spoken summary."""
        if not _configure_tesseract(self._tesseract_cmd):
            return "Tesseract OCR is not installed"

        try:
            image = self._grabber.grab_screen()
            raw_text = pytesseract.image_to_string(image, config="--psm 6 --oem 3", timeout=10)
        except Exception as exc:
            logger.warning("ocr_screen_failed", error=str(exc))
            return "Could not read the screen"

        words = raw_text.split()
        if not words:
            return "No text found on screen"
        if len(words) > 12:
            return " ".join(words[:12])
        return " ".join(words)
