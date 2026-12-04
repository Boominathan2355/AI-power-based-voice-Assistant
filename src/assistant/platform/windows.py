"""Windows 10/11 platform implementations."""

from __future__ import annotations

import os
from pathlib import Path

import structlog
from PIL import Image
from platformdirs import user_cache_dir, user_data_dir

from assistant.platform.base import grab_screen_via_mss, play_wav_via_sounddevice

logger = structlog.get_logger(__name__)

_APP_NAME = "voice-assistant"


class WindowsAudioPlayer:
    """Audio playback via winsound.PlaySound with sounddevice fallback."""

    def play_wav_bytes(self, wav_bytes: bytes) -> None:
        """Play WAV bytes synchronously using winsound or sounddevice."""
        try:
            import winsound

            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
            return
        except Exception as exc:
            logger.warning("winsound_failed_using_fallback", error=str(exc))

        play_wav_via_sounddevice(wav_bytes)


class WindowsAppLauncher:
    """Launch desktop applications on Windows using os.startfile."""

    _APP_CANDIDATES: dict[str, tuple[str, ...]] = {
        "chrome": ("chrome.exe", "msedge.exe"),
        "editor": ("notepad.exe",),
        "files": ("explorer.exe",),
    }

    def launch(self, app_key: str) -> bool:
        """Launch the first available Windows application for app_key."""
        candidates = self._APP_CANDIDATES.get(app_key, (app_key,))
        for target in candidates:
            try:
                os.startfile(target)  # type: ignore[attr-defined]
                return True
            except Exception as exc:
                logger.warning("windows_app_launch_failed", target=target, error=str(exc))
        return False


class WindowsScreenGrabber:
    """Screen capture on Windows via mss."""

    def grab_screen(self) -> Image.Image:
        """Capture the primary screen."""
        return grab_screen_via_mss()


class WindowsPaths:
    """AppData-compliant data and cache paths on Windows."""

    def data_dir(self) -> Path:
        """Return and ensure the user data directory."""
        path = Path(user_data_dir(_APP_NAME))
        path.mkdir(parents=True, exist_ok=True)
        return path

    def cache_dir(self) -> Path:
        """Return and ensure the user cache directory."""
        path = Path(user_cache_dir(_APP_NAME))
        path.mkdir(parents=True, exist_ok=True)
        return path
