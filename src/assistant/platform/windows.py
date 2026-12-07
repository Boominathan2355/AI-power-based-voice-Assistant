"""Windows 10/11 platform implementations."""

from __future__ import annotations

import os

import structlog

from assistant.platform.base import (
    MssScreenGrabber,
    PlatformPaths,
    play_wav_via_sounddevice,
)

logger = structlog.get_logger(__name__)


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
        """Launch the first available Windows application for an allowlisted app_key."""
        candidates = self._APP_CANDIDATES.get(app_key)
        if candidates is None:
            return False
        startfile = getattr(os, "startfile", None)
        if startfile is None:
            return False
        for target in candidates:
            try:
                startfile(target)
                return True
            except Exception as exc:
                logger.warning("windows_app_launch_failed", target=target, error=str(exc))
        return False


class WindowsScreenGrabber(MssScreenGrabber):
    """Screen capture on Windows via mss."""


class WindowsPaths(PlatformPaths):
    """AppData-compliant data and cache paths on Windows."""
