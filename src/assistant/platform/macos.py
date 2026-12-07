"""macOS platform implementations."""

from __future__ import annotations

import subprocess
import tempfile

import structlog

from assistant.platform.base import (
    MssScreenGrabber,
    PlatformPaths,
    play_wav_via_sounddevice,
)

logger = structlog.get_logger(__name__)


class MacOSAudioPlayer:
    """Audio playback via afplay with sounddevice fallback."""

    def play_wav_bytes(self, wav_bytes: bytes) -> None:
        """Play WAV bytes synchronously using afplay or sounddevice."""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                tmp.write(wav_bytes)
                tmp.flush()
                subprocess.run(["afplay", tmp.name], check=True, timeout=30)
            return
        except Exception as exc:
            logger.warning("afplay_failed_using_fallback", error=str(exc))

        play_wav_via_sounddevice(wav_bytes)


class MacOSAppLauncher:
    """Launch desktop applications on macOS using 'open -a'."""

    _APP_CANDIDATES: dict[str, tuple[str, ...]] = {
        "chrome": ("Google Chrome", "Safari"),
        "editor": ("TextEdit",),
        "files": ("Finder",),
    }

    def launch(self, app_key: str) -> bool:
        """Launch the first available macOS application for an allowlisted app_key."""
        candidates = self._APP_CANDIDATES.get(app_key)
        if candidates is None:
            return False
        for app_name in candidates:
            try:
                result = subprocess.run(
                    ["open", "-a", app_name],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
                if result.returncode == 0:
                    return True
            except Exception as exc:
                logger.warning("macos_app_launch_failed", app=app_name, error=str(exc))
        return False


class MacOSScreenGrabber(MssScreenGrabber):
    """Screen capture on macOS via mss (requires Screen Recording permission)."""


class MacOSPaths(PlatformPaths):
    """Library/Application Support data and cache paths on macOS."""
