"""macOS platform implementations."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import structlog
from PIL import Image
from platformdirs import user_cache_dir, user_data_dir

from assistant.platform.base import grab_screen_via_mss, play_wav_via_sounddevice

logger = structlog.get_logger(__name__)

_APP_NAME = "voice-assistant"


class MacOSAudioPlayer:
    """Audio playback via afplay with sounddevice fallback."""

    def play_wav_bytes(self, wav_bytes: bytes) -> None:
        """Play WAV bytes synchronously using afplay or sounddevice."""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                tmp.write(wav_bytes)
                tmp.flush()
                subprocess.run(["afplay", tmp.name], check=True)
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
        """Launch the first available macOS application for app_key."""
        candidates = self._APP_CANDIDATES.get(app_key, (app_key,))
        for app_name in candidates:
            try:
                result = subprocess.run(
                    ["open", "-a", app_name],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if result.returncode == 0:
                    return True
            except Exception as exc:
                logger.warning("macos_app_launch_failed", app=app_name, error=str(exc))
        return False


class MacOSScreenGrabber:
    """Screen capture on macOS via mss (requires Screen Recording permission)."""

    def grab_screen(self) -> Image.Image:
        """Capture the primary screen."""
        return grab_screen_via_mss()


class MacOSPaths:
    """Library/Application Support data and cache paths on macOS."""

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
