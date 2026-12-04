"""Linux platform implementations (Ubuntu, Debian, Raspberry Pi OS, etc.)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import structlog
from PIL import Image
from platformdirs import user_cache_dir, user_data_dir

from assistant.platform.base import grab_screen_via_mss, play_wav_via_sounddevice

logger = structlog.get_logger(__name__)

_APP_NAME = "voice-assistant"


class LinuxAudioPlayer:
    """Audio playback via paplay -> pw-play -> aplay -> sounddevice."""

    _CLI_PLAYERS: tuple[str, ...] = ("paplay", "pw-play", "aplay")

    def play_wav_bytes(self, wav_bytes: bytes) -> None:
        """Play WAV bytes using the first available Linux audio tool."""
        for binary in self._CLI_PLAYERS:
            exe = shutil.which(binary)
            if exe is None:
                continue
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                    tmp.write(wav_bytes)
                    tmp.flush()
                    subprocess.run([exe, tmp.name], check=True)
                return
            except Exception as exc:
                logger.warning("linux_audio_cli_failed", binary=binary, error=str(exc))

        play_wav_via_sounddevice(wav_bytes)


class LinuxAppLauncher:
    """Launch desktop applications on Linux."""

    _APP_CANDIDATES: dict[str, tuple[str, ...]] = {
        "chrome": ("google-chrome", "chromium", "chromium-browser"),
        "editor": ("gedit", "kate", "mousepad", "xed"),
        "files": ("nautilus", "dolphin", "thunar"),
    }

    def launch(self, app_key: str) -> bool:
        """Launch the first available executable for app_key."""
        candidates = self._APP_CANDIDATES.get(app_key, (app_key,))
        for binary in candidates:
            exe = shutil.which(binary)
            if exe is None:
                continue
            try:
                subprocess.Popen(
                    [exe],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return True
            except Exception as exc:
                logger.warning("linux_app_launch_failed", binary=binary, error=str(exc))
        return False


class LinuxScreenGrabber:
    """Screen capture on Linux via mss."""

    def grab_screen(self) -> Image.Image:
        """Capture the primary screen."""
        return grab_screen_via_mss()


class LinuxPaths:
    """XDG-compliant data and cache paths on Linux."""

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
