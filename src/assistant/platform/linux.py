"""Linux platform implementations (Ubuntu, Debian, Raspberry Pi OS, etc.)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile

import structlog

from assistant.platform.base import (
    MssScreenGrabber,
    PlatformPaths,
    play_wav_via_sounddevice,
)

logger = structlog.get_logger(__name__)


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
                    subprocess.run([exe, tmp.name], check=True, timeout=30)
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
        """Launch the first available executable for an allowlisted app_key."""
        candidates = self._APP_CANDIDATES.get(app_key)
        if candidates is None:
            return False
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


class LinuxScreenGrabber(MssScreenGrabber):
    """Screen capture on Linux via mss."""


class LinuxPaths(PlatformPaths):
    """XDG-compliant data and cache paths on Linux."""
