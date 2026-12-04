"""Platform abstraction protocols and shared cross-platform helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Protocol, runtime_checkable

from PIL import Image
from platformdirs import user_cache_dir, user_data_dir

APP_NAME = "voice-assistant"


@runtime_checkable
class AudioPlayer(Protocol):
    """Protocol for playing WAV audio bytes through the system speaker."""

    def play_wav_bytes(self, wav_bytes: bytes) -> None:
        """Play in-memory WAV bytes synchronously."""
        ...


@runtime_checkable
class AppLauncher(Protocol):
    """Protocol for launching desktop applications by logical name."""

    def launch(self, app_key: str) -> bool:
        """Launch an application (e.g., 'chrome', 'editor', 'files')."""
        ...


@runtime_checkable
class ScreenGrabber(Protocol):
    """Protocol for capturing the primary display."""

    def grab_screen(self) -> Image.Image:
        """Capture and return the primary screen as a PIL Image."""
        ...


@runtime_checkable
class Paths(Protocol):
    """Protocol for OS-appropriate application data and cache directories."""

    def data_dir(self) -> Path:
        """Return the writable application data directory."""
        ...

    def cache_dir(self) -> Path:
        """Return the writable application cache directory."""
        ...


def play_wav_via_sounddevice(wav_bytes: bytes) -> None:
    """Fallback WAV playback using soundfile and sounddevice."""
    import sounddevice as sd
    import soundfile as sf

    data, samplerate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    sd.play(data, samplerate)
    sd.wait()


def grab_screen_via_mss() -> Image.Image:
    """Capture the primary monitor using mss and return an RGB PIL Image."""
    import mss

    with mss.mss() as sct:
        monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        shot = sct.grab(monitor)
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


class MssScreenGrabber:
    """Cross-platform ScreenGrabber backed by mss."""

    def grab_screen(self) -> Image.Image:
        """Capture the primary screen."""
        return grab_screen_via_mss()


class PlatformPaths:
    """OS-appropriate data and cache directories via platformdirs."""

    def data_dir(self) -> Path:
        """Return and ensure the user data directory."""
        path = Path(user_data_dir(APP_NAME))
        path.mkdir(parents=True, exist_ok=True)
        return path

    def cache_dir(self) -> Path:
        """Return and ensure the user cache directory."""
        path = Path(user_cache_dir(APP_NAME))
        path.mkdir(parents=True, exist_ok=True)
        return path
