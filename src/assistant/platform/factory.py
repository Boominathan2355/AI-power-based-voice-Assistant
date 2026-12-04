"""Platform factory dispatching OS-specific implementations via sys.platform."""

from __future__ import annotations

import sys
from functools import lru_cache

from assistant.platform.base import AppLauncher, AudioPlayer, Paths, ScreenGrabber


def _current_os() -> str:
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    raise RuntimeError(f"Unsupported operating system: {sys.platform}")


@lru_cache(maxsize=1)
def get_audio_player() -> AudioPlayer:
    """Return the cached OS-specific AudioPlayer implementation."""
    os_name = _current_os()
    if os_name == "linux":
        from assistant.platform.linux import LinuxAudioPlayer

        return LinuxAudioPlayer()
    if os_name == "windows":
        from assistant.platform.windows import WindowsAudioPlayer

        return WindowsAudioPlayer()
    from assistant.platform.macos import MacOSAudioPlayer

    return MacOSAudioPlayer()


@lru_cache(maxsize=1)
def get_app_launcher() -> AppLauncher:
    """Return the cached OS-specific AppLauncher implementation."""
    os_name = _current_os()
    if os_name == "linux":
        from assistant.platform.linux import LinuxAppLauncher

        return LinuxAppLauncher()
    if os_name == "windows":
        from assistant.platform.windows import WindowsAppLauncher

        return WindowsAppLauncher()
    from assistant.platform.macos import MacOSAppLauncher

    return MacOSAppLauncher()


@lru_cache(maxsize=1)
def get_screen_grabber() -> ScreenGrabber:
    """Return the cached OS-specific ScreenGrabber implementation."""
    os_name = _current_os()
    if os_name == "linux":
        from assistant.platform.linux import LinuxScreenGrabber

        return LinuxScreenGrabber()
    if os_name == "windows":
        from assistant.platform.windows import WindowsScreenGrabber

        return WindowsScreenGrabber()
    from assistant.platform.macos import MacOSScreenGrabber

    return MacOSScreenGrabber()


@lru_cache(maxsize=1)
def get_paths() -> Paths:
    """Return the cached OS-specific Paths implementation."""
    os_name = _current_os()
    if os_name == "linux":
        from assistant.platform.linux import LinuxPaths

        return LinuxPaths()
    if os_name == "windows":
        from assistant.platform.windows import WindowsPaths

        return WindowsPaths()
    from assistant.platform.macos import MacOSPaths

    return MacOSPaths()
