"""Speaker playback wrapper delegating to the OS platform AudioPlayer."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from assistant.platform.base import AudioPlayer
from assistant.platform.factory import get_audio_player


class SpeakerPlayer:
    """High-level audio player delegating to the platform abstraction layer."""

    def __init__(self, platform_player: AudioPlayer | None = None) -> None:
        self._player = platform_player or get_audio_player()

    def play_wav_bytes(self, wav_bytes: bytes) -> None:
        """Play in-memory WAV bytes through the system speaker."""
        if not wav_bytes:
            return
        self._player.play_wav_bytes(wav_bytes)

    def play_array(self, samples: np.ndarray, sample_rate: int) -> None:
        """Encode a numpy audio array as WAV and play it."""
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
        self.play_wav_bytes(buf.getvalue())
