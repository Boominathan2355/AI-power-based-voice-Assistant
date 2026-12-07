"""Wake-word detection using rolling audio windows and the shared ASR singleton."""

from __future__ import annotations

import re
from typing import Protocol

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class ASRTranscriber(Protocol):
    """Minimal ASR interface required by WakeWordDetector."""

    def transcribe_array(self, audio: np.ndarray, sample_rate: int = 16000) -> tuple[str, str]:
        """Transcribe an audio array to (text, language)."""
        ...


ASRTransriber = ASRTranscriber


class WindowRecorder(Protocol):
    """Minimal recorder interface required by WakeWordDetector."""

    def capture_window(self, ms: int) -> np.ndarray:
        """Capture a fixed-duration audio window."""
        ...


class WakeWordDetector:
    """Continuously listens on short rolling windows for a configured wake phrase."""

    def __init__(
        self,
        asr: ASRTranscriber,
        wake_words: tuple[str, ...],
        window_ms: int = 1500,
        recorder: WindowRecorder | None = None,
    ) -> None:
        self._asr = asr
        self._wake_words = tuple(w.strip().lower() for w in wake_words if w.strip())
        self._wake_patterns = tuple(
            re.compile(rf"(?<!\w){re.escape(w)}(?!\w)") for w in self._wake_words
        )
        self._window_ms = window_ms
        self._recorder = recorder

    def matches_text(self, text: str) -> bool:
        """Return True if any configured wake word appears in the lowercased text."""
        lowered = text.lower().strip()
        if not lowered:
            return False
        return any(pat.search(lowered) is not None for pat in self._wake_patterns)

    def wait_for_wake(self) -> bool:
        """Block until a wake phrase is detected in a rolling audio window."""
        if self._recorder is None:
            raise RuntimeError("WakeWordDetector requires a recorder to call wait_for_wake()")

        dropped_count = 0
        stream_fn = getattr(self._recorder, "stream_wake_windows", None)
        if callable(stream_fn):
            for audio in stream_fn(self._window_ms):
                text, _lang = self._asr.transcribe_array(audio, 16000)
                if self.matches_text(text):
                    logger.info("wake_word_detected", transcript=text)
                    return True
                dropped_count += 1
                if dropped_count % 10 == 0:
                    logger.debug("wake_windows_dropped", count=dropped_count, last_text=text)
            return False

        while True:
            audio = self._recorder.capture_window(self._window_ms)
            text, _lang = self._asr.transcribe_array(audio, 16000)
            if self.matches_text(text):
                logger.info("wake_word_detected", transcript=text)
                return True

            dropped_count += 1
            if dropped_count % 10 == 0:
                logger.debug("wake_windows_dropped", count=dropped_count, last_text=text)
