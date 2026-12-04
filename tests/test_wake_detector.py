"""Unit tests for WakeWordDetector using fake ASR and recorder."""

from __future__ import annotations

import numpy as np

from assistant.wake.detector import WakeWordDetector


class _FakeASR:
    def __init__(self, transcripts: list[str]) -> None:
        self._transcripts = list(transcripts)
        self.calls = 0

    def transcribe_array(self, audio: np.ndarray, sample_rate: int = 16000) -> tuple[str, str]:
        self.calls += 1
        text = self._transcripts.pop(0) if self._transcripts else ""
        return text, "en"


class _FakeRecorder:
    def __init__(self) -> None:
        self.windows_captured = 0

    def capture_window(self, ms: int) -> np.ndarray:
        self.windows_captured += 1
        return np.zeros(1600, dtype=np.int16)


def test_matches_text_case_insensitive() -> None:
    """Wake phrase matching is case-insensitive and substring-based."""
    asr = _FakeASR([])
    detector = WakeWordDetector(asr=asr, wake_words=("assistant", "hey assistant"))
    assert detector.matches_text("Hey Assistant, what time is it") is True
    assert detector.matches_text("ASSISTANT") is True
    assert detector.matches_text("hello world") is False
    assert detector.matches_text("") is False


def test_wait_for_wake_drops_non_matching_windows() -> None:
    """wait_for_wake drops non-matching windows and returns True on match."""
    asr = _FakeASR(["", "random noise", "okay hey assistant"])
    recorder = _FakeRecorder()
    detector = WakeWordDetector(
        asr=asr,
        wake_words=("assistant", "hey assistant"),
        window_ms=1500,
        recorder=recorder,
    )

    assert detector.wait_for_wake() is True
    assert recorder.windows_captured == 3
    assert asr.calls == 3
