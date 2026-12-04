"""Main voice-first execution loop."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import structlog

from assistant.audio.player import SpeakerPlayer
from assistant.brain.llm_brain import BrainProtocol
from assistant.nlu.matcher import CommandMatcher
from assistant.wake.detector import WakeWordDetector

logger = structlog.get_logger(__name__)
UNMATCHED_REPLY = "Sorry, I did not catch that"


class RecorderProtocol(Protocol):
    """Minimal recorder interface used by Engine."""

    def record_until_silence(self, out_path: Path) -> Path:
        """Record speech until silence and return the WAV path."""
        ...


class ASRProtocol(Protocol):
    """Minimal ASR interface used by Engine."""

    def transcribe_file(self, path: Path) -> tuple[str, str]:
        """Transcribe a WAV file to (text, language)."""
        ...


class TTSProtocol(Protocol):
    """Minimal TTS interface used by Engine."""

    def synthesize_wav_bytes(self, text: str) -> bytes:
        """Synthesize text into WAV bytes."""
        ...


ClassifierFn = Callable[[str], tuple[str, str] | None]


def resolve_reply(
    text: str,
    matcher: CommandMatcher,
    *,
    brain: BrainProtocol | None = None,
    classifier: ClassifierFn | None = None,
) -> tuple[str, str]:
    """Resolve an utterance using rules first, falling back to the AI brain."""
    if not text.strip():
        return "unmatched", UNMATCHED_REPLY

    if classifier is not None:
        try:
            classified = classifier(text)
            if classified is not None:
                return classified
        except Exception as exc:
            logger.warning("classifier_failed_falling_back_to_regex", error=str(exc))

    matched = matcher.match(text)
    if matched is not None:
        return matched

    if brain is not None:
        try:
            reply = brain.generate(text)
            if reply:
                return "ai_brain", reply
        except Exception as exc:
            logger.warning("ai_brain_failed", error=str(exc))

    return "unmatched", UNMATCHED_REPLY


class Engine:
    """Orchestrates wake detection, VAD recording, ASR, rule matching, and TTS."""

    def __init__(
        self,
        recorder: RecorderProtocol,
        asr: ASRProtocol,
        tts: TTSProtocol,
        matcher: CommandMatcher,
        wake_detector: WakeWordDetector,
        player: SpeakerPlayer | None = None,
        classifier: ClassifierFn | None = None,
        brain: BrainProtocol | None = None,
    ) -> None:
        self._recorder = recorder
        self._asr = asr
        self._tts = tts
        self._matcher = matcher
        self._wake_detector = wake_detector
        self._player = player or SpeakerPlayer()
        self._classifier = classifier
        self._brain = brain

    def speak(self, text: str) -> float:
        """Synthesize and play a short phrase, returning total TTS+playback ms."""
        t0 = time.perf_counter()
        wav_bytes = self._tts.synthesize_wav_bytes(text)
        self._player.play_wav_bytes(wav_bytes)
        return (time.perf_counter() - t0) * 1000.0

    def _classify_or_match(self, text: str) -> tuple[str, str]:
        return resolve_reply(
            text,
            self._matcher,
            brain=self._brain,
            classifier=self._classifier,
        )

    def run_once(self) -> None:
        """Execute a single wake -> listen -> match -> speak turn."""
        t_wake0 = time.perf_counter()
        self._wake_detector.wait_for_wake()
        wake_ms = (time.perf_counter() - t_wake0) * 1000.0

        self.speak("Yes?")

        with tempfile.TemporaryDirectory(prefix="assistant_turn_") as tmp_dir:
            tmp_wav = Path(tmp_dir) / "command.wav"

            t_rec0 = time.perf_counter()
            self._recorder.record_until_silence(tmp_wav)
            record_ms = (time.perf_counter() - t_rec0) * 1000.0

            t_asr0 = time.perf_counter()
            text, lang = self._asr.transcribe_file(tmp_wav)
            asr_ms = (time.perf_counter() - t_asr0) * 1000.0

        t_match0 = time.perf_counter()
        cmd_name, reply = self._classify_or_match(text)
        match_ms = (time.perf_counter() - t_match0) * 1000.0

        tts_ms = self.speak(reply)

        logger.info(
            "turn_completed",
            command=cmd_name,
            language=lang,
            transcript=text,
            wake_ms=round(wake_ms, 1),
            record_ms=round(record_ms, 1),
            asr_ms=round(asr_ms, 1),
            match_ms=round(match_ms, 1),
            tts_ms=round(tts_ms, 1),
        )

    def run_forever(self) -> None:
        """Run the voice assistant loop until interrupted."""
        while True:
            try:
                self.run_once()
            except KeyboardInterrupt:
                logger.info("assistant_stopping")
                try:
                    self.speak("Goodbye")
                except Exception as exc:
                    logger.warning("goodbye_tts_failed", error=str(exc))
                return
            except Exception as exc:
                logger.exception("turn_error", error=str(exc))
