"""Main voice-first execution loop."""

from __future__ import annotations

import concurrent.futures
import contextlib
import inspect
import tempfile
import threading
import time
import uuid
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

import structlog

from assistant.audio.player import SpeakerPlayer
from assistant.brain.llm_brain import BrainProtocol
from assistant.nlu.matcher import CommandMatcher
from assistant.storage.db import AssistantDB
from assistant.tools.action_router import ActionRouter
from assistant.wake.detector import WakeWordDetector

logger = structlog.get_logger(__name__)

LanguageMode = Literal["auto", "english", "tamil", "thanglish"]
_VALID_LANGUAGE_MODES = frozenset({"auto", "english", "tamil", "thanglish"})

_LOCALIZED_PHRASES: dict[str, tuple[str, str, str]] = {
    "tamil": ("சொல்லுங்கள்", "நன்றி", "புரியவில்லை"),
    "thanglish": ("Sollunga", "Poitu varen", "Puriyala"),
    "english": ("Yes?", "Goodbye", "I didn't catch that."),
    "auto": ("Yes?", "Goodbye", "I didn't catch that."),
}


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


@dataclass(frozen=True)
class TurnOutcome:
    """Structured outcome returned by Engine.run_once()."""

    turn_id: str
    command: str
    reply: str
    language: str
    transcript_chars: int
    reply_chars: int
    wake_ms: float
    ack_ms: float
    record_ms: float
    asr_ms: float
    classify_ms: float
    tts_ms: float


def _supports_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == kwarg_name or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


_T = TypeVar("_T")


def _run_with_timeout(fn: Callable[[], _T], timeout_s: float | None) -> _T:
    if timeout_s is None or timeout_s <= 0:
        return fn()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_s)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


@dataclass(frozen=True)
class EngineOptions:
    """Optional runtime tuning parameters for Engine."""

    session_id: str = "desktop-default"
    step_timeout_s: float | None = 30.0
    wake_cooldown_s: float = 0.0


class Engine:
    """Orchestrates wake detection, VAD recording, ASR, routing, and TTS."""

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
        db: AssistantDB | None = None,
        router: ActionRouter | None = None,
        language_mode: LanguageMode | str = "auto",
        stop_event: threading.Event | None = None,
        options: EngineOptions | None = None,
    ) -> None:
        clean_mode = str(language_mode).strip().lower()
        if clean_mode not in _VALID_LANGUAGE_MODES:
            raise ValueError(f"Unsupported language_mode: {language_mode}")
        opts = options or EngineOptions()
        self._recorder = recorder
        self._asr = asr
        self._tts = tts
        self._matcher = matcher
        self._wake_detector = wake_detector
        self._player = player or SpeakerPlayer()
        self._classifier = classifier
        self._brain = brain
        self._db = db
        self._language_mode = clean_mode
        self._session_id = opts.session_id
        self._custom_stop_event = stop_event is not None
        self._stop_event = stop_event or threading.Event()
        self._step_timeout_s = opts.step_timeout_s
        self._wake_cooldown_s = max(0.0, opts.wake_cooldown_s)
        self._last_turn_end_ts = 0.0
        self._asr_accepts_lang = _supports_kwarg(asr.transcribe_file, "language_mode")
        self._router = router or ActionRouter(matcher, db=db, brain=brain)

    def stop(self) -> None:
        """Signal run_forever() to exit cleanly."""
        self._stop_event.set()

    def speak(self, text: str) -> float:
        """Synthesize and play a short phrase, returning total TTS+playback ms."""
        t0 = time.perf_counter()
        wav_bytes = _run_with_timeout(
            lambda: self._tts.synthesize_wav_bytes(text),
            self._step_timeout_s,
        )
        self._player.play_wav_bytes(wav_bytes)
        return (time.perf_counter() - t0) * 1000.0

    def _speak_safe(self, text: str, *, turn_id: str) -> float:
        if not text.strip():
            return 0.0
        try:
            return self.speak(text)
        except Exception as exc:
            logger.warning("tts_speak_failed", turn_id=turn_id, error=str(exc))
            return 0.0

    def _transcribe_wav(self, wav_path: Path) -> tuple[str, str]:
        if self._language_mode != "auto" and self._asr_accepts_lang:
            return _run_with_timeout(
                lambda: self._asr.transcribe_file(  # type: ignore[call-arg]
                    wav_path,
                    language_mode=self._language_mode,
                ),
                self._step_timeout_s,
            )
        return _run_with_timeout(
            lambda: self._asr.transcribe_file(wav_path),
            self._step_timeout_s,
        )

    def _classify_or_match(self, text: str) -> tuple[str, str]:
        if self._classifier is not None and text.strip():
            try:
                classified = self._classifier(text)
                if classified is not None:
                    return classified
            except Exception as exc:
                logger.warning("classifier_failed_falling_back_to_regex", error=str(exc))
        res = self._router.resolve(
            text,
            session_id=self._session_id,
            language_mode=self._language_mode,
        )
        return res.command, res.reply

    @staticmethod
    def _wav_has_audio(path: Path) -> bool:
        try:
            with wave.open(str(path), "rb") as wf:
                return wf.getnframes() > 0
        except (wave.Error, OSError) as exc:
            logger.warning("wav_probe_failed", path=str(path), error=str(exc))
            return False

    def _record_audit(self, turn_id: str, cmd_name: str, lang: str) -> None:
        if self._db is None:
            return
        with contextlib.suppress(Exception):
            self._db.add_audit_log(
                "turn",
                "desktop_turn",
                status="error" if cmd_name == "error" else "ok",
                detail=(
                    f"turn={turn_id} cmd={cmd_name} lang={lang} mode={self._language_mode}"
                ),
            )

    def run_once(self) -> TurnOutcome | None:
        """Execute a single wake -> listen -> match -> speak turn."""
        if self._wake_cooldown_s > 0 and self._last_turn_end_ts > 0:
            since_last = time.monotonic() - self._last_turn_end_ts
            if since_last < self._wake_cooldown_s:
                self._stop_event.wait(self._wake_cooldown_s - since_last)
        if self._stop_event.is_set():
            return None

        turn_id = uuid.uuid4().hex[:8]
        ack_phrase, _goodbye, unclear_phrase = _LOCALIZED_PHRASES[self._language_mode]

        t_wake0 = time.perf_counter()
        self._wake_detector.wait_for_wake()
        wake_ms = (time.perf_counter() - t_wake0) * 1000.0
        if self._stop_event.is_set():
            return None

        ack_ms = self._speak_safe(ack_phrase, turn_id=turn_id)

        with tempfile.TemporaryDirectory(
            prefix="assistant_turn_",
            ignore_cleanup_errors=True,
        ) as tmp_dir:
            tmp_wav = Path(tmp_dir) / "command.wav"

            t_rec0 = time.perf_counter()
            self._recorder.record_until_silence(tmp_wav)
            record_ms = (time.perf_counter() - t_rec0) * 1000.0

            if not self._wav_has_audio(tmp_wav):
                self._last_turn_end_ts = time.monotonic()
                logger.info(
                    "turn_silence_timeout",
                    turn_id=turn_id,
                    wake_ms=round(wake_ms, 1),
                    ack_ms=round(ack_ms, 1),
                    record_ms=round(record_ms, 1),
                )
                return None

            t_asr0 = time.perf_counter()
            text, lang = self._transcribe_wav(tmp_wav)
            asr_ms = (time.perf_counter() - t_asr0) * 1000.0

        if not text.strip():
            tts_ms = self._speak_safe(unclear_phrase, turn_id=turn_id)
            self._last_turn_end_ts = time.monotonic()
            logger.info("turn_empty_transcript", turn_id=turn_id, asr_ms=round(asr_ms, 1))
            return TurnOutcome(
                turn_id=turn_id,
                command="empty",
                reply=unclear_phrase,
                language=lang,
                transcript_chars=0,
                reply_chars=len(unclear_phrase),
                wake_ms=round(wake_ms, 1),
                ack_ms=round(ack_ms, 1),
                record_ms=round(record_ms, 1),
                asr_ms=round(asr_ms, 1),
                classify_ms=0.0,
                tts_ms=round(tts_ms, 1),
            )

        t_match0 = time.perf_counter()
        cmd_name, reply = self._classify_or_match(text)
        classify_ms = (time.perf_counter() - t_match0) * 1000.0

        tts_ms = self._speak_safe(reply, turn_id=turn_id)
        self._record_audit(turn_id, cmd_name, lang)
        self._last_turn_end_ts = time.monotonic()

        logger.debug(
            "turn_transcript",
            turn_id=turn_id,
            text=text[:120],
            reply=reply[:120],
        )
        logger.info(
            "turn_completed",
            turn_id=turn_id,
            command=cmd_name,
            language=lang,
            transcript_chars=len(text),
            reply_chars=len(reply),
            wake_ms=round(wake_ms, 1),
            ack_ms=round(ack_ms, 1),
            record_ms=round(record_ms, 1),
            asr_ms=round(asr_ms, 1),
            classify_ms=round(classify_ms, 1),
            tts_ms=round(tts_ms, 1),
        )
        return TurnOutcome(
            turn_id=turn_id,
            command=cmd_name,
            reply=reply,
            language=lang,
            transcript_chars=len(text),
            reply_chars=len(reply),
            wake_ms=round(wake_ms, 1),
            ack_ms=round(ack_ms, 1),
            record_ms=round(record_ms, 1),
            asr_ms=round(asr_ms, 1),
            classify_ms=round(classify_ms, 1),
            tts_ms=round(tts_ms, 1),
        )

    def run_forever(self) -> None:
        """Run the voice assistant loop until interrupted or stopped."""
        consecutive_errors = 0
        _, goodbye_phrase, _ = _LOCALIZED_PHRASES[self._language_mode]
        while not self._stop_event.is_set():
            try:
                self.run_once()
                consecutive_errors = 0
            except KeyboardInterrupt:
                logger.info("assistant_stopping")
                self._speak_safe(goodbye_phrase, turn_id="shutdown")
                return
            except Exception as exc:
                consecutive_errors += 1
                backoff_s = min(5.0, 0.5 * (2 ** min(consecutive_errors - 1, 4)))
                logger.exception(
                    "turn_error",
                    consecutive_errors=consecutive_errors,
                    backoff_s=backoff_s,
                    error_type=type(exc).__name__,
                )
                if self._custom_stop_event:
                    self._stop_event.wait(backoff_s)
                else:
                    time.sleep(backoff_s)
