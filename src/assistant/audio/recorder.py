"""Microphone audio capture with fixed-window and VAD-based recording."""

from __future__ import annotations

import contextlib
import math
import queue
import threading
import wave
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import sounddevice as sd
import structlog

logger = structlog.get_logger(__name__)

SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_MS = 30
FRAME_SAMPLES = (SAMPLE_RATE * FRAME_MS) // 1000  # 480 samples
FRAME_BYTES = FRAME_SAMPLES * 2  # int16 = 2 bytes


def _enqueue_bounded(audio_q: queue.Queue[bytes], chunk: bytes) -> None:
    """Push audio chunk into a bounded queue, dropping oldest frame on overflow."""
    try:
        audio_q.put_nowait(chunk)
    except queue.Full:
        with contextlib.suppress(queue.Empty):
            audio_q.get_nowait()
        with contextlib.suppress(queue.Full):
            audio_q.put_nowait(chunk)


class AudioRecorder:
    """16 kHz mono int16 recorder supporting fixed windows and VAD utterance capture."""

    def __init__(
        self,
        vad_mode: Literal["webrtc", "energy"] = "energy",
        vad_aggressiveness: int = 2,
        silence_ms: int = 800,
        max_record_s: int = 10,
        energy_threshold: float = 350.0,
        min_speech_frames: int = 3,
        adaptive_vad: bool = True,
        max_queue_frames: int = 200,
    ) -> None:
        self._vad_mode = vad_mode
        self._vad_aggressiveness = vad_aggressiveness
        self._silence_ms = silence_ms
        self._max_record_s = max_record_s
        self._energy_threshold = energy_threshold
        self._min_speech_frames = max(1, min_speech_frames)
        self._adaptive_vad = adaptive_vad
        self._max_queue_frames = max(20, max_queue_frames)
        self._noise_floor_rms = energy_threshold * 0.4
        self._webrtc_vad = self._init_webrtc_vad() if vad_mode == "webrtc" else None

    def _init_webrtc_vad(self) -> object | None:
        try:
            import webrtcvad

            vad_instance: object = webrtcvad.Vad(self._vad_aggressiveness)
            return vad_instance
        except Exception as exc:
            logger.warning("webrtcvad_unavailable_falling_back_to_energy", error=str(exc))
            self._vad_mode = "energy"
            return None

    @staticmethod
    def _frame_rms(frame_bytes: bytes) -> float:
        samples = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(samples * samples)))

    def _is_speech(self, frame_bytes: bytes) -> bool:
        if len(frame_bytes) != FRAME_BYTES:
            return False
        if self._webrtc_vad is not None:
            return bool(
                self._webrtc_vad.is_speech(frame_bytes, SAMPLE_RATE)  # type: ignore[attr-defined]
            )
        rms = self._frame_rms(frame_bytes)
        threshold = (
            max(self._energy_threshold, self._noise_floor_rms * 2.2)
            if self._adaptive_vad
            else self._energy_threshold
        )
        speech = rms >= threshold
        if not speech and self._adaptive_vad:
            self._noise_floor_rms = 0.95 * self._noise_floor_rms + 0.05 * rms
        return speech

    def capture_window(self, ms: int) -> np.ndarray:
        """Capture a fixed-duration audio window as a 1D int16 numpy array."""
        num_frames = max(1, math.ceil(ms / FRAME_MS))
        audio_q: queue.Queue[bytes] = queue.Queue(maxsize=self._max_queue_frames)

        def _callback(
            indata: bytes,
            frames: int,
            time_info: object,
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                logger.debug("audio_input_status", status=str(status))
            _enqueue_bounded(audio_q, bytes(indata))

        chunks: list[bytes] = []
        try:
            with sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=FRAME_SAMPLES,
                channels=CHANNELS,
                dtype="int16",
                callback=_callback,
            ):
                for _ in range(num_frames):
                    chunks.append(audio_q.get(timeout=5.0))
        except (sd.PortAudioError, queue.Empty, OSError) as exc:
            raise RuntimeError(f"Microphone capture failed: {exc}") from exc

        raw = b"".join(chunks)
        return np.frombuffer(raw, dtype=np.int16).copy()

    def stream_wake_windows(
        self,
        window_ms: int,
        *,
        step_ms: int = 450,
        stop_event: threading.Event | None = None,
    ) -> Iterator[np.ndarray]:
        """Continuously yield overlapping wake-word windows gated by VAD activity."""
        window_frames = max(1, math.ceil(window_ms / FRAME_MS))
        step_frames = max(1, math.ceil(step_ms / FRAME_MS))
        ring: deque[bytes] = deque(maxlen=window_frames)
        audio_q: queue.Queue[bytes] = queue.Queue(maxsize=self._max_queue_frames)

        def _callback(
            indata: bytes,
            frames: int,
            time_info: object,
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                logger.debug("audio_input_status", status=str(status))
            _enqueue_bounded(audio_q, bytes(indata))

        frames_since_emit = 0
        speech_in_step = False
        try:
            with sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=FRAME_SAMPLES,
                channels=CHANNELS,
                dtype="int16",
                callback=_callback,
            ):
                while stop_event is None or not stop_event.is_set():
                    frame = audio_q.get(timeout=5.0)
                    if len(frame) < FRAME_BYTES:
                        continue
                    exact_frame = frame[:FRAME_BYTES]
                    ring.append(exact_frame)
                    if self._is_speech(exact_frame):
                        speech_in_step = True
                    frames_since_emit += 1
                    if len(ring) >= window_frames and frames_since_emit >= step_frames:
                        frames_since_emit = 0
                        if speech_in_step:
                            speech_in_step = False
                            yield np.frombuffer(b"".join(ring), dtype=np.int16).copy()
                        else:
                            speech_in_step = False
        except (sd.PortAudioError, queue.Empty, OSError) as exc:
            raise RuntimeError(f"Microphone stream failed: {exc}") from exc

    def record_until_silence(self, out_path: Path) -> Path:
        """Record a command utterance until trailing silence or max_record_s."""
        max_frames = max(1, (self._max_record_s * 1000) // FRAME_MS)
        silence_frames_needed = max(1, math.ceil(self._silence_ms / FRAME_MS))
        pre_roll: deque[bytes] = deque(maxlen=10)  # ~300ms pre-speech buffer
        recorded: list[bytes] = []

        audio_q: queue.Queue[bytes] = queue.Queue(maxsize=self._max_queue_frames)

        def _callback(
            indata: bytes,
            frames: int,
            time_info: object,
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                logger.debug("audio_input_status", status=str(status))
            _enqueue_bounded(audio_q, bytes(indata))

        triggered = False
        speech_streak = 0
        silent_frames = 0

        try:
            with sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=FRAME_SAMPLES,
                channels=CHANNELS,
                dtype="int16",
                callback=_callback,
            ):
                for _ in range(max_frames):
                    frame = audio_q.get(timeout=5.0)
                    if len(frame) < FRAME_BYTES:
                        continue
                    exact_frame = frame[:FRAME_BYTES]
                    speech = self._is_speech(exact_frame)

                    if not triggered:
                        pre_roll.append(exact_frame)
                        speech_streak = speech_streak + 1 if speech else 0
                        if speech_streak >= self._min_speech_frames:
                            triggered = True
                            recorded.extend(pre_roll)
                            pre_roll.clear()
                            silent_frames = 0
                    else:
                        recorded.append(exact_frame)
                        if speech:
                            silent_frames = 0
                        else:
                            silent_frames += 1
                            if silent_frames >= silence_frames_needed:
                                break
        except (sd.PortAudioError, queue.Empty, OSError) as exc:
            raise RuntimeError(f"Microphone recording failed: {exc}") from exc

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # int16
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b"".join(recorded))

        return out_path
