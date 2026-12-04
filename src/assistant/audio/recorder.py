"""Microphone audio capture with fixed-window and VAD-based recording."""

from __future__ import annotations

import math
import queue
import wave
from collections import deque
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


class AudioRecorder:
    """16 kHz mono int16 recorder supporting fixed windows and VAD utterance capture."""

    def __init__(
        self,
        vad_mode: Literal["webrtc", "energy"] = "energy",
        vad_aggressiveness: int = 2,
        silence_ms: int = 800,
        max_record_s: int = 10,
        energy_threshold: float = 350.0,
    ) -> None:
        self._vad_mode = vad_mode
        self._vad_aggressiveness = vad_aggressiveness
        self._silence_ms = silence_ms
        self._max_record_s = max_record_s
        self._energy_threshold = energy_threshold
        self._webrtc_vad = self._init_webrtc_vad() if vad_mode == "webrtc" else None

    def _init_webrtc_vad(self) -> object | None:
        try:
            import webrtcvad

            return webrtcvad.Vad(self._vad_aggressiveness)
        except Exception as exc:
            logger.warning("webrtcvad_unavailable_falling_back_to_energy", error=str(exc))
            self._vad_mode = "energy"
            return None

    def _is_speech(self, frame_bytes: bytes) -> bool:
        if self._webrtc_vad is not None:
            return bool(
                self._webrtc_vad.is_speech(frame_bytes, SAMPLE_RATE)  # type: ignore[attr-defined]
            )
        samples = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return False
        rms = float(np.sqrt(np.mean(samples * samples)))
        return rms >= self._energy_threshold

    def capture_window(self, ms: int) -> np.ndarray:
        """Capture a fixed-duration audio window as a 1D int16 numpy array."""
        num_frames = max(1, math.ceil(ms / FRAME_MS))
        audio_q: queue.Queue[bytes] = queue.Queue()

        def _callback(
            indata: bytes,
            frames: int,
            time_info: object,
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                logger.debug("audio_input_status", status=str(status))
            audio_q.put(bytes(indata))

        chunks: list[bytes] = []
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            channels=CHANNELS,
            dtype="int16",
            callback=_callback,
        ):
            for _ in range(num_frames):
                chunks.append(audio_q.get(timeout=5.0))

        raw = b"".join(chunks)
        return np.frombuffer(raw, dtype=np.int16).copy()

    def record_until_silence(self, out_path: Path) -> Path:
        """Record a command utterance until trailing silence or max_record_s."""
        max_frames = max(1, (self._max_record_s * 1000) // FRAME_MS)
        silence_frames_needed = max(1, self._silence_ms // FRAME_MS)
        pre_roll: deque[bytes] = deque(maxlen=10)  # ~300ms pre-speech buffer
        recorded: list[bytes] = []

        audio_q: queue.Queue[bytes] = queue.Queue()

        def _callback(
            indata: bytes,
            frames: int,
            time_info: object,
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                logger.debug("audio_input_status", status=str(status))
            audio_q.put(bytes(indata))

        triggered = False
        silent_frames = 0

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
                speech = self._is_speech(frame[:FRAME_BYTES])

                if not triggered:
                    pre_roll.append(frame)
                    if speech:
                        triggered = True
                        recorded.extend(pre_roll)
                        pre_roll.clear()
                        silent_frames = 0
                else:
                    recorded.append(frame)
                    if speech:
                        silent_frames = 0
                    else:
                        silent_frames += 1
                        if silent_frames >= silence_frames_needed:
                            break

        if not recorded:
            recorded.extend(pre_roll)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # int16
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b"".join(recorded))

        return out_path
