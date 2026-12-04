"""CPU-only Faster-Whisper automatic speech recognition (ASR)."""

from __future__ import annotations

import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import structlog
from faster_whisper import WhisperModel

logger = structlog.get_logger(__name__)

TARGET_SAMPLE_RATE = 16000


class WhisperASR:
    """CPU-only WhisperModel wrapper using int8 quantization."""

    def __init__(
        self,
        model_size: str = "tiny",
        beam_size: int = 1,
        cpu_threads: int = 2,
    ) -> None:
        self._model_size = model_size
        self._beam_size = beam_size
        self._cpu_threads = cpu_threads
        self._model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
        )

    @staticmethod
    def _decode_with_ffmpeg(path: Path) -> np.ndarray:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required to decode non-WAV audio fallback")
        proc = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-threads",
                "1",
                "-i",
                str(path),
                "-f",
                "s16le",
                "-ac",
                "1",
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        return np.frombuffer(proc.stdout, dtype=np.int16)

    def transcribe_file(self, path: Path) -> tuple[str, str]:
        """Transcribe an audio file and return (text, detected_language)."""
        t0 = time.perf_counter()
        try:
            segments, info = self._model.transcribe(
                str(path),
                beam_size=self._beam_size,
                vad_filter=True,
                condition_on_previous_text=False,
            )
        except TypeError as exc:
            if "metadata_errors" not in str(exc):
                raise
            samples = self._decode_with_ffmpeg(path)
            return self.transcribe_array(samples, TARGET_SAMPLE_RATE)
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "asr_transcribe_file",
            elapsed_ms=round(elapsed_ms, 1),
            language=info.language,
            text=text,
        )
        return text, info.language

    def transcribe_array(
        self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
    ) -> tuple[str, str]:
        """Transcribe a 1D numpy audio array and return (text, detected_language)."""
        t0 = time.perf_counter()
        samples = self._prepare_audio(audio, sample_rate)
        segments, info = self._model.transcribe(
            samples,
            beam_size=self._beam_size,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "asr_transcribe_array",
            elapsed_ms=round(elapsed_ms, 1),
            language=info.language,
            text=text,
        )
        return text, info.language

    @staticmethod
    def _prepare_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if audio.dtype == np.int16:
            samples = audio.astype(np.float32) / 32768.0
        else:
            samples = audio.astype(np.float32)
        if sample_rate != TARGET_SAMPLE_RATE and samples.size > 0:
            duration = samples.size / float(sample_rate)
            target_len = max(1, int(round(duration * TARGET_SAMPLE_RATE)))
            old_idx = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
            new_idx = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            samples = np.interp(new_idx, old_idx, samples).astype(np.float32)
        return samples


@lru_cache(maxsize=1)
def get_asr(model_size: str, beam_size: int, cpu_threads: int) -> WhisperASR:
    """Return the process-wide WhisperASR singleton."""
    return WhisperASR(model_size=model_size, beam_size=beam_size, cpu_threads=cpu_threads)
