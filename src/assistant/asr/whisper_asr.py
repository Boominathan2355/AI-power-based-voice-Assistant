"""CPU-only Faster-Whisper automatic speech recognition (ASR)."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import structlog
from faster_whisper import WhisperModel

logger = structlog.get_logger(__name__)

TARGET_SAMPLE_RATE = 16000
ALLOWED_LANGUAGES = frozenset({"en", "ta"})
_AUTO_PROMPT = "English, Tamil, and Thanglish conversation."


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
        self._infer_lock = threading.Lock()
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
            timeout=30,
        )
        return np.frombuffer(proc.stdout, dtype=np.int16)

    @staticmethod
    def _whisper_language_args(language_mode: str) -> tuple[str | None, str | None]:
        mode = language_mode.strip().lower()
        if mode == "english":
            return "en", None
        if mode == "tamil":
            return "ta", None
        if mode == "thanglish":
            return "en", _AUTO_PROMPT
        return None, _AUTO_PROMPT

    def transcribe_file(
        self,
        path: Path,
        *,
        language_mode: str = "auto",
    ) -> tuple[str, str]:
        """Transcribe an audio file and return (text, detected_language)."""
        t0 = time.perf_counter()
        lang_arg, prompt_arg = self._whisper_language_args(language_mode)
        try:
            with self._infer_lock:
                segments, info = self._model.transcribe(
                    str(path),
                    language=lang_arg,
                    initial_prompt=prompt_arg,
                    beam_size=self._beam_size,
                    vad_filter=True,
                    condition_on_previous_text=False,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        except Exception as exc:
            if isinstance(exc, TypeError) and "metadata_errors" not in str(exc):
                raise
            if shutil.which("ffmpeg") is None:
                raise
            samples = self._decode_with_ffmpeg(path)
            return self.transcribe_array(samples, TARGET_SAMPLE_RATE, language_mode=language_mode)
        detected = info.language if info.language in ALLOWED_LANGUAGES else "en"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "asr_transcribe_file",
            elapsed_ms=round(elapsed_ms, 1),
            language=detected,
            text=text,
        )
        return text, detected

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        *,
        language_mode: str = "auto",
    ) -> tuple[str, str]:
        """Transcribe a 1D numpy audio array and return (text, detected_language)."""
        t0 = time.perf_counter()
        samples = self._prepare_audio(audio, sample_rate)
        if samples.size == 0:
            return "", "en"
        lang_arg, prompt_arg = self._whisper_language_args(language_mode)
        with self._infer_lock:
            segments, info = self._model.transcribe(
                samples,
                language=lang_arg,
                initial_prompt=prompt_arg,
                beam_size=self._beam_size,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        detected = info.language if info.language in ALLOWED_LANGUAGES else "en"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "asr_transcribe_array",
            elapsed_ms=round(elapsed_ms, 1),
            language=detected,
            text=text,
        )
        return text, detected

    @staticmethod
    def _prepare_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if audio.size == 0 or sample_rate <= 0:
            return np.zeros(0, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if audio.dtype == np.int16:
            samples = audio.astype(np.float32) / 32768.0
        else:
            samples = audio.astype(np.float32)
        if sample_rate != TARGET_SAMPLE_RATE and samples.size > 0:
            # Simple anti-alias pre-averaging when downsampling >= 2x before linear interpolation
            if sample_rate >= TARGET_SAMPLE_RATE * 2:
                factor = sample_rate // TARGET_SAMPLE_RATE
                trimmed = (samples.size // factor) * factor
                if trimmed > 0:
                    samples = samples[:trimmed].reshape(-1, factor).mean(axis=1)
                    sample_rate = sample_rate // factor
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
