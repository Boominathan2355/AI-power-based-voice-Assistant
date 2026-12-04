"""CPU-only Kokoro text-to-speech (TTS) synthesizer."""

from __future__ import annotations

import io
import os
import time
from functools import lru_cache

import numpy as np
import soundfile as sf
import structlog

logger = structlog.get_logger(__name__)

KOKORO_SAMPLE_RATE = 24000


def configure_cpu_threads(cpu_threads: int) -> None:
    """Pin torch, OpenMP, and MKL thread counts before loading torch models."""
    threads_str = str(max(1, cpu_threads))
    os.environ["OMP_NUM_THREADS"] = threads_str
    os.environ["MKL_NUM_THREADS"] = threads_str
    import torch

    torch.set_num_threads(max(1, cpu_threads))


class KokoroTTS:
    """CPU-only Kokoro KPipeline wrapper for single-sentence synthesis."""

    def __init__(
        self,
        lang_code: str = "a",
        cpu_threads: int = 2,
        voice: str = "af_heart",
    ) -> None:
        configure_cpu_threads(cpu_threads)
        from kokoro import KPipeline

        self._voice = voice
        self._pipeline = KPipeline(lang_code=lang_code, device="cpu")
        self._cached_short_wav = lru_cache(maxsize=64)(self._render_wav_bytes)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize a short phrase to (float32_samples, sample_rate)."""
        t0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        for _graphemes, _phonemes, audio in self._pipeline(text, voice=self._voice):
            if audio is None:
                continue
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            chunks.append(arr.astype(np.float32))

        samples = (
            np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug("tts_synthesize", elapsed_ms=round(elapsed_ms, 1), chars=len(text))
        return samples, KOKORO_SAMPLE_RATE

    def _render_wav_bytes(self, text: str) -> bytes:
        samples, sr = self.synthesize(text)
        if samples.size == 0:
            return b""
        buf = io.BytesIO()
        sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def synthesize_wav_bytes(self, text: str) -> bytes:
        """Synthesize text directly to in-memory 16-bit PCM WAV bytes (cached for short phrases)."""
        clean = text.strip()
        if not clean:
            return b""
        if len(clean) <= 120:
            return self._cached_short_wav(clean)
        return self._render_wav_bytes(clean)


@lru_cache(maxsize=1)
def get_tts(lang_code: str, cpu_threads: int, voice: str = "af_heart") -> KokoroTTS:
    """Return the process-wide KokoroTTS singleton."""
    return KokoroTTS(lang_code=lang_code, cpu_threads=cpu_threads, voice=voice)
