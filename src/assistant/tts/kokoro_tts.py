"""CPU-only Kokoro text-to-speech (TTS) synthesizer."""

from __future__ import annotations

import io
import os
import threading
import time
from collections import OrderedDict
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


_VOICE_BY_LANG_AND_GENDER: dict[tuple[str, str], str] = {
    ("a", "male"): "am_michael",
    ("a", "female"): "af_heart",
    ("b", "male"): "bm_george",
    ("b", "female"): "bf_emma",
}


def resolve_voice_id(lang_code: str, gender: str | None, default_voice: str) -> str:
    """Map requested gender ('male'/'female') to a Kokoro voice ID for lang_code."""
    if not gender:
        return default_voice
    key = (lang_code.lower(), gender.strip().lower())
    return _VOICE_BY_LANG_AND_GENDER.get(key, default_voice)


class KokoroTTS:
    """CPU-only Kokoro KPipeline wrapper for single-sentence synthesis."""

    _SHORT_CACHE_MAX = 64

    def __init__(
        self,
        lang_code: str = "a",
        cpu_threads: int = 2,
        voice: str = "af_heart",
    ) -> None:
        configure_cpu_threads(cpu_threads)
        try:
            from kokoro import KPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Kokoro TTS requires the 'kokoro' package (supported on Python 3.11–3.12)"
            ) from exc

        self._lang_code = lang_code
        self._voice = voice
        self._pipeline = KPipeline(lang_code=lang_code, device="cpu")
        self._synth_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._short_cache: OrderedDict[tuple[str, str], bytes] = OrderedDict()

    def synthesize(self, text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
        """Synthesize a short phrase to (float32_samples, sample_rate)."""
        t0 = time.perf_counter()
        active_voice = voice or self._voice
        chunks: list[np.ndarray] = []
        with self._synth_lock:
            for _graphemes, _phonemes, audio in self._pipeline(text, voice=active_voice):
                if audio is None:
                    continue
                if hasattr(audio, "detach"):
                    arr = audio.detach().cpu().numpy()
                else:
                    arr = np.asarray(audio)
                chunks.append(arr.astype(np.float32))

        samples = (
            np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "tts_synthesize",
            elapsed_ms=round(elapsed_ms, 1),
            chars=len(text),
            voice=active_voice,
        )
        return samples, KOKORO_SAMPLE_RATE

    def _render_wav_bytes(self, text: str, voice: str | None = None) -> bytes:
        samples, sr = self.synthesize(text, voice=voice)
        if samples.size == 0:
            return b""
        buf = io.BytesIO()
        sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def synthesize_wav_bytes(self, text: str, voice: str | None = None) -> bytes:
        """Synthesize text directly to in-memory 16-bit PCM WAV bytes (cached for short phrases)."""
        clean = text.strip()
        if not clean:
            return b""
        if voice and voice.strip().lower() in ("male", "female"):
            resolved = resolve_voice_id(self._lang_code, voice, self._voice)
        else:
            resolved = voice or self._voice
        if len(clean) <= 120:
            cache_key = (clean, resolved)
            with self._cache_lock:
                cached = self._short_cache.get(cache_key)
                if cached is not None:
                    self._short_cache.move_to_end(cache_key)
                    return cached
            rendered = self._render_wav_bytes(clean, resolved)
            if rendered:
                with self._cache_lock:
                    self._short_cache[cache_key] = rendered
                    self._short_cache.move_to_end(cache_key)
                    while len(self._short_cache) > self._SHORT_CACHE_MAX:
                        self._short_cache.popitem(last=False)
            return rendered
        return self._render_wav_bytes(clean, resolved)


@lru_cache(maxsize=1)
def get_tts(lang_code: str, cpu_threads: int, voice: str = "af_heart") -> KokoroTTS:
    """Return the process-wide KokoroTTS singleton."""
    return KokoroTTS(lang_code=lang_code, cpu_threads=cpu_threads, voice=voice)
