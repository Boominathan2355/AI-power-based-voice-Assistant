"""CPU-only Kokoro text-to-speech (TTS) synthesizer."""

from __future__ import annotations

import io
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
import soundfile as sf
import structlog

from assistant.config import resolve_cpu_threads

logger = structlog.get_logger(__name__)

KOKORO_SAMPLE_RATE = 24000
_THREADS_LOCK = threading.Lock()
_THREADS_CONFIGURED = False


def configure_cpu_threads(cpu_threads: int) -> None:
    """Pin torch, OpenMP, and MKL thread counts once per process before loading torch models."""
    global _THREADS_CONFIGURED
    with _THREADS_LOCK:
        if _THREADS_CONFIGURED:
            return
        resolved = resolve_cpu_threads(cpu_threads)
        threads_str = str(resolved)
        os.environ["OMP_NUM_THREADS"] = threads_str
        os.environ["MKL_NUM_THREADS"] = threads_str
        import torch

        torch.set_num_threads(resolved)
        _THREADS_CONFIGURED = True


_VOICE_BY_LANG_AND_GENDER: dict[tuple[str, str], str] = {
    ("a", "male"): "am_michael",
    ("a", "female"): "af_heart",
    ("b", "male"): "bm_george",
    ("b", "female"): "bf_emma",
}
_DEFAULT_VOICE_BY_LANG: dict[str, str] = {
    "a": "af_heart",
    "b": "bf_emma",
}


def resolve_voice_id(lang_code: str, gender: str | None, default_voice: str) -> str:
    """Map requested gender ('male'/'female') to a Kokoro voice ID for lang_code."""
    clean_lang = lang_code.strip().lower()
    if not gender:
        return default_voice
    key = (clean_lang, gender.strip().lower())
    if key in _VOICE_BY_LANG_AND_GENDER:
        return _VOICE_BY_LANG_AND_GENDER[key]
    return _DEFAULT_VOICE_BY_LANG.get(clean_lang, default_voice)


def _truncate_tts_text(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    cut = text[:max_chars].rsplit(" ", 1)[0].strip()
    return (cut or text[:max_chars]), True


class KokoroTTS:
    """CPU-only Kokoro KPipeline wrapper for single-sentence synthesis."""

    _SHORT_CACHE_MAX = 64
    _SHORT_TEXT_MAX_CHARS = 120
    _MAX_SYNTH_CHARS = 600

    def __init__(
        self,
        lang_code: str = "b",
        cpu_threads: int = 0,
        voice: str = "bf_emma",
        *,
        pipeline_factory: Callable[[str], Any] | None = None,
    ) -> None:
        configure_cpu_threads(cpu_threads)
        if pipeline_factory is not None:
            pipeline = pipeline_factory(lang_code)
        else:
            try:
                from kokoro import KPipeline
            except ImportError as exc:
                raise RuntimeError(
                    "Kokoro TTS requires the 'kokoro' package (supported on Python 3.11–3.12)"
                ) from exc
            pipeline = KPipeline(lang_code=lang_code, device="cpu")

        self._lang_code = lang_code
        self._voice = voice
        self._pipeline: Any = pipeline
        self._sample_rate = int(getattr(pipeline, "sample_rate", KOKORO_SAMPLE_RATE))
        self._synth_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._short_cache: OrderedDict[tuple[str, str], bytes] = OrderedDict()

    def _resolve_voice(self, voice: str | None) -> str:
        if voice and voice.strip().lower() in ("male", "female"):
            return resolve_voice_id(self._lang_code, voice, self._voice)
        return voice or self._voice

    def synthesize(self, text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
        """Synthesize text directly (bypasses WAV cache) to (float32_samples, sample_rate)."""
        clean = text.strip()
        if not clean:
            return np.zeros(0, dtype=np.float32), self._sample_rate

        clean, truncated = _truncate_tts_text(clean, self._MAX_SYNTH_CHARS)
        if truncated:
            logger.warning("tts_text_truncated", max_chars=self._MAX_SYNTH_CHARS)

        t0 = time.perf_counter()
        active_voice = self._resolve_voice(voice)
        chunks: list[np.ndarray] = []
        with self._synth_lock:
            for _graphemes, _phonemes, audio in self._pipeline(clean, voice=active_voice):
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
        duration_s = round(samples.size / float(self._sample_rate), 2) if samples.size else 0.0
        logger.debug(
            "tts_synthesize",
            elapsed_ms=round(elapsed_ms, 1),
            duration_s=duration_s,
            chars=len(clean),
            voice=active_voice,
        )
        return samples, self._sample_rate

    def _render_wav_bytes(self, text: str, voice: str) -> bytes:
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
        resolved = self._resolve_voice(voice)
        if len(clean) <= self._SHORT_TEXT_MAX_CHARS:
            cache_key = (clean, resolved)
            with self._cache_lock:
                cached = self._short_cache.get(cache_key)
                if cached is not None:
                    self._short_cache.move_to_end(cache_key)
                    logger.debug("tts_cache_hit", voice=resolved, chars=len(clean))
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

    def clear_cache(self) -> None:
        """Clear cached WAV phrases."""
        with self._cache_lock:
            self._short_cache.clear()

    def close(self) -> None:
        """Release cached WAV entries and pipeline reference."""
        self.clear_cache()
        self._pipeline = None

    def warm_up(self) -> None:
        """Pre-load default male and female voices at startup to avoid turn-time downloads."""
        for gender in ("female", "male"):
            voice_id = resolve_voice_id(self._lang_code, gender, self._voice)
            try:
                self.synthesize_wav_bytes("Ready", voice=voice_id)
            except Exception as exc:
                logger.warning("tts_warmup_failed", voice=voice_id, error=str(exc))


@lru_cache(maxsize=2)
def get_tts(lang_code: str = "b", cpu_threads: int = 0, voice: str = "bf_emma") -> KokoroTTS:
    """Return a cached KokoroTTS instance matching (lang_code, cpu_threads, voice)."""
    return KokoroTTS(lang_code=lang_code, cpu_threads=cpu_threads, voice=voice)
