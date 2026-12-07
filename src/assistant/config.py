"""Application configuration loaded via pydantic-settings."""

from __future__ import annotations

import os
import sys
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def resolve_cpu_threads(configured: int) -> int:
    """Resolve CPU thread count, defaulting 0 to half of available cores."""
    if configured > 0:
        return configured
    cores = os.cpu_count() or 2
    return max(1, cores // 2)


def resolve_vad_mode(
    configured: Literal["auto", "webrtc", "energy"],
) -> Literal["webrtc", "energy"]:
    """Resolve 'auto' VAD mode based on the current operating system."""
    if configured == "auto":
        return "energy" if sys.platform == "win32" else "webrtc"
    return configured


class Settings(BaseSettings):
    """Runtime settings for the CPU-only voice assistant."""

    model_config = SettingsConfigDict(
        env_prefix="ASSISTANT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: str = "INFO"
    name: str = "Assistant"
    asr_model: Literal["tiny", "base", "small", "medium"] = "small"
    asr_beam_size: int = Field(default=1, ge=1, le=5)
    tts_lang: str = "b"
    tts_voice: str = "bf_emma"
    vad_mode: Literal["auto", "webrtc", "energy"] = "auto"
    vad_aggressiveness: int = Field(default=2, ge=0, le=3)
    silence_ms: int = Field(default=800, ge=200, le=5000)
    max_record_s: int = Field(default=10, ge=2, le=60)
    wake_words: Annotated[tuple[str, ...], NoDecode] = ("assistant", "hey assistant")
    wake_window_ms: int = Field(default=1500, ge=500, le=5000)
    ws_host: str = "127.0.0.1"
    ws_port: int = Field(default=8765, ge=1, le=65535)
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_key: str | None = None
    api_max_audio_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    llm_provider: Literal["none", "ollama", "gemini", "openai"] = "none"
    llm_model: str = "qwen2.5:1.5b"
    llm_api_key: str | None = None
    llm_base_url: str = "http://127.0.0.1:11434"
    llm_system_prompt: str = (
        "You are a helpful, concise voice assistant. "
        "Reply in 1 to 2 short spoken sentences without markdown or bullet points."
    )
    llm_timeout_s: float = Field(default=15.0, ge=1.0, le=120.0)
    llm_max_tokens: int = Field(default=120, ge=16, le=2048)
    llm_memory_turns: int = Field(default=8, ge=0, le=30)
    db_path: str = "data/assistant.db"
    music_dir: str = "data/music"
    tesseract_cmd: str | None = None
    cpu_threads: int = Field(default=0, ge=0)

    @field_validator("wake_words", mode="before")
    @classmethod
    def _parse_wake_words(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, str):
            items = tuple(part.strip().lower() for part in value.split(",") if part.strip())
            return items or ("assistant",)
        if isinstance(value, (list, tuple)):
            items = tuple(str(part).strip().lower() for part in value if str(part).strip())
            return items or ("assistant",)
        raise ValueError("wake_words must be a comma-separated string or sequence of strings")

    @field_validator("tesseract_cmd", "api_key", "llm_api_key", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value if value is None else str(value)

    @model_validator(mode="after")
    def _finalize_runtime_defaults(self) -> Settings:
        self.cpu_threads = resolve_cpu_threads(self.cpu_threads)
        self.vad_mode = resolve_vad_mode(self.vad_mode)
        return self
