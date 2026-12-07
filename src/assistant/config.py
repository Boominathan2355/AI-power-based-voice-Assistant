"""Application configuration loaded via pydantic-settings."""

from __future__ import annotations

import os
import sys
import urllib.parse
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


def is_loopback_host(host: str) -> bool:
    """Return True if host refers strictly to the local loopback interface."""
    return host.strip().lower() in {"127.0.0.1", "localhost", "::1"}


def _parse_csv_items(
    value: object,
    *,
    field_name: str,
    lowercase: bool = False,
) -> tuple[str, ...]:
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        parts = [str(part).strip() for part in value if str(part).strip()]
    else:
        raise ValueError(f"{field_name} must be a comma-separated string or sequence of strings")
    if lowercase:
        parts = [part.lower() for part in parts]
    return tuple(dict.fromkeys(parts))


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
    language_mode: Literal["auto", "english", "tamil", "thanglish"] = "auto"
    tts_lang: str = "b"
    tts_voice: str = "bf_emma"
    vad_mode: Literal["auto", "webrtc", "energy"] = "auto"
    vad_aggressiveness: int = Field(default=2, ge=0, le=3)
    silence_ms: int = Field(default=800, ge=200, le=5000)
    max_record_s: int = Field(default=10, ge=2, le=60)
    wake_words: Annotated[tuple[str, ...], NoDecode] = ("assistant", "hey assistant")
    wake_words_include_name: bool = True
    wake_window_ms: int = Field(default=1500, ge=500, le=5000)
    ws_partial_asr: bool = False
    ws_host: str = "127.0.0.1"
    ws_port: int = Field(default=8765, ge=1, le=65535)
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_key: str | None = None
    api_allow_insecure: bool = False
    cors_origins: Annotated[tuple[str, ...], NoDecode] = ()
    api_max_audio_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    llm_provider: Literal["none", "ollama", "gemini", "openai", "claude"] = "none"
    llm_model: str = "qwen2.5:1.5b"
    llm_api_key: str | None = None
    llm_base_url: str = "http://127.0.0.1:11434"
    llm_system_prompt: str = (
        "You are a helpful, concise voice assistant. "
        "Reply in 1 to 2 short spoken sentences without markdown or bullet points."
    )
    llm_timeout_s: float = Field(default=15.0, ge=1.0, le=120.0)
    llm_max_tokens: int = Field(default=256, ge=16, le=2048)
    llm_memory_turns: int = Field(default=8, ge=0, le=30)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_retry_count: int = Field(default=1, ge=0, le=3)
    llm_keep_alive: str = "10m"
    db_path: str = "data/assistant.db"
    music_dir: str = "data/music"
    tesseract_cmd: str | None = None
    cpu_threads: int = Field(default=0, ge=0)

    @field_validator("wake_words", mode="before")
    @classmethod
    def _parse_wake_words(cls, value: object) -> tuple[str, ...]:
        items = _parse_csv_items(value, field_name="wake_words", lowercase=True)
        return items or ("assistant",)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> tuple[str, ...]:
        origins = _parse_csv_items(value, field_name="cors_origins")
        for origin in origins:
            if origin == "*":
                continue
            parsed = urllib.parse.urlsplit(origin)
            if (
                parsed.scheme.lower() not in ("http", "https")
                or not parsed.netloc
                or parsed.path not in ("", "/")
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(f"Invalid CORS origin: {origin}")
        return origins

    @field_validator("tesseract_cmd", "api_key", "llm_api_key", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value if value is None else str(value)

    @model_validator(mode="after")
    def _finalize_runtime_defaults(self) -> Settings:
        if self.api_allow_insecure and not is_loopback_host(self.api_host) and not self.api_key:
            raise ValueError(
                "api_allow_insecure=True on a non-loopback api_host requires api_key"
            )
        self.cpu_threads = resolve_cpu_threads(self.cpu_threads)
        self.vad_mode = resolve_vad_mode(self.vad_mode)
        clean_name = self.name.strip() or "Assistant"
        self.name = clean_name
        name_wake = clean_name.lower()
        if "wake_words" not in self.model_fields_set:
            self.wake_words = (name_wake,)
        elif self.wake_words_include_name and name_wake not in self.wake_words:
            self.wake_words = (name_wake, *self.wake_words)
        return self
