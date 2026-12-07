"""Headless FastAPI server exposing ASR, NLU, AI Brain, TTS, and organizer APIs."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import io
import ipaddress
import logging
import os
import re
import tempfile
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import soundfile as sf
import structlog
import uvicorn
from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, field_validator, model_validator

from assistant.asr.whisper_asr import get_asr
from assistant.brain.llm_brain import (
    BrainProtocol,
    get_brain,
    resolve_model_language_support,
    warm_up_ollama,
)
from assistant.config import Settings, is_loopback_host
from assistant.core.engine import ASRProtocol, TTSProtocol
from assistant.logging_setup import configure_logging
from assistant.main import build_matcher
from assistant.nlu.matcher import CommandMatcher
from assistant.storage.db import AssistantDB, normalize_due_at_utc
from assistant.tools.action_router import ActionRouter
from assistant.tools.action_validator import MAX_EXPENSE_AMOUNT
from assistant.tts.kokoro_tts import configure_cpu_threads, get_tts

logger = structlog.get_logger(__name__)

_SAFE_SUFFIX_RE = re.compile(r"^\.[a-z0-9]{1,8}$")
_NOT_FOUND_RESPONSE: dict[int | str, dict[str, Any]] = {404: {"description": "Not found"}}
_MAX_LOG_ENTRIES = 100


def _append_server_log(
    log_buffer: deque[dict[str, str]],
    log_lock: threading.Lock,
    level: str,
    event: str,
    detail: str = "",
) -> None:
    with log_lock:
        log_buffer.appendleft(
            {
                "time": time.strftime("%H:%M:%S"),
                "level": level,
                "event": event,
                "detail": detail,
            }
        )


class ASRResponse(BaseModel):
    """Response payload for speech-to-text transcription."""

    text: str
    language: str


def _strip_non_empty(value: str) -> str:
    clean = value.strip()
    if not clean:
        raise ValueError("Value must not be empty or whitespace")
    return clean


class TTSRequest(BaseModel):
    """Request payload for text-to-speech synthesis."""

    text: str = Field(min_length=1, max_length=1000)
    voice: str | None = Field(default=None, pattern="^(male|female)$")

    @field_validator("text")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        return _strip_non_empty(value)


class ChatRequest(BaseModel):
    """Request payload for a text-only assistant turn."""

    text: str = Field(min_length=1, max_length=1000)
    include_audio: bool = True
    session_id: str = Field(default="default", min_length=1, max_length=64)
    language_mode: str = Field(default="auto", pattern="^(auto|english|tamil|thanglish)$")
    voice: str | None = Field(default=None, pattern="^(male|female)$")

    @field_validator("text", "session_id")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        return _strip_non_empty(value)


class TurnResponse(BaseModel):
    """Response payload for a full voice turn (ASR -> NLU/Brain -> TTS)."""

    transcript: str
    language: str
    command: str
    reply: str
    action: dict[str, Any] | None = None
    actions: list[dict[str, Any]] = Field(default_factory=list)
    audio_base64: str | None = None


class TodoCreate(BaseModel):
    """Create a new to-do item."""

    title: str = Field(min_length=1, max_length=200)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        return _strip_non_empty(value)


class TodoPatch(BaseModel):
    """Update completion state of a to-do item."""

    done: bool


class ReminderCreate(BaseModel):
    """Create a new reminder."""

    title: str = Field(min_length=1, max_length=200)
    due_at: str = Field(min_length=4, max_length=64)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        return _strip_non_empty(value)

    @field_validator("due_at")
    @classmethod
    def _validate_due_at(cls, value: str) -> str:
        return normalize_due_at_utc(value)


class ContactCreate(BaseModel):
    """Create or update a contact for voice calling."""

    name: str = Field(min_length=1, max_length=100)
    phone: str = Field(min_length=3, max_length=30)

    @field_validator("name", "phone")
    @classmethod
    def _validate_fields(cls, value: str) -> str:
        return _strip_non_empty(value)


class NoteCreate(BaseModel):
    """Create a quick note."""

    content: str = Field(min_length=1, max_length=1000)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        return _strip_non_empty(value)


class ExpenseCreate(BaseModel):
    """Create a personal expense entry."""

    amount: float = Field(gt=0, le=MAX_EXPENSE_AMOUNT, allow_inf_nan=False)
    description: str = Field(min_length=1, max_length=200)
    category: str = Field(default="General", min_length=1, max_length=50)

    @field_validator("description", "category")
    @classmethod
    def _validate_fields(cls, value: str) -> str:
        return _strip_non_empty(value)


class CreationCreate(BaseModel):
    """Save a story, song, or idea."""

    kind: str = Field(pattern="^(story|song|idea)$")
    title: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=4000)

    @field_validator("title", "content")
    @classmethod
    def _validate_fields(cls, value: str) -> str:
        return _strip_non_empty(value)


_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})


def _parse_ip_host(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    cleaned = host.strip().rstrip(".")
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        return None


def _effective_port(parsed: urllib.parse.SplitResult) -> int | None:
    if parsed.port is not None:
        return parsed.port
    scheme = parsed.scheme.lower()
    if scheme == "http":
        return 80
    if scheme == "https":
        return 443
    return None


def _same_url_target(a: str, b: str) -> bool:
    pa = urllib.parse.urlsplit(a.strip().rstrip("/"))
    pb = urllib.parse.urlsplit(b.strip().rstrip("/"))
    return (
        pa.scheme.lower(),
        (pa.hostname or "").lower(),
        _effective_port(pa),
        pa.path.rstrip("/"),
    ) == (
        pb.scheme.lower(),
        (pb.hostname or "").lower(),
        _effective_port(pb),
        pb.path.rstrip("/"),
    )


def _has_control_or_line_break(value: str) -> bool:
    return any(
        ord(ch) < 32 or ord(ch) == 127 or ch in ("\u0085", "\u2028", "\u2029")
        for ch in value
    )


def _strip_single_line(value: str) -> str:
    clean = _strip_non_empty(value)
    if _has_control_or_line_break(clean):
        raise ValueError("Value must be a single line without control characters")
    return clean


def _constant_time_equals(candidate: str | None, expected: str) -> bool:
    if not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def _record_audit(
    db_service: AssistantDB | None,
    category: str,
    event: str,
    *,
    status: str = "ok",
    detail: str = "",
) -> None:
    if db_service is None:
        return
    with contextlib.suppress(Exception):
        db_service.add_audit_log(category, event, status=status, detail=detail)


class LLMSettingsResponse(BaseModel):
    """Runtime AI Brain (LLM) settings returned to clients (secret masked)."""

    llm_provider: Literal["none", "ollama", "gemini", "openai", "claude"]
    llm_model: str
    has_llm_api_key: bool
    llm_base_url: str
    llm_timeout_s: float
    llm_max_tokens: int
    llm_memory_turns: int
    supported_languages: list[str]
    supports_english: bool
    supports_tamil: bool
    supports_thanglish: bool
    language_note: str


def _llm_settings_response(cfg: Settings) -> LLMSettingsResponse:
    lang_info = resolve_model_language_support(
        cfg.llm_provider,
        cfg.llm_model,
        cfg.asr_model,
    )
    return LLMSettingsResponse(
        llm_provider=cfg.llm_provider,
        llm_model=cfg.llm_model,
        has_llm_api_key=bool(cfg.llm_api_key),
        llm_base_url=cfg.llm_base_url,
        llm_timeout_s=cfg.llm_timeout_s,
        llm_max_tokens=cfg.llm_max_tokens,
        llm_memory_turns=cfg.llm_memory_turns,
        supported_languages=list(lang_info["supported_languages"]),
        supports_english=bool(lang_info["supports_english"]),
        supports_tamil=bool(lang_info["supports_tamil"]),
        supports_thanglish=bool(lang_info["supports_thanglish"]),
        language_note=str(lang_info["note"]),
    )


class LLMSettingsUpdate(BaseModel):
    """Validated payload to update runtime AI Brain (LLM) settings."""

    llm_provider: Literal["none", "ollama", "gemini", "openai", "claude"]
    llm_model: str = Field(min_length=1, max_length=120)
    llm_api_key: str | None = Field(default=None, max_length=512)
    clear_llm_api_key: bool = False
    llm_base_url: str = Field(min_length=1, max_length=300)
    llm_timeout_s: float = Field(ge=1.0, le=120.0, allow_inf_nan=False)
    llm_max_tokens: int = Field(ge=16, le=2048)
    llm_memory_turns: int = Field(ge=0, le=30)

    @field_validator("llm_model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        return _strip_single_line(value)

    @field_validator("llm_base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        clean = _strip_single_line(value)
        if any(ch.isspace() for ch in clean):
            raise ValueError("llm_base_url must not contain whitespace")
        parsed = urllib.parse.urlsplit(clean)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ValueError("llm_base_url must be a valid http:// or https:// URL")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("llm_base_url must not embed credentials")
        if parsed.query or parsed.fragment:
            raise ValueError("llm_base_url must not contain query parameters or fragments")
        host = parsed.hostname
        try:
            _ = parsed.port
        except ValueError as exc:
            raise ValueError("llm_base_url contains an invalid port") from exc
        if not host or host.lower() in _METADATA_HOSTS:
            raise ValueError("llm_base_url host is not allowed")
        ip_addr = _parse_ip_host(host)
        if ip_addr is not None and (
            ip_addr.is_link_local or ip_addr.is_unspecified or ip_addr.is_multicast
        ):
            raise ValueError("llm_base_url IP address is not allowed")
        return clean.rstrip("/")

    @field_validator("llm_api_key")
    @classmethod
    def _validate_api_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        clean = value.strip()
        if not clean:
            return None
        if _has_control_or_line_break(clean):
            raise ValueError("llm_api_key must not contain control characters or newlines")
        return clean

    @model_validator(mode="after")
    def _validate_provider_transport(self) -> LLMSettingsUpdate:
        if self.llm_provider in ("openai", "claude", "gemini"):
            parsed = urllib.parse.urlsplit(self.llm_base_url)
            host = (parsed.hostname or "").lower()
            ip_addr = _parse_ip_host(host)
            is_loopback = host == "localhost" or (ip_addr is not None and ip_addr.is_loopback)
            if parsed.scheme.lower() == "http" and not is_loopback:
                raise ValueError(
                    f"{self.llm_provider.title()} provider requires https:// for non-loopback URLs"
                )
        return self


def _format_env_value(value: str) -> str:
    """Format a single-line .env value safely without variable expansion or comment clipping."""
    if not value:
        return ""
    needs_quoting = any(
        ch.isspace() or ch in ("#", "$", "'", '"', "=", "`", "\\")
        for ch in value
    )
    if not needs_quoting:
        return value
    if "'" not in value:
        return f"'{value}'"
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
    )
    return f'"{escaped}"'


def _read_env_lines(env_path: Path) -> list[str]:
    if not env_path.exists():
        return []
    raw_text = env_path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    lines = raw_text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _extract_env_key(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in line:
        return None
    key, _sep, _val = line.partition("=")
    return key.strip()


def _merge_env_lines(lines: list[str], sanitized: dict[str, str]) -> str:
    written_keys: set[str] = set()
    new_lines: list[str] = []
    for line in lines:
        clean_key = _extract_env_key(line)
        if clean_key is not None and clean_key in sanitized:
            if clean_key not in written_keys:
                new_lines.append(f"{clean_key}={_format_env_value(sanitized[clean_key])}")
                written_keys.add(clean_key)
            continue
        new_lines.append(line)
    for key, val in sanitized.items():
        if key not in written_keys:
            new_lines.append(f"{key}={_format_env_value(val)}")
    return "\n".join(new_lines) + "\n"


def _persist_env_updates(env_path: Path, updates: dict[str, str]) -> None:
    """Atomically update KEY=VALUE pairs in a .env file, deduplicating matching keys."""
    sanitized = {
        k: "".join(ch for ch in v if not _has_control_or_line_break(ch))
        for k, v in updates.items()
    }
    content = _merge_env_lines(_read_env_lines(env_path), sanitized)
    env_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".env.", suffix=".tmp", dir=str(env_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, env_path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _safe_audio_suffix(filename: str | None) -> str:
    if not filename:
        return ".wav"
    suffix = Path(filename).suffix.lower()
    return suffix if _SAFE_SUFFIX_RE.match(suffix) else ".wav"


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    data = await upload.read(max_bytes + 1)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty",
        )
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio file exceeds {max_bytes} byte limit",
        )
    return data


def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    return token


def _transcribe_upload_bytes(
    asr: ASRProtocol,
    audio_bytes: bytes,
    suffix: str,
    *,
    language_mode: str = "auto",
) -> tuple[str, str]:
    transcribe_array = getattr(asr, "transcribe_array", None)
    if suffix == ".wav" and callable(transcribe_array):
        try:
            samples, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            try:
                res = transcribe_array(samples, int(sample_rate), language_mode=language_mode)
            except TypeError:
                res = transcribe_array(samples, int(sample_rate))
            return str(res[0]), str(res[1])
        except Exception:
            pass
    with tempfile.TemporaryDirectory(prefix="assistant_api_audio_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"input{suffix}"
        tmp_path.write_bytes(audio_bytes)
        try:
            return asr.transcribe_file(tmp_path, language_mode=language_mode)  # type: ignore[call-arg]
        except TypeError:
            return asr.transcribe_file(tmp_path)


def _synthesize_wav(tts: TTSProtocol, text: str, voice: str | None = None) -> bytes:
    if voice:
        try:
            return tts.synthesize_wav_bytes(text, voice=voice)  # type: ignore[call-arg]
        except TypeError:
            pass
    return tts.synthesize_wav_bytes(text)


def _build_turn_response(
    transcript: str,
    language: str,
    session_id: str,
    include_audio: bool,
    router: ActionRouter,
    tts: TTSProtocol,
    *,
    language_mode: str = "auto",
    voice: str | None = None,
) -> TurnResponse:
    resolution = router.resolve(
        transcript,
        session_id=session_id,
        language_mode=language_mode,
    )
    audio_b64: str | None = None
    if include_audio and resolution.reply:
        wav_bytes = _synthesize_wav(tts, resolution.reply, voice=voice)
        if wav_bytes:
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

    actions_list = resolution.actions or ([resolution.action] if resolution.action else [])
    return TurnResponse(
        transcript=transcript,
        language=language,
        command=resolution.command,
        reply=resolution.reply,
        action=resolution.action,
        actions=actions_list,
        audio_base64=audio_b64,
    )


def _verify_ws_header_api_key(websocket: WebSocket, expected_key: str | None) -> bool:
    if not expected_key:
        return True
    candidate = (
        websocket.headers.get("x-api-key")
        or _extract_bearer_token(websocket.headers.get("authorization"))
    )
    return _constant_time_equals(candidate, expected_key)


_ERR_AUDIO_TOO_LARGE = "Audio exceeds size limit"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|\n+")
_WS_AUTH_TIMEOUT_S = 5.0
_WS_PARTIAL_MIN_BYTES = 8192
_WS_PARTIAL_DELTA_BYTES = 6144
_WS_PARTIAL_INTERVAL_S = 1.2


def _split_tts_sentences(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    return parts or [cleaned]


@dataclass
class _WsStreamState:
    active: bool = False
    buffer: bytearray = field(default_factory=bytearray)
    suffix: str = ".aac"
    session_id: str = "default"
    language_mode: str = "auto"
    voice: str | None = None
    include_audio: bool = True
    transcribing_partial: bool = False
    last_partial_at: float = 0.0
    last_partial_bytes: int = 0


async def _finalize_ws_audio(
    websocket: WebSocket,
    audio_bytes: bytes,
    suffix: str,
    session_id: str,
    language_mode: str,
    include_audio: bool,
    get_asr_service: Callable[[], ASRProtocol],
    get_tts_service: Callable[[], TTSProtocol],
    get_router_service: Callable[[], ActionRouter],
    voice: str | None = None,
) -> None:
    await websocket.send_json({"type": "status", "stage": "transcribing"})
    transcript, language = await asyncio.to_thread(
        _transcribe_upload_bytes,
        get_asr_service(),
        audio_bytes,
        suffix,
        language_mode=language_mode,
    )
    await websocket.send_json(
        {"type": "transcript", "transcript": transcript, "language": language}
    )
    await websocket.send_json(
        {
            "type": "thinking_step",
            "step": "asr_done",
            "detail": f'ASR ({language}): "{transcript[:80]}"' if transcript else "ASR: (silence)",
        }
    )

    await websocket.send_json({"type": "status", "stage": "thinking"})
    resolution = await asyncio.to_thread(
        get_router_service().resolve,
        transcript,
        session_id=session_id,
        language_mode=language_mode,
    )
    actions_list = resolution.actions or ([resolution.action] if resolution.action else [])
    await websocket.send_json(
        {
            "type": "thinking_step",
            "step": "llm_done",
            "detail": f"INTENT: {resolution.command} | ACTIONS: {len(actions_list)}",
        }
    )
    await websocket.send_json(
        {
            "type": "reply",
            "command": resolution.command,
            "reply": resolution.reply,
            "action": resolution.action,
            "actions": actions_list,
        }
    )

    streamed_chunks = False
    if include_audio and resolution.reply:
        tts_svc = get_tts_service()
        sentences = _split_tts_sentences(resolution.reply)
        await websocket.send_json(
            {
                "type": "thinking_step",
                "step": "tts_synth",
                "detail": f"TTS: streaming {len(sentences)} chunk(s)",
            }
        )
        for idx, sentence in enumerate(sentences):
            wav_bytes = await asyncio.to_thread(_synthesize_wav, tts_svc, sentence, voice)
            if wav_bytes:
                streamed_chunks = True
                chunk_b64 = base64.b64encode(wav_bytes).decode("ascii")
                await websocket.send_json(
                    {
                        "type": "audio_chunk",
                        "index": idx,
                        "text": sentence,
                        "audio_base64": chunk_b64,
                    }
                )
    await websocket.send_json(
        {"type": "audio", "audio_base64": None, "streamed": streamed_chunks}
    )


async def _handle_ws_turn(
    websocket: WebSocket,
    payload: dict[str, Any],
    cfg: Settings,
    get_asr_service: Callable[[], ASRProtocol],
    get_tts_service: Callable[[], TTSProtocol],
    get_router_service: Callable[[], ActionRouter],
) -> None:
    raw_b64 = str(payload.get("audio_base64") or "")
    if not raw_b64:
        await websocket.send_json({"type": "error", "detail": "Missing audio_base64"})
        return
    try:
        audio_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception:
        await websocket.send_json({"type": "error", "detail": "Invalid base64 audio"})
        return
    if len(audio_bytes) > cfg.api_max_audio_bytes:
        await websocket.send_json({"type": "error", "detail": _ERR_AUDIO_TOO_LARGE})
        return

    suffix = _safe_audio_suffix(str(payload.get("filename") or "turn.m4a"))
    session_id = str(payload.get("session_id") or "default")[:64]
    language_mode = str(payload.get("language_mode") or "auto")
    if language_mode not in ("auto", "english", "tamil", "thanglish"):
        language_mode = "auto"
    include_audio = bool(payload.get("include_audio", True))
    raw_voice = str(payload.get("voice") or "").strip().lower()
    voice = raw_voice if raw_voice in ("male", "female") else None

    await _finalize_ws_audio(
        websocket,
        audio_bytes,
        suffix,
        session_id,
        language_mode,
        include_audio,
        get_asr_service,
        get_tts_service,
        get_router_service,
        voice=voice,
    )


async def _handle_ws_stream_chunk(
    websocket: WebSocket,
    msg: dict[str, Any],
    state: _WsStreamState,
    cfg: Settings,
    get_asr_service: Callable[[], ASRProtocol],
    sem: asyncio.Semaphore,
) -> None:
    if not state.active:
        return
    raw_b64 = str(msg.get("audio_base64") or "")
    if not raw_b64:
        return
    try:
        chunk = base64.b64decode(raw_b64, validate=True)
    except Exception:
        return
    if len(state.buffer) + len(chunk) > cfg.api_max_audio_bytes:
        await websocket.send_json({"type": "error", "detail": _ERR_AUDIO_TOO_LARGE})
        state.active = False
        state.buffer.clear()
        return
    state.buffer.extend(chunk)
    if not cfg.ws_partial_asr:
        return
    buf_len = len(state.buffer)
    now = time.monotonic()
    if (
        state.transcribing_partial
        or buf_len < _WS_PARTIAL_MIN_BYTES
        or (
            buf_len - state.last_partial_bytes < _WS_PARTIAL_DELTA_BYTES
            and now - state.last_partial_at < _WS_PARTIAL_INTERVAL_S
        )
    ):
        return
    state.transcribing_partial = True
    state.last_partial_at = now
    state.last_partial_bytes = buf_len
    try:
        snapshot = bytes(state.buffer)
        async with sem:
            partial_text, partial_lang = await asyncio.to_thread(
                _transcribe_upload_bytes,
                get_asr_service(),
                snapshot,
                state.suffix,
                language_mode=state.language_mode,
            )
        if partial_text and state.active:
            await websocket.send_json(
                {
                    "type": "partial_transcript",
                    "transcript": partial_text,
                    "language": partial_lang,
                }
            )
    except Exception as exc:
        logger.debug("ws_partial_asr_skipped", error=str(exc))
    finally:
        state.transcribing_partial = False


async def _handle_ws_stream_end(
    websocket: WebSocket,
    msg: dict[str, Any],
    state: _WsStreamState,
    cfg: Settings,
    get_asr_service: Callable[[], ASRProtocol],
    get_tts_service: Callable[[], TTSProtocol],
    get_router_service: Callable[[], ActionRouter],
    log_buffer: deque[dict[str, str]],
    log_lock: threading.Lock,
) -> None:
    raw_b64 = str(msg.get("audio_base64") or "")
    if raw_b64:
        try:
            audio_bytes = base64.b64decode(raw_b64, validate=True)
        except Exception:
            await websocket.send_json({"type": "error", "detail": "Invalid base64 audio"})
            state.active = False
            state.buffer.clear()
            return
    else:
        audio_bytes = bytes(state.buffer)

    state.active = False
    state.buffer.clear()
    if not audio_bytes:
        await websocket.send_json({"type": "error", "detail": "Empty audio stream"})
        return
    if len(audio_bytes) > cfg.api_max_audio_bytes:
        await websocket.send_json({"type": "error", "detail": _ERR_AUDIO_TOO_LARGE})
        return

    await _finalize_ws_audio(
        websocket,
        audio_bytes,
        state.suffix,
        state.session_id,
        state.language_mode,
        state.include_audio,
        get_asr_service,
        get_tts_service,
        get_router_service,
        voice=state.voice,
    )
    _append_server_log(log_buffer, log_lock, "INFO", "ws_stream_turn", "Streamed turn completed")


async def _dispatch_ws_message(
    websocket: WebSocket,
    msg: dict[str, Any],
    state: _WsStreamState,
    cfg: Settings,
    get_asr_service: Callable[[], ASRProtocol],
    get_tts_service: Callable[[], TTSProtocol],
    get_router_service: Callable[[], ActionRouter],
    log_buffer: deque[dict[str, str]],
    log_lock: threading.Lock,
    sem: asyncio.Semaphore,
) -> None:
    msg_type = str(msg.get("type") or "")
    if msg_type == "ping":
        await websocket.send_json({"type": "pong"})
        return
    if msg_type == "start":
        lang = str(msg.get("language_mode") or "auto")
        raw_voice = str(msg.get("voice") or "").strip().lower()
        state.active = True
        state.buffer.clear()
        state.last_partial_at = 0.0
        state.last_partial_bytes = 0
        state.suffix = _safe_audio_suffix(str(msg.get("filename") or "stream.aac"))
        state.session_id = str(msg.get("session_id") or "default")[:64]
        state.language_mode = lang if lang in ("auto", "english", "tamil", "thanglish") else "auto"
        state.voice = raw_voice if raw_voice in ("male", "female") else None
        state.include_audio = bool(msg.get("include_audio", True))
        return
    if msg_type == "chunk":
        await _handle_ws_stream_chunk(websocket, msg, state, cfg, get_asr_service, sem)
        return
    if msg_type == "end":
        async with sem:
            await _handle_ws_stream_end(
                websocket,
                msg,
                state,
                cfg,
                get_asr_service,
                get_tts_service,
                get_router_service,
                log_buffer,
                log_lock,
            )
        return
    async with sem:
        await _handle_ws_turn(
            websocket,
            msg,
            cfg,
            get_asr_service,
            get_tts_service,
            get_router_service,
        )
    _append_server_log(log_buffer, log_lock, "INFO", "ws_turn", "Turn streamed")


async def _authenticate_ws_first_frame(
    websocket: WebSocket,
    expected_key: str,
) -> bool:
    try:
        msg = await asyncio.wait_for(websocket.receive_json(), timeout=_WS_AUTH_TIMEOUT_S)
    except Exception:
        return False
    if not isinstance(msg, dict) or msg.get("type") != "auth":
        return False
    candidate = msg.get("api_key")
    if not isinstance(candidate, str) or not _constant_time_equals(candidate, expected_key):
        return False
    await websocket.send_json({"type": "auth_ok"})
    return True


async def _authorize_ws_connection(websocket: WebSocket, cfg: Settings) -> bool:
    if websocket.query_params.get("api_key") is not None:
        with contextlib.suppress(Exception):
            await websocket.close(code=4401)
        return False
    header_ok = _verify_ws_header_api_key(websocket, cfg.api_key)
    await websocket.accept()
    if not cfg.api_key or header_ok:
        return True
    if await _authenticate_ws_first_frame(websocket, cfg.api_key):
        return True
    with contextlib.suppress(Exception):
        await websocket.close(code=4401)
    return False


async def _handle_ws_turn_message(
    websocket: WebSocket,
    msg: object,
    state: _WsStreamState,
    cfg: Settings,
    get_asr_service: Callable[[], ASRProtocol],
    get_tts_service: Callable[[], TTSProtocol],
    get_router_service: Callable[[], ActionRouter],
    log_buffer: deque[dict[str, str]],
    log_lock: threading.Lock,
    sem: asyncio.Semaphore,
) -> None:
    if not isinstance(msg, dict):
        return
    try:
        await _dispatch_ws_message(
            websocket,
            msg,
            state,
            cfg,
            get_asr_service,
            get_tts_service,
            get_router_service,
            log_buffer,
            log_lock,
            sem,
        )
    except WebSocketDisconnect:
        raise
    except Exception as exc:
        logger.exception("ws_turn_error", error=str(exc))
        _append_server_log(log_buffer, log_lock, "ERROR", "ws_turn_error", str(exc)[:200])
        with contextlib.suppress(Exception):
            await websocket.send_json({"type": "error", "detail": "Failed to process voice turn"})


async def _run_ws_session(
    websocket: WebSocket,
    cfg: Settings,
    get_asr_service: Callable[[], ASRProtocol],
    get_tts_service: Callable[[], TTSProtocol],
    get_router_service: Callable[[], ActionRouter],
    log_buffer: deque[dict[str, str]],
    log_lock: threading.Lock,
    sem: asyncio.Semaphore,
) -> None:
    """Authenticate and loop over WebSocket voice turns until disconnect."""
    if not await _authorize_ws_connection(websocket, cfg):
        return
    _append_server_log(log_buffer, log_lock, "INFO", "ws_connected", "Mobile WebSocket opened")
    state = _WsStreamState()
    try:
        while True:
            try:
                msg = await websocket.receive_json()
            except WebSocketDisconnect:
                return
            except Exception:
                with contextlib.suppress(Exception):
                    await websocket.send_json({"type": "error", "detail": "Invalid JSON message"})
                continue
            await _handle_ws_turn_message(
                websocket,
                msg,
                state,
                cfg,
                get_asr_service,
                get_tts_service,
                get_router_service,
                log_buffer,
                log_lock,
                sem,
            )
    except WebSocketDisconnect:
        return


def _register_voice_routes(
    app: FastAPI,
    cfg: Settings,
    auth_dep: Any,
    get_asr_service: Callable[[], ASRProtocol],
    get_tts_service: Callable[[], TTSProtocol],
    get_router_service: Callable[[], ActionRouter],
    log_buffer: deque[dict[str, str]],
    log_lock: threading.Lock,
    sem: asyncio.Semaphore,
    db_service: AssistantDB,
) -> None:
    @app.post("/api/v1/asr", dependencies=[auth_dep])
    async def transcribe_audio(
        file: Annotated[UploadFile, File(...)],
        language_mode: Annotated[
            str,
            Query(pattern="^(auto|english|tamil|thanglish)$"),
        ] = "auto",
    ) -> ASRResponse:
        """Transcribe an uploaded audio file into text."""
        audio_bytes = await _read_bounded_upload(file, cfg.api_max_audio_bytes)
        suffix = _safe_audio_suffix(file.filename)
        async with sem:
            text, language = await asyncio.to_thread(
                _transcribe_upload_bytes,
                get_asr_service(),
                audio_bytes,
                suffix,
                language_mode=language_mode,
            )
        return ASRResponse(text=text, language=language)

    @app.post("/api/v1/tts", dependencies=[auth_dep])
    async def synthesize_speech(payload: TTSRequest) -> Response:
        """Synthesize text into 16-bit PCM WAV audio."""
        async with sem:
            wav_bytes = await asyncio.to_thread(
                _synthesize_wav,
                get_tts_service(),
                payload.text,
                payload.voice,
            )
        if not wav_bytes:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No audio generated for provided text",
            )
        return Response(content=wav_bytes, media_type="audio/wav")

    @app.post("/api/v1/turn", dependencies=[auth_dep])
    async def process_turn(
        file: Annotated[UploadFile, File(...)],
        include_audio: Annotated[bool, Query()] = True,
        session_id: Annotated[str, Query(min_length=1, max_length=64)] = "default",
        language_mode: Annotated[
            str,
            Query(pattern="^(auto|english|tamil|thanglish)$"),
        ] = "auto",
        voice: Annotated[str | None, Query(pattern="^(male|female)$")] = None,
    ) -> TurnResponse:
        """Run a complete mobile voice turn: ASR -> Router/Brain -> optional TTS."""
        t0 = time.perf_counter()
        audio_bytes = await _read_bounded_upload(file, cfg.api_max_audio_bytes)
        suffix = _safe_audio_suffix(file.filename)

        def _run_turn() -> TurnResponse:
            transcript, language = _transcribe_upload_bytes(
                get_asr_service(),
                audio_bytes,
                suffix,
                language_mode=language_mode,
            )
            return _build_turn_response(
                transcript,
                language,
                session_id,
                include_audio,
                get_router_service(),
                get_tts_service(),
                language_mode=language_mode,
                voice=voice,
            )

        async with sem:
            result = await asyncio.to_thread(_run_turn)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        _append_server_log(
            log_buffer,
            log_lock,
            "INFO",
            "http_turn",
            f"cmd={result.command} lang={result.language} {elapsed_ms}ms",
        )
        _record_audit(
            db_service,
            "turn",
            "voice_turn",
            status="ok" if result.command != "error" else "error",
            detail=(
                f"cmd={result.command} lang={result.language} "
                f"mode={language_mode} ({elapsed_ms}ms)"
            ),
        )
        logger.info(
            "api_turn_completed",
            command=result.command,
            language=result.language,
            has_action=result.action is not None,
            elapsed_ms=elapsed_ms,
        )
        return result

    @app.post("/api/v1/chat", dependencies=[auth_dep])
    async def process_text_turn(payload: ChatRequest) -> TurnResponse:
        """Run a text turn through Router/Brain and optional TTS."""
        t0 = time.perf_counter()
        async with sem:
            result = await asyncio.to_thread(
                lambda: _build_turn_response(
                    payload.text,
                    "ta" if payload.language_mode == "tamil" else "en",
                    payload.session_id,
                    payload.include_audio,
                    get_router_service(),
                    get_tts_service(),
                    language_mode=payload.language_mode,
                    voice=payload.voice,
                )
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        _append_server_log(
            log_buffer,
            log_lock,
            "INFO",
            "http_chat",
            f"cmd={result.command} {elapsed_ms}ms",
        )
        _record_audit(
            db_service,
            "turn",
            "text_turn",
            status="ok" if result.command != "error" else "error",
            detail=(
                f"cmd={result.command} lang={result.language} "
                f"mode={payload.language_mode} ({elapsed_ms}ms)"
            ),
        )
        logger.info(
            "api_chat_completed",
            command=result.command,
            elapsed_ms=elapsed_ms,
        )
        return result

    @app.websocket("/api/v1/ws/turn")
    async def websocket_voice_turn(websocket: WebSocket) -> None:
        """Stream progressive ASR -> Router/Brain -> TTS events over WebSocket."""
        await _run_ws_session(
            websocket,
            cfg,
            get_asr_service,
            get_tts_service,
            get_router_service,
            log_buffer,
            log_lock,
            sem,
        )


def _register_todo_reminder_routes(
    app: FastAPI,
    auth_dep: Any,
    db_service: AssistantDB,
) -> None:
    @app.get("/api/v1/todos", dependencies=[auth_dep])
    async def list_todos(include_done: bool = True) -> list[dict[str, Any]]:
        return db_service.list_todos(include_done=include_done)

    @app.post(
        "/api/v1/todos",
        status_code=status.HTTP_201_CREATED,
        dependencies=[auth_dep],
    )
    async def create_todo(payload: TodoCreate) -> dict[str, Any]:
        item = db_service.add_todo(payload.title)
        _record_audit(db_service, "organizer", "todo_created", detail=str(item["title"]))
        return item

    @app.patch(
        "/api/v1/todos/{todo_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def update_todo(todo_id: int, payload: TodoPatch) -> dict[str, object]:
        if not db_service.set_todo_done(todo_id, payload.done):
            raise HTTPException(status_code=404, detail="Todo not found")
        _record_audit(
            db_service,
            "organizer",
            "todo_updated",
            detail=f"id={todo_id} done={payload.done}",
        )
        return {"id": todo_id, "done": payload.done}

    @app.delete(
        "/api/v1/todos/{todo_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_todo(todo_id: int) -> dict[str, object]:
        if not db_service.delete_todo(todo_id):
            raise HTTPException(status_code=404, detail="Todo not found")
        _record_audit(db_service, "organizer", "todo_deleted", detail=f"id={todo_id}")
        return {"deleted": todo_id}

    @app.get("/api/v1/reminders", dependencies=[auth_dep])
    async def list_reminders(include_done: bool = True) -> list[dict[str, Any]]:
        return db_service.list_reminders(include_done=include_done)

    @app.post(
        "/api/v1/reminders",
        status_code=status.HTTP_201_CREATED,
        dependencies=[auth_dep],
    )
    async def create_reminder(payload: ReminderCreate) -> dict[str, Any]:
        item = db_service.add_reminder(payload.title, payload.due_at)
        _record_audit(db_service, "organizer", "reminder_created", detail=str(item["title"]))
        return item

    @app.patch(
        "/api/v1/reminders/{reminder_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def update_reminder(reminder_id: int, payload: TodoPatch) -> dict[str, object]:
        if not db_service.set_reminder_done(reminder_id, payload.done):
            raise HTTPException(status_code=404, detail="Reminder not found")
        _record_audit(
            db_service,
            "organizer",
            "reminder_updated",
            detail=f"id={reminder_id} done={payload.done}",
        )
        return {"id": reminder_id, "done": payload.done}

    @app.delete(
        "/api/v1/reminders/{reminder_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_reminder(reminder_id: int) -> dict[str, object]:
        if not db_service.delete_reminder(reminder_id):
            raise HTTPException(status_code=404, detail="Reminder not found")
        _record_audit(db_service, "organizer", "reminder_deleted", detail=f"id={reminder_id}")
        return {"deleted": reminder_id}


def _register_contact_note_routes(
    app: FastAPI,
    auth_dep: Any,
    db_service: AssistantDB,
) -> None:
    @app.get("/api/v1/contacts", dependencies=[auth_dep])
    async def list_contacts() -> list[dict[str, Any]]:
        return db_service.list_contacts()

    @app.post(
        "/api/v1/contacts",
        status_code=status.HTTP_201_CREATED,
        dependencies=[auth_dep],
    )
    async def upsert_contact(payload: ContactCreate) -> dict[str, Any]:
        item = db_service.upsert_contact(payload.name, payload.phone)
        _record_audit(db_service, "organizer", "contact_saved", detail=str(item["name"]))
        return item

    @app.delete(
        "/api/v1/contacts/{contact_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_contact(contact_id: int) -> dict[str, object]:
        if not db_service.delete_contact(contact_id):
            raise HTTPException(status_code=404, detail="Contact not found")
        _record_audit(db_service, "organizer", "contact_deleted", detail=f"id={contact_id}")
        return {"deleted": contact_id}

    @app.get("/api/v1/notes", dependencies=[auth_dep])
    async def list_notes() -> list[dict[str, Any]]:
        return db_service.list_notes()

    @app.post(
        "/api/v1/notes",
        status_code=status.HTTP_201_CREATED,
        dependencies=[auth_dep],
    )
    async def create_note(payload: NoteCreate) -> dict[str, Any]:
        item = db_service.add_note(payload.content)
        _record_audit(db_service, "organizer", "note_created", detail=f"id={item['id']}")
        return item

    @app.delete(
        "/api/v1/notes/{note_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_note(note_id: int) -> dict[str, object]:
        if not db_service.delete_note(note_id):
            raise HTTPException(status_code=404, detail="Note not found")
        _record_audit(db_service, "organizer", "note_deleted", detail=f"id={note_id}")
        return {"deleted": note_id}

    @app.delete("/api/v1/memory/{session_id}", dependencies=[auth_dep])
    async def clear_session_memory(session_id: str) -> dict[str, object]:
        deleted = db_service.clear_memory(session_id)
        _record_audit(
            db_service, "organizer", "memory_cleared", detail=f"session={session_id} rows={deleted}"
        )
        return {"session_id": session_id, "cleared": deleted}


def _register_expense_creation_routes(
    app: FastAPI,
    auth_dep: Any,
    db_service: AssistantDB,
) -> None:
    @app.get("/api/v1/expenses", dependencies=[auth_dep])
    async def list_expenses(
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> list[dict[str, Any]]:
        return db_service.list_expenses(limit=limit)

    @app.post(
        "/api/v1/expenses",
        status_code=status.HTTP_201_CREATED,
        dependencies=[auth_dep],
    )
    async def create_expense(payload: ExpenseCreate) -> dict[str, Any]:
        item = db_service.add_expense(
            payload.amount,
            payload.description,
            category=payload.category,
        )
        _record_audit(
            db_service,
            "organizer",
            "expense_added",
            detail=f"{item['amount']} ({item['category']}): {item['description']}",
        )
        return item

    @app.delete(
        "/api/v1/expenses/{expense_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_expense(expense_id: int) -> dict[str, object]:
        if not db_service.delete_expense(expense_id):
            raise HTTPException(status_code=404, detail="Expense not found")
        _record_audit(db_service, "organizer", "expense_deleted", detail=f"id={expense_id}")
        return {"deleted": expense_id}

    @app.get("/api/v1/creations", dependencies=[auth_dep])
    async def list_creations(
        kind: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> list[dict[str, Any]]:
        return db_service.list_creations(kind=kind, limit=limit)

    @app.post(
        "/api/v1/creations",
        status_code=status.HTTP_201_CREATED,
        dependencies=[auth_dep],
    )
    async def create_creation(payload: CreationCreate) -> dict[str, Any]:
        item = db_service.add_creation(payload.kind, payload.title, payload.content)
        _record_audit(
            db_service, "organizer", "creation_saved", detail=f"{item['kind']}: {item['title']}"
        )
        return item

    @app.delete(
        "/api/v1/creations/{creation_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_creation(creation_id: int) -> dict[str, object]:
        if not db_service.delete_creation(creation_id):
            raise HTTPException(status_code=404, detail="Creation not found")
        _record_audit(db_service, "organizer", "creation_deleted", detail=f"id={creation_id}")
        return {"deleted": creation_id}


def _register_music_routes(
    app: FastAPI,
    cfg: Settings,
    auth_dep: Any,
) -> None:
    music_root = Path(cfg.music_dir).resolve()
    allowed_exts = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}

    @app.get("/api/v1/music", dependencies=[auth_dep])
    async def list_music_tracks() -> list[dict[str, str]]:
        if not music_root.is_dir():
            return []
        return [
            {"name": p.stem, "filename": p.name}
            for p in sorted(music_root.iterdir())
            if p.is_file() and p.suffix.lower() in allowed_exts
        ]

    @app.get(
        "/api/v1/music/stream/{filename}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def stream_music_track(filename: str) -> FileResponse:
        target = (music_root / filename).resolve()
        if not target.is_relative_to(music_root) or not target.is_file():
            raise HTTPException(status_code=404, detail="Track not found")
        if target.suffix.lower() not in allowed_exts:
            raise HTTPException(status_code=404, detail="Track not found")
        return FileResponse(target)


class _AppContainer:
    """Holds lazily initialized or injected server dependencies."""

    def __init__(
        self,
        cfg: Settings,
        *,
        asr: ASRProtocol | None = None,
        tts: TTSProtocol | None = None,
        matcher: CommandMatcher | None = None,
        brain: BrainProtocol | None = None,
        db: AssistantDB | None = None,
    ) -> None:
        self.cfg = cfg
        self.asr = asr
        self.tts = tts
        self.matcher = matcher
        self.brain = brain if brain is not None else get_brain(cfg)
        self.owns_db = db is None
        self.db = db if db is not None else AssistantDB(cfg.db_path)
        self.router: ActionRouter | None = None
        self._asr_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._llm_lock = threading.Lock()
        self.inference_sem = asyncio.Semaphore(2)

    def get_asr(self) -> ASRProtocol:
        with self._asr_lock:
            if self.asr is None:
                self.asr = get_asr(
                    model_size=self.cfg.asr_model,
                    beam_size=self.cfg.asr_beam_size,
                    cpu_threads=self.cfg.cpu_threads,
                )
            return self.asr

    def get_tts(self) -> TTSProtocol:
        with self._tts_lock:
            if self.tts is None:
                self.tts = get_tts(
                    lang_code=self.cfg.tts_lang,
                    cpu_threads=self.cfg.cpu_threads,
                    voice=self.cfg.tts_voice,
                )
            return self.tts

    def get_router(self) -> ActionRouter:
        with self._llm_lock:
            if self.matcher is None:
                self.matcher = build_matcher(self.cfg)
            if self.router is None:
                self.router = ActionRouter(
                    self.matcher,
                    db=self.db,
                    brain=self.brain,
                    memory_turns=self.cfg.llm_memory_turns,
                    music_dir=self.cfg.music_dir,
                )
            return self.router

    def get_llm_settings(self) -> LLMSettingsResponse:
        with self._llm_lock:
            return _llm_settings_response(self.cfg)

    def update_llm_settings(
        self,
        payload: LLMSettingsUpdate,
        *,
        env_path: Path | None = None,
    ) -> LLMSettingsResponse:
        with self._llm_lock:
            if payload.clear_llm_api_key:
                next_api_key: str | None = None
            elif payload.llm_api_key is not None:
                next_api_key = payload.llm_api_key
            else:
                if self.cfg.llm_api_key:
                    same_provider = payload.llm_provider == self.cfg.llm_provider
                    same_url = _same_url_target(payload.llm_base_url, self.cfg.llm_base_url)
                    if not (same_provider and same_url):
                        raise ValueError(
                            "Re-enter llm_api_key (or set clear_llm_api_key=true) "
                            "when changing llm_provider or llm_base_url"
                        )
                next_api_key = self.cfg.llm_api_key

            next_cfg = self.cfg.model_copy(
                update={
                    "llm_provider": payload.llm_provider,
                    "llm_model": payload.llm_model,
                    "llm_api_key": next_api_key,
                    "llm_base_url": payload.llm_base_url,
                    "llm_timeout_s": payload.llm_timeout_s,
                    "llm_max_tokens": payload.llm_max_tokens,
                    "llm_memory_turns": payload.llm_memory_turns,
                }
            )
            new_brain = get_brain(next_cfg)
            if env_path is not None:
                _persist_env_updates(
                    env_path,
                    {
                        "ASSISTANT_LLM_PROVIDER": next_cfg.llm_provider,
                        "ASSISTANT_LLM_MODEL": next_cfg.llm_model,
                        "ASSISTANT_LLM_API_KEY": next_cfg.llm_api_key or "",
                        "ASSISTANT_LLM_BASE_URL": next_cfg.llm_base_url,
                        "ASSISTANT_LLM_TIMEOUT_S": str(next_cfg.llm_timeout_s),
                        "ASSISTANT_LLM_MAX_TOKENS": str(next_cfg.llm_max_tokens),
                        "ASSISTANT_LLM_MEMORY_TURNS": str(next_cfg.llm_memory_turns),
                    },
                )
            self.cfg = next_cfg
            self.brain = new_brain
            if self.router is not None:
                self.router.update_llm(
                    brain=new_brain,
                    memory_turns=next_cfg.llm_memory_turns,
                )
            return _llm_settings_response(next_cfg)


def _make_auth_dependency(
    expected_key: str | None,
    *,
    db_service: AssistantDB | None = None,
) -> Any:
    def verify_api_key(
        x_api_key: Annotated[str | None, Header()] = None,
        authorization: Annotated[str | None, Header()] = None,
    ) -> None:
        if not expected_key:
            return
        candidate = x_api_key or _extract_bearer_token(authorization)
        if not _constant_time_equals(candidate, expected_key):
            _record_audit(
                db_service,
                "auth",
                "auth_rejected",
                status="warn",
                detail="Invalid or missing API key",
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key",
            )

    return Depends(verify_api_key)


def _build_lifespan(
    container: _AppContainer,
    *,
    preload: bool,
    log_handler: logging.Handler,
) -> Any:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if preload:
            await asyncio.to_thread(container.get_asr)
            tts_svc = await asyncio.to_thread(container.get_tts)
            warm_up = getattr(tts_svc, "warm_up", None)
            if callable(warm_up):
                await asyncio.to_thread(warm_up)
            container.get_router()
            if container.cfg.llm_provider == "ollama":
                asyncio.create_task(asyncio.to_thread(warm_up_ollama, container.cfg))
            logger.info("api_models_preloaded")
        try:
            yield
        finally:
            logging.getLogger().removeHandler(log_handler)
            if container.owns_db:
                container.db.close()

    return lifespan


def create_app(
    settings: Settings | None = None,
    asr: ASRProtocol | None = None,
    tts: TTSProtocol | None = None,
    matcher: CommandMatcher | None = None,
    brain: BrainProtocol | None = None,
    db: AssistantDB | None = None,
    *,
    preload: bool = False,
    env_path: Path | None = None,
) -> FastAPI:
    """Create and configure the headless FastAPI mobile API application."""
    cfg = settings or Settings()
    if not is_loopback_host(cfg.api_host) and not cfg.api_key and not cfg.api_allow_insecure:
        raise RuntimeError(
            "ASSISTANT_API_KEY is required when binding to a non-loopback host "
            "(set ASSISTANT_API_ALLOW_INSECURE=true only for local testing)."
        )
    configure_cpu_threads(cfg.cpu_threads)

    if not cfg.api_key:
        logger.warning("api_key_not_configured", msg="API endpoints are unauthenticated")

    container = _AppContainer(
        cfg,
        asr=asr,
        tts=tts,
        matcher=matcher,
        brain=brain,
        db=db,
    )
    log_buffer: deque[dict[str, str]] = deque(maxlen=_MAX_LOG_ENTRIES)
    log_lock = threading.Lock()
    _append_server_log(log_buffer, log_lock, "INFO", "server_ready", f"llm={cfg.llm_provider}")

    class _BufferLogHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                _append_server_log(
                    log_buffer,
                    log_lock,
                    record.levelname,
                    record.name,
                    self.format(record)[:240],
                )

    root_logger = logging.getLogger()
    root_logger.handlers[:] = [
        h for h in root_logger.handlers if type(h).__name__ != "_BufferLogHandler"
    ]
    log_handler = _BufferLogHandler()
    root_logger.addHandler(log_handler)

    app = FastAPI(
        title="Voice Assistant Mobile API",
        version="0.2.0",
        lifespan=_build_lifespan(container, preload=preload, log_handler=log_handler),
    )
    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg.cors_origins),
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "X-API-Key", "Content-Type"],
        )

    @app.get("/health")
    async def health() -> dict[str, object]:
        """Return server health status for monitoring and reverse proxies."""
        llm_info = await asyncio.to_thread(container.get_llm_settings)
        return {
            "status": "ok",
            "assistant_name": cfg.name,
            "allowed_languages": llm_info.supported_languages,
            "supports_tamil": llm_info.supports_tamil,
            "supports_thanglish": llm_info.supports_thanglish,
            "llm_provider": llm_info.llm_provider,
            "llm_model": llm_info.llm_model,
            "language_note": llm_info.language_note,
            "asr_loaded": container.asr is not None,
            "tts_loaded": container.tts is not None,
        }

    auth_dep = _make_auth_dependency(cfg.api_key, db_service=container.db)

    @app.get("/api/v1/logs", dependencies=[auth_dep])
    async def get_recent_logs() -> list[dict[str, str]]:
        """Return recent server API/WebSocket events."""
        with log_lock:
            return list(log_buffer)

    @app.get("/api/v1/audit", dependencies=[auth_dep])
    async def get_audit_trail(
        category: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> dict[str, Any]:
        """Return persistent server audit trail and summary counts."""
        return {
            "items": container.db.list_audit_logs(category=category, limit=limit),
            "summary": container.db.audit_summary(),
        }

    @app.get("/api/v1/settings/llm", dependencies=[auth_dep])
    async def get_llm_settings() -> LLMSettingsResponse:
        """Return current AI Brain (LLM) settings (with API key masked)."""
        return await asyncio.to_thread(container.get_llm_settings)

    @app.patch("/api/v1/settings/llm", dependencies=[auth_dep])
    async def update_llm_settings(payload: LLMSettingsUpdate) -> LLMSettingsResponse:
        """Validate, persist, and hot-swap updated AI Brain (LLM) settings."""
        try:
            updated = await asyncio.to_thread(
                container.update_llm_settings,
                payload,
                env_path=env_path,
            )
        except ValueError as exc:
            _record_audit(
                container.db,
                "settings",
                "llm_settings_rejected",
                status="warn",
                detail=str(exc),
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        _record_audit(
            container.db,
            "settings",
            "llm_settings_updated",
            status="ok",
            detail=(
                f"provider={updated.llm_provider} model={updated.llm_model} "
                f"langs={','.join(updated.supported_languages)}"
            ),
        )
        _append_server_log(
            log_buffer,
            log_lock,
            "INFO",
            "llm_settings_updated",
            f"provider={updated.llm_provider} model={updated.llm_model}",
        )
        logger.info(
            "llm_settings_updated",
            provider=updated.llm_provider,
            model=updated.llm_model,
            timeout_s=updated.llm_timeout_s,
            max_tokens=updated.llm_max_tokens,
            memory_turns=updated.llm_memory_turns,
        )
        return updated

    _register_voice_routes(
        app,
        cfg,
        auth_dep,
        container.get_asr,
        container.get_tts,
        container.get_router,
        log_buffer,
        log_lock,
        container.inference_sem,
        container.db,
    )
    _register_todo_reminder_routes(app, auth_dep, container.db)
    _register_contact_note_routes(app, auth_dep, container.db)
    _register_expense_creation_routes(app, auth_dep, container.db)
    _register_music_routes(app, cfg, auth_dep)
    return app


def run() -> None:
    """Run the headless Mobile API server with uvicorn."""
    settings = Settings()
    configure_logging(settings.log_level)
    app = create_app(settings=settings, preload=True, env_path=Path(".env"))
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
    )
