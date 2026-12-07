"""Headless FastAPI server exposing ASR, NLU, AI Brain, TTS, and organizer APIs."""

from __future__ import annotations

import asyncio
import base64
import hmac
import io
import logging
import re
import tempfile
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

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
from pydantic import BaseModel, Field

from assistant.asr.whisper_asr import get_asr
from assistant.brain.llm_brain import BrainProtocol, get_brain
from assistant.config import Settings
from assistant.core.engine import ASRProtocol, TTSProtocol
from assistant.logging_setup import configure_logging
from assistant.main import build_matcher
from assistant.nlu.matcher import CommandMatcher
from assistant.storage.db import AssistantDB
from assistant.tools.action_router import ActionRouter
from assistant.tts.kokoro_tts import configure_cpu_threads, get_tts

logger = structlog.get_logger(__name__)

_SAFE_SUFFIX_RE = re.compile(r"^\.[a-z0-9]{1,8}$")
_NOT_FOUND_RESPONSE: dict[int | str, dict[str, Any]] = {404: {"description": "Not found"}}
_MAX_LOG_ENTRIES = 100


def _append_server_log(
    log_buffer: deque[dict[str, str]],
    level: str,
    event: str,
    detail: str = "",
) -> None:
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


class TTSRequest(BaseModel):
    """Request payload for text-to-speech synthesis."""

    text: str = Field(min_length=1, max_length=1000)
    voice: str | None = Field(default=None, pattern="^(male|female)$")


class ChatRequest(BaseModel):
    """Request payload for a text-only assistant turn."""

    text: str = Field(min_length=1, max_length=1000)
    include_audio: bool = True
    session_id: str = Field(default="default", min_length=1, max_length=64)
    language_mode: str = Field(default="auto", pattern="^(auto|english|tamil|thanglish)$")
    voice: str | None = Field(default=None, pattern="^(male|female)$")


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


class TodoPatch(BaseModel):
    """Update completion state of a to-do item."""

    done: bool


class ReminderCreate(BaseModel):
    """Create a new reminder."""

    title: str = Field(min_length=1, max_length=200)
    due_at: str = Field(min_length=4, max_length=64)


class ContactCreate(BaseModel):
    """Create or update a contact for voice calling."""

    name: str = Field(min_length=1, max_length=100)
    phone: str = Field(min_length=3, max_length=30)


class NoteCreate(BaseModel):
    """Create a quick note."""

    content: str = Field(min_length=1, max_length=1000)


class ExpenseCreate(BaseModel):
    """Create a personal expense entry."""

    amount: float = Field(gt=0)
    description: str = Field(min_length=1, max_length=200)
    category: str = Field(default="General", min_length=1, max_length=50)


class CreationCreate(BaseModel):
    """Save a story, song, or idea."""

    kind: str = Field(pattern="^(story|song|idea)$")
    title: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=4000)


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
                return transcribe_array(samples, int(sample_rate), language_mode=language_mode)
            except TypeError:
                return transcribe_array(samples, int(sample_rate))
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


def _verify_ws_api_key(websocket: WebSocket, expected_key: str | None) -> bool:
    if not expected_key:
        return True
    candidate = (
        websocket.headers.get("x-api-key")
        or _extract_bearer_token(websocket.headers.get("authorization"))
        or websocket.query_params.get("api_key")
    )
    return bool(candidate and hmac.compare_digest(candidate, expected_key))


_ERR_AUDIO_TOO_LARGE = "Audio exceeds size limit"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|\n+")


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
    if state.transcribing_partial or len(state.buffer) < 1536:
        return
    state.transcribing_partial = True
    try:
        snapshot = bytes(state.buffer)
        partial_text, partial_lang = await asyncio.to_thread(
            _transcribe_upload_bytes,
            get_asr_service(),
            snapshot,
            state.suffix,
            language_mode=state.language_mode,
        )
        if partial_text:
            await websocket.send_json(
                {
                    "type": "partial_transcript",
                    "transcript": partial_text,
                    "language": partial_lang,
                }
            )
    except Exception:
        pass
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
    _append_server_log(log_buffer, "INFO", "ws_stream_turn", "Streamed turn completed")


async def _dispatch_ws_message(
    websocket: WebSocket,
    msg: dict[str, Any],
    state: _WsStreamState,
    cfg: Settings,
    get_asr_service: Callable[[], ASRProtocol],
    get_tts_service: Callable[[], TTSProtocol],
    get_router_service: Callable[[], ActionRouter],
    log_buffer: deque[dict[str, str]],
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
        state.suffix = _safe_audio_suffix(str(msg.get("filename") or "stream.aac"))
        state.session_id = str(msg.get("session_id") or "default")[:64]
        state.language_mode = lang if lang in ("auto", "english", "tamil", "thanglish") else "auto"
        state.voice = raw_voice if raw_voice in ("male", "female") else None
        state.include_audio = bool(msg.get("include_audio", True))
        return
    if msg_type == "chunk":
        await _handle_ws_stream_chunk(websocket, msg, state, cfg, get_asr_service)
        return
    if msg_type == "end":
        await _handle_ws_stream_end(
            websocket,
            msg,
            state,
            cfg,
            get_asr_service,
            get_tts_service,
            get_router_service,
            log_buffer,
        )
        return
    await _handle_ws_turn(
        websocket,
        msg,
        cfg,
        get_asr_service,
        get_tts_service,
        get_router_service,
    )
    _append_server_log(log_buffer, "INFO", "ws_turn", "Turn streamed")


async def _run_ws_session(
    websocket: WebSocket,
    cfg: Settings,
    get_asr_service: Callable[[], ASRProtocol],
    get_tts_service: Callable[[], TTSProtocol],
    get_router_service: Callable[[], ActionRouter],
    log_buffer: deque[dict[str, str]],
) -> None:
    """Authenticate and loop over WebSocket voice turns until disconnect."""
    if not _verify_ws_api_key(websocket, cfg.api_key):
        await websocket.close(code=4401)
        return
    await websocket.accept()
    _append_server_log(log_buffer, "INFO", "ws_connected", "Mobile WebSocket opened")
    state = _WsStreamState()
    try:
        while True:
            msg = await websocket.receive_json()
            if isinstance(msg, dict):
                await _dispatch_ws_message(
                    websocket,
                    msg,
                    state,
                    cfg,
                    get_asr_service,
                    get_tts_service,
                    get_router_service,
                    log_buffer,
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
        wav_bytes = await asyncio.to_thread(
            _synthesize_wav,
            get_tts_service(),
            payload.text,
            payload.voice,
        )
        if not wav_bytes:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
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

        result = await asyncio.to_thread(_run_turn)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        _append_server_log(
            log_buffer,
            "INFO",
            "http_turn",
            f"cmd={result.command} lang={result.language} {elapsed_ms}ms",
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
            "INFO",
            "http_chat",
            f"cmd={result.command} {elapsed_ms}ms",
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
        return db_service.add_todo(payload.title)

    @app.patch(
        "/api/v1/todos/{todo_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def update_todo(todo_id: int, payload: TodoPatch) -> dict[str, object]:
        if not db_service.set_todo_done(todo_id, payload.done):
            raise HTTPException(status_code=404, detail="Todo not found")
        return {"id": todo_id, "done": payload.done}

    @app.delete(
        "/api/v1/todos/{todo_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_todo(todo_id: int) -> dict[str, object]:
        if not db_service.delete_todo(todo_id):
            raise HTTPException(status_code=404, detail="Todo not found")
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
        return db_service.add_reminder(payload.title, payload.due_at)

    @app.patch(
        "/api/v1/reminders/{reminder_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def update_reminder(reminder_id: int, payload: TodoPatch) -> dict[str, object]:
        if not db_service.set_reminder_done(reminder_id, payload.done):
            raise HTTPException(status_code=404, detail="Reminder not found")
        return {"id": reminder_id, "done": payload.done}

    @app.delete(
        "/api/v1/reminders/{reminder_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_reminder(reminder_id: int) -> dict[str, object]:
        if not db_service.delete_reminder(reminder_id):
            raise HTTPException(status_code=404, detail="Reminder not found")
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
        return db_service.upsert_contact(payload.name, payload.phone)

    @app.delete(
        "/api/v1/contacts/{contact_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_contact(contact_id: int) -> dict[str, object]:
        if not db_service.delete_contact(contact_id):
            raise HTTPException(status_code=404, detail="Contact not found")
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
        return db_service.add_note(payload.content)

    @app.delete(
        "/api/v1/notes/{note_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_note(note_id: int) -> dict[str, object]:
        if not db_service.delete_note(note_id):
            raise HTTPException(status_code=404, detail="Note not found")
        return {"deleted": note_id}

    @app.delete("/api/v1/memory/{session_id}", dependencies=[auth_dep])
    async def clear_session_memory(session_id: str) -> dict[str, object]:
        deleted = db_service.clear_memory(session_id)
        return {"session_id": session_id, "cleared": deleted}


def _register_expense_creation_routes(
    app: FastAPI,
    auth_dep: Any,
    db_service: AssistantDB,
) -> None:
    @app.get("/api/v1/expenses", dependencies=[auth_dep])
    async def list_expenses(limit: int = 50) -> list[dict[str, Any]]:
        return db_service.list_expenses(limit=limit)

    @app.post(
        "/api/v1/expenses",
        status_code=status.HTTP_201_CREATED,
        dependencies=[auth_dep],
    )
    async def create_expense(payload: ExpenseCreate) -> dict[str, Any]:
        return db_service.add_expense(
            payload.amount,
            payload.description,
            category=payload.category,
        )

    @app.delete(
        "/api/v1/expenses/{expense_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_expense(expense_id: int) -> dict[str, object]:
        if not db_service.delete_expense(expense_id):
            raise HTTPException(status_code=404, detail="Expense not found")
        return {"deleted": expense_id}

    @app.get("/api/v1/creations", dependencies=[auth_dep])
    async def list_creations(kind: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return db_service.list_creations(kind=kind, limit=limit)

    @app.post(
        "/api/v1/creations",
        status_code=status.HTTP_201_CREATED,
        dependencies=[auth_dep],
    )
    async def create_creation(payload: CreationCreate) -> dict[str, Any]:
        return db_service.add_creation(payload.kind, payload.title, payload.content)

    @app.delete(
        "/api/v1/creations/{creation_id}",
        dependencies=[auth_dep],
        responses=_NOT_FOUND_RESPONSE,
    )
    async def delete_creation(creation_id: int) -> dict[str, object]:
        if not db_service.delete_creation(creation_id):
            raise HTTPException(status_code=404, detail="Creation not found")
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

    def get_asr(self) -> ASRProtocol:
        if self.asr is None:
            self.asr = get_asr(
                model_size=self.cfg.asr_model,
                beam_size=self.cfg.asr_beam_size,
                cpu_threads=self.cfg.cpu_threads,
            )
        return self.asr

    def get_tts(self) -> TTSProtocol:
        if self.tts is None:
            self.tts = get_tts(
                lang_code=self.cfg.tts_lang,
                cpu_threads=self.cfg.cpu_threads,
                voice=self.cfg.tts_voice,
            )
        return self.tts

    def get_router(self) -> ActionRouter:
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


def _make_auth_dependency(expected_key: str | None) -> Any:
    def verify_api_key(
        x_api_key: Annotated[str | None, Header()] = None,
        authorization: Annotated[str | None, Header()] = None,
    ) -> None:
        if not expected_key:
            return
        candidate = x_api_key or _extract_bearer_token(authorization)
        if not candidate or not hmac.compare_digest(candidate, expected_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key",
            )

    return Depends(verify_api_key)


def _build_lifespan(container: _AppContainer, *, preload: bool) -> Any:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if preload:
            await asyncio.to_thread(container.get_asr)
            await asyncio.to_thread(container.get_tts)
            container.get_router()
            logger.info("api_models_preloaded")
        try:
            yield
        finally:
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
) -> FastAPI:
    """Create and configure the headless FastAPI mobile API application."""
    cfg = settings or Settings()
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
    _append_server_log(log_buffer, "INFO", "server_ready", f"llm={cfg.llm_provider}")

    class _BufferLogHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                _append_server_log(
                    log_buffer,
                    record.levelname,
                    record.name,
                    self.format(record)[:240],
                )

    root_logger = logging.getLogger()
    if not any(type(h).__name__ == "_BufferLogHandler" for h in root_logger.handlers):
        root_logger.addHandler(_BufferLogHandler())
    app = FastAPI(
        title="Voice Assistant Mobile API",
        version="0.2.0",
        lifespan=_build_lifespan(container, preload=preload),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, object]:
        """Return server health status for monitoring and reverse proxies."""
        return {
            "status": "ok",
            "assistant_name": cfg.name,
            "allowed_languages": ["auto", "english", "tamil", "thanglish"],
            "asr_loaded": container.asr is not None,
            "tts_loaded": container.tts is not None,
            "llm_provider": cfg.llm_provider,
        }

    auth_dep = _make_auth_dependency(cfg.api_key)

    @app.get("/api/v1/logs", dependencies=[auth_dep])
    async def get_recent_logs() -> list[dict[str, str]]:
        """Return recent server API/WebSocket events."""
        return list(log_buffer)

    _register_voice_routes(
        app,
        cfg,
        auth_dep,
        container.get_asr,
        container.get_tts,
        container.get_router,
        log_buffer,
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
    app = create_app(settings=settings, preload=True)
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
    )
