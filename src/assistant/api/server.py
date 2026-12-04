"""Headless FastAPI server exposing ASR, NLU, and TTS for mobile clients."""

from __future__ import annotations

import asyncio
import base64
import hmac
import re
import tempfile
import time
from pathlib import Path
from typing import Annotated

import structlog
import uvicorn
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel, Field

from assistant.asr.whisper_asr import get_asr
from assistant.brain.llm_brain import BrainProtocol, get_brain
from assistant.config import Settings
from assistant.core.engine import ASRProtocol, TTSProtocol, resolve_reply
from assistant.logging_setup import configure_logging
from assistant.main import build_matcher
from assistant.nlu.matcher import CommandMatcher
from assistant.tts.kokoro_tts import configure_cpu_threads, get_tts

logger = structlog.get_logger(__name__)

_SAFE_SUFFIX_RE = re.compile(r"^\.[a-z0-9]{1,8}$")


class ASRResponse(BaseModel):
    """Response payload for speech-to-text transcription."""

    text: str
    language: str


class TTSRequest(BaseModel):
    """Request payload for text-to-speech synthesis."""

    text: str = Field(min_length=1, max_length=1000)


class TurnResponse(BaseModel):
    """Response payload for a full voice turn (ASR -> NLU -> TTS)."""

    transcript: str
    language: str
    command: str
    reply: str
    audio_base64: str | None = None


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


def create_app(
    settings: Settings | None = None,
    asr: ASRProtocol | None = None,
    tts: TTSProtocol | None = None,
    matcher: CommandMatcher | None = None,
    brain: BrainProtocol | None = None,
) -> FastAPI:
    """Create and configure the headless FastAPI mobile API application."""
    cfg = settings or Settings()
    configure_cpu_threads(cfg.cpu_threads)

    if not cfg.api_key:
        logger.warning("api_key_not_configured", msg="API endpoints are unauthenticated")

    asr_service = asr
    tts_service = tts
    matcher_service = matcher
    brain_service = brain if brain is not None else get_brain(cfg)

    def get_asr_service() -> ASRProtocol:
        nonlocal asr_service
        if asr_service is None:
            asr_service = get_asr(
                model_size=cfg.asr_model,
                beam_size=cfg.asr_beam_size,
                cpu_threads=cfg.cpu_threads,
            )
        return asr_service

    def get_tts_service() -> TTSProtocol:
        nonlocal tts_service
        if tts_service is None:
            tts_service = get_tts(
                lang_code=cfg.tts_lang,
                cpu_threads=cfg.cpu_threads,
            )
        return tts_service

    def get_matcher_service() -> CommandMatcher:
        nonlocal matcher_service
        if matcher_service is None:
            matcher_service = build_matcher(cfg)
        return matcher_service

    def verify_api_key(
        x_api_key: Annotated[str | None, Header()] = None,
        authorization: Annotated[str | None, Header()] = None,
    ) -> None:
        if not cfg.api_key:
            return
        candidate = x_api_key or _extract_bearer_token(authorization)
        if not candidate or not hmac.compare_digest(candidate, cfg.api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key",
            )

    app = FastAPI(title="Voice Assistant Mobile API", version="0.1.0")

    @app.get("/health")
    async def health() -> dict[str, object]:
        """Return server health status for monitoring and reverse proxies."""
        return {
            "status": "ok",
            "asr_loaded": asr_service is not None,
            "tts_loaded": tts_service is not None,
            "llm_provider": cfg.llm_provider,
        }

    @app.post(
        "/api/v1/asr",
        response_model=ASRResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def transcribe_audio(file: UploadFile = File(...)) -> ASRResponse:
        """Transcribe an uploaded audio file into text."""
        audio_bytes = await _read_bounded_upload(file, cfg.api_max_audio_bytes)
        suffix = _safe_audio_suffix(file.filename)

        def _run() -> tuple[str, str]:
            with tempfile.TemporaryDirectory(prefix="assistant_api_asr_") as tmp_dir:
                tmp_path = Path(tmp_dir) / f"input{suffix}"
                tmp_path.write_bytes(audio_bytes)
                return get_asr_service().transcribe_file(tmp_path)

        text, language = await asyncio.to_thread(_run)
        return ASRResponse(text=text, language=language)

    @app.post(
        "/api/v1/tts",
        dependencies=[Depends(verify_api_key)],
    )
    async def synthesize_speech(payload: TTSRequest) -> Response:
        """Synthesize text into 16-bit PCM WAV audio."""
        wav_bytes = await asyncio.to_thread(
            get_tts_service().synthesize_wav_bytes,
            payload.text,
        )
        if not wav_bytes:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No audio generated for provided text",
            )
        return Response(content=wav_bytes, media_type="audio/wav")

    @app.post(
        "/api/v1/turn",
        response_model=TurnResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def process_turn(
        file: UploadFile = File(...),
        include_audio: Annotated[bool, Query()] = True,
    ) -> TurnResponse:
        """Run a complete mobile voice turn: ASR -> NLU -> optional TTS."""
        t0 = time.perf_counter()
        audio_bytes = await _read_bounded_upload(file, cfg.api_max_audio_bytes)
        suffix = _safe_audio_suffix(file.filename)

        def _run_turn() -> TurnResponse:
            with tempfile.TemporaryDirectory(prefix="assistant_api_turn_") as tmp_dir:
                tmp_path = Path(tmp_dir) / f"turn{suffix}"
                tmp_path.write_bytes(audio_bytes)
                transcript, language = get_asr_service().transcribe_file(tmp_path)

            command, reply = resolve_reply(
                transcript,
                get_matcher_service(),
                brain=brain_service,
            )

            audio_b64: str | None = None
            if include_audio:
                wav_bytes = get_tts_service().synthesize_wav_bytes(reply)
                if wav_bytes:
                    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

            return TurnResponse(
                transcript=transcript,
                language=language,
                command=command,
                reply=reply,
                audio_base64=audio_b64,
            )

        result = await asyncio.to_thread(_run_turn)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "api_turn_completed",
            command=result.command,
            language=result.language,
            elapsed_ms=round(elapsed_ms, 1),
        )
        return result

    return app


def run() -> None:
    """Run the headless Mobile API server with uvicorn."""
    settings = Settings()
    configure_logging(settings.log_level)
    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
    )
