"""Unit tests for the headless Mobile API server."""

from __future__ import annotations

import base64
import re
from pathlib import Path

from fastapi.testclient import TestClient

from assistant.api.server import create_app
from assistant.brain.llm_brain import BrainProtocol
from assistant.config import Settings
from assistant.nlu.matcher import Command, CommandMatcher
from assistant.storage.db import AssistantDB


class _FakeASR:
    def __init__(self, text: str = "what time is it", language: str = "en") -> None:
        self._text = text
        self._language = language

    def transcribe_file(self, path: Path) -> tuple[str, str]:
        assert path.exists()
        return self._text, self._language


class _FakeTTS:
    def __init__(self, wav_bytes: bytes = b"RIFFfakewav") -> None:
        self._wav_bytes = wav_bytes

    def synthesize_wav_bytes(self, text: str) -> bytes:
        return self._wav_bytes if text else b""


def _build_matcher() -> CommandMatcher:
    return CommandMatcher(
        [
            Command(
                name="time",
                patterns=(re.compile(r"\btime\b", re.IGNORECASE),),
                handler=lambda _text: "It is 10:00 AM",
            ),
        ]
    )


def _make_client(
    *,
    api_key: str | None = None,
    max_audio_bytes: int = 1024 * 1024,
    asr_text: str = "what time is it",
    brain: BrainProtocol | None = None,
    db: AssistantDB | None = None,
) -> TestClient:
    settings = Settings(
        _env_file=None,
        api_key=api_key,
        api_max_audio_bytes=max_audio_bytes,
    )
    app = create_app(
        settings=settings,
        asr=_FakeASR(text=asr_text),
        tts=_FakeTTS(),
        matcher=_build_matcher(),
        brain=brain,
        db=db or AssistantDB(":memory:"),
    )
    return TestClient(app)


def test_health_endpoint() -> None:
    """Health endpoint returns ok without authentication."""
    client = _make_client(api_key="secret-token")
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_api_key_auth_enforced() -> None:
    """Protected endpoints require a valid X-API-Key or Bearer token when configured."""
    client = _make_client(api_key="secret-token")

    res_missing = client.post("/api/v1/tts", json={"text": "hello"})
    assert res_missing.status_code == 401

    res_wrong = client.post(
        "/api/v1/tts",
        json={"text": "hello"},
        headers={"X-API-Key": "wrong"},
    )
    assert res_wrong.status_code == 401

    res_header = client.post(
        "/api/v1/tts",
        json={"text": "hello"},
        headers={"X-API-Key": "secret-token"},
    )
    assert res_header.status_code == 200
    assert res_header.content == b"RIFFfakewav"

    res_bearer = client.post(
        "/api/v1/tts",
        json={"text": "hello"},
        headers={"Authorization": "Bearer secret-token"},
    )
    assert res_bearer.status_code == 200


def test_asr_endpoint() -> None:
    """ASR endpoint transcribes uploaded audio bytes."""
    client = _make_client(asr_text="hello world")
    res = client.post(
        "/api/v1/asr",
        files={"file": ("clip.wav", b"fake-audio-bytes", "audio/wav")},
    )
    assert res.status_code == 200
    assert res.json() == {"text": "hello world", "language": "en"}


def test_turn_endpoint_matched_and_unmatched() -> None:
    """Turn endpoint runs ASR -> NLU -> TTS and returns base64 WAV audio."""
    client = _make_client(asr_text="what time is it")
    res = client.post(
        "/api/v1/turn",
        files={"file": ("turn.wav", b"fake-audio-bytes", "audio/wav")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["transcript"] == "what time is it"
    assert body["command"] == "time"
    assert body["reply"] == "It is 10:00 AM"
    assert base64.b64decode(body["audio_base64"]) == b"RIFFfakewav"

    client_no_audio = _make_client(asr_text="unknown phrase")
    res_unmatched = client_no_audio.post(
        "/api/v1/turn?include_audio=false",
        files={"file": ("turn.wav", b"fake-audio-bytes", "audio/wav")},
    )
    assert res_unmatched.status_code == 200
    body_unmatched = res_unmatched.json()
    assert body_unmatched["command"] == "unmatched"
    assert body_unmatched["audio_base64"] is None


def test_upload_validation() -> None:
    """Empty and oversized audio uploads are rejected with 400 and 413."""
    client = _make_client(max_audio_bytes=1024)

    res_empty = client.post(
        "/api/v1/asr",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert res_empty.status_code == 400

    res_large = client.post(
        "/api/v1/asr",
        files={"file": ("big.wav", b"x" * 1025, "audio/wav")},
    )
    assert res_large.status_code == 413


class _FakeBrain:
    def __init__(self, reply: str = "Paris is the capital of France.", fail: bool = False) -> None:
        self._reply = reply
        self._fail = fail

    def generate(self, user_text: str) -> str:
        if self._fail:
            raise RuntimeError("LLM offline")
        return self._reply


def test_turn_hybrid_brain_fallback() -> None:
    """Rules win when matched; unmatched queries fall back to AI brain."""
    # 1. Rule matches -> brain is not used
    client_rule = _make_client(asr_text="what time is it", brain=_FakeBrain())
    res_rule = client_rule.post(
        "/api/v1/turn?include_audio=false",
        files={"file": ("turn.wav", b"fake-audio-bytes", "audio/wav")},
    )
    assert res_rule.status_code == 200
    assert res_rule.json()["command"] == "time"

    # 2. Unmatched -> AI brain answers
    client_ai = _make_client(asr_text="what is the capital of france", brain=_FakeBrain())
    res_ai = client_ai.post(
        "/api/v1/turn?include_audio=false",
        files={"file": ("turn.wav", b"fake-audio-bytes", "audio/wav")},
    )
    assert res_ai.status_code == 200
    assert res_ai.json()["command"] == "ai_brain"
    assert res_ai.json()["reply"] == "Paris is the capital of France."

    # 3. Brain failure -> graceful unmatched fallback
    client_fail = _make_client(asr_text="hello", brain=_FakeBrain(fail=True))
    res_fail = client_fail.post(
        "/api/v1/turn?include_audio=false",
        files={"file": ("turn.wav", b"fake-audio-bytes", "audio/wav")},
    )
    assert res_fail.status_code == 200
    assert res_fail.json()["command"] == "unmatched"


def test_organizer_rest_endpoints() -> None:
    """Todos, reminders, contacts, and notes REST endpoints work end-to-end."""
    client = _make_client()

    todo = client.post("/api/v1/todos", json={"title": "Buy bread"}).json()
    assert todo["title"] == "Buy bread"
    assert len(client.get("/api/v1/todos").json()) == 1
    assert client.patch(f"/api/v1/todos/{todo['id']}", json={"done": True}).status_code == 200

    rem = client.post(
        "/api/v1/reminders",
        json={"title": "Call doctor", "due_at": "2026-12-04T15:00:00Z"},
    )
    assert rem.status_code == 201
    assert len(client.get("/api/v1/reminders").json()) == 1

    contact = client.post("/api/v1/contacts", json={"name": "Mom", "phone": "+919876543210"})
    assert contact.status_code == 201
    assert len(client.get("/api/v1/contacts").json()) == 1


def test_chat_text_endpoint() -> None:
    """Text chat endpoint resolves typed utterances without requiring audio upload."""
    client = _make_client()
    res = client.post(
        "/api/v1/chat",
        json={"text": "what time is it", "include_audio": False, "session_id": "t1"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["transcript"] == "what time is it"
    assert body["command"] == "time"
    assert body["reply"] == "It is 10:00 AM"
    assert body["audio_base64"] is None


def test_websocket_voice_turn_streams_stages() -> None:
    """WebSocket /api/v1/ws/turn streams status, transcript, reply, and audio."""
    client = _make_client(api_key="secret-token", asr_text="what time is it")
    audio_b64 = base64.b64encode(b"fake-audio-bytes").decode("ascii")

    with client.websocket_connect("/api/v1/ws/turn?api_key=secret-token") as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}

        ws.send_json(
            {
                "type": "turn",
                "filename": "clip.m4a",
                "audio_base64": audio_b64,
                "include_audio": True,
                "session_id": "ws1",
                "language_mode": "auto",
            }
        )
        assert ws.receive_json() == {"type": "status", "stage": "transcribing"}
        assert ws.receive_json() == {
            "type": "transcript",
            "transcript": "what time is it",
            "language": "en",
        }
        assert ws.receive_json() == {"type": "status", "stage": "thinking"}
        reply_msg = ws.receive_json()
        assert reply_msg["type"] == "reply"
        assert reply_msg["command"] == "time"
        assert reply_msg["reply"] == "It is 10:00 AM"

        audio_msg = ws.receive_json()
        assert audio_msg["type"] == "audio"
        assert base64.b64decode(audio_msg["audio_base64"]) == b"RIFFfakewav"

