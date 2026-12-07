"""Unit tests for the headless Mobile API server."""

from __future__ import annotations

import base64
import re
import threading
from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from assistant.api.server import _constant_time_equals, _persist_env_updates, create_app
from assistant.brain.llm_brain import BrainProtocol
from assistant.config import Settings
from assistant.nlu.matcher import Command, CommandMatcher
from assistant.storage.db import AssistantDB
from assistant.tools.action_router import ActionRouter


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

    def generate(
        self,
        user_text: str,
        *,
        history: Sequence[dict[str, str]] | None = None,
        context: str | None = None,
    ) -> str:
        _ = (user_text, history, context)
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
    """WebSocket /api/v1/ws/turn authenticates via first frame and streams turn events."""
    client = _make_client(api_key="secret-token", asr_text="what time is it")
    audio_b64 = base64.b64encode(b"fake-audio-bytes").decode("ascii")

    # Query-string api_key must be rejected so credentials never enter server logs
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/api/v1/ws/turn?api_key=secret-token") as _ws_rejected,
    ):
        pass

    with client.websocket_connect("/api/v1/ws/turn") as ws:
        ws.send_json({"type": "auth", "api_key": "secret-token"})
        assert ws.receive_json() == {"type": "auth_ok"}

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
        asr_step = ws.receive_json()
        assert asr_step["type"] == "thinking_step"
        assert asr_step["step"] == "asr_done"

        assert ws.receive_json() == {"type": "status", "stage": "thinking"}
        llm_step = ws.receive_json()
        assert llm_step["type"] == "thinking_step"
        assert llm_step["step"] == "llm_done"

        reply_msg = ws.receive_json()
        assert reply_msg["type"] == "reply"
        assert reply_msg["command"] == "time"
        assert reply_msg["reply"] == "It is 10:00 AM"

        tts_step = ws.receive_json()
        assert tts_step["type"] == "thinking_step"
        assert tts_step["step"] == "tts_synth"

        chunk_msg = ws.receive_json()
        assert chunk_msg["type"] == "audio_chunk"
        assert base64.b64decode(chunk_msg["audio_base64"]) == b"RIFFfakewav"

        audio_msg = ws.receive_json()
        assert audio_msg == {"type": "audio", "audio_base64": None, "streamed": True}


def test_security_and_validation_rejects_public_unauth_and_bad_inputs() -> None:
    """Non-loopback without API key fails closed, and invalid reminder/expense inputs fail 422."""
    with pytest.raises(RuntimeError, match="ASSISTANT_API_KEY"):
        create_app(settings=Settings(_env_file=None, api_host="0.0.0.0", api_key=None))

    client = _make_client()
    assert client.post("/api/v1/todos", json={"title": "   "}).status_code == 422
    assert (
        client.post(
            "/api/v1/reminders",
            json={"title": "Test", "due_at": "not-a-date"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/expenses",
            json={"amount": -10, "description": "tea"},
        ).status_code
        == 422
    )
    assert client.get("/api/v1/expenses?limit=-1").status_code == 422


def test_llm_settings_get_requires_auth_and_masks_api_key() -> None:
    """GET /api/v1/settings/llm enforces auth and never returns the raw LLM API key."""
    settings = Settings(
        _env_file=None,
        api_key="secret-token",
        llm_provider="ollama",
        llm_model="qwen2.5:3b",
        llm_api_key="super-secret-llm-key",
        llm_base_url="http://127.0.0.1:11434",
        llm_timeout_s=18.5,
        llm_max_tokens=512,
        llm_memory_turns=12,
    )
    app = create_app(
        settings=settings,
        asr=_FakeASR(),
        tts=_FakeTTS(),
        matcher=_build_matcher(),
        db=AssistantDB(":memory:"),
    )
    client = TestClient(app)

    assert client.get("/api/v1/settings/llm").status_code == 401
    res = client.get("/api/v1/settings/llm", headers={"X-API-Key": "secret-token"})
    assert res.status_code == 200
    body = res.json()
    assert body["llm_provider"] == "ollama"
    assert body["llm_model"] == "qwen2.5:3b"
    assert body["has_llm_api_key"] is True
    assert body["llm_base_url"] == "http://127.0.0.1:11434"
    assert body["llm_timeout_s"] == 18.5
    assert body["llm_max_tokens"] == 512
    assert body["llm_memory_turns"] == 12
    assert body["supported_languages"] == ["auto", "english", "tamil", "thanglish"]
    assert body["supports_tamil"] is True
    assert "super-secret-llm-key" not in res.text


def test_llm_settings_patch_persists_env_validates_and_clears_key(tmp_path: Path) -> None:
    """PATCH /api/v1/settings/llm validates inputs, persists .env lines, and masks secret."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "ASSISTANT_API_KEY=secret-token\nASSISTANT_LLM_PROVIDER=none\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=None, api_key="secret-token", llm_provider="none")
    app = create_app(
        settings=settings,
        asr=_FakeASR(),
        tts=_FakeTTS(),
        matcher=_build_matcher(),
        db=AssistantDB(":memory:"),
        env_path=env_file,
    )
    client = TestClient(app)
    headers = {"X-API-Key": "secret-token"}

    assert client.patch("/api/v1/settings/llm", json={}).status_code == 401

    res = client.patch(
        "/api/v1/settings/llm",
        headers=headers,
        json={
            "llm_provider": "gemini",
            "llm_model": "gemini-2.0-flash",
            "llm_api_key": "gem-test-key",
            "llm_base_url": "https://generativelanguage.googleapis.com",
            "llm_timeout_s": 22.5,
            "llm_max_tokens": 512,
            "llm_memory_turns": 10,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["llm_provider"] == "gemini"
    assert body["llm_model"] == "gemini-2.0-flash"
    assert body["has_llm_api_key"] is True
    assert body["llm_base_url"] == "https://generativelanguage.googleapis.com"
    assert body["llm_timeout_s"] == 22.5
    assert body["llm_max_tokens"] == 512
    assert body["llm_memory_turns"] == 10
    assert body["supports_tamil"] is True
    assert "gem-test-key" not in res.text

    env_text = env_file.read_text(encoding="utf-8")
    assert "ASSISTANT_API_KEY=secret-token" in env_text
    assert "ASSISTANT_LLM_PROVIDER=gemini" in env_text
    assert "ASSISTANT_LLM_MODEL=gemini-2.0-flash" in env_text
    assert "ASSISTANT_LLM_API_KEY=gem-test-key" in env_text
    assert "ASSISTANT_LLM_BASE_URL=https://generativelanguage.googleapis.com" in env_text
    assert "ASSISTANT_LLM_TIMEOUT_S=22.5" in env_text
    assert "ASSISTANT_LLM_MAX_TOKENS=512" in env_text
    assert "ASSISTANT_LLM_MEMORY_TURNS=10" in env_text

    # Clearing key and switching to ollama clears the stored secret cleanly.
    res_clear = client.patch(
        "/api/v1/settings/llm",
        headers=headers,
        json={
            "llm_provider": "ollama",
            "llm_model": "qwen2.5:3b",
            "clear_llm_api_key": True,
            "llm_base_url": "http://127.0.0.1:11434",
            "llm_timeout_s": 15.0,
            "llm_max_tokens": 256,
            "llm_memory_turns": 8,
        },
    )
    assert res_clear.status_code == 200
    assert res_clear.json()["has_llm_api_key"] is False
    assert "ASSISTANT_LLM_API_KEY=\n" in env_file.read_text(encoding="utf-8")

    # Missing key for Gemini fails 422.
    assert (
        client.patch(
            "/api/v1/settings/llm",
            headers=headers,
            json={
                "llm_provider": "gemini",
                "llm_model": "gemini-2.0-flash",
                "llm_base_url": "https://generativelanguage.googleapis.com",
                "llm_timeout_s": 15.0,
                "llm_max_tokens": 256,
                "llm_memory_turns": 8,
            },
        ).status_code
        == 422
    )

    # Newline injection, bad URL, and out-of-range numbers fail 422.
    assert (
        client.patch(
            "/api/v1/settings/llm",
            headers=headers,
            json={
                "llm_provider": "ollama",
                "llm_model": "qwen\nEVIL=1",
                "llm_base_url": "http://127.0.0.1:11434",
                "llm_timeout_s": 15.0,
                "llm_max_tokens": 256,
                "llm_memory_turns": 8,
            },
        ).status_code
        == 422
    )
    assert (
        client.patch(
            "/api/v1/settings/llm",
            headers=headers,
            json={
                "llm_provider": "ollama",
                "llm_model": "qwen2.5:3b",
                "llm_base_url": "ftp://127.0.0.1:11434",
                "llm_timeout_s": 15.0,
                "llm_max_tokens": 256,
                "llm_memory_turns": 8,
            },
        ).status_code
        == 422
    )
    assert (
        client.patch(
            "/api/v1/settings/llm",
            headers=headers,
            json={
                "llm_provider": "ollama",
                "llm_model": "qwen2.5:3b",
                "llm_base_url": "http://127.0.0.1:11434",
                "llm_timeout_s": 0.2,
                "llm_max_tokens": 256,
                "llm_memory_turns": 8,
            },
        ).status_code
        == 422
    )


def test_llm_settings_security_ssrf_masked_key_and_non_ascii_auth(tmp_path: Path) -> None:
    """Block SSRF/redirect key exfiltration, bad URLs, Unicode newlines, and non-ASCII 500s."""
    env_file = tmp_path / ".env"
    settings = Settings(
        _env_file=None,
        api_key="secret-token",
        llm_provider="gemini",
        llm_model="gemini-2.0-flash",
        llm_api_key="top-secret-gem-key",
        llm_base_url="https://generativelanguage.googleapis.com",
        llm_timeout_s=15.0,
        llm_max_tokens=256,
        llm_memory_turns=8,
    )
    app = create_app(
        settings=settings,
        asr=_FakeASR(),
        tts=_FakeTTS(),
        matcher=_build_matcher(),
        db=AssistantDB(":memory:"),
        env_path=env_file,
    )
    client = TestClient(app)
    bearer_headers = {"Authorization": "Bearer secret-token"}

    # Wrong API key returns 401, and non-ASCII candidates never raise TypeError.
    assert client.get("/api/v1/settings/llm", headers={"X-API-Key": "wrong-key"}).status_code == 401
    assert _constant_time_equals("clés-invalide", "secret-token") is False
    assert client.get("/api/v1/settings/llm", headers=bearer_headers).status_code == 200

    # Retaining existing key succeeds when provider and base_url stay unchanged.
    keep_res = client.patch(
        "/api/v1/settings/llm",
        headers=bearer_headers,
        json={
            "llm_provider": "gemini",
            "llm_model": "gemini-2.0-flash",
            "llm_base_url": "https://generativelanguage.googleapis.com/",
            "llm_timeout_s": 20.0,
            "llm_max_tokens": 512,
            "llm_memory_turns": 4,
        },
    )
    assert keep_res.status_code == 200
    assert keep_res.json()["has_llm_api_key"] is True

    # Switching provider to openai or changing base_url without re-entering key is blocked.
    assert (
        client.patch(
            "/api/v1/settings/llm",
            headers=bearer_headers,
            json={
                "llm_provider": "openai",
                "llm_model": "gpt-4o-mini",
                "llm_base_url": "https://evil.example/v1",
                "llm_timeout_s": 15.0,
                "llm_max_tokens": 256,
                "llm_memory_turns": 8,
            },
        ).status_code
        == 422
    )
    assert (
        client.patch(
            "/api/v1/settings/llm",
            headers=bearer_headers,
            json={
                "llm_provider": "gemini",
                "llm_model": "gemini-2.0-flash",
                "llm_base_url": "https://other.example",
                "llm_timeout_s": 15.0,
                "llm_max_tokens": 256,
                "llm_memory_turns": 8,
            },
        ).status_code
        == 422
    )

    # Blocked SSRF / malformed URLs / plaintext remote OpenAI / Unicode line breaks.
    bad_payloads = [
        {"llm_provider": "ollama", "llm_base_url": "http://169.254.169.254/latest"},
        {"llm_provider": "ollama", "llm_base_url": "http://0.0.0.0:11434"},
        {"llm_provider": "ollama", "llm_base_url": "http://[fe80::1]:11434"},
        {"llm_provider": "ollama", "llm_base_url": "http://metadata.google.internal"},
        {"llm_provider": "ollama", "llm_base_url": "http://user:pass@127.0.0.1:11434"},
        {"llm_provider": "ollama", "llm_base_url": "http://127.0.0.1:11434?x=1"},
        {"llm_provider": "ollama", "llm_base_url": "http://127.0.0.1:11434#frag"},
        {"llm_provider": "openai", "llm_base_url": "http://api.openai.com/v1", "llm_api_key": "k"},
        {"llm_provider": "ollama", "llm_api_key": "abc\u2028INJECT=1"},
    ]
    for overrides in bad_payloads:
        payload = {
            "llm_provider": "ollama",
            "llm_model": "qwen2.5:3b",
            "llm_base_url": "http://127.0.0.1:11434",
            "llm_timeout_s": 15.0,
            "llm_max_tokens": 256,
            "llm_memory_turns": 8,
            **overrides,
        }
        res = client.patch("/api/v1/settings/llm", headers=bearer_headers, json=payload)
        assert res.status_code == 422


def test_llm_settings_hot_swap_router_and_env_dedup_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PATCH hot-swaps live ActionRouter before/after init and deduplicates/quotes .env keys."""
    class _SwapBrain:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def generate(
            self,
            prompt: str,
            *,
            history: Sequence[tuple[str, str]] | None = None,
            context: str | None = None,
        ) -> str:
            _ = history, context
            return f"[{self.tag}] {prompt}"

    def _fake_get_brain(cfg: Settings) -> BrainProtocol | None:
        if cfg.llm_provider == "none":
            return None
        return _SwapBrain(f"{cfg.llm_provider}:{cfg.llm_model}")

    monkeypatch.setattr("assistant.api.server.get_brain", _fake_get_brain)

    env_file = tmp_path / "subdir" / ".env"
    env_file.parent.mkdir(parents=True)
    env_file.write_text(
        "ASSISTANT_LLM_MODEL=first\n# comment\nASSISTANT_LLM_MODEL=duplicate\n",
        encoding="utf-8",
    )

    client = TestClient(
        create_app(
            settings=Settings(_env_file=None, llm_provider="none"),
            asr=_FakeASR(),
            tts=_FakeTTS(),
            matcher=_build_matcher(),
            db=AssistantDB(":memory:"),
            env_path=env_file,
        )
    )

    # Router not yet initialized: switching from none -> ollama applies to newly created router.
    res1 = client.patch(
        "/api/v1/settings/llm",
        json={
            "llm_provider": "ollama",
            "llm_model": "qwen2.5:3b",
            "llm_api_key": "key#with$chars",
            "llm_base_url": "http://127.0.0.1:11434",
            "llm_timeout_s": 12.0,
            "llm_max_tokens": 128,
            "llm_memory_turns": 6,
        },
    )
    assert res1.status_code == 200
    turn1 = client.post("/api/v1/chat", json={"text": "explain gravity", "include_audio": False})
    assert turn1.status_code == 200
    assert turn1.json()["reply"] == "[ollama:qwen2.5:3b] explain gravity"

    # Duplicate keys in .env collapsed to one and special chars round-trip via pydantic Settings.
    env_lines = [
        ln
        for ln in env_file.read_text(encoding="utf-8").splitlines()
        if ln.startswith("ASSISTANT_LLM_MODEL=")
    ]
    assert env_lines == ["ASSISTANT_LLM_MODEL=qwen2.5:3b"]
    reloaded = Settings(_env_file=env_file)
    assert reloaded.llm_api_key == "key#with$chars"

    # Router already initialized: PATCH hot-swaps live router to a different model and back to none.
    assert (
        client.patch(
            "/api/v1/settings/llm",
            json={
                "llm_provider": "openai",
                "llm_model": "gpt-4o-mini",
                "llm_api_key": "openai-key",
                "llm_base_url": "https://api.openai.com/v1",
                "llm_timeout_s": 15.0,
                "llm_max_tokens": 256,
                "llm_memory_turns": 8,
            },
        ).status_code
        == 200
    )
    turn2 = client.post("/api/v1/chat", json={"text": "hi", "include_audio": False})
    assert turn2.status_code == 200
    assert turn2.json()["reply"] == "[openai:gpt-4o-mini] hi"

    assert (
        client.patch(
            "/api/v1/settings/llm",
            json={
                "llm_provider": "none",
                "llm_model": "qwen2.5:3b",
                "clear_llm_api_key": True,
                "llm_base_url": "http://127.0.0.1:11434",
                "llm_timeout_s": 15.0,
                "llm_max_tokens": 256,
                "llm_memory_turns": 8,
            },
        ).status_code
        == 200
    )
    turn3 = client.post("/api/v1/chat", json={"text": "unmatched", "include_audio": False})
    assert turn3.status_code == 200
    assert turn3.json()["command"] == "unmatched"

    # Standalone _persist_env_updates creates parent dir/file cleanly.
    brand_new = tmp_path / "fresh" / ".env"
    _persist_env_updates(brand_new, {"ASSISTANT_LLM_MODEL": "llama3"})
    assert brand_new.read_text(encoding="utf-8") == "ASSISTANT_LLM_MODEL=llama3\n"


def test_action_router_update_llm_concurrency() -> None:
    """Concurrent update_llm swaps never crash resolve or studio generation."""
    class _StubBrain:
        def generate(
            self,
            prompt: str,
            *,
            history: Sequence[tuple[str, str]] | None = None,
            context: str | None = None,
        ) -> str:
            _ = prompt, history, context
            return "stub reply"

    router = ActionRouter(
        _build_matcher(),
        db=AssistantDB(":memory:"),
        brain=_StubBrain(),
        memory_turns=4,
    )
    errors: list[BaseException] = []

    def _toggle_brain() -> None:
        try:
            for i in range(60):
                router.update_llm(brain=_StubBrain() if i % 2 == 0 else None, memory_turns=i % 5)
        except BaseException as exc:
            errors.append(exc)

    def _run_turns() -> None:
        try:
            for i in range(60):
                router.resolve("tell me something", session_id="race")
                router._do_create_studio_item("idea", f"topic {i}")
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_toggle_brain)
    t2 = threading.Thread(target=_run_turns)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert not errors


def test_wake_words_sync_with_assistant_name() -> None:
    """ASSISTANT_WAKE_WORDS defaults to and always includes ASSISTANT_NAME."""
    s1 = Settings(_env_file=None, name="Jarvis")
    assert s1.wake_words == ("jarvis",)

    s2 = Settings(_env_file=None, name="Nova", wake_words="hey nova")
    assert s2.wake_words == ("nova", "hey nova")


def test_audit_trail_tracks_turns_organizer_settings_claude_and_auth() -> None:
    """GET /api/v1/audit tracks auth rejections, organizer ops, turns, and Claude updates."""
    client = _make_client(api_key="secret-token")
    headers = {"X-API-Key": "secret-token"}

    assert client.get("/api/v1/audit").status_code == 401
    todo_res = client.post("/api/v1/todos", headers=headers, json={"title": "Buy milk"})
    assert todo_res.status_code == 201
    assert (
        client.post(
            "/api/v1/chat",
            headers=headers,
            json={"text": "what time is it", "include_audio": False, "language_mode": "tamil"},
        ).status_code
        == 200
    )
    claude_res = client.patch(
        "/api/v1/settings/llm",
        headers=headers,
        json={
            "llm_provider": "claude",
            "llm_model": "claude-3-5-haiku-latest",
            "llm_api_key": "sk-ant-test",
            "llm_base_url": "https://api.anthropic.com",
            "llm_timeout_s": 15.0,
            "llm_max_tokens": 256,
            "llm_memory_turns": 8,
        },
    )
    assert claude_res.status_code == 200
    assert claude_res.json()["supported_languages"] == ["auto", "english", "tamil", "thanglish"]

    audit_all = client.get("/api/v1/audit", headers=headers)
    assert audit_all.status_code == 200
    data = audit_all.json()
    assert data["summary"]["total"] >= 4
    categories = {item["category"] for item in data["items"]}
    assert {"auth", "organizer", "turn", "settings"}.issubset(categories)

    audit_settings = client.get("/api/v1/audit?category=settings", headers=headers).json()
    assert len(audit_settings["items"]) == 1
    assert "claude" in audit_settings["items"][0]["detail"]
    assert "sk-ant-test" not in str(audit_settings)


def test_ai_brain_timeout_logs_error_to_audit_trail() -> None:
    """LLM failures during turn resolution are recorded as category='error' in audit_logs."""
    class _TimeoutBrain:
        def generate(
            self,
            prompt: str,
            *,
            history: Sequence[tuple[str, str]] | None = None,
            context: str | None = None,
        ) -> str:
            _ = prompt, history, context
            raise RuntimeError("LLM connection failed: timed out")

    db = AssistantDB(":memory:")
    client = _make_client(brain=_TimeoutBrain(), db=db)
    res = client.post(
        "/api/v1/chat",
        json={"text": "explain quantum physics", "include_audio": False},
    )
    assert res.status_code == 200
    assert res.json()["command"] == "unmatched"

    err_audit = client.get("/api/v1/audit?category=error").json()
    assert len(err_audit["items"]) == 1
    assert err_audit["items"][0]["event"] == "ai_brain_failed"
    assert "timed out" in err_audit["items"][0]["detail"]




