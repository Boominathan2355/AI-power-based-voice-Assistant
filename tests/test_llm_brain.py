"""Unit tests for the configurable LLMBrain."""

from __future__ import annotations

import http.client
from unittest.mock import MagicMock, patch

import pytest

from assistant.brain.llm_brain import (
    LLMBrain,
    LLMError,
    _post_json,
    close_all_pooled_connections,
    get_brain,
    resolve_model_language_support,
)
from assistant.config import Settings


def test_get_brain_none_provider() -> None:
    """get_brain returns None when llm_provider is 'none'."""
    settings = Settings(_env_file=None, llm_provider="none")
    assert get_brain(settings) is None


def test_get_brain_ollama_formats_assistant_name() -> None:
    """get_brain injects settings.name without breaking JSON braces in instructions."""
    settings = Settings(_env_file=None, llm_provider="ollama", name="Jarvis")
    brain = get_brain(settings)
    assert brain is not None
    assert "You are Jarvis," in brain._system_prompt
    assert len(brain._system_prompt) < 1800


def test_cloud_provider_requires_api_key() -> None:
    """Gemini and OpenAI providers raise ValueError when api_key is missing."""
    with pytest.raises(ValueError, match="ASSISTANT_LLM_API_KEY"):
        LLMBrain(provider="gemini", model="gemini-2.5-flash", api_key=None)

    with pytest.raises(ValueError, match="ASSISTANT_LLM_API_KEY"):
        LLMBrain(provider="openai", model="gpt-4o-mini", api_key=None)

    with pytest.raises(ValueError, match="ASSISTANT_LLM_API_KEY"):
        LLMBrain(provider="claude", model="claude-3-5-haiku-latest", api_key=None)


def test_ollama_provider_parses_response() -> None:
    """Ollama provider posts to /api/chat and cleans whitespace."""
    brain = LLMBrain(provider="ollama", model="qwen2.5:1.5b")
    with patch("assistant.brain.llm_brain._post_json") as mock_post:
        mock_post.return_value = {"message": {"content": '  "The sky is blue.\nEnjoy!"  '}}
        reply = brain.generate("Why is the sky blue?")
    assert reply == "The sky is blue. Enjoy!"
    assert mock_post.call_args.args[0] == "http://127.0.0.1:11434/api/chat"
    assert mock_post.call_args.args[1]["keep_alive"] == "10m"


def test_gemini_provider_parses_response() -> None:
    """Gemini provider uses x-goog-api-key header and parses candidates."""
    brain = LLMBrain(provider="gemini", model="gemini-2.5-flash", api_key="test-key")
    with patch("assistant.brain.llm_brain._post_json") as mock_post:
        mock_post.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Hello from Gemini."}]}}]
        }
        reply = brain.generate("Hi")
    assert reply == "Hello from Gemini."
    assert (
        mock_post.call_args.args[0]
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert mock_post.call_args.kwargs["headers"] == {"x-goog-api-key": "test-key"}


def test_openai_provider_uses_default_openai_url() -> None:
    """OpenAI provider switches default Ollama URL to OpenAI API URL."""
    brain = LLMBrain(provider="openai", model="gpt-4o-mini", api_key="sk-test")
    with patch("assistant.brain.llm_brain._post_json") as mock_post:
        mock_post.return_value = {
            "choices": [{"message": {"content": "Hello from OpenAI."}}]
        }
        reply = brain.generate("Hi")
    assert reply == "Hello from OpenAI."
    assert mock_post.call_args.args[0] == "https://api.openai.com/v1/chat/completions"


def test_claude_provider_parses_response() -> None:
    """Claude provider posts to /v1/messages with Anthropic headers."""
    brain = LLMBrain(
        provider="claude",
        model="claude-3-5-haiku-latest",
        api_key="sk-ant-test",
    )
    with patch("assistant.brain.llm_brain._post_json") as mock_post:
        mock_post.return_value = {
            "content": [{"type": "text", "text": "Hello from Claude."}]
        }
        reply = brain.generate("Hi")
    assert reply == "Hello from Claude."
    assert mock_post.call_args.args[0] == "https://api.anthropic.com/v1/messages"
    assert mock_post.call_args.kwargs["headers"] == {
        "x-api-key": "sk-ant-test",
        "anthropic-version": "2023-06-01",
    }


def test_resolve_model_language_support_by_model() -> None:
    """Language support adapts to ASR + LLM model capabilities."""
    qwen = resolve_model_language_support("ollama", "qwen2.5:3b", "small")
    assert qwen["supported_languages"] == ["auto", "english", "tamil", "thanglish"]
    assert qwen["supports_tamil"] is True

    claude = resolve_model_language_support("claude", "claude-3-5-haiku-latest", "small")
    assert claude["supported_languages"] == ["auto", "english", "tamil", "thanglish"]

    tiny_llm = resolve_model_language_support("ollama", "tinyllama", "small")
    assert tiny_llm["supports_tamil"] is False
    assert tiny_llm["supported_languages"] == ["auto", "english", "thanglish"]

    en_asr = resolve_model_language_support("gemini", "gemini-2.0-flash", "small.en")
    assert en_asr["supported_languages"] == ["english"]
    assert en_asr["supports_tamil"] is False
    assert en_asr["supports_thanglish"] is False


def test_localhost_default_url_substitution_and_url_builders() -> None:
    """http://localhost:11434 switches to cloud defaults and Gemini/Claude URLs normalize."""
    openai_brain = LLMBrain(
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-test",
        base_url="http://localhost:11434",
    )
    assert openai_brain._base_url == "https://api.openai.com/v1"

    claude_brain = LLMBrain(
        provider="claude",
        model="claude-3-5-haiku-latest",
        api_key="sk-ant",
        base_url="https://api.anthropic.com/v1/messages",
    )
    with patch("assistant.brain.llm_brain._post_json") as mock_post:
        mock_post.return_value = {"content": [{"type": "text", "text": "Ok"}]}
        claude_brain.generate("Hi")
        assert mock_post.call_args.args[0] == "https://api.anthropic.com/v1/messages"

    for base_url, expected_prefix in [
        ("https://proxy.example.com", "https://proxy.example.com/v1beta/models/"),
        ("https://proxy.example.com/v1beta", "https://proxy.example.com/v1beta/models/"),
        ("https://proxy.example.com/v1beta/models", "https://proxy.example.com/v1beta/models/"),
    ]:
        gem_brain = LLMBrain(
            provider="gemini",
            model="gemini-2.0-flash",
            api_key="gem-key",
            base_url=base_url,
        )
        with patch("assistant.brain.llm_brain._post_json") as mock_post:
            mock_post.return_value = {
                "candidates": [{"content": {"parts": [{"text": "Hi"}]}}]
            }
            gem_brain.generate("Hi")
            assert mock_post.call_args.args[0] == (
                f"{expected_prefix}gemini-2.0-flash:generateContent"
            )


def test_history_cap_temperature_and_agenerate() -> None:
    """History is capped to max_history_turns*2, temperature is passed, and agenerate works."""
    brain = LLMBrain(
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-test",
        temperature=0.1,
        max_history_turns=1,
    )
    long_history = [
        {"role": "user", "content": "turn1"},
        {"role": "assistant", "content": "reply1"},
        {"role": "user", "content": "turn2"},
        {"role": "assistant", "content": "reply2"},
    ]
    with patch("assistant.brain.llm_brain._post_json") as mock_post:
        mock_post.return_value = {
            "choices": [{"message": {"content": "Final"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 25},
        }
        reply = brain.generate("Now", history=long_history)
    assert reply == "Final"
    sent_payload = mock_post.call_args.args[1]
    assert sent_payload["temperature"] == 0.1
    assert [m["content"] for m in sent_payload["messages"][1:-1]] == ["turn2", "reply2"]


@pytest.mark.asyncio
async def test_agenerate_delegates_cleanly() -> None:
    """agenerate runs generate asynchronously."""
    brain = LLMBrain(provider="ollama", model="qwen2.5:3b")
    with patch("assistant.brain.llm_brain._post_json") as mock_post:
        mock_post.return_value = {"message": {"content": "Async hello"}}
        reply = await brain.agenerate("Hi")
    assert reply == "Async hello"


def test_post_json_retries_transient_429_and_rejects_bad_json_or_oversized() -> None:
    """_post_json retries 429/CannotSendRequest and wraps invalid JSON or oversized bodies."""
    resp_429 = MagicMock()
    resp_429.status = 429
    resp_429.getheader.return_value = "0"
    resp_429.read.return_value = b"rate limited"

    resp_ok = MagicMock()
    resp_ok.status = 200
    resp_ok.read.return_value = b'{"ok": true}'

    conn = MagicMock()
    conn.getresponse.side_effect = [resp_429, resp_ok]

    with (
        patch("assistant.brain.llm_brain._get_pooled_connection", return_value=conn),
        patch("assistant.brain.llm_brain._drop_pooled_connection"),
    ):
        data = _post_json("https://api.example.com/v1", {"x": 1}, max_retries=1)
    assert data == {"ok": True}

    # CannotSendRequest retries once and succeeds.
    conn2 = MagicMock()
    conn2.request.side_effect = [http.client.CannotSendRequest("half-open"), None]
    conn2.getresponse.return_value = resp_ok
    with (
        patch("assistant.brain.llm_brain._get_pooled_connection", return_value=conn2),
        patch("assistant.brain.llm_brain._drop_pooled_connection"),
    ):
        assert _post_json("https://api.example.com/v1", {"x": 1}, max_retries=1) == {"ok": True}

    # Invalid JSON wraps in LLMError.
    resp_bad = MagicMock()
    resp_bad.status = 200
    resp_bad.read.return_value = b"<html>not json</html>"
    conn3 = MagicMock()
    conn3.getresponse.return_value = resp_bad
    with (
        patch("assistant.brain.llm_brain._get_pooled_connection", return_value=conn3),
        pytest.raises(LLMError, match="invalid JSON"),
    ):
        _post_json("https://api.example.com/v1", {"x": 1}, max_retries=0)

    # Oversized body raises LLMError.
    resp_big = MagicMock()
    resp_big.status = 200
    resp_big.read.return_value = b"x" * (2 * 1024 * 1024 + 1)
    conn4 = MagicMock()
    conn4.getresponse.return_value = resp_big
    with (
        patch("assistant.brain.llm_brain._get_pooled_connection", return_value=conn4),
        pytest.raises(LLMError, match="maximum size limit"),
    ):
        _post_json("https://api.example.com/v1", {"x": 1}, max_retries=0)

    close_all_pooled_connections()
