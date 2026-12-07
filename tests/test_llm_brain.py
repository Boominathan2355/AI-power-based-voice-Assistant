"""Unit tests for the configurable LLMBrain."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from assistant.brain.llm_brain import LLMBrain, get_brain, resolve_model_language_support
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


def test_gemini_provider_parses_response() -> None:
    """Gemini provider uses x-goog-api-key header and parses candidates."""
    brain = LLMBrain(provider="gemini", model="gemini-2.5-flash", api_key="test-key")
    with patch("assistant.brain.llm_brain._post_json") as mock_post:
        mock_post.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Hello from Gemini."}]}}]
        }
        reply = brain.generate("Hi")
    assert reply == "Hello from Gemini."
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
