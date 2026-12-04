"""Unit tests for the configurable LLMBrain."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from assistant.brain.llm_brain import LLMBrain, get_brain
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
