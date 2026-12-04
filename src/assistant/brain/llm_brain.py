"""Configurable LLM brain supporting local Ollama and cloud Gemini/OpenAI APIs."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Literal, Protocol

import structlog

from assistant.config import Settings

logger = structlog.get_logger(__name__)

LLMProvider = Literal["none", "ollama", "gemini", "openai"]
_DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_DEFAULT_OPENAI_URL = "https://api.openai.com/v1"
_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class BrainProtocol(Protocol):
    """Minimal interface for an AI brain generating spoken replies."""

    def generate(self, user_text: str) -> str:
        """Generate a concise spoken reply for user_text."""
        ...


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Send an HTTP POST with JSON payload and return the parsed JSON object."""
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"LLM HTTP {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM connection failed: {exc.reason}") from exc

    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError("LLM response was not a JSON object")
    return parsed


def _clean_spoken_reply(text: str) -> str:
    """Collapse whitespace and strip surrounding quotes for cleaner TTS output."""
    return " ".join(text.strip().split()).strip('"')


class LLMBrain:
    """Stateless single-turn LLM client supporting Ollama, Gemini, and OpenAI."""

    def __init__(
        self,
        provider: Literal["ollama", "gemini", "openai"],
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = _DEFAULT_OLLAMA_URL,
        system_prompt: str = (
            "You are a helpful, concise voice assistant. "
            "Reply in 1 to 2 short spoken sentences without markdown or bullet points."
        ),
        timeout_s: float = 15.0,
        max_tokens: int = 120,
    ) -> None:
        if provider in ("gemini", "openai") and not api_key:
            raise ValueError(f"ASSISTANT_LLM_API_KEY is required for provider '{provider}'")

        self._provider = provider
        self._model = model
        self._api_key = api_key
        if provider == "openai" and base_url.rstrip("/") == _DEFAULT_OLLAMA_URL:
            self._base_url = _DEFAULT_OPENAI_URL
        else:
            self._base_url = base_url.rstrip("/")
        self._system_prompt = system_prompt
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens

    def generate(self, user_text: str) -> str:
        """Generate a concise spoken reply for the given user utterance."""
        if not user_text.strip():
            return ""

        t0 = time.perf_counter()
        handlers = {
            "ollama": self._call_ollama,
            "gemini": self._call_gemini,
            "openai": self._call_openai,
        }
        reply = _clean_spoken_reply(handlers[self._provider](user_text))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "llm_generate",
            provider=self._provider,
            model=self._model,
            elapsed_ms=round(elapsed_ms, 1),
            chars=len(reply),
        )
        return reply

    def _call_ollama(self, user_text: str) -> str:
        url = f"{self._base_url}/api/chat"
        payload = {
            "model": self._model,
            "stream": False,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_text},
            ],
            "options": {"num_predict": self._max_tokens},
        }
        data = _post_json(url, payload, timeout_s=self._timeout_s)
        message = data.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
        raise RuntimeError("Unexpected Ollama response format")

    def _call_gemini(self, user_text: str) -> str:
        url = f"{_GEMINI_API_BASE}/{self._model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": self._system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"maxOutputTokens": self._max_tokens},
        }
        headers = {"x-goog-api-key": self._api_key or ""}
        data = _post_json(url, payload, headers=headers, timeout_s=self._timeout_s)
        candidates = data.get("candidates")
        if isinstance(candidates, list) and candidates:
            content = candidates[0].get("content", {})
            parts = content.get("parts", [])
            if isinstance(parts, list) and parts and isinstance(parts[0].get("text"), str):
                return parts[0]["text"]
        raise RuntimeError("Unexpected Gemini response format")

    def _call_openai(self, user_text: str) -> str:
        url = f"{self._base_url}/chat/completions"
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_text},
            ],
            "max_tokens": self._max_tokens,
        }
        headers = {"Authorization": f"Bearer {self._api_key or ''}"}
        data = _post_json(url, payload, headers=headers, timeout_s=self._timeout_s)
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
        raise RuntimeError("Unexpected OpenAI response format")


def get_brain(settings: Settings) -> LLMBrain | None:
    """Build an LLMBrain from settings, or return None when llm_provider is 'none'."""
    if settings.llm_provider == "none":
        return None
    return LLMBrain(
        provider=settings.llm_provider,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        system_prompt=settings.llm_system_prompt,
        timeout_s=settings.llm_timeout_s,
        max_tokens=settings.llm_max_tokens,
    )
