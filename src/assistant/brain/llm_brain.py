"""Configurable LLM brain supporting local Ollama and cloud Gemini/OpenAI APIs."""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.parse
from collections.abc import Sequence
from typing import Any, Literal, Protocol

import structlog

from assistant.config import Settings

logger = structlog.get_logger(__name__)

LLMProvider = Literal["none", "ollama", "gemini", "openai"]
_DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_DEFAULT_OPENAI_URL = "https://api.openai.com/v1"
_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

DYNAMIC_ACTION_INSTRUCTIONS = (
    "You are {assistant_name}, a helpful, concise voice assistant with conversation memory. "
    "Only understand and respond in English, Tamil, or Thanglish (Tamil written in English letters). "
    "If asked to use another language, politely state that only English, Tamil, and Thanglish are supported. "
    "For normal questions or conversation, reply in 1 to 2 short spoken sentences "
    "without markdown or bullet points. "
    "If the user asks you to perform a device or organizer action, respond ONLY with a single "
    "JSON object (no markdown fences) using one of these schemas: "
    '{"action":"call","target":"<name or phone>","reply":"Calling ..."} | '
    '{"action":"whatsapp","target":"<name or phone>","text":"<message>","reply":"Opening WhatsApp..."} | '
    '{"action":"sms","target":"<name or phone>","text":"<message>","reply":"Opening messages..."} | '
    '{"action":"add_todo","title":"<task>","reply":"Added ... to your to-do list"} | '
    '{"action":"list_todos","reply":"Checking your to-do list"} | '
    '{"action":"complete_todo","title":"<task>","reply":"Marked ... as done"} | '
    '{"action":"add_reminder","title":"<reminder>","delay_minutes":15,"due_at":null,"reply":"Reminder set"} | '
    '{"action":"list_reminders","reply":"Checking your reminders"} | '
    '{"action":"add_note","content":"<note>","reply":"Saved your note"} | '
    '{"action":"list_notes","reply":"Checking your notes"} | '
    '{"action":"play_music","query":"<song or artist>","provider":"spotify|youtube_music|youtube|auto","reply":"Playing ..."} | '
    '{"action":"set_timer","seconds":300,"label":"<label>","reply":"Timer set"} | '
    '{"action":"add_expense","amount":100,"category":"Food|Travel|Bills|Shopping|General","description":"<item>","reply":"Logged expense"} | '
    '{"action":"expense_summary","period":"today|week","reply":"Checking your expenses"} | '
    '{"action":"briefing","reply":"Preparing your briefing"} | '
    '{"action":"navigate","destination":"<place>","reply":"Opening maps"} | '
    '{"action":"write_story","topic":"<topic>","reply":"Here is a story"} | '
    '{"action":"write_song","topic":"<topic>","reply":"Here is a song"} | '
    '{"action":"create_idea","topic":"<topic>","reply":"Here is an idea"} | '
    '{"action":"list_creations","kind":"story|song|idea","reply":"Checking your creations"} '
    'For multiple actions in one request, return {"actions":[<action1>,<action2>]}'
)


class BrainProtocol(Protocol):
    """Minimal interface for an AI brain generating spoken replies."""

    def generate(
        self,
        user_text: str,
        *,
        history: Sequence[dict[str, str]] | None = None,
        context: str | None = None,
    ) -> str:
        """Generate a concise spoken reply (or JSON action) for user_text."""
        ...


_THREAD_LOCAL = threading.local()


def _get_pooled_connection(
    scheme: str,
    netloc: str,
    timeout_s: float,
) -> http.client.HTTPConnection:
    pool: dict[tuple[str, str], http.client.HTTPConnection] | None = getattr(
        _THREAD_LOCAL, "http_pool", None
    )
    if pool is None:
        pool = {}
        _THREAD_LOCAL.http_pool = pool
    key = (scheme, netloc)
    conn = pool.get(key)
    if conn is None:
        conn = (
            http.client.HTTPSConnection(netloc, timeout=timeout_s)
            if scheme == "https"
            else http.client.HTTPConnection(netloc, timeout=timeout_s)
        )
        pool[key] = conn
    else:
        conn.timeout = timeout_s
    return conn


def _drop_pooled_connection(scheme: str, netloc: str) -> None:
    pool: dict[tuple[str, str], http.client.HTTPConnection] | None = getattr(
        _THREAD_LOCAL, "http_pool", None
    )
    if pool is None:
        return
    conn = pool.pop((scheme, netloc), None)
    if conn is not None:
        conn.close()


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Send an HTTP POST with JSON payload using thread-local keep-alive pooling."""
    parsed_url = urllib.parse.urlsplit(url)
    path = parsed_url.path or "/"
    if parsed_url.query:
        path = f"{path}?{parsed_url.query}"

    body = json.dumps(payload).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "Connection": "keep-alive",
        **(headers or {}),
    }

    raw = ""
    for attempt in range(2):
        conn = _get_pooled_connection(parsed_url.scheme, parsed_url.netloc, timeout_s)
        try:
            conn.request("POST", path, body=body, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status >= 400:
                raise RuntimeError(f"LLM HTTP {resp.status}: {raw[:300]}")
            break
        except (http.client.HTTPException, OSError) as exc:
            _drop_pooled_connection(parsed_url.scheme, parsed_url.netloc)
            if attempt == 1:
                raise RuntimeError(f"LLM connection failed: {exc}") from exc

    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError("LLM response was not a JSON object")
    return parsed


def _clean_spoken_reply(text: str) -> str:
    """Collapse whitespace for cleaner TTS output while preserving JSON payloads."""
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    return " ".join(stripped.split()).strip('"')


def _normalize_history(history: Sequence[dict[str, str]] | None) -> list[dict[str, str]]:
    if not history:
        return []
    cleaned: list[dict[str, str]] = []
    for item in history:
        role = item.get("role", "")
        content = item.get("content", "")
        if role in ("user", "assistant") and content.strip():
            cleaned.append({"role": role, "content": content.strip()})
    return cleaned


class LLMBrain:
    """Multi-turn LLM client supporting Ollama, Gemini, and OpenAI."""

    def __init__(
        self,
        provider: Literal["ollama", "gemini", "openai"],
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = _DEFAULT_OLLAMA_URL,
        system_prompt: str = DYNAMIC_ACTION_INSTRUCTIONS,
        timeout_s: float = 15.0,
        max_tokens: int = 180,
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

    def generate(
        self,
        user_text: str,
        *,
        history: Sequence[dict[str, str]] | None = None,
        context: str | None = None,
    ) -> str:
        """Generate a concise spoken reply or JSON action for user_text."""
        if not user_text.strip():
            return ""

        t0 = time.perf_counter()
        messages = _normalize_history(history)
        system_msg = (
            f"{self._system_prompt}\n\nLive context: {context}"
            if context
            else self._system_prompt
        )
        handlers = {
            "ollama": self._call_ollama,
            "gemini": self._call_gemini,
            "openai": self._call_openai,
        }
        reply = _clean_spoken_reply(handlers[self._provider](user_text, messages, system_msg))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "llm_generate",
            provider=self._provider,
            model=self._model,
            history_turns=len(messages),
            elapsed_ms=round(elapsed_ms, 1),
            chars=len(reply),
        )
        return reply

    def _build_openai_messages(
        self,
        user_text: str,
        history: list[dict[str, str]],
        system_msg: str,
    ) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_msg},
            *history,
            {"role": "user", "content": user_text},
        ]

    def _call_ollama(
        self,
        user_text: str,
        history: list[dict[str, str]],
        system_msg: str,
    ) -> str:
        url = f"{self._base_url}/api/chat"
        payload = {
            "model": self._model,
            "stream": False,
            "messages": self._build_openai_messages(user_text, history, system_msg),
            "options": {"num_predict": self._max_tokens},
        }
        data = _post_json(url, payload, timeout_s=self._timeout_s)
        message = data.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
        raise RuntimeError("Unexpected Ollama response format")

    def _call_gemini(
        self,
        user_text: str,
        history: list[dict[str, str]],
        system_msg: str,
    ) -> str:
        url = f"{_GEMINI_API_BASE}/{self._model}:generateContent"
        contents = [
            {
                "role": "model" if item["role"] == "assistant" else "user",
                "parts": [{"text": item["content"]}],
            }
            for item in history
        ]
        contents.append({"role": "user", "parts": [{"text": user_text}]})
        payload = {
            "system_instruction": {"parts": [{"text": system_msg}]},
            "contents": contents,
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

    def _call_openai(
        self,
        user_text: str,
        history: list[dict[str, str]],
        system_msg: str,
    ) -> str:
        url = f"{self._base_url}/chat/completions"
        payload = {
            "model": self._model,
            "messages": self._build_openai_messages(user_text, history, system_msg),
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
    instructions = DYNAMIC_ACTION_INSTRUCTIONS.replace("{assistant_name}", settings.name)
    system_prompt = (
        f"{settings.llm_system_prompt}\n\n{instructions}"
        if settings.llm_system_prompt
        else instructions
    )
    return LLMBrain(
        provider=settings.llm_provider,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        system_prompt=system_prompt,
        timeout_s=settings.llm_timeout_s,
        max_tokens=settings.llm_max_tokens,
    )
