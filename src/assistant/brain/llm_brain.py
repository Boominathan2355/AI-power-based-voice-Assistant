"""Configurable LLM brain supporting Ollama, Gemini, OpenAI, and Claude APIs."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import http.client
import json
import threading
import time
import urllib.parse
import uuid
from collections.abc import Sequence
from typing import Any, Literal, Protocol

import structlog

from assistant.config import Settings

logger = structlog.get_logger(__name__)

ActiveLLMProvider = Literal["ollama", "gemini", "openai", "claude"]
LLMProvider = Literal["none", "ollama", "gemini", "openai", "claude"]
_DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_DEFAULT_OPENAI_URL = "https://api.openai.com/v1"
_DEFAULT_CLAUDE_URL = "https://api.anthropic.com"
_DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
_ANTHROPIC_VERSION = "2023-06-01"
_MAX_LLM_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_POOL_PER_THREAD = 8
_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
_TRUNCATED_REASONS = frozenset({"length", "MAX_TOKENS", "max_tokens"})


class LLMError(RuntimeError):
    """Typed runtime error raised when an LLM request fails or returns invalid output."""


class _TransientHTTPStatusError(LLMError):
    def __init__(self, status: int, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after_s = retry_after_s
_ENGLISH_ONLY_LLM_PREFIXES = (
    "tinyllama",
    "codellama",
    "starcoder",
    "sqlcoder",
    "orca-mini",
    "vicuna",
    "llama2",
)


def resolve_model_language_support(
    llm_provider: str,
    llm_model: str,
    asr_model: str = "small",
) -> dict[str, Any]:
    """Determine supported languages (English, Tamil, Thanglish) from active ASR + LLM models."""
    asr_clean = asr_model.strip().lower()
    if asr_clean.endswith(".en"):
        return {
            "supported_languages": ["english"],
            "supports_english": True,
            "supports_tamil": False,
            "supports_thanglish": False,
            "recommended_mode": "english",
            "note": f"English-only ASR model ({asr_model}); Tamil and Thanglish disabled.",
        }

    provider = llm_provider.strip().lower()
    model_lower = llm_model.strip().lower()
    supports_english = True
    supports_thanglish = True

    if provider == "none":
        supports_tamil = False
        note = "Rule-based mode (LLM=none): English and Thanglish commands supported."
    elif model_lower.endswith(".en") or any(
        model_lower.startswith(prefix) for prefix in _ENGLISH_ONLY_LLM_PREFIXES
    ):
        supports_tamil = False
        note = (
            f"Model '{llm_model}' is English-centric; English and rule-based Thanglish supported."
        )
    elif asr_clean in ("tiny", "base"):
        supports_tamil = True
        note = (
            f"{provider}:{llm_model} supports English, Tamil & Thanglish "
            f"(Whisper '{asr_model}' has limited Tamil accuracy; small/medium recommended)."
        )
    else:
        supports_tamil = True
        note = f"{provider}:{llm_model} + Whisper '{asr_model}' support English, Tamil & Thanglish."

    supported = (
        ["auto", "english", "tamil", "thanglish"]
        if supports_tamil
        else ["auto", "english", "thanglish"]
    )
    return {
        "supported_languages": supported,
        "supports_english": supports_english,
        "supports_tamil": supports_tamil,
        "supports_thanglish": supports_thanglish,
        "recommended_mode": "auto",
        "note": note,
    }

DYNAMIC_ACTION_INSTRUCTIONS = (
    "You are {assistant_name}, a concise voice assistant with conversation memory. "
    "Languages: English, Tamil, and Thanglish (Tamil in English letters). "
    "Follow Live context Language mode if fixed; if auto, match the user's language. "
    "For normal chat, answer in 1-2 short spoken sentences with no markdown. "
    "For device/organizer requests, output ONLY valid JSON (no fences or extra text); "
    "ask a short question if required fields are missing and never invent contact details. "
    "Schemas: "
    '{"action":"call|whatsapp|sms","target":"<name/phone>","text":"<msg>","reply":"..."} | '
    '{"action":"add_todo|complete_todo","title":"<task>","reply":"..."} | '
    '{"action":"list_todos|list_reminders|list_notes|briefing","reply":"..."} | '
    '{"action":"add_reminder","title":"<title>","delay_minutes":15,"due_at":null,"reply":"..."} | '
    '{"action":"add_note","content":"<note>","reply":"..."} | '
    '{"action":"play_music","query":"<song>","provider":"auto","reply":"..."} | '
    '{"action":"set_timer","seconds":300,"label":"<label>","reply":"..."} | '
    '{"action":"add_expense","amount":100,"currency":"INR",'
    '"category":"General","description":"<item>","reply":"..."} | '
    '{"action":"expense_summary","period":"today|week","reply":"..."} | '
    '{"action":"navigate","destination":"<place>","reply":"..."} | '
    '{"action":"write_story|write_song|create_idea","topic":"<topic>","reply":"..."} | '
    '{"action":"list_creations","kind":"story|song|idea","reply":"..."} | '
    '{"actions":[...]}'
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
_POOLS_LOCK = threading.Lock()
_ALL_POOLS: list[dict[tuple[str, str], http.client.HTTPConnection]] = []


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
        with _POOLS_LOCK:
            _ALL_POOLS.append(pool)
    key = (scheme, netloc)
    conn = pool.get(key)
    if conn is None:
        if len(pool) >= _MAX_POOL_PER_THREAD:
            oldest_key = next(iter(pool))
            oldest_conn = pool.pop(oldest_key)
            with contextlib.suppress(Exception):
                oldest_conn.close()
        conn = (
            http.client.HTTPSConnection(netloc, timeout=timeout_s)
            if scheme == "https"
            else http.client.HTTPConnection(netloc, timeout=timeout_s)
        )
        pool[key] = conn
    else:
        conn.timeout = timeout_s
        if conn.sock is not None:
            conn.sock.settimeout(timeout_s)
    return conn


def _drop_pooled_connection(scheme: str, netloc: str) -> None:
    pool: dict[tuple[str, str], http.client.HTTPConnection] | None = getattr(
        _THREAD_LOCAL, "http_pool", None
    )
    if pool is None:
        return
    conn = pool.pop((scheme, netloc), None)
    if conn is not None:
        with contextlib.suppress(Exception):
            conn.close()


def close_all_pooled_connections() -> None:
    """Close all thread-local keep-alive HTTP connections (registered atexit)."""
    with _POOLS_LOCK:
        pools = list(_ALL_POOLS)
        _ALL_POOLS.clear()
    for pool in pools:
        for conn in list(pool.values()):
            with contextlib.suppress(Exception):
                conn.close()
        pool.clear()


atexit.register(close_all_pooled_connections)


def _strip_markdown_fence(stripped: str) -> str:
    if not (stripped.startswith("```") and stripped.endswith("```")):
        return stripped
    first_newline = stripped.find("\n")
    if first_newline == -1:
        return stripped
    header = stripped[3:first_newline].strip().lower()
    if header not in ("", "json"):
        return stripped
    return stripped[first_newline + 1 : -3].strip()


_RETRYABLE_SOCKET_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.CannotSendRequest,
    http.client.BadStatusLine,
    ConnectionResetError,
    BrokenPipeError,
)


def _parse_retry_after(raw_header: str | None) -> float | None:
    if not raw_header:
        return None
    try:
        val = float(raw_header.strip())
    except ValueError:
        return None
    return max(0.0, min(val, 2.0))


def _send_json_once(
    scheme: str,
    netloc: str,
    path: str,
    body: bytes,
    req_headers: dict[str, str],
    timeout_s: float,
) -> str:
    conn = _get_pooled_connection(scheme, netloc, timeout_s)
    conn.request("POST", path, body=body, headers=req_headers)
    resp = conn.getresponse()
    raw_bytes = resp.read(_MAX_LLM_RESPONSE_BYTES + 1)
    if len(raw_bytes) > _MAX_LLM_RESPONSE_BYTES:
        raise LLMError("LLM response exceeded maximum size limit")
    raw = raw_bytes.decode("utf-8", errors="replace")
    if resp.status in _TRANSIENT_HTTP_STATUSES:
        retry_after = _parse_retry_after(resp.getheader("Retry-After"))
        raise _TransientHTTPStatusError(
            resp.status,
            f"LLM HTTP {resp.status}: {raw[:300]}",
            retry_after_s=retry_after,
        )
    if resp.status >= 400:
        raise LLMError(f"LLM HTTP {resp.status}: {raw[:300]}")
    return raw


def _sleep_retry_backoff(attempt: int, retry_after_s: float | None = None) -> None:
    delay = retry_after_s if retry_after_s is not None else min(1.5, 0.25 * (attempt + 1))
    if delay > 0:
        time.sleep(delay)


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 15.0,
    max_retries: int = 1,
) -> dict[str, Any]:
    """POST JSON using thread-local keep-alive pooling with bounded retries.

    Retries socket disconnects/half-open pooled sockets and transient HTTP 429/5xx
    responses up to `max_retries` times. Connections are bounded per thread and drained
    at process exit via `close_all_pooled_connections`.
    """
    parsed_url = urllib.parse.urlsplit(url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        raise ValueError(f"Invalid LLM endpoint URL: {url}")
    path = parsed_url.path or "/"
    if parsed_url.query:
        path = f"{path}?{parsed_url.query}"

    body = json.dumps(payload).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "Connection": "keep-alive",
        **(headers or {}),
    }

    attempts = max(1, 1 + max_retries)
    raw = ""
    for attempt in range(attempts):
        try:
            raw = _send_json_once(
                parsed_url.scheme,
                parsed_url.netloc,
                path,
                body,
                req_headers,
                timeout_s,
            )
            break
        except _TransientHTTPStatusError as exc:
            _drop_pooled_connection(parsed_url.scheme, parsed_url.netloc)
            if attempt + 1 >= attempts:
                raise LLMError(str(exc)) from exc
            _sleep_retry_backoff(attempt, exc.retry_after_s)
        except _RETRYABLE_SOCKET_ERRORS as exc:
            _drop_pooled_connection(parsed_url.scheme, parsed_url.netloc)
            if attempt + 1 >= attempts:
                raise LLMError(f"LLM connection failed: {exc}") from exc
            _sleep_retry_backoff(attempt)
        except (http.client.HTTPException, OSError) as exc:
            _drop_pooled_connection(parsed_url.scheme, parsed_url.netloc)
            raise LLMError(f"LLM connection failed: {exc}") from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMError(f"LLM returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMError("LLM response was not a JSON object")
    return parsed


def _clean_spoken_reply(text: str) -> str:
    """Collapse whitespace for cleaner TTS output while preserving JSON payloads."""
    stripped = _strip_markdown_fence(text.strip())
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        return stripped
    return " ".join(stripped.split()).strip('"')


def _normalize_history(
    history: Sequence[dict[str, str]] | None,
    *,
    max_turns: int = 16,
) -> list[dict[str, str]]:
    if not history or max_turns <= 0:
        return []
    cleaned: list[dict[str, str]] = []
    for item in history:
        role = item.get("role", "")
        content = item.get("content", "")
        if role in ("user", "assistant") and content.strip():
            cleaned.append({"role": role, "content": content.strip()})
    max_messages = max_turns * 2
    return cleaned[-max_messages:]


def _is_default_ollama_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url.strip().rstrip("/"))
    return (
        parsed.scheme.lower() == "http"
        and (parsed.hostname or "").lower() in ("127.0.0.1", "localhost")
        and parsed.port == 11434
        and parsed.path.rstrip("/") == ""
    )


class LLMBrain:
    """Multi-turn LLM client supporting Ollama, Gemini, OpenAI, and Claude."""

    def __init__(
        self,
        provider: ActiveLLMProvider,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = _DEFAULT_OLLAMA_URL,
        system_prompt: str = DYNAMIC_ACTION_INSTRUCTIONS,
        timeout_s: float = 15.0,
        max_tokens: int = 180,
        temperature: float = 0.2,
        max_history_turns: int = 16,
        retry_count: int = 1,
        keep_alive: str = "10m",
    ) -> None:
        if provider in ("gemini", "openai", "claude") and not api_key:
            raise ValueError(f"ASSISTANT_LLM_API_KEY is required for provider '{provider}'")

        self._provider: ActiveLLMProvider = provider
        self._model = model
        self._api_key = api_key
        cleaned_url = base_url.rstrip("/")
        default_cloud_urls: dict[str, str] = {
            "openai": _DEFAULT_OPENAI_URL,
            "claude": _DEFAULT_CLAUDE_URL,
            "gemini": _DEFAULT_GEMINI_URL,
        }
        if provider in default_cloud_urls and _is_default_ollama_url(cleaned_url):
            self._base_url = default_cloud_urls[provider]
        else:
            self._base_url = cleaned_url
        self._system_prompt = system_prompt
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._max_history_turns = max(0, max_history_turns)
        self._retry_count = max(0, retry_count)
        self._keep_alive = keep_alive

    async def agenerate(
        self,
        user_text: str,
        *,
        history: Sequence[dict[str, str]] | None = None,
        context: str | None = None,
    ) -> str:
        """Async wrapper around generate() for async voice pipelines."""
        return await asyncio.to_thread(self.generate, user_text, history=history, context=context)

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

        req_id = uuid.uuid4().hex[:8]
        t0 = time.perf_counter()
        messages = _normalize_history(history, max_turns=self._max_history_turns)
        system_msg = (
            f"{self._system_prompt}\n\nLive context: {context}"
            if context
            else self._system_prompt
        )
        handlers = {
            "ollama": self._call_ollama,
            "gemini": self._call_gemini,
            "openai": self._call_openai,
            "claude": self._call_claude,
        }
        try:
            raw_reply, finish_reason, total_tokens = handlers[self._provider](
                user_text,
                messages,
                system_msg,
            )
        except Exception as exc:
            logger.warning(
                "llm_generate_failed",
                request_id=req_id,
                provider=self._provider,
                model=self._model,
                error=str(exc),
            )
            raise

        reply = _clean_spoken_reply(raw_reply)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if finish_reason in _TRUNCATED_REASONS:
            logger.warning(
                "llm_truncated",
                request_id=req_id,
                provider=self._provider,
                model=self._model,
                finish_reason=finish_reason,
                max_tokens=self._max_tokens,
            )
        logger.debug(
            "llm_generate",
            request_id=req_id,
            provider=self._provider,
            model=self._model,
            history_turns=len(messages),
            finish_reason=finish_reason,
            tokens=total_tokens,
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
    ) -> tuple[str, str | None, int | None]:
        url = f"{self._base_url}/api/chat"
        payload = {
            "model": self._model,
            "stream": False,
            "keep_alive": self._keep_alive,
            "messages": self._build_openai_messages(user_text, history, system_msg),
            "options": {"num_predict": self._max_tokens, "temperature": self._temperature},
        }
        data = _post_json(url, payload, timeout_s=self._timeout_s, max_retries=self._retry_count)
        message = data.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            done_reason = data.get("done_reason")
            in_tok = data.get("prompt_eval_count")
            out_tok = data.get("eval_count")
            total_tok = (
                int(in_tok) + int(out_tok)
                if isinstance(in_tok, int) and isinstance(out_tok, int)
                else None
            )
            return message["content"], str(done_reason) if done_reason else None, total_tok
        raise LLMError("Unexpected Ollama response format")

    def _call_gemini(
        self,
        user_text: str,
        history: list[dict[str, str]],
        system_msg: str,
    ) -> tuple[str, str | None, int | None]:
        encoded_model = urllib.parse.quote(self._model, safe="")
        base = self._base_url.rstrip("/")
        if base.endswith("/models"):
            url = f"{base}/{encoded_model}:generateContent"
        elif base.endswith(("/v1beta", "/v1")):
            url = f"{base}/models/{encoded_model}:generateContent"
        else:
            url = f"{base}/v1beta/models/{encoded_model}:generateContent"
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
            "generationConfig": {
                "maxOutputTokens": self._max_tokens,
                "temperature": self._temperature,
            },
        }
        headers = {"x-goog-api-key": self._api_key or ""}
        data = _post_json(
            url,
            payload,
            headers=headers,
            timeout_s=self._timeout_s,
            max_retries=self._retry_count,
        )
        candidates = data.get("candidates")
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
            first = candidates[0]
            content = first.get("content")
            parts = content.get("parts") if isinstance(content, dict) else None
            if isinstance(parts, list):
                texts = [
                    str(part.get("text", ""))
                    for part in parts
                    if isinstance(part, dict)
                    and not part.get("thought")
                    and isinstance(part.get("text"), str)
                    and part.get("text", "").strip()
                ]
                if texts:
                    usage_meta = data.get("usageMetadata")
                    total_tok = (
                        usage_meta.get("totalTokenCount")
                        if isinstance(usage_meta, dict)
                        and isinstance(usage_meta.get("totalTokenCount"), int)
                        else None
                    )
                    finish = first.get("finishReason")
                    return "\n".join(texts), str(finish) if finish else None, total_tok
        raise LLMError("Unexpected Gemini response format")

    def _call_openai(
        self,
        user_text: str,
        history: list[dict[str, str]],
        system_msg: str,
    ) -> tuple[str, str | None, int | None]:
        url = f"{self._base_url}/chat/completions"
        payload = {
            "model": self._model,
            "messages": self._build_openai_messages(user_text, history, system_msg),
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
        }
        headers = {"Authorization": f"Bearer {self._api_key or ''}"}
        data = _post_json(
            url,
            payload,
            headers=headers,
            timeout_s=self._timeout_s,
            max_retries=self._retry_count,
        )
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            first = choices[0]
            message = first.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                usage = data.get("usage")
                total_tok = (
                    usage.get("total_tokens")
                    if isinstance(usage, dict) and isinstance(usage.get("total_tokens"), int)
                    else None
                )
                finish = first.get("finish_reason")
                return message["content"], str(finish) if finish else None, total_tok
        raise LLMError("Unexpected OpenAI response format")

    def _call_claude(
        self,
        user_text: str,
        history: list[dict[str, str]],
        system_msg: str,
    ) -> tuple[str, str | None, int | None]:
        cleaned_base = self._base_url.rstrip("/")
        if cleaned_base.endswith("/v1/messages"):
            url = cleaned_base
        elif cleaned_base.endswith("/v1"):
            url = f"{cleaned_base}/messages"
        else:
            url = f"{cleaned_base}/v1/messages"
        payload = {
            "model": self._model,
            "system": system_msg,
            "messages": [*history, {"role": "user", "content": user_text}],
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
        }
        headers = {
            "x-api-key": self._api_key or "",
            "anthropic-version": _ANTHROPIC_VERSION,
        }
        data = _post_json(
            url,
            payload,
            headers=headers,
            timeout_s=self._timeout_s,
            max_retries=self._retry_count,
        )
        content = data.get("content")
        if isinstance(content, list):
            texts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
                and block.get("text", "").strip()
            ]
            if texts:
                usage = data.get("usage")
                total_tok = None
                if (
                    isinstance(usage, dict)
                    and isinstance(usage.get("input_tokens"), int)
                    and isinstance(usage.get("output_tokens"), int)
                ):
                    total_tok = usage["input_tokens"] + usage["output_tokens"]
                stop_reason = data.get("stop_reason")
                return "\n".join(texts), str(stop_reason) if stop_reason else None, total_tok
        raise LLMError("Unexpected Claude response format")


def warm_up_ollama(settings: Settings) -> None:
    """Ask local Ollama to load the configured model into RAM without generating tokens."""
    if settings.llm_provider != "ollama":
        return
    url = f"{settings.llm_base_url.rstrip('/')}/api/chat"
    payload = {"model": settings.llm_model, "messages": [], "keep_alive": settings.llm_keep_alive}
    try:
        _post_json(url, payload, timeout_s=min(settings.llm_timeout_s, 10.0), max_retries=0)
        logger.info("ollama_warmup_ok", model=settings.llm_model)
    except Exception as exc:
        logger.debug("ollama_warmup_skipped", model=settings.llm_model, error=str(exc))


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
        temperature=settings.llm_temperature,
        max_history_turns=settings.llm_memory_turns,
        retry_count=settings.llm_retry_count,
        keep_alive=settings.llm_keep_alive,
    )
