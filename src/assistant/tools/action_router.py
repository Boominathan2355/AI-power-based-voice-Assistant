"""Hybrid action router combining fast rules, SQLite tools, memory, and dynamic LLM."""

from __future__ import annotations

import contextlib
import json
import math
import re
import threading
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import structlog

from assistant.brain.llm_brain import BrainProtocol
from assistant.nlu.matcher import CommandMatcher
from assistant.storage.db import AssistantDB
from assistant.tools.action_validator import (
    LARGE_EXPENSE_CONFIRM_THRESHOLD,
    MAX_ACTIONS_PER_TURN,
    MAX_EXPENSE_AMOUNT,
    VALID_MUSIC_PROVIDERS,
    check_contact_target,
    is_valid_phone_digits,
    validate_action_payload,
)

logger = structlog.get_logger(__name__)

UNMATCHED_REPLY = "Sorry, I did not catch that"

_PHONE_RE = re.compile(r"^\+?[\d\s\-()]{5,30}$")
_CALL_RE = re.compile(
    r"^(?:please\s+)?call\s+(?!(?:me|us|it|this|that)\b)(\S.{0,80})$",
    re.IGNORECASE,
)
_ADD_TODO_RE = re.compile(
    r"^(?:add\s+(.{1,120}?)\s+to\s+(?:my\s+)?to[\s-]?do(?:\s+list)?|"
    r"to[\s-]?do\s+add\s+(.{1,120}))$",
    re.IGNORECASE,
)
_LIST_TODOS_RE = re.compile(
    r"\b(?:what(?:'s| is)\s+on|read|list|show)\s+(?:my\s+)?to[\s-]?do(?:\s+list)?\b",
    re.IGNORECASE,
)
_COMPLETE_TODO_RE = re.compile(
    r"^(?:mark|complete|finish)\s+(.{1,120}?)\s+(?:as\s+done|done)$",
    re.IGNORECASE,
)
_REMIND_IN_RE = re.compile(
    r"^remind\s+me\s+in\s+(\d{1,4})\s+(minute|minutes|min|hour|hours|hr|hrs)\s+to\s+(.{1,120})$",
    re.IGNORECASE,
)
_REMIND_TO_IN_RE = re.compile(
    r"^remind\s+me\s+to\s+(.{1,120}?)\s+in\s+(\d{1,4})\s+(minute|minutes|min|hour|hours|hr|hrs)$",
    re.IGNORECASE,
)
_LIST_REMINDERS_RE = re.compile(
    r"\b(?:what\s+are|read|list|show)\s+(?:my\s+)?reminders?\b",
    re.IGNORECASE,
)
_ADD_NOTE_RE = re.compile(
    r"^(?:note\s+down|save\s+note|take\s+a\s+note)\s+(.{1,500})$",
    re.IGNORECASE,
)
_LIST_NOTES_RE = re.compile(
    r"\b(?:read|list|show)\s+(?:my\s+)?notes?\b",
    re.IGNORECASE,
)
_PLAY_MUSIC_RE = re.compile(
    r"^(?:please\s+)?play\s+(.{1,120})$",
    re.IGNORECASE,
)
_NON_MUSIC_PLAY_RE = re.compile(
    r"^(?:a\s+game|a\s+movie|the\s+news|my\s+voicemail|back|chess|cricket|"
    r"football|soccer|cards|tennis|badminton)\b|\bgame$",
    re.IGNORECASE,
)
_CONFIRM_YES_RE = re.compile(
    r"^(?:yes|yeah|yep|confirm(?:\s+it)?|ok|okay|sure|yeah\s+sure|ok\s+sure|"
    r"proceed|go\s+ahead|do\s+it|please\s+do)(?:\s+please)?[.!]?$",
    re.IGNORECASE,
)
_CONFIRM_NO_RE = re.compile(
    r"^(?:no|nope|nah|cancel|stop|abort|never\s+mind|forget\s+it|"
    r"not\s+now|no\s+thanks|do\s+not|don't)[.!]?$",
    re.IGNORECASE,
)
_TO_SPLIT_RE = re.compile(r"\s+to\b\s*", re.IGNORECASE)
_REMIND_AT_HEAD_RE = re.compile(
    r"^remind me (?:(tomorrow) )?at (\d{1,2})(?::(\d{2}))?\s*(am|pm)?$",
    re.IGNORECASE,
)
_REMIND_TO_AT_RE = re.compile(
    r"^remind\s+me\s+to\s+(.{1,120}?)\s+(?:(tomorrow)\s+)?at\s+"
    r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$",
    re.IGNORECASE,
)
_TIMER_UNIFIED_RE = re.compile(
    r"^(?:set\s+(?:a\s+)?)?(?:timer\s+for\s+)?(\d{1,4})\s*([a-z]+)"
    r"(?:\s+timer)?(?:\s+for\s+(.+))?$",
    re.IGNORECASE,
)
_EXPENSE_RE = re.compile(
    r"^(?:spent|paid)\s+(\d+(?:\.\d{1,2})?)\s+(?:on|for)\s+(.{1,120})$",
    re.IGNORECASE,
)
_EXPENSE_SUM_RE = re.compile(
    r"\b(?:how much did i spend|total expenses?|spending)\b",
    re.IGNORECASE,
)
_BRIEFING_RE = re.compile(
    r"\b(?:morning briefing|daily briefing|start my day|daily summary|"
    r"upcoming events|upcoming schedule|my events)\b",
    re.IGNORECASE,
)
_NAVIGATE_RE = re.compile(
    r"^(?:navigate to|directions to|take me to)\s+(.{1,120})$",
    re.IGNORECASE,
)
_STORY_HEAD_RE = re.compile(r"^(?:write|tell)(?: me)? (?:a )?(?:short )?story\b", re.IGNORECASE)
_SONG_HEAD_RE = re.compile(
    r"^(?:write|compose|sing)(?: me)? (?:a )?(?:short )?(?:song|lyrics)\b",
    re.IGNORECASE,
)
_IDEA_HEAD_RE = re.compile(
    r"^(?:create|generate|brainstorm|save) (?:an? |my )?idea\b",
    re.IGNORECASE,
)
_LIST_CREATIONS_RE = re.compile(
    r"\b(?:read|list|show)\s+(?:my\s+)?(?:saved\s+)?(story|stories|song|songs|lyrics|idea|ideas)\b",
    re.IGNORECASE,
)
_VALID_TIMER_UNITS = frozenset(
    {"second", "seconds", "sec", "minute", "minutes", "min", "hour", "hours", "hr", "hrs"}
)
_MUSIC_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}

_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Food": ("lunch", "dinner", "breakfast", "coffee", "tea", "food", "snack", "groceries", "milk"),
    "Travel": ("uber", "ola", "bus", "train", "fuel", "petrol", "diesel", "taxi", "auto", "flight"),
    "Bills": ("bill", "electricity", "water", "internet", "wifi", "rent", "recharge", "mobile"),
    "Shopping": ("amazon", "flipkart", "clothes", "shoes", "shopping", "buy", "bought"),
}


@dataclass(frozen=True, slots=True)
class TurnResolution:
    """Resolved command, spoken reply, and optional phone/device actions."""

    command: str
    reply: str
    action: dict[str, Any] | None = None
    actions: list[dict[str, Any]] | None = None


def _clean_phone(raw: str) -> str:
    return re.sub(r"[\s\-()]", "", raw.strip())


def _resolve_phone_target(
    target: str,
    db: AssistantDB | None,
) -> tuple[str, str | None]:
    clean = target.strip()
    if _PHONE_RE.match(clean) and is_valid_phone_digits(clean):
        return clean, _clean_phone(clean)
    if db is not None:
        contact = db.find_contact(clean)
        if contact is not None:
            cleaned = _clean_phone(str(contact["phone"]))
            if is_valid_phone_digits(cleaned):
                return str(contact["name"]), cleaned
    return clean, None


def _strip_code_fence(raw: str) -> str:
    text = raw.strip()
    if not text.startswith("```"):
        return text
    first_newline = text.find("\n")
    text = text[first_newline + 1 :] if first_newline != -1 else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def _str_arg(payload: dict[str, Any], key: str, default: str = "") -> str:
    val = payload.get(key)
    return str(val) if val else default


def _num_arg(payload: dict[str, Any], key: str, default: float) -> float:
    val = payload.get(key)
    return float(val) if val not in (None, "") else default


def _parse_delay_minutes(delay: Any) -> int | None:
    if isinstance(delay, (int, float)):
        return max(1, int(round(float(delay))))
    return None


def _resolve_reminder_hour(
    hour: int, minute: int, meridiem: str | None
) -> tuple[int | None, str | None]:
    if minute < 0 or minute > 59:
        return None, "Please specify valid minutes between 0 and 59."
    if not meridiem:
        if hour < 0 or hour > 23:
            return None, "Please specify a valid hour between 0 and 23."
        return hour, None
    if hour < 1 or hour > 12:
        return None, "Please specify an hour between 1 and 12 with AM or PM."
    mer = meridiem.lower()
    if mer == "pm" and hour < 12:
        return hour + 12, None
    if mer == "am" and hour == 12:
        return 0, None
    return hour, None


def _try_parse_llm_actions(raw: str) -> list[dict[str, Any]]:
    text = _strip_code_fence(raw)
    if not (text.startswith(("{", "[")) and text.endswith(("}", "]"))):
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, dict):
        if isinstance(parsed.get("actions"), list):
            return [
                a
                for a in parsed["actions"]
                if isinstance(a, dict) and isinstance(a.get("action"), str)
            ]
        if isinstance(parsed.get("action"), str):
            return [parsed]
    if isinstance(parsed, list):
        return [a for a in parsed if isinstance(a, dict) and isinstance(a.get("action"), str)]
    return []


class ActionRouter:
    """Routes utterances across fast rules, SQLite tools, and memory-backed LLM."""

    def __init__(
        self,
        matcher: CommandMatcher,
        *,
        db: AssistantDB | None = None,
        brain: BrainProtocol | None = None,
        memory_turns: int = 8,
        music_dir: str | Path | None = None,
    ) -> None:
        self._matcher = matcher
        self._db = db
        self._brain = brain
        self._memory_turns = memory_turns
        self._music_dir = Path(music_dir) if music_dir else None
        self._confirm_lock = threading.Lock()
        self._pending_confirmations: dict[str, list[dict[str, Any]]] = {}

    def update_llm(self, *, brain: BrainProtocol | None, memory_turns: int) -> None:
        """Hot-swap the LLM brain and memory turn window safely at runtime."""
        with self._confirm_lock:
            self._brain = brain
            self._memory_turns = max(0, memory_turns)

    def _store_pending_confirmation(self, session_id: str, actions: list[dict[str, Any]]) -> None:
        with self._confirm_lock:
            self._pending_confirmations.pop(session_id, None)
            if len(self._pending_confirmations) >= 100:
                oldest = next(iter(self._pending_confirmations))
                self._pending_confirmations.pop(oldest, None)
            self._pending_confirmations[session_id] = actions

    def _pop_pending_confirmation(self, session_id: str) -> list[dict[str, Any]] | None:
        with self._confirm_lock:
            return self._pending_confirmations.pop(session_id, None)

    def resolve(
        self,
        text: str,
        *,
        session_id: str = "default",
        language_mode: str = "auto",
    ) -> TurnResolution:
        """Resolve an utterance to a command, spoken reply, and optional device action."""
        cleaned = text.strip()
        if not cleaned:
            return TurnResolution(command="unmatched", reply=UNMATCHED_REPLY)

        pending = self._pop_pending_confirmation(session_id)
        if pending is not None:
            if _CONFIRM_YES_RE.match(cleaned):
                confirmed_actions = [{**item, "_confirmed": True} for item in pending]
                return self._validate_and_execute_actions(
                    confirmed_actions,
                    user_text=cleaned,
                    session_id=session_id,
                    language_mode=language_mode,
                )
            if _CONFIRM_NO_RE.match(cleaned):
                cancel_res = TurnResolution(command="clarify", reply="Okay, cancelled.")
                self._record_memory(session_id, cleaned, cancel_res.reply)
                return cancel_res

        fast = self._try_fast_action(cleaned, session_id=session_id, language_mode=language_mode)
        if fast is not None:
            self._record_memory(session_id, cleaned, fast.reply)
            return fast

        matched = self._matcher.match(cleaned)
        if matched is not None:
            cmd_name, reply = matched
            self._record_memory(session_id, cleaned, reply)
            return TurnResolution(command=cmd_name, reply=reply)

        with self._confirm_lock:
            brain = self._brain
            memory_turns = self._memory_turns

        if brain is not None:
            res = self._resolve_with_brain(
                cleaned,
                session_id,
                language_mode=language_mode,
                brain_override=brain,
                memory_turns_override=memory_turns,
            )
            if res is not None:
                return res

        return TurnResolution(command="unmatched", reply=UNMATCHED_REPLY)

    def _build_live_context(self, language_mode: str = "auto") -> str:
        now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
        mode = language_mode.strip().lower()
        if mode == "english":
            lang_hint = "Language mode: english — respond strictly in English."
        elif mode == "tamil":
            lang_hint = "Language mode: tamil — respond in Tamil script (தமிழ்)."
        elif mode == "thanglish":
            lang_hint = (
                "Language mode: thanglish — respond in Thanglish "
                "(Tamil written using English letters)."
            )
        else:
            lang_hint = (
                "Language mode: auto (allowed: English, Tamil, Thanglish; "
                "match the user's language)."
            )
        if self._db is None:
            return f"Local time: {now_str}; {lang_hint}"
        contacts = [str(c["name"]) for c in self._db.list_contacts()[:20]]
        contacts_str = ", ".join(contacts) if contacts else "none"
        first_tokens: dict[str, list[str]] = {}
        for name in contacts:
            tok = name.split()[0].lower() if name.split() else ""
            if tok:
                first_tokens.setdefault(tok, []).append(name)
        ambiguous = [
            f"{tok} ({', '.join(names)})"
            for tok, names in first_tokens.items()
            if len(names) > 1
        ]
        amb_str = f"; Ambiguous contacts: {'; '.join(ambiguous)}" if ambiguous else ""
        return f"Local time: {now_str}; {lang_hint}; Saved contacts: {contacts_str}{amb_str}"

    @staticmethod
    def _deduplicate_actions(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        deduped: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in actions[:MAX_ACTIONS_PER_TURN]:
            key = json.dumps(item, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped

    def _validate_actions_batch(
        self,
        unique_actions: list[dict[str, Any]],
        *,
        user_text: str,
        session_id: str,
        memory_turns_override: int | None,
    ) -> tuple[list[dict[str, Any]], TurnResolution | None]:
        validated_payloads: list[dict[str, Any]] = []
        for item in unique_actions:
            verdict = validate_action_payload(item, db=self._db)
            if not verdict.valid or verdict.payload is None:
                reply = verdict.clarification or UNMATCHED_REPLY
                if verdict.requires_confirmation:
                    self._store_pending_confirmation(session_id, unique_actions)
                self._record_memory(
                    session_id,
                    user_text,
                    reply,
                    memory_turns_override=memory_turns_override,
                )
                return [], TurnResolution(command="clarify", reply=reply)
            validated_payloads.append(verdict.payload)
        return validated_payloads, None

    def _audit_action(self, action_name: str, *, status: str, detail: str) -> None:
        if self._db is None:
            return
        with contextlib.suppress(Exception):
            self._db.add_audit_log(
                "action",
                f"action:{action_name}",
                status=status,
                detail=detail[:200],
            )

    def _execute_validated_action(
        self,
        item: dict[str, Any],
        *,
        session_id: str,
        language_mode: str,
    ) -> TurnResolution:
        act_name = _str_arg(item, "action", "action")
        try:
            res_item = self._execute_dynamic_action(
                item,
                session_id=session_id,
                language_mode=language_mode,
            )
            self._audit_action(
                act_name,
                status="ok" if res_item.action else "warn",
                detail=res_item.reply,
            )
            return res_item
        except Exception as exc:
            logger.warning("dynamic_action_failed", action=act_name, error=str(exc))
            self._audit_action(act_name, status="error", detail=str(exc))
            return TurnResolution(
                command=act_name,
                reply=f"Could not complete {act_name}.",
            )

    def _validate_and_execute_actions(
        self,
        actions: list[dict[str, Any]],
        *,
        user_text: str,
        session_id: str,
        language_mode: str = "auto",
        memory_turns_override: int | None = None,
    ) -> TurnResolution:
        unique_actions = self._deduplicate_actions(actions)
        validated_payloads, early_res = self._validate_actions_batch(
            unique_actions,
            user_text=user_text,
            session_id=session_id,
            memory_turns_override=memory_turns_override,
        )
        if early_res is not None:
            return early_res

        results = [
            self._execute_validated_action(
                item,
                session_id=session_id,
                language_mode=language_mode,
            )
            for item in validated_payloads
        ]

        parts = [r.reply.strip().rstrip(".") for r in results if r.reply and r.reply.strip()]
        combined_reply = ". ".join(parts)
        all_actions = [r.action for r in results if r.action is not None]
        self._record_memory(
            session_id,
            user_text,
            combined_reply,
            memory_turns_override=memory_turns_override,
        )
        return TurnResolution(
            command=results[0].command,
            reply=combined_reply,
            action=all_actions[0] if all_actions else None,
            actions=all_actions or None,
        )

    def _resolve_with_brain(
        self,
        text: str,
        session_id: str,
        *,
        language_mode: str = "auto",
        brain_override: BrainProtocol | None = None,
        memory_turns_override: int | None = None,
    ) -> TurnResolution | None:
        if brain_override is not None:
            brain: BrainProtocol | None = brain_override
        else:
            with self._confirm_lock:
                brain = self._brain
        if brain is None:
            return None
        if memory_turns_override is not None:
            turns = memory_turns_override
        else:
            with self._confirm_lock:
                turns = self._memory_turns
        history = (
            self._db.get_recent_memory(session_id, limit=turns * 2)
            if self._db is not None and turns > 0
            else []
        )
        try:
            raw_reply = brain.generate(
                text,
                history=history,
                context=self._build_live_context(language_mode),
            )
        except Exception as exc:
            logger.warning("ai_brain_failed", session_id=session_id, error=str(exc))
            if self._db is not None:
                with contextlib.suppress(Exception):
                    self._db.add_audit_log(
                        "error",
                        "ai_brain_failed",
                        status="error",
                        detail=f"session={session_id} {str(exc)[:220]}",
                    )
            return None
        if not raw_reply:
            return None
        actions = _try_parse_llm_actions(raw_reply)
        if not actions:
            stripped_reply = raw_reply.lstrip()
            looks_like_json = (
                stripped_reply.startswith(('{"', "[{"))
                or '"action"' in stripped_reply[:80]
            )
            if looks_like_json:
                logger.warning("ai_brain_malformed_json", session_id=session_id)
                return TurnResolution(
                    command="clarify",
                    reply="Sorry, I could not complete that request. Please try again.",
                )
            self._record_memory(
                session_id,
                text,
                raw_reply,
                memory_turns_override=turns,
            )
            return TurnResolution(command="ai_brain", reply=raw_reply)

        return self._validate_and_execute_actions(
            actions,
            user_text=text,
            session_id=session_id,
            language_mode=language_mode,
            memory_turns_override=turns,
        )

    def _record_memory(
        self,
        session_id: str,
        user_text: str,
        reply: str,
        *,
        memory_turns_override: int | None = None,
    ) -> None:
        if memory_turns_override is not None:
            turns = memory_turns_override
        else:
            with self._confirm_lock:
                turns = self._memory_turns
        if self._db is None or turns <= 0:
            return
        self._db.append_memory(session_id, "user", user_text)
        self._db.append_memory(session_id, "assistant", reply)

    def _try_fast_action(
        self,
        text: str,
        *,
        session_id: str = "default",
        language_mode: str = "auto",
    ) -> TurnResolution | None:
        if result := self._match_briefing_or_expense(text, session_id=session_id):
            return result
        if result := self._match_timer(text):
            return result
        if result := self._match_reminder(text):
            return result
        if result := self._match_studio_or_media(text, language_mode=language_mode):
            return result
        return self._match_core_patterns(text)

    @staticmethod
    def _normalize_expense_text(text: str) -> str:
        clean = text[2:].lstrip() if text.lower().startswith("i ") else text
        for verb in ("spent ", "paid "):
            if not clean.lower().startswith(verb):
                continue
            rest = clean[len(verb):].lstrip()
            for curr in ("rs.", "rs", "₹", "$"):
                if rest.lower().startswith(curr):
                    rest = rest[len(curr):].lstrip()
                    break
            return f"{verb}{rest}"
        return clean

    def _match_briefing_or_expense(
        self,
        text: str,
        *,
        session_id: str = "default",
    ) -> TurnResolution | None:
        if _BRIEFING_RE.search(text):
            return self._do_briefing()
        if _EXPENSE_SUM_RE.search(text):
            period = "week" if "week" in text.lower() else "today"
            return self._do_expense_summary(period)
        if match := _EXPENSE_RE.match(self._normalize_expense_text(text)):
            return self._do_add_expense(
                float(match.group(1)),
                match.group(2),
                session_id=session_id,
            )
        return None

    def _match_timer(self, text: str) -> TurnResolution | None:
        match = _TIMER_UNIFIED_RE.match(text)
        if match and match.group(2).lower() in _VALID_TIMER_UNITS:
            lowered = text.lower()
            if "timer" in lowered or lowered.startswith("set "):
                return self._do_set_timer(
                    int(match.group(1)),
                    match.group(2),
                    match.group(3) or "",
                )
        return None

    def _match_reminder(self, text: str) -> TurnResolution | None:
        if m := _REMIND_TO_AT_RE.match(text):
            return self._do_add_reminder_at(
                m.group(1),
                int(m.group(3)),
                int(m.group(4) or 0),
                m.group(5),
                tomorrow=bool(m.group(2)),
            )
        to_parts = _TO_SPLIT_RE.split(text, maxsplit=1)
        if len(to_parts) == 2:
            rem_head, rem_title = to_parts
            if m := _REMIND_AT_HEAD_RE.match(rem_head):
                return self._do_add_reminder_at(
                    rem_title,
                    int(m.group(2)),
                    int(m.group(3) or 0),
                    m.group(4),
                    tomorrow=bool(m.group(1)),
                )
        if m := _REMIND_IN_RE.match(text):
            return self._do_add_reminder(
                m.group(3),
                delay_minutes=self._to_minutes(int(m.group(1)), m.group(2)),
            )
        if m := _REMIND_TO_IN_RE.match(text):
            return self._do_add_reminder(
                m.group(1),
                delay_minutes=self._to_minutes(int(m.group(2)), m.group(3)),
            )
        if _LIST_REMINDERS_RE.search(text):
            return self._do_list_reminders()
        return None

    def _match_studio_or_media(
        self,
        text: str,
        *,
        language_mode: str = "auto",
    ) -> TurnResolution | None:
        if match := _LIST_CREATIONS_RE.search(text):
            return self._do_list_creations(match.group(1))
        for regex, kind in (
            (_STORY_HEAD_RE, "story"),
            (_SONG_HEAD_RE, "song"),
            (_IDEA_HEAD_RE, "idea"),
        ):
            if match := regex.match(text):
                topic = text[match.end():].strip()
                for prefix in ("about ", "for "):
                    if topic.lower().startswith(prefix):
                        topic = topic[len(prefix):].strip()
                        break
                return self._do_create_studio_item(kind, topic, language_mode=language_mode)
        if match := _PLAY_MUSIC_RE.match(text):
            candidate = match.group(1).strip()
            if not _NON_MUSIC_PLAY_RE.search(candidate):
                return self._do_play_music_phrase(candidate)
        if match := _NAVIGATE_RE.match(text):
            return self._do_navigate(match.group(1))
        return None

    def _match_core_patterns(self, text: str) -> TurnResolution | None:
        if match := _CALL_RE.match(text):
            return self._do_call(match.group(1))
        if match := _ADD_TODO_RE.match(text):
            return self._do_add_todo(match.group(1) or match.group(2) or "")
        if _LIST_TODOS_RE.search(text):
            return self._do_list_todos()
        if match := _COMPLETE_TODO_RE.match(text):
            return self._do_complete_todo(match.group(1))
        if match := _ADD_NOTE_RE.match(text):
            return self._do_add_note(match.group(1))
        if _LIST_NOTES_RE.search(text):
            return self._do_list_notes()
        return None

    def _execute_dynamic_action(
        self,
        payload: dict[str, Any],
        *,
        session_id: str = "default",
        language_mode: str = "auto",
    ) -> TurnResolution:
        action_name = _str_arg(payload, "action").strip().lower()
        custom_reply = _str_arg(payload, "reply").strip()
        due_at = payload.get("due_at")
        due_at_iso = due_at if isinstance(due_at, str) and due_at else None

        handlers: dict[str, Callable[[], TurnResolution]] = {
            "whatsapp": lambda: self._do_message(
                "whatsapp",
                _str_arg(payload, "target"),
                _str_arg(payload, "text"),
                custom_reply=custom_reply,
            ),
            "sms": lambda: self._do_message(
                "sms",
                _str_arg(payload, "target"),
                _str_arg(payload, "text"),
                custom_reply=custom_reply,
            ),
            "add_reminder": lambda: self._do_add_reminder(
                _str_arg(payload, "title"),
                delay_minutes=_parse_delay_minutes(payload.get("delay_minutes")),
                due_at_iso=due_at_iso,
            ),
            "call": lambda: self._do_call(
                _str_arg(payload, "target"), custom_reply=custom_reply
            ),
            "add_todo": lambda: self._do_add_todo(_str_arg(payload, "title")),
            "list_todos": self._do_list_todos,
            "complete_todo": lambda: self._do_complete_todo(_str_arg(payload, "title")),
            "list_reminders": self._do_list_reminders,
            "add_note": lambda: self._do_add_note(_str_arg(payload, "content")),
            "list_notes": self._do_list_notes,
            "play_music": lambda: self._do_play_music(
                _str_arg(payload, "query"),
                provider=_str_arg(payload, "provider", "auto"),
                custom_reply=custom_reply,
            ),
            "set_timer": lambda: self._do_set_timer(
                int(round(_num_arg(payload, "seconds", 60.0))),
                "seconds",
                _str_arg(payload, "label"),
            ),
            "add_expense": lambda: self._do_add_expense(
                _num_arg(payload, "amount", 0.0),
                _str_arg(payload, "description"),
                category=_str_arg(payload, "category"),
                currency=_str_arg(payload, "currency", "INR"),
                confirmed=bool(payload.get("_confirmed", False)),
                session_id=session_id,
            ),
            "expense_summary": lambda: self._do_expense_summary(
                _str_arg(payload, "period", "today"),
            ),
            "briefing": self._do_briefing,
            "navigate": lambda: self._do_navigate(_str_arg(payload, "destination")),
            "write_story": lambda: self._do_create_studio_item(
                "story", _str_arg(payload, "topic"), language_mode=language_mode
            ),
            "write_song": lambda: self._do_create_studio_item(
                "song", _str_arg(payload, "topic"), language_mode=language_mode
            ),
            "create_idea": lambda: self._do_create_studio_item(
                "idea", _str_arg(payload, "topic"), language_mode=language_mode
            ),
            "list_creations": lambda: self._do_list_creations(
                _str_arg(payload, "kind", "story")
            ),
        }
        handler = handlers.get(action_name)
        if handler is not None:
            return handler()

        return TurnResolution(
            command="ai_brain",
            reply=custom_reply or UNMATCHED_REPLY,
        )

    @staticmethod
    def _to_minutes(amount: int, unit: str) -> int:
        return amount * 60 if unit.lower().startswith("h") else amount

    def _do_call(self, target: str, *, custom_reply: str = "") -> TurnResolution:
        err = check_contact_target(target, self._db)
        if err:
            return TurnResolution(command="call", reply=err)
        name, phone = _resolve_phone_target(target, self._db)
        if not phone:
            return TurnResolution(
                command="call",
                reply=f"I could not find a phone number for {name}. Please add them in Contacts.",
            )
        return TurnResolution(
            command="call",
            reply=custom_reply or f"Calling {name}",
            action={"type": "call", "target": name, "phone": phone},
        )

    def _do_message(
        self,
        channel: str,
        target: str,
        text: str,
        *,
        custom_reply: str = "",
    ) -> TurnResolution:
        name, phone = _resolve_phone_target(target, self._db)
        if not phone:
            return TurnResolution(
                command=channel,
                reply=f"I could not find a phone number for {name}. Please add them in Contacts.",
            )
        clean_text = text.strip()
        if not clean_text:
            return TurnResolution(
                command=channel,
                reply=f"What message would you like to send to {name}?",
            )
        return TurnResolution(
            command=channel,
            reply=custom_reply or f"Opening {channel} for {name}",
            action={"type": channel, "target": name, "phone": phone, "text": clean_text},
        )

    def _do_add_todo(self, title: str) -> TurnResolution:
        if not title.strip() or self._db is None:
            return TurnResolution(command="add_todo", reply="What should I add to your to-do list?")
        item = self._db.add_todo(title)
        return TurnResolution(
            command="add_todo",
            reply=f"Added {item['title']} to your to-do list",
            action={"type": "todo_updated", "todo": item},
        )

    def _do_list_todos(self) -> TurnResolution:
        if self._db is None:
            return TurnResolution(command="list_todos", reply="Your to-do list is empty")
        items = self._db.list_todos(include_done=False)
        if not items:
            return TurnResolution(command="list_todos", reply="Your to-do list is empty")
        names = ", ".join(str(item["title"]) for item in items[:5])
        more = f" (and {len(items) - 5} more)" if len(items) > 5 else ""
        return TurnResolution(
            command="list_todos",
            reply=f"You have {len(items)} pending tasks: {names}{more}",
        )

    def _do_complete_todo(self, title: str) -> TurnResolution:
        if self._db is None or not title.strip():
            return TurnResolution(command="complete_todo", reply="Which task did you finish?")
        updated = self._db.complete_todo_by_title(title)
        if updated is None:
            return TurnResolution(
                command="complete_todo",
                reply=f"I could not find {title} on your to-do list",
            )
        return TurnResolution(
            command="complete_todo",
            reply=f"Marked {updated['title']} as done",
            action={"type": "todo_updated", "todo": updated},
        )

    def _do_add_reminder(
        self,
        title: str,
        *,
        delay_minutes: int | None = None,
        due_at_iso: str | None = None,
    ) -> TurnResolution:
        if not title.strip() or self._db is None:
            return TurnResolution(command="add_reminder", reply="What should I remind you about?")
        if due_at_iso:
            due_at = due_at_iso
        elif delay_minutes is not None and delay_minutes > 0:
            due_at = (datetime.now(UTC) + timedelta(minutes=delay_minutes)).isoformat(
                timespec="seconds"
            )
        else:
            return TurnResolution(
                command="add_reminder",
                reply=f"When should I remind you about {title.strip()}?",
            )
        reminder = self._db.add_reminder(title, due_at)
        unit_label = "minute" if delay_minutes == 1 else "minutes"
        reply = (
            f"Reminder set for {delay_minutes} {unit_label}: {reminder['title']}"
            if delay_minutes and not due_at_iso
            else f"Reminder set: {reminder['title']}"
        )
        return TurnResolution(
            command="add_reminder",
            reply=reply,
            action={
                "type": "schedule_reminder",
                "id": reminder["id"],
                "title": reminder["title"],
                "due_at": reminder["due_at"],
            },
        )

    def _do_list_reminders(self) -> TurnResolution:
        if self._db is None:
            return TurnResolution(command="list_reminders", reply="You have no reminders")
        items = self._db.list_reminders(include_done=False)
        if not items:
            return TurnResolution(command="list_reminders", reply="You have no pending reminders")
        names = ", ".join(str(item["title"]) for item in items[:5])
        return TurnResolution(
            command="list_reminders",
            reply=f"You have {len(items)} reminders: {names}",
        )

    def _do_add_note(self, content: str) -> TurnResolution:
        if not content.strip() or self._db is None:
            return TurnResolution(command="add_note", reply="What would you like me to note down?")
        note = self._db.add_note(content)
        return TurnResolution(command="add_note", reply=f"Saved note: {note['content']}")

    def _do_list_notes(self) -> TurnResolution:
        if self._db is None:
            return TurnResolution(command="list_notes", reply="You have no saved notes")
        items = self._db.list_notes()
        if not items:
            return TurnResolution(command="list_notes", reply="You have no saved notes")
        summary = ", ".join(str(item["content"]) for item in items[:3])
        return TurnResolution(
            command="list_notes",
            reply=f"Your latest notes: {summary}",
        )

    def _do_play_music_phrase(self, raw_query: str) -> TurnResolution:
        lower = raw_query.lower()
        provider = "auto"
        query = raw_query.strip()
        for suffix, target_provider in (
            (" on spotify", "spotify"),
            (" on youtube music", "youtube_music"),
            (" on youtube", "youtube"),
        ):
            if lower.endswith(suffix):
                provider = target_provider
                query = raw_query[: len(raw_query) - len(suffix)].strip()
                break
        return self._do_play_music(query, provider=provider)

    def _find_local_track(self, query: str) -> Path | None:
        if self._music_dir is None or not self._music_dir.is_dir():
            return None
        needle = query.strip().lower()
        tracks = sorted(
            p for p in self._music_dir.iterdir()
            if p.is_file() and p.suffix.lower() in _MUSIC_EXTS
        )
        if not tracks:
            return None
        if needle in ("", "music", "song", "songs", "some music"):
            return tracks[0]
        for track in tracks:
            if needle in track.stem.lower():
                return track
        return None

    def _do_play_music(
        self,
        query: str,
        *,
        provider: str = "auto",
        custom_reply: str = "",
    ) -> TurnResolution:
        clean_provider = provider.strip().lower() or "auto"
        if clean_provider not in VALID_MUSIC_PROVIDERS and clean_provider != "server":
            return TurnResolution(
                command="play_music",
                reply=(
                    "Unsupported music provider. "
                    "Choose spotify, youtube_music, youtube, or auto."
                ),
            )
        clean_query = "".join(ch for ch in query if ord(ch) >= 32 and ord(ch) != 127).strip()[:120]
        clean_query = clean_query or "top hits"
        if clean_provider == "auto":
            local_track = self._find_local_track(clean_query)
            if local_track is not None:
                encoded_name = urllib.parse.quote(local_track.name, safe="")
                return TurnResolution(
                    command="play_music",
                    reply=custom_reply or f"Playing {local_track.stem}",
                    action={
                        "type": "play_music",
                        "provider": "server",
                        "query": local_track.stem,
                        "stream_path": f"/api/v1/music/stream/{encoded_name}",
                    },
                )
            clean_provider = "youtube_music"

        return TurnResolution(
            command="play_music",
            reply=custom_reply or f"Playing {clean_query}",
            action={
                "type": "play_music",
                "provider": clean_provider,
                "query": clean_query,
            },
        )

    def _do_add_reminder_at(
        self,
        title: str,
        hour: int,
        minute: int,
        meridiem: str | None,
        *,
        tomorrow: bool = False,
    ) -> TurnResolution:
        resolved_hour, error_reply = _resolve_reminder_hour(hour, minute, meridiem)
        if error_reply is not None or resolved_hour is None:
            return TurnResolution(
                command="add_reminder",
                reply=error_reply or "Please specify a valid reminder time.",
            )
        now_local = datetime.now().astimezone()
        target = now_local.replace(
            hour=resolved_hour,
            minute=minute,
            second=0,
            microsecond=0,
        )
        if tomorrow or target <= now_local:
            target += timedelta(days=1)
        due_iso = target.astimezone(UTC).isoformat(timespec="seconds")
        res = self._do_add_reminder(title, due_at_iso=due_iso)
        if res.action is None:
            return res
        return TurnResolution(
            command=res.command,
            reply=f"Reminder set for {target.strftime('%I:%M %p')}: {title.strip()}",
            action=res.action,
        )

    @staticmethod
    def _unit_seconds_multiplier(unit: str) -> int:
        unit_l = unit.lower()
        if unit_l.startswith("h"):
            return 3600
        if unit_l.startswith("m"):
            return 60
        return 1

    def _do_set_timer(self, amount: int, unit: str, label: str) -> TurnResolution:
        if amount <= 0:
            return TurnResolution(
                command="set_timer",
                reply="Please specify a valid timer duration between 1 second and 24 hours.",
            )
        multiplier = self._unit_seconds_multiplier(unit)
        seconds = amount * multiplier
        if seconds > 86400:
            return TurnResolution(
                command="set_timer",
                reply="Please specify a valid timer duration between 1 second and 24 hours.",
            )
        clean_label = label.strip() or "Timer"
        unit_l = unit.lower().rstrip("s")
        display_unit = unit_l if amount == 1 else f"{unit_l}s"
        return TurnResolution(
            command="set_timer",
            reply=f"{clean_label} set for {amount} {display_unit}",
            action={"type": "set_timer", "seconds": seconds, "label": clean_label},
        )

    @staticmethod
    def _infer_category(description: str) -> str:
        lower = description.lower()
        for category, words in _CATEGORY_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(word)}\b", lower) for word in words):
                return category
        return "General"

    def _do_add_expense(
        self,
        amount: float,
        description: str,
        *,
        category: str = "",
        currency: str = "INR",
        confirmed: bool = False,
        session_id: str | None = None,
    ) -> TurnResolution:
        if (
            not math.isfinite(amount)
            or amount <= 0
            or amount > MAX_EXPENSE_AMOUNT
            or self._db is None
        ):
            return TurnResolution(command="add_expense", reply="Please say a valid expense amount.")
        chosen_cat = category.strip() or self._infer_category(description)
        clean_currency = currency.strip().upper() or "INR"
        if amount >= LARGE_EXPENSE_CONFIRM_THRESHOLD and not confirmed:
            if session_id is not None:
                self._store_pending_confirmation(
                    session_id,
                    [
                        {
                            "action": "add_expense",
                            "amount": amount,
                            "currency": clean_currency,
                            "category": chosen_cat,
                            "description": description.strip(),
                        }
                    ],
                )
            return TurnResolution(
                command="clarify",
                reply=(
                    f"That is a large expense ({clean_currency} {amount:g}). "
                    "Please say yes to confirm logging it."
                ),
            )
        item = self._db.add_expense(amount, description, category=chosen_cat)
        return TurnResolution(
            command="add_expense",
            reply=(
                f"Logged {clean_currency} {item['amount']} for {item['description']} "
                f"under {item['category']}"
            ),
            action={"type": "expense_updated", "expense": {**item, "currency": clean_currency}},
        )

    def _do_expense_summary(self, period: str = "today") -> TurnResolution:
        if self._db is None:
            return TurnResolution(command="expense_summary", reply="No expenses recorded yet.")
        clean_period = period.strip().lower()
        if clean_period not in ("today", "week"):
            return TurnResolution(
                command="expense_summary",
                reply="Please specify whether you want expenses for today or this week.",
            )
        now_local = datetime.now().astimezone()
        if clean_period == "week":
            since = (now_local - timedelta(days=7)).astimezone(UTC).isoformat(timespec="seconds")
            label = "this week"
        else:
            local_midnight = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
            since = local_midnight.astimezone(UTC).isoformat(timespec="seconds")
            label = "today"
        total = self._db.sum_expenses_since(since)
        return TurnResolution(
            command="expense_summary",
            reply=f"You spent {total} {label}",
        )

    def _do_briefing(self) -> TurnResolution:
        now_local = datetime.now().astimezone()
        date_str = now_local.strftime("%A, %B %d")
        if self._db is None:
            return TurnResolution(command="briefing", reply=f"Today is {date_str}.")
        todos = self._db.list_todos(include_done=False)
        reminders = sorted(
            self._db.list_reminders(include_done=False),
            key=lambda r: str(r.get("due_at") or "9999"),
        )
        local_midnight_utc = (
            now_local.replace(hour=0, minute=0, second=0, microsecond=0)
            .astimezone(UTC)
            .isoformat(timespec="seconds")
        )
        spent_today = self._db.sum_expenses_since(local_midnight_utc)
        next_event = f" Next reminder: {reminders[0]['title']}." if reminders else ""
        return TurnResolution(
            command="briefing",
            reply=(
                f"Good day! Today is {date_str}. "
                f"You have {len(todos)} pending tasks, {len(reminders)} reminders, "
                f"and {spent_today} spent today.{next_event}"
            ),
        )

    def _do_navigate(self, destination: str) -> TurnResolution:
        clean = "".join(ch for ch in destination if ord(ch) >= 32 and ord(ch) != 127).strip()[:160]
        if not clean:
            return TurnResolution(command="navigate", reply="Where would you like to navigate?")
        return TurnResolution(
            command="navigate",
            reply=f"Opening maps to {clean}",
            action={"type": "navigate", "destination": clean},
        )

    def _do_create_studio_item(
        self,
        kind: str,
        topic: str,
        *,
        language_mode: str = "auto",
    ) -> TurnResolution:
        clean_topic = topic.strip().lstrip(":- ") or "something inspiring"
        prompts = {
            "story": (
                f"Write and tell a vivid, complete short spoken story about {clean_topic} "
                "in 4 short sentences without markdown."
            ),
            "song": (
                f"Write a short rhythmic, singable 4-line song about {clean_topic} "
                "without markdown or labels like Verse."
            ),
            "idea": (
                f"Create a practical, creative idea about {clean_topic} "
                "and explain it in 2 short spoken sentences without markdown."
            ),
        }
        fallbacks = {
            "story": (
                f"Once upon a time, a curious traveler set out to explore {clean_topic}. "
                "Along the way, every small step turned into a bright adventure, "
                "proving that imagination opens every door."
            ),
            "song": (
                f"La la la, singing a melody for {clean_topic}, "
                "notes in the air, bright and free, "
                "dancing along to the rhythm tonight, "
                "everything shines in the morning light."
            ),
            "idea": f"Idea saved: {clean_topic}.",
        }

        content = fallbacks[kind]
        with self._confirm_lock:
            brain = self._brain
        if brain is not None:
            try:
                generated = brain.generate(
                    prompts[kind],
                    context=(
                        f"Respond in plain spoken text only (no JSON, no markdown). "
                        f"Language mode: {language_mode}"
                    ),
                )
                if generated and not _try_parse_llm_actions(generated):
                    content = generated
            except Exception as exc:
                logger.warning("studio_generation_failed", kind=kind, error=str(exc))

        saved: dict[str, Any] | None = None
        if self._db is not None:
            saved = self._db.add_creation(kind, clean_topic, content)

        return TurnResolution(
            command=f"create_{kind}",
            reply=content,
            action={"type": "creation_saved", "creation": saved} if saved else None,
        )

    @staticmethod
    def _normalize_creation_kind(raw_kind: str) -> str | None:
        lower = raw_kind.strip().lower()
        if lower in ("story", "stories"):
            return "story"
        if lower in ("song", "songs", "lyric", "lyrics"):
            return "song"
        if lower in ("idea", "ideas"):
            return "idea"
        return None

    def _do_list_creations(self, raw_kind: str) -> TurnResolution:
        kind = self._normalize_creation_kind(raw_kind)
        if kind is None:
            return TurnResolution(
                command="list_creations",
                reply="Specify whether you want to list stories, songs, or ideas.",
            )
        plural = {"story": "stories", "song": "songs", "idea": "ideas"}[kind]
        if self._db is None:
            return TurnResolution(command=f"list_{plural}", reply=f"No saved {plural} yet.")
        items = self._db.list_creations(kind=kind, limit=5)
        if not items:
            return TurnResolution(
                command=f"list_{plural}",
                reply=f"You have no saved {plural} yet.",
            )
        titles = ", ".join(str(item["title"]) for item in items)
        return TurnResolution(
            command=f"list_{plural}",
            reply=f"Your saved {plural}: {titles}",
        )
