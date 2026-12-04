"""Hybrid action router combining fast rules, SQLite tools, memory, and dynamic LLM."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import structlog

from assistant.brain.llm_brain import BrainProtocol
from assistant.nlu.matcher import CommandMatcher
from assistant.storage.db import AssistantDB

logger = structlog.get_logger(__name__)

UNMATCHED_REPLY = "Sorry, I did not catch that"

_PHONE_RE = re.compile(r"^\+?[\d\s\-()]{5,20}$")
_CALL_RE = re.compile(r"^(?:please\s+)?call\s+(\S.{0,80})$", re.IGNORECASE)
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
    r"^(?:mark|complete|finish)\s+(.{1,120}?)(?:\s+as\s+done|\s+done)?$",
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
_REMIND_AT_RE = re.compile(
    r"^remind\s+me\s+(?:(tomorrow)\s+)?at\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s+to\s+(.{1,120})$",
    re.IGNORECASE,
)
_TIMER_RE = re.compile(
    r"^(?:set\s+(?:a\s+)?)?(\d{1,4})\s*(second|seconds|sec|minute|minutes|min|hour|hours|hr|hrs)\s+timer(?:\s+for\s+(.{1,60}))?$",
    re.IGNORECASE,
)
_TIMER_FOR_RE = re.compile(
    r"^(?:set\s+(?:a\s+)?)?timer\s+for\s+(\d{1,4})\s*(second|seconds|sec|minute|minutes|min|hour|hours|hr|hrs)(?:\s+for\s+(.{1,60}))?$",
    re.IGNORECASE,
)
_EXPENSE_RE = re.compile(
    r"^(?:i\s+)?(?:spent|paid)\s+(?:rs\.?|₹|\$)?\s*(\d+(?:\.\d{1,2})?)\s+(?:on|for)\s+(.{1,120})$",
    re.IGNORECASE,
)
_EXPENSE_SUM_RE = re.compile(
    r"\b(?:how\s+much\s+did\s+i\s+spend|total\s+expenses?|spending)\b(?:\s+(today|this\s+week|week))?",
    re.IGNORECASE,
)
_BRIEFING_RE = re.compile(
    r"\b(?:morning\s+briefing|daily\s+briefing|start\s+my\s+day|daily\s+summary)\b",
    re.IGNORECASE,
)
_NAVIGATE_RE = re.compile(
    r"^(?:navigate\s+to|directions\s+to|take\s+me\s+to)\s+(.{1,120})$",
    re.IGNORECASE,
)
_STORY_RE = re.compile(
    r"^(?:write|tell)(?:\s+me)?\s+(?:a\s+)?(?:short\s+)?story(?:\s+about)?\s*(.{0,120})$",
    re.IGNORECASE,
)
_SONG_WRITE_RE = re.compile(
    r"^(?:write|compose|sing)(?:\s+me)?\s+(?:a\s+)?(?:short\s+)?(?:song|lyrics)(?:\s+about)?\s*(.{0,120})$",
    re.IGNORECASE,
)
_IDEA_RE = re.compile(
    r"^(?:create|generate|brainstorm|save)\s+(?:an?\s+|my\s+)?idea(?:\s+(?:for|about))?\s*(.{0,120})$",
    re.IGNORECASE,
)
_LIST_CREATIONS_RE = re.compile(
    r"\b(?:read|list|show)\s+(?:my\s+)?(?:saved\s+)?(story|stories|song|songs|lyrics|idea|ideas)\b",
    re.IGNORECASE,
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
    if _PHONE_RE.match(clean):
        return clean, _clean_phone(clean)
    if db is not None:
        contact = db.find_contact(clean)
        if contact is not None:
            return str(contact["name"]), _clean_phone(str(contact["phone"]))
    return clean, None


def _try_parse_llm_actions(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    if not (text.startswith(("{", "[")) and text.endswith(("}", "]"))):
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, dict):
        if isinstance(parsed.get("actions"), list):
            return [a for a in parsed["actions"] if isinstance(a, dict) and isinstance(a.get("action"), str)]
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

    def resolve(self, text: str, *, session_id: str = "default") -> TurnResolution:
        """Resolve an utterance to a command, spoken reply, and optional device action."""
        cleaned = text.strip()
        if not cleaned:
            return TurnResolution(command="unmatched", reply=UNMATCHED_REPLY)

        fast = self._try_fast_action(cleaned)
        if fast is not None:
            self._record_memory(session_id, cleaned, fast.reply)
            return fast

        matched = self._matcher.match(cleaned)
        if matched is not None:
            cmd_name, reply = matched
            self._record_memory(session_id, cleaned, reply)
            return TurnResolution(command=cmd_name, reply=reply)

        if self._brain is not None:
            res = self._resolve_with_brain(cleaned, session_id)
            if res is not None:
                self._record_memory(session_id, cleaned, res.reply)
                return res

        return TurnResolution(command="unmatched", reply=UNMATCHED_REPLY)

    def _build_live_context(self) -> str:
        now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
        if self._db is None:
            return f"Local time: {now_str}"
        contacts = [str(c["name"]) for c in self._db.list_contacts()[:20]]
        contacts_str = ", ".join(contacts) if contacts else "none"
        return f"Local time: {now_str}; Saved contacts: {contacts_str}"

    def _resolve_with_brain(self, text: str, session_id: str) -> TurnResolution | None:
        if self._brain is None:
            return None
        history = (
            self._db.get_recent_memory(session_id, limit=self._memory_turns * 2)
            if self._db is not None and self._memory_turns > 0
            else []
        )
        try:
            raw_reply = self._brain.generate(
                text,
                history=history,
                context=self._build_live_context(),
            )
        except Exception as exc:
            logger.warning("ai_brain_failed", error=str(exc))
            return None
        if not raw_reply:
            return None
        actions = _try_parse_llm_actions(raw_reply)
        if not actions:
            return TurnResolution(command="ai_brain", reply=raw_reply)
        results = [self._execute_dynamic_action(item) for item in actions]
        combined_reply = ". ".join(r.reply for r in results if r.reply)
        all_actions = [r.action for r in results if r.action is not None]
        return TurnResolution(
            command=results[0].command,
            reply=combined_reply,
            action=all_actions[0] if all_actions else None,
            actions=all_actions or None,
        )

    def _record_memory(self, session_id: str, user_text: str, reply: str) -> None:
        if self._db is None or self._memory_turns <= 0:
            return
        self._db.append_memory(session_id, "user", user_text)
        self._db.append_memory(session_id, "assistant", reply)

    def _try_fast_action(self, text: str) -> TurnResolution | None:
        if _BRIEFING_RE.search(text):
            return self._do_briefing()
        if match := _EXPENSE_SUM_RE.search(text):
            period = "week" if match.group(1) and "week" in match.group(1).lower() else "today"
            return self._do_expense_summary(period)
        if match := _LIST_CREATIONS_RE.search(text):
            return self._do_list_creations(match.group(1))

        pattern_handlers = (
            (_CALL_RE, lambda m: self._do_call(m.group(1))),
            (_ADD_TODO_RE, lambda m: self._do_add_todo(m.group(1) or m.group(2) or "")),
            (_COMPLETE_TODO_RE, lambda m: self._do_complete_todo(m.group(1))),
            (_REMIND_IN_RE, lambda m: self._do_add_reminder(m.group(3), delay_minutes=self._to_minutes(int(m.group(1)), m.group(2)))),
            (_REMIND_TO_IN_RE, lambda m: self._do_add_reminder(m.group(1), delay_minutes=self._to_minutes(int(m.group(2)), m.group(3)))),
            (_REMIND_AT_RE, lambda m: self._do_add_reminder_at(m.group(5), int(m.group(2)), int(m.group(3) or 0), m.group(4), tomorrow=bool(m.group(1)))),
            (_TIMER_RE, lambda m: self._do_set_timer(int(m.group(1)), m.group(2), m.group(3) or "")),
            (_TIMER_FOR_RE, lambda m: self._do_set_timer(int(m.group(1)), m.group(2), m.group(3) or "")),
            (_EXPENSE_RE, lambda m: self._do_add_expense(float(m.group(1)), m.group(2))),
            (_ADD_NOTE_RE, lambda m: self._do_add_note(m.group(1))),
            (_STORY_RE, lambda m: self._do_create_studio_item("story", m.group(1))),
            (_SONG_WRITE_RE, lambda m: self._do_create_studio_item("song", m.group(1))),
            (_IDEA_RE, lambda m: self._do_create_studio_item("idea", m.group(1))),
            (_PLAY_MUSIC_RE, lambda m: self._do_play_music_phrase(m.group(1))),
            (_NAVIGATE_RE, lambda m: self._do_navigate(m.group(1))),
        )
        for regex, handler in pattern_handlers:
            if match := regex.match(text):
                return handler(match)

        if _LIST_TODOS_RE.search(text):
            return self._do_list_todos()
        if _LIST_REMINDERS_RE.search(text):
            return self._do_list_reminders()
        if _LIST_NOTES_RE.search(text):
            return self._do_list_notes()
        return None

    def _execute_dynamic_action(self, payload: dict[str, Any]) -> TurnResolution:
        action_name = str(payload.get("action", "")).strip().lower()
        custom_reply = str(payload.get("reply") or "").strip()

        if action_name in ("whatsapp", "sms"):
            return self._do_message(
                action_name,
                str(payload.get("target", "")),
                str(payload.get("text", "")),
                custom_reply=custom_reply,
            )
        if action_name == "add_reminder":
            delay = payload.get("delay_minutes")
            due_at = payload.get("due_at")
            return self._do_add_reminder(
                str(payload.get("title", "")),
                delay_minutes=int(delay) if isinstance(delay, (int, float)) else None,
                due_at_iso=str(due_at) if isinstance(due_at, str) and due_at else None,
            )

        handlers = {
            "call": lambda: self._do_call(str(payload.get("target", "")), custom_reply=custom_reply),
            "add_todo": lambda: self._do_add_todo(str(payload.get("title", ""))),
            "list_todos": self._do_list_todos,
            "complete_todo": lambda: self._do_complete_todo(str(payload.get("title", ""))),
            "list_reminders": self._do_list_reminders,
            "add_note": lambda: self._do_add_note(str(payload.get("content", ""))),
            "list_notes": self._do_list_notes,
            "play_music": lambda: self._do_play_music(
                str(payload.get("query", "")),
                provider=str(payload.get("provider", "auto")),
                custom_reply=custom_reply,
            ),
            "set_timer": lambda: self._do_set_timer(
                int(payload.get("seconds", 60)),
                "seconds",
                str(payload.get("label", "")),
            ),
            "add_expense": lambda: self._do_add_expense(
                float(payload.get("amount", 0)),
                str(payload.get("description", "")),
                category=str(payload.get("category", "")),
            ),
            "expense_summary": lambda: self._do_expense_summary(
                str(payload.get("period", "today")),
            ),
            "briefing": self._do_briefing,
            "navigate": lambda: self._do_navigate(str(payload.get("destination", ""))),
            "write_story": lambda: self._do_create_studio_item("story", str(payload.get("topic", ""))),
            "write_song": lambda: self._do_create_studio_item("song", str(payload.get("topic", ""))),
            "create_idea": lambda: self._do_create_studio_item("idea", str(payload.get("topic", ""))),
            "list_creations": lambda: self._do_list_creations(str(payload.get("kind", "story"))),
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
        return TurnResolution(
            command=channel,
            reply=custom_reply or f"Opening {channel} for {name}",
            action={"type": channel, "target": name, "phone": phone, "text": text},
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
        return TurnResolution(
            command="list_todos",
            reply=f"You have {len(items)} pending tasks: {names}",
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
        else:
            mins = max(1, delay_minutes or 15)
            due_at = (datetime.now(UTC) + timedelta(minutes=mins)).isoformat(timespec="seconds")
        reminder = self._db.add_reminder(title, due_at)
        reply = (
            f"Reminder set for {delay_minutes} minutes: {reminder['title']}"
            if delay_minutes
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
        clean_query = query.strip() or "top hits"
        if provider == "auto":
            local_track = self._find_local_track(clean_query)
            if local_track is not None:
                return TurnResolution(
                    command="play_music",
                    reply=custom_reply or f"Playing {local_track.stem}",
                    action={
                        "type": "play_music",
                        "provider": "server",
                        "query": local_track.stem,
                        "stream_path": f"/api/v1/music/stream/{local_track.name}",
                    },
                )
            provider = "youtube_music"

        return TurnResolution(
            command="play_music",
            reply=custom_reply or f"Playing {clean_query}",
            action={
                "type": "play_music",
                "provider": provider,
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
        resolved_hour = hour % 24
        if meridiem:
            mer = meridiem.lower()
            if mer == "pm" and resolved_hour < 12:
                resolved_hour += 12
            elif mer == "am" and resolved_hour == 12:
                resolved_hour = 0
        now_local = datetime.now().astimezone()
        target = now_local.replace(
            hour=resolved_hour,
            minute=min(59, minute),
            second=0,
            microsecond=0,
        )
        if tomorrow or target <= now_local:
            target += timedelta(days=1)
        due_iso = target.astimezone(UTC).isoformat(timespec="seconds")
        res = self._do_add_reminder(title, due_at_iso=due_iso)
        return TurnResolution(
            command=res.command,
            reply=f"Reminder set for {target.strftime('%I:%M %p')}: {title.strip()}",
            action=res.action,
        )

    def _do_set_timer(self, amount: int, unit: str, label: str) -> TurnResolution:
        unit_l = unit.lower()
        multiplier = 3600 if unit_l.startswith("h") else 60 if unit_l.startswith("m") else 1
        seconds = max(1, amount * multiplier)
        clean_label = label.strip() or "Timer"
        return TurnResolution(
            command="set_timer",
            reply=f"{clean_label} set for {amount} {unit}",
            action={"type": "set_timer", "seconds": seconds, "label": clean_label},
        )

    @staticmethod
    def _infer_category(description: str) -> str:
        lower = description.lower()
        for category, words in _CATEGORY_KEYWORDS.items():
            if any(word in lower for word in words):
                return category
        return "General"

    def _do_add_expense(
        self,
        amount: float,
        description: str,
        *,
        category: str = "",
    ) -> TurnResolution:
        if amount <= 0 or self._db is None:
            return TurnResolution(command="add_expense", reply="Please say a valid expense amount.")
        chosen_cat = category.strip() or self._infer_category(description)
        item = self._db.add_expense(amount, description, category=chosen_cat)
        return TurnResolution(
            command="add_expense",
            reply=f"Logged {item['amount']} for {item['description']} under {item['category']}",
            action={"type": "expense_updated", "expense": item},
        )

    def _do_expense_summary(self, period: str = "today") -> TurnResolution:
        if self._db is None:
            return TurnResolution(command="expense_summary", reply="No expenses recorded yet.")
        now = datetime.now(UTC)
        if period == "week":
            since = (now - timedelta(days=7)).isoformat(timespec="seconds")
            label = "this week"
        else:
            since = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
            label = "today"
        total = self._db.sum_expenses_since(since)
        return TurnResolution(
            command="expense_summary",
            reply=f"You spent {total} {label}",
        )

    def _do_briefing(self) -> TurnResolution:
        now = datetime.now().astimezone()
        date_str = now.strftime("%A, %B %d")
        if self._db is None:
            return TurnResolution(command="briefing", reply=f"Today is {date_str}.")
        todos = self._db.list_todos(include_done=False)
        reminders = self._db.list_reminders(include_done=False)
        today_utc = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
        spent_today = self._db.sum_expenses_since(today_utc)
        return TurnResolution(
            command="briefing",
            reply=(
                f"Good day! Today is {date_str}. "
                f"You have {len(todos)} pending tasks, {len(reminders)} reminders, "
                f"and {spent_today} spent today."
            ),
        )

    def _do_navigate(self, destination: str) -> TurnResolution:
        clean = destination.strip()
        if not clean:
            return TurnResolution(command="navigate", reply="Where would you like to navigate?")
        return TurnResolution(
            command="navigate",
            reply=f"Opening maps to {clean}",
            action={"type": "navigate", "destination": clean},
        )

    def _do_create_studio_item(self, kind: str, topic: str) -> TurnResolution:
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
        if self._brain is not None:
            try:
                generated = self._brain.generate(prompts[kind])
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

    def _do_list_creations(self, raw_kind: str) -> TurnResolution:
        lower = raw_kind.lower()
        kind = "story" if "stor" in lower else "song" if ("song" in lower or "lyric" in lower) else "idea"
        plural = {"story": "stories", "song": "songs", "idea": "ideas"}[kind]
        if self._db is None:
            return TurnResolution(command=f"list_{plural}", reply=f"No saved {plural} yet.")
        items = self._db.list_creations(kind=kind, limit=5)
        if not items:
            return TurnResolution(command=f"list_{plural}", reply=f"You have no saved {plural} yet.")
        titles = ", ".join(str(item["title"]) for item in items)
        return TurnResolution(
            command=f"list_{plural}",
            reply=f"Your saved {plural}: {titles}",
        )
