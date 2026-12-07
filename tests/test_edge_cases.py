"""Edge-case regression tests for ActionValidator, ActionRouter, LLMBrain, and AssistantDB."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from assistant.brain.llm_brain import LLMBrain, _clean_spoken_reply
from assistant.nlu.matcher import Command, CommandMatcher
from assistant.storage.db import AssistantDB
from assistant.tools.action_router import ActionRouter
from assistant.tools.action_validator import validate_action_payload


class _SequencedBrain:
    def __init__(self, replies: list[str], *, fail: bool = False) -> None:
        self._replies = list(replies)
        self._fail = fail
        self.histories: list[list[dict[str, str]]] = []

    def generate(
        self,
        user_text: str,
        *,
        history: Sequence[dict[str, str]] | None = None,
        context: str | None = None,
    ) -> str:
        _ = (user_text, context)
        self.histories.append(list(history or []))
        if self._fail:
            raise RuntimeError("LLM timeout")
        return self._replies.pop(0) if self._replies else ""


def _matcher() -> CommandMatcher:
    return CommandMatcher(
        [
            Command(
                name="time",
                patterns=(re.compile(r"\bwhat\s+time\b", re.IGNORECASE),),
                handler=lambda _t: "It is 10:00 AM",
            )
        ]
    )


def test_validator_rejects_bool_nan_inf_extra_fields_and_bad_dates() -> None:
    """Validator rejects bool/NaN/Inf, unknown actions, past dates, and strips extra fields."""
    assert not validate_action_payload({"action": "set_timer", "seconds": True}).valid
    assert not validate_action_payload(
        {"action": "add_expense", "amount": float("nan"), "description": "tea"}
    ).valid
    assert not validate_action_payload(
        {"action": "add_expense", "amount": float("inf"), "description": "tea"}
    ).valid
    assert not validate_action_payload(
        {"action": "add_expense", "amount": True, "description": "tea"}
    ).valid
    assert not validate_action_payload(
        {"action": "add_reminder", "title": "x", "delay_minutes": float("nan")}
    ).valid
    assert not validate_action_payload(
        {"action": "add_reminder", "title": "x", "delay_minutes": 0.4}
    ).valid
    assert not validate_action_payload({"action": "rm_rf"}).valid
    assert not validate_action_payload({"action": "add_todo", "title": 12345}).valid
    assert not validate_action_payload(
        {"action": "add_reminder", "title": "past", "due_at": "1999-01-01T00:00:00Z"}
    ).valid
    assert not validate_action_payload(
        {"action": "add_reminder", "title": "bad", "due_at": "invalid-date"}
    ).valid

    future = (datetime.now(UTC) + timedelta(hours=2)).isoformat(timespec="seconds")
    res = validate_action_payload(
        {"action": "add_reminder", "title": "Meet", "due_at": future, "evil": "drop_me"}
    )
    assert res.valid
    assert res.payload is not None
    assert "evil" not in res.payload


def test_validator_handles_contact_digits_and_ambiguity() -> None:
    """Contact names with digits resolve when saved; ambiguous names prompt clarification."""
    db = AssistantDB(":memory:")
    try:
        db.upsert_contact("Alex 2", "+919876543210")
        db.upsert_contact("John Smith", "+911111111111")
        db.upsert_contact("John Doe", "+912222222222")

        assert validate_action_payload({"action": "call", "target": "Alex 2"}, db=db).valid
        assert not validate_action_payload({"action": "call", "target": "123"}, db=db).valid
        amb = validate_action_payload({"action": "call", "target": "John"}, db=db)
        assert not amb.valid
        assert amb.clarification is not None and "Multiple contacts match" in amb.clarification
    finally:
        db.close()


def test_router_timer_reminder_and_hijack_regressions() -> None:
    """Timer uppercase FOR, invalid reminder hours, ambiguity, and non-hijacks behave safely."""
    db = AssistantDB(":memory:")
    db.upsert_contact("John Smith", "+911111111111")
    db.upsert_contact("John Doe", "+912222222222")
    brain = _SequencedBrain(["I am Jarvis.", "Here is a general answer."])
    router = ActionRouter(_matcher(), db=db, brain=brain)

    try:
        # Case-insensitive split for timer label
        timer_res = router.resolve("Set a 5 minute timer FOR tea")
        assert timer_res.command == "set_timer"
        assert timer_res.action == {"type": "set_timer", "seconds": 300, "label": "tea"}

        # Invalid timer bounds
        bad_timer = router.resolve("Set a 0 minute timer")
        assert bad_timer.action is None
        too_long = router.resolve("Set a 30 hour timer")
        assert too_long.action is None

        # Invalid reminder times & blank title must NOT falsely claim Reminder set
        bad_hr = router.resolve("Remind me at 25:00 to sleep")
        assert "Reminder set" not in bad_hr.reply
        bad_min = router.resolve("Remind me at 8:99 to sleep")
        assert "Reminder set" not in bad_min.reply
        blank_title = router.resolve("Remind me at 8 PM to   ")
        assert blank_title.action is None
        assert "Reminder set" not in blank_title.reply

        # Fast-rule contact ambiguity
        call_john = router.resolve("Call John")
        assert call_john.action is None
        assert "Multiple contacts match" in call_john.reply

        # Conversational queries must not be hijacked by fast rules
        assert router.resolve("Call me Jarvis").command == "ai_brain"
        assert router.resolve("Finish the story").command == "ai_brain"
    finally:
        db.close()


def test_router_conversational_memory_fenced_json_and_large_expense_confirm() -> None:
    """Plain LLM turns persist memory, fenced JSON parses cleanly, and large expenses confirm."""
    db = AssistantDB(":memory:")
    fenced_json = '```json\n{"action":"add_todo","title":"Buy tea"}\n```'
    large_exp = json.dumps(
        {
            "action": "add_expense",
            "amount": 75000,
            "currency": "INR",
            "category": "Shopping",
            "description": "laptop",
        }
    )
    brain = _SequencedBrain(["Paris is in France.", fenced_json, large_exp])
    router = ActionRouter(_matcher(), db=db, brain=brain, memory_turns=5)

    try:
        r1 = router.resolve("Where is Paris?", session_id="s1")
        assert r1.command == "ai_brain"
        assert len(db.get_recent_memory("s1", limit=10)) == 2

        r2 = router.resolve("Remind me to buy tea", session_id="s1")
        assert r2.command == "add_todo"
        assert len(brain.histories[1]) == 2  # Prior plain chat turn was remembered!

        # Large expense asks confirmation, then "yes" commits it
        r3 = router.resolve("Log laptop purchase", session_id="s1")
        assert r3.command == "clarify"
        assert db.list_expenses() == []

        r4 = router.resolve("Yes", session_id="s1")
        assert r4.command == "add_expense"
        assert len(db.list_expenses()) == 1
        assert db.list_expenses()[0]["amount"] == 75000.0
    finally:
        db.close()


def test_router_multi_action_partial_failure_and_dedup() -> None:
    """Duplicate actions deduplicate and one failing action does not crash the batch."""
    db = AssistantDB(":memory:")
    multi = json.dumps(
        {
            "actions": [
                {"action": "add_todo", "title": "Buy milk"},
                {"action": "add_todo", "title": "Buy milk"},
                {"action": "call", "target": "UnknownPerson"},
            ]
        }
    )
    router = ActionRouter(_matcher(), db=db, brain=_SequencedBrain([multi]))
    try:
        res = router.resolve("Add milk twice and call UnknownPerson")
        assert len(db.list_todos()) == 1
        assert "Buy milk" in res.reply
        assert "could not find a phone number" in res.reply
    finally:
        db.close()


def test_llm_brain_fenced_cleaning_and_no_timeout_retry() -> None:
    """_clean_spoken_reply preserves JSON inside code fences; timeouts are not retried."""
    cleaned = _clean_spoken_reply('```json\n{"action": "call", "target": "Mom"}\n```')
    assert cleaned == '{"action": "call", "target": "Mom"}'

    brain = LLMBrain(provider="ollama", model="qwen2.5:1.5b")
    with patch("http.client.HTTPConnection.request", side_effect=TimeoutError("timed out")) as req:
        with pytest.raises(RuntimeError, match="LLM connection failed"):
            brain.generate("Hello")
        assert req.call_count == 1


def test_router_handles_json_null_optional_fields() -> None:
    """Explicit JSON null for optional LLM action fields falls back to safe defaults."""
    db = AssistantDB(":memory:")
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat(timespec="seconds")
    payload = json.dumps(
        {
            "actions": [
                {"action": "play_music", "query": "Believer", "provider": None},
                {"action": "set_timer", "seconds": 30, "label": None},
                {
                    "action": "add_expense",
                    "amount": 50,
                    "description": "bus ticket",
                    "category": None,
                },
                {"action": "expense_summary", "period": None},
                {
                    "action": "add_reminder",
                    "title": "Check oven",
                    "delay_minutes": 5,
                    "due_at": future,
                },
            ]
        }
    )
    router = ActionRouter(_matcher(), db=db, brain=_SequencedBrain([payload]))
    try:
        res = router.resolve("Run null field test")
        assert res.actions is not None
        assert res.actions[0]["provider"] == "youtube_music"
        assert res.actions[1]["label"] == "Timer"
        assert res.actions[2]["expense"]["category"] == "Travel"
        assert "5 minutes" not in res.reply
    finally:
        db.close()


def test_db_validation_wildcards_and_migration_version() -> None:
    """AssistantDB enforces domain invariants, escapes LIKE wildcards, and tracks schema version."""
    db = AssistantDB(":memory:")
    try:
        assert db.schema_version() == 1
        with pytest.raises(ValueError):
            db.add_todo("   ")
        with pytest.raises(ValueError):
            db.add_expense(float("nan"), "tea")
        with pytest.raises(ValueError):
            db.add_expense(-5.0, "tea")
        with pytest.raises(ValueError):
            db.add_reminder("test", "garbage-date")

        db.add_todo("buy milk")
        assert db.complete_todo_by_title("%") is None
        db.upsert_contact("Alice", "+911234567890")
        assert db.find_contact("%") is None

        # Timezone normalization sorts reminders accurately in UTC
        r_ist = db.add_reminder("Morning", "2026-12-08T10:00:00+05:30")  # 04:30 UTC
        r_utc = db.add_reminder("Early", "2026-12-08T04:00:00Z")  # 04:00 UTC
        rems = db.list_reminders()
        assert [r["id"] for r in rems] == [r_utc["id"], r_ist["id"]]
    finally:
        db.close()


def test_action_router_timer_for_x_for_y_remind_to_at_and_llm_expense_confirm() -> None:
    """Verify 'timer for X for Y', 'remind me to X at Y', LLM expense confirm, and JSON guard."""
    db = AssistantDB(":memory:")
    try:
        # 1) LLM large expense passes session_id, accepts 'yeah sure', and stores clean history.
        llm_expense = json.dumps(
            {
                "action": "add_expense",
                "amount": 75000,
                "currency": "INR",
                "category": "Shopping",
                "description": "headphones",
            }
        )
        router = ActionRouter(
            _matcher(),
            db=db,
            brain=_SequencedBrain([llm_expense, '{"action":"add_todo","title":"truncated']),
        )
        ask = router.resolve("bought headphones costing twenty five thousand", session_id="room-a")
        assert ask.command == "clarify"
        confirmed = router.resolve("yeah sure", session_id="room-a")
        assert confirmed.command == "add_expense"
        assert confirmed.action is not None
        mem = db.get_recent_memory("room-a", limit=4)
        assert all("[actions:" not in text for _role, text in mem)

        # 2) Truncated LLM JSON is not spoken verbatim.
        trunc = router.resolve("add something", session_id="room-b")
        assert trunc.command == "clarify"
        assert '{"action"' not in trunc.reply

        # 3) "set a timer for 5 minutes for pasta" and "remind me to call mom at 5pm".
        timer_res = router.resolve("set a timer for 5 minutes for pasta", session_id="room-c")
        assert timer_res.command == "set_timer"
        assert timer_res.action == {"type": "set_timer", "seconds": 300, "label": "pasta"}

        rem_res = router.resolve("remind me to call mom at 5pm", session_id="room-c")
        assert rem_res.command == "add_reminder"
        assert rem_res.action is not None
        assert rem_res.action["title"] == "call mom"

        # 4) "play a movie" does not misroute to music.
        movie_res = router.resolve("play a movie", session_id="room-d")
        assert movie_res.command != "play_music"
    finally:
        db.close()
