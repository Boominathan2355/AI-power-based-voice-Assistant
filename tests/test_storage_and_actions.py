"""Unit tests for SQLite AssistantDB, ActionRouter, memory, and dynamic LLM actions."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from assistant.nlu.matcher import Command, CommandMatcher
from assistant.storage.db import AssistantDB
from assistant.tools.action_router import ActionRouter


class _MemoryAwareBrain:
    def __init__(self, fixed_reply: str) -> None:
        self._fixed_reply = fixed_reply
        self.seen_histories: list[list[dict[str, str]]] = []
        self.seen_contexts: list[str | None] = []

    def generate(
        self,
        user_text: str,
        *,
        history: Sequence[dict[str, str]] | None = None,
        context: str | None = None,
    ) -> str:
        self.seen_histories.append(list(history or []))
        self.seen_contexts.append(context)
        return self._fixed_reply


def _matcher() -> CommandMatcher:
    return CommandMatcher(
        [
            Command(
                name="time",
                patterns=(re.compile(r"\btime\b", re.IGNORECASE),),
                handler=lambda _t: "It is 10:00 AM",
            )
        ]
    )


def test_db_todos_reminders_contacts_notes() -> None:
    """AssistantDB persists todos, reminders, contacts, notes, and memory."""
    db = AssistantDB(":memory:")
    try:
        todo = db.add_todo("Buy milk")
        assert len(db.list_todos()) == 1
        assert db.complete_todo_by_title("milk") is not None
        assert db.list_todos(include_done=False) == []
        assert db.delete_todo(todo["id"]) is True

        rem = db.add_reminder("Stretch", "2026-12-04T10:30:00+00:00")
        assert len(db.list_reminders()) == 1
        assert db.delete_reminder(rem["id"]) is True

        db.upsert_contact("Mom", "+91 98765 43210")
        found = db.find_contact("mom")
        assert found is not None
        assert found["phone"] == "+91 98765 43210"

        note = db.add_note("Gate code is 1234")
        assert len(db.list_notes()) == 1
        assert db.delete_note(note["id"]) is True
    finally:
        db.close()


def test_action_router_fast_rules() -> None:
    """Fast rules handle call, todo, reminder, and note without an LLM."""
    db = AssistantDB(":memory:")
    db.upsert_contact("Mom", "+919876543210")
    router = ActionRouter(_matcher(), db=db, brain=None)

    call_res = router.resolve("Call Mom")
    assert call_res.command == "call"
    assert call_res.action == {"type": "call", "target": "Mom", "phone": "+919876543210"}

    todo_res = router.resolve("Add buy coffee to my to-do list")
    assert todo_res.command == "add_todo"
    assert "buy coffee" in todo_res.reply

    list_res = router.resolve("What's on my to-do list?")
    assert list_res.command == "list_todos"
    assert "buy coffee" in list_res.reply

    rem_res = router.resolve("Remind me in 15 minutes to drink water")
    assert rem_res.command == "add_reminder"
    assert rem_res.action is not None
    assert rem_res.action["type"] == "schedule_reminder"

    note_res = router.resolve("Note down wifi password is alpha")
    assert note_res.command == "add_note"
    db.close()


def test_action_router_dynamic_llm_and_memory() -> None:
    """Dynamic LLM JSON actions execute against DB and conversation memory is persisted."""
    db = AssistantDB(":memory:")
    db.upsert_contact("Ravi", "+919999988888")

    whatsapp_json = json.dumps(
        {
            "action": "whatsapp",
            "target": "Ravi",
            "text": "On my way",
            "reply": "Opening WhatsApp for Ravi",
        }
    )
    brain = _MemoryAwareBrain(whatsapp_json)
    router = ActionRouter(_matcher(), db=db, brain=brain, memory_turns=4)

    res1 = router.resolve("Ping Ravi on WhatsApp that I am on my way", session_id="s1")
    assert res1.command == "whatsapp"
    assert res1.action == {
        "type": "whatsapp",
        "target": "Ravi",
        "phone": "+919999988888",
        "text": "On my way",
    }

    # Second turn should pass prior turn in history
    brain._fixed_reply = "You asked me to message Ravi."
    res2 = router.resolve("What did I just ask?", session_id="s1")
    assert res2.command == "ai_brain"
    assert len(brain.seen_histories[1]) == 2
    assert brain.seen_histories[1][0]["role"] == "user"
    assert brain.seen_histories[1][1]["role"] == "assistant"
    db.close()


def test_action_router_play_music(tmp_path: Path) -> None:
    """play_music routes to Spotify, YouTube Music, or local Intabox audio files."""
    (tmp_path / "lofi_beats.mp3").write_bytes(b"fake-mp3")
    router = ActionRouter(_matcher(), music_dir=tmp_path)

    spotify_res = router.resolve("Play Believer on Spotify")
    assert spotify_res.command == "play_music"
    assert spotify_res.action == {
        "type": "play_music",
        "provider": "spotify",
        "query": "Believer",
    }

    local_res = router.resolve("Play lofi")
    assert local_res.command == "play_music"
    assert local_res.action == {
        "type": "play_music",
        "provider": "server",
        "query": "lofi_beats",
        "stream_path": "/api/v1/music/stream/lofi_beats.mp3",
    }

    yt_res = router.resolve("Play Tamil songs")
    assert yt_res.command == "play_music"
    assert yt_res.action == {
        "type": "play_music",
        "provider": "youtube_music",
        "query": "Tamil songs",
    }


def test_timer_natural_reminder_expenses_briefing_navigation() -> None:
    """Timer, natural-time reminders, expenses, briefing, and navigation work end-to-end."""
    db = AssistantDB(":memory:")
    router = ActionRouter(_matcher(), db=db)

    timer_res = router.resolve("Set a 5 minute timer for tea")
    assert timer_res.command == "set_timer"
    assert timer_res.action == {"type": "set_timer", "seconds": 300, "label": "tea"}

    rem_res = router.resolve("Remind me tomorrow at 8:30 AM to take medicine")
    assert rem_res.command == "add_reminder"
    assert rem_res.action is not None
    assert rem_res.action["type"] == "schedule_reminder"

    exp_res = router.resolve("Spent 250 on lunch")
    assert exp_res.command == "add_expense"
    assert "Food" in exp_res.reply

    sum_res = router.resolve("How much did I spend today")
    assert sum_res.command == "expense_summary"
    assert "250.0" in sum_res.reply

    brief_res = router.resolve("Give me my morning briefing")
    assert brief_res.command == "briefing"
    assert "1 reminders" in brief_res.reply

    nav_res = router.resolve("Navigate to Marina Beach")
    assert nav_res.command == "navigate"
    assert nav_res.action == {"type": "navigate", "destination": "Marina Beach"}
    db.close()


def test_dynamic_multi_action_and_live_context() -> None:
    """Dynamic LLM multi-action JSON executes all actions and receives live context."""
    db = AssistantDB(":memory:")
    db.upsert_contact("John", "+919888877777")
    multi_json = json.dumps(
        {
            "actions": [
                {"action": "add_todo", "title": "Call John"},
                {
                    "action": "add_expense",
                    "amount": 250,
                    "category": "Food",
                    "description": "lunch",
                },
            ]
        }
    )
    brain = _MemoryAwareBrain(multi_json)
    router = ActionRouter(_matcher(), db=db, brain=brain)

    res = router.resolve("Add call John to my list and log 250 for lunch")
    assert "Call John" in res.reply
    assert "250.0" in res.reply
    assert res.actions is not None
    assert len(res.actions) == 2
    assert len(db.list_todos()) == 1
    assert len(db.list_expenses()) == 1
    assert brain.seen_contexts[0] is not None
    assert "John" in brain.seen_contexts[0]
    db.close()


def test_story_song_and_idea_saved_and_listed() -> None:
    """Stories, songs, and ideas are generated, saved to DB, and retrievable."""
    db = AssistantDB(":memory:")
    brain = _MemoryAwareBrain("Once upon a time, a little robot learned to sing.")
    router = ActionRouter(_matcher(), db=db, brain=brain)

    story_res = router.resolve("Write a story about a little robot")
    assert story_res.command == "create_story"
    assert "little robot" in story_res.reply

    song_res = router.resolve("Sing a song about rain")
    assert song_res.command == "create_song"
    assert len(db.list_creations(kind="song")) == 1

    idea_res = router.resolve("Create an idea for a smart garden")
    assert idea_res.command == "create_idea"
    assert len(db.list_creations(kind="idea")) == 1

    list_res = router.resolve("Show my saved stories")
    assert list_res.command == "list_stories"
    assert "a little robot" in list_res.reply
    db.close()
