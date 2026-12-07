"""Layer 2: Action Validator for LLM-extracted intent payloads."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, TypeGuard

from assistant.storage.db import AssistantDB, normalize_due_at_utc

SUPPORTED_ACTIONS: frozenset[str] = frozenset(
    {
        "call",
        "whatsapp",
        "sms",
        "add_todo",
        "list_todos",
        "complete_todo",
        "add_reminder",
        "list_reminders",
        "add_note",
        "list_notes",
        "play_music",
        "set_timer",
        "add_expense",
        "expense_summary",
        "briefing",
        "navigate",
        "write_story",
        "write_song",
        "create_idea",
        "list_creations",
    }
)

ALLOWED_FIELDS_BY_ACTION: dict[str, frozenset[str]] = {
    "call": frozenset({"action", "target", "reply"}),
    "whatsapp": frozenset({"action", "target", "text", "reply"}),
    "sms": frozenset({"action", "target", "text", "reply"}),
    "add_todo": frozenset({"action", "title", "reply"}),
    "list_todos": frozenset({"action", "reply"}),
    "complete_todo": frozenset({"action", "title", "reply"}),
    "add_reminder": frozenset({"action", "title", "delay_minutes", "due_at", "reply"}),
    "list_reminders": frozenset({"action", "reply"}),
    "add_note": frozenset({"action", "content", "reply"}),
    "list_notes": frozenset({"action", "reply"}),
    "play_music": frozenset({"action", "query", "provider", "reply"}),
    "set_timer": frozenset({"action", "seconds", "label", "reply"}),
    "add_expense": frozenset(
        {"action", "amount", "currency", "category", "description", "reply", "_confirmed"}
    ),
    "expense_summary": frozenset({"action", "period", "reply"}),
    "briefing": frozenset({"action", "reply"}),
    "navigate": frozenset({"action", "destination", "reply"}),
    "write_story": frozenset({"action", "topic", "reply"}),
    "write_song": frozenset({"action", "topic", "reply"}),
    "create_idea": frozenset({"action", "topic", "reply"}),
    "list_creations": frozenset({"action", "kind", "reply"}),
}

VALID_MUSIC_PROVIDERS: frozenset[str] = frozenset({"auto", "spotify", "youtube_music", "youtube"})
VALID_EXPENSE_PERIODS: frozenset[str] = frozenset({"today", "week"})
VALID_CREATION_KINDS: frozenset[str] = frozenset(
    {"story", "stories", "song", "songs", "lyric", "lyrics", "idea", "ideas"}
)

_REQUIRED_TEXT_FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    "call": (("target", "Who would you like me to call?"),),
    "whatsapp": (
        ("target", "Who should I send the WhatsApp message to?"),
        ("text", "What message would you like to send on WhatsApp?"),
    ),
    "sms": (
        ("target", "Who should I send the SMS to?"),
        ("text", "What message would you like to send?"),
    ),
    "add_todo": (("title", "What task should I add to your to-do list?"),),
    "complete_todo": (("title", "Which task should I mark as done?"),),
    "add_reminder": (("title", "What would you like me to remind you about?"),),
    "add_note": (("content", "What would you like me to note down?"),),
    "play_music": (("query", "Which song or artist would you like to play?"),),
    "navigate": (("destination", "Where would you like to navigate?"),),
    "write_story": (("topic", "What topic should the story be about?"),),
    "write_song": (("topic", "What topic should the song be about?"),),
    "create_idea": (("topic", "What should the idea be about?"),),
}

LARGE_EXPENSE_CONFIRM_THRESHOLD = 50000.0
MAX_EXPENSE_AMOUNT = 10_000_000.0
MAX_ACTIONS_PER_TURN = 5


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating a parsed LLM action payload."""

    valid: bool
    payload: dict[str, Any] | None = None
    clarification: str | None = None
    requires_confirmation: bool = False


def is_valid_phone_digits(raw: str) -> bool:
    """Return True if raw contains a valid 7-to-15-digit phone number."""
    digits = "".join(ch for ch in raw if ch.isdigit())
    return 7 <= len(digits) <= 15


def is_finite_number(raw: object) -> TypeGuard[int | float]:
    """Return True if raw is an int/float (excluding bool) and finite."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return False
    return math.isfinite(float(raw))


def check_contact_target(
    target: str,
    db: AssistantDB | None,
) -> str | None:
    """Validate phone-number digits and check contact-name ambiguity against DB."""
    clean = target.strip()
    if not clean:
        return "Who would you like me to contact?"
    if db is not None:
        matches = db.find_contacts(clean)
        if len(matches) > 1:
            options = ", ".join(str(m["name"]) for m in matches[:3])
            return f"Multiple contacts match {clean}: {options}. Which one did you mean?"
        if len(matches) == 1:
            return None
    if any(ch.isdigit() for ch in clean) and not is_valid_phone_digits(clean):
        return f"'{clean}' does not look like a valid phone number."
    return None


def _check_required_text(action_name: str, payload: dict[str, Any]) -> str | None:
    for field_name, prompt in _REQUIRED_TEXT_FIELDS.get(action_name, ()):
        raw_val = payload.get(field_name)
        if not isinstance(raw_val, str):
            return prompt
        val = raw_val.strip()
        if not val or (val.startswith("<") and val.endswith(">")):
            return prompt
    return None


def _check_enum_fields(action_name: str, payload: dict[str, Any]) -> str | None:
    if action_name == "play_music":
        raw_provider = payload.get("provider")
        raw_str = raw_provider if isinstance(raw_provider, str) else "auto"
        provider = raw_str.strip().lower() or "auto"
        if provider not in VALID_MUSIC_PROVIDERS:
            return "Choose a music provider: spotify, youtube_music, youtube, or auto."
    if action_name == "expense_summary":
        raw_period = payload.get("period")
        period = (raw_period if isinstance(raw_period, str) else "today").strip().lower() or "today"
        if period not in VALID_EXPENSE_PERIODS:
            return "Please specify whether you want expenses for today or this week."
    if action_name == "list_creations":
        raw_kind = payload.get("kind")
        kind = (raw_kind if isinstance(raw_kind, str) else "").strip().lower()
        if kind not in VALID_CREATION_KINDS:
            return "Specify whether you want to list stories, songs, or ideas."
    return None


def _check_contact_ambiguity(
    action_name: str,
    payload: dict[str, Any],
    db: AssistantDB | None,
) -> str | None:
    if action_name not in ("call", "whatsapp", "sms"):
        return None
    target = str(payload.get("target") or "").strip()
    return check_contact_target(target, db)


def _check_reminder_timing(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    delay = payload.get("delay_minutes")
    due_at = payload.get("due_at")
    if delay is None and (not isinstance(due_at, str) or not due_at.strip()):
        title = str(payload.get("title") or "this").strip()
        return f"When should I remind you about {title}?", None
    if delay is not None and (
        not is_finite_number(delay) or float(delay) < 1 or float(delay) > 525600
    ):
        return "Please provide a valid reminder delay of at least 1 minute.", None
    if isinstance(due_at, str) and due_at.strip():
        try:
            normalized_due = normalize_due_at_utc(due_at)
        except ValueError:
            return "Please provide a valid date and time for the reminder.", None
        parsed_dt = datetime.fromisoformat(normalized_due)
        if parsed_dt <= datetime.now(UTC) - timedelta(seconds=30):
            return "That reminder time is in the past. Please choose a future time.", None
        return None, normalized_due
    return None, None


def _check_numeric_bounds(
    action_name: str,
    payload: dict[str, Any],
) -> tuple[str | None, bool, str | None]:
    if action_name == "set_timer":
        raw_sec = payload.get("seconds")
        if not is_finite_number(raw_sec) or float(raw_sec) < 1 or float(raw_sec) > 86400:
            return (
                "Please specify a valid timer duration between 1 second and 24 hours.",
                False,
                None,
            )
    if action_name == "add_expense":
        raw_amt = payload.get("amount")
        raw_desc = payload.get("description")
        if not is_finite_number(raw_amt) or float(raw_amt) <= 0:
            return "What amount did you spend?", False, None
        amt = float(raw_amt)
        if amt > MAX_EXPENSE_AMOUNT:
            return f"Expense amount {amt} exceeds the maximum allowed limit.", False, None
        if not isinstance(raw_desc, str) or not raw_desc.strip():
            return "What item or description should I log for this expense?", False, None
        if amt >= LARGE_EXPENSE_CONFIRM_THRESHOLD and not bool(payload.get("_confirmed")):
            return (
                f"That is a large expense ({amt:g}). Please say yes to confirm logging it.",
                True,
                None,
            )
    if action_name == "add_reminder":
        err, normalized_due = _check_reminder_timing(payload)
        return err, False, normalized_due
    return None, False, None


def validate_action_payload(
    payload: dict[str, Any],
    *,
    db: AssistantDB | None = None,
) -> ValidationResult:
    """Validate an LLM action JSON object for schema, types, bounds, and ambiguity."""
    if not isinstance(payload, dict):
        return ValidationResult(valid=False, clarification="I could not understand that action.")

    action_name = str(payload.get("action") or "").strip().lower()
    if action_name not in SUPPORTED_ACTIONS:
        return ValidationResult(
            valid=False,
            clarification=f"Action '{action_name or 'unknown'}' is not supported.",
        )

    for check in (
        _check_required_text(action_name, payload),
        _check_enum_fields(action_name, payload),
        _check_contact_ambiguity(action_name, payload, db),
    ):
        if check:
            return ValidationResult(valid=False, clarification=check)

    num_err, needs_confirm, normalized_due = _check_numeric_bounds(action_name, payload)
    if num_err:
        return ValidationResult(
            valid=False,
            clarification=num_err,
            requires_confirmation=needs_confirm,
        )

    allowed_keys = ALLOWED_FIELDS_BY_ACTION.get(action_name, frozenset({"action"}))
    normalized = {k: v for k, v in payload.items() if k in allowed_keys}
    normalized["action"] = action_name
    if normalized_due is not None:
        normalized["due_at"] = normalized_due
    return ValidationResult(valid=True, payload=normalized)
