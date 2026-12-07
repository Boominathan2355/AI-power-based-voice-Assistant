"""Thread-safe SQLite store for assistant state and conversation memory."""

from __future__ import annotations

import math
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_DELETABLE_TABLES = frozenset({"todos", "reminders", "contacts", "notes", "expenses", "creations"})
_DONE_TABLES = frozenset({"todos", "reminders"})
_MAX_MEMORY_ROWS_PER_SESSION = 100
_MAX_MEMORY_SESSIONS = 100
_SCHEMA_VERSION = 1


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _escape_like(fragment: str) -> str:
    """Escape SQL LIKE wildcard characters so user input matches literally."""
    return fragment.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _clamp_limit(limit: int, *, default: int = 50, max_limit: int = 500) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int):
        return default
    return max(1, min(limit, max_limit))


def normalize_due_at_utc(raw: str) -> str:
    """Parse an ISO-8601 timestamp string and normalize it to UTC ISO-8601."""
    clean = raw.strip()
    if not clean:
        raise ValueError("Reminder due_at cannot be empty")
    parsed = datetime.fromisoformat(clean.replace("Z", "+00:00"))
    try:
        if parsed.tzinfo is None:
            local_tz = datetime.now().astimezone().tzinfo or UTC
            parsed = parsed.replace(tzinfo=local_tz)
        return parsed.astimezone(UTC).isoformat(timespec="seconds")
    except OverflowError as exc:
        raise ValueError("Reminder due_at is out of range") from exc


class AssistantDB:
    """Lightweight SQLite persistence for todos, reminders, contacts, notes, and memory."""

    def __init__(self, db_path: str | Path = "data/assistant.db") -> None:
        self._path = Path(db_path)
        is_memory = str(self._path) == ":memory:"
        if not is_memory:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema(is_memory=is_memory)

    def _init_schema(self, *, is_memory: bool) -> None:
        with self._lock:
            if not is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS todos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_todos_done
                    ON todos (done, id DESC);
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    due_at TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reminders_done_due
                    ON reminders (done, due_at ASC, id DESC);
                CREATE TABLE IF NOT EXISTS contacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    phone TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS expenses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    amount REAL NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_expenses_created
                    ON expenses (created_at);
                CREATE TABLE IF NOT EXISTS creations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_creations_kind
                    ON creations (kind, id DESC);
                CREATE TABLE IF NOT EXISTS memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memory_session
                    ON memory (session_id, id DESC);
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    event TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audit_logs_cat_id
                    ON audit_logs (category, id DESC);
                PRAGMA user_version = 1;
                """
            )
            self._conn.commit()

    def schema_version(self) -> int:
        """Return the current SQLite schema PRAGMA user_version."""
        with self._lock:
            row = self._conn.execute("PRAGMA user_version").fetchone()
        return int(row[0]) if row is not None else _SCHEMA_VERSION

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def _delete_by_id(self, table: str, row_id: int) -> bool:
        if table not in _DELETABLE_TABLES:
            raise ValueError(f"Unsupported table: {table}")
        with self._lock, self._conn:
            cur = self._conn.execute(f"DELETE FROM {table} WHERE id = ?", (row_id,))  # noqa: S608
            return cur.rowcount > 0

    def _set_done(self, table: str, row_id: int, done: bool) -> bool:
        if table not in _DONE_TABLES:
            raise ValueError(f"Unsupported table: {table}")
        with self._lock, self._conn:
            cur = self._conn.execute(
                f"UPDATE {table} SET done = ? WHERE id = ?",  # noqa: S608
                (1 if done else 0, row_id),
            )
            return cur.rowcount > 0

    # ---- Todos ----
    def add_todo(self, title: str) -> dict[str, Any]:
        clean = title.strip()
        if not clean:
            raise ValueError("Todo title cannot be empty")
        now = _utc_now_iso()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO todos (title, done, created_at) VALUES (?, 0, ?)",
                (clean, now),
            )
            row_id = int(cur.lastrowid or 0)
        return {"id": row_id, "title": clean, "done": False, "created_at": now}

    def list_todos(self, *, include_done: bool = True, limit: int = 200) -> list[dict[str, Any]]:
        safe_limit = _clamp_limit(limit, default=200)
        query = "SELECT id, title, done, created_at FROM todos"
        if not include_done:
            query += " WHERE done = 0"
        query += " ORDER BY id DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(query, (safe_limit,)).fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "done": bool(r["done"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def set_todo_done(self, todo_id: int, done: bool = True) -> bool:
        return self._set_done("todos", todo_id, done)

    def complete_todo_by_title(self, title_fragment: str) -> dict[str, Any] | None:
        frag = title_fragment.strip().lower()
        if not frag:
            return None
        pattern = f"%{_escape_like(frag)}%"
        with self._lock, self._conn:
            row = self._conn.execute(
                """
                SELECT id, title FROM todos
                WHERE done = 0 AND lower(title) LIKE ? ESCAPE '\\'
                ORDER BY id DESC LIMIT 1
                """,
                (pattern,),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute("UPDATE todos SET done = 1 WHERE id = ?", (row["id"],))
            return {"id": row["id"], "title": row["title"], "done": True}

    def delete_todo(self, todo_id: int) -> bool:
        return self._delete_by_id("todos", todo_id)

    # ---- Reminders ----
    def add_reminder(self, title: str, due_at: str) -> dict[str, Any]:
        clean = title.strip()
        if not clean:
            raise ValueError("Reminder title cannot be empty")
        normalized_due = normalize_due_at_utc(due_at)
        now = _utc_now_iso()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO reminders (title, due_at, done, created_at) VALUES (?, ?, 0, ?)",
                (clean, normalized_due, now),
            )
            row_id = int(cur.lastrowid or 0)
        return {
            "id": row_id,
            "title": clean,
            "due_at": normalized_due,
            "done": False,
            "created_at": now,
        }

    def list_reminders(
        self, *, include_done: bool = True, limit: int = 200
    ) -> list[dict[str, Any]]:
        safe_limit = _clamp_limit(limit, default=200)
        query = "SELECT id, title, due_at, done, created_at FROM reminders"
        if not include_done:
            query += " WHERE done = 0"
        query += " ORDER BY due_at ASC, id DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(query, (safe_limit,)).fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "due_at": r["due_at"],
                "done": bool(r["done"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def set_reminder_done(self, reminder_id: int, done: bool = True) -> bool:
        return self._set_done("reminders", reminder_id, done)

    def delete_reminder(self, reminder_id: int) -> bool:
        return self._delete_by_id("reminders", reminder_id)

    # ---- Contacts ----
    def upsert_contact(self, name: str, phone: str) -> dict[str, Any]:
        clean_name = name.strip()
        clean_phone = phone.strip()
        if not clean_name or not clean_phone:
            raise ValueError("Contact name and phone cannot be empty")
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO contacts (name, phone) VALUES (?, ?)
                ON CONFLICT(name) DO UPDATE SET phone = excluded.phone
                """,
                (clean_name, clean_phone),
            )
            row = self._conn.execute(
                "SELECT id, name, phone FROM contacts WHERE name = ?",
                (clean_name,),
            ).fetchone()
        return {"id": int(row["id"]), "name": row["name"], "phone": row["phone"]}

    def find_contacts(self, name_query: str) -> list[dict[str, Any]]:
        """Return matching contacts (exact case-insensitive match first, else LIKE matches)."""
        clean = name_query.strip().lower()
        if not clean:
            return []
        pattern = f"%{_escape_like(clean)}%"
        with self._lock:
            exact = self._conn.execute(
                "SELECT id, name, phone FROM contacts WHERE lower(name) = ? LIMIT 1",
                (clean,),
            ).fetchall()
            if exact:
                rows = exact
            else:
                rows = self._conn.execute(
                    """
                    SELECT id, name, phone FROM contacts
                    WHERE lower(name) LIKE ? ESCAPE '\\'
                    ORDER BY name ASC LIMIT 10
                    """,
                    (pattern,),
                ).fetchall()
        return [{"id": r["id"], "name": r["name"], "phone": r["phone"]} for r in rows]

    def find_contact(self, name_query: str) -> dict[str, Any] | None:
        matches = self.find_contacts(name_query)
        return matches[0] if matches else None

    def list_contacts(self, *, limit: int = 500) -> list[dict[str, Any]]:
        safe_limit = _clamp_limit(limit, default=500)
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, phone FROM contacts ORDER BY name ASC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [{"id": r["id"], "name": r["name"], "phone": r["phone"]} for r in rows]

    def delete_contact(self, contact_id: int) -> bool:
        return self._delete_by_id("contacts", contact_id)

    # ---- Notes ----
    def add_note(self, content: str) -> dict[str, Any]:
        clean = content.strip()
        if not clean:
            raise ValueError("Note content cannot be empty")
        now = _utc_now_iso()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO notes (content, created_at) VALUES (?, ?)",
                (clean, now),
            )
            row_id = int(cur.lastrowid or 0)
        return {"id": row_id, "content": clean, "created_at": now}

    def list_notes(self, *, limit: int = 200) -> list[dict[str, Any]]:
        safe_limit = _clamp_limit(limit, default=200)
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, content, created_at FROM notes ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [
            {"id": r["id"], "content": r["content"], "created_at": r["created_at"]}
            for r in rows
        ]

    def delete_note(self, note_id: int) -> bool:
        return self._delete_by_id("notes", note_id)

    # ---- Conversation Memory ----
    def append_memory(self, session_id: str, role: str, content: str) -> None:
        clean_session = session_id.strip()
        clean_content = content.strip()
        if not clean_session or role not in ("user", "assistant") or not clean_content:
            return
        now = _utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO memory (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (clean_session, role, clean_content, now),
            )
            self._conn.execute(
                """
                DELETE FROM memory WHERE session_id = ? AND id NOT IN (
                    SELECT id FROM memory WHERE session_id = ? ORDER BY id DESC LIMIT ?
                )
                """,
                (clean_session, clean_session, _MAX_MEMORY_ROWS_PER_SESSION),
            )
            self._conn.execute(
                """
                DELETE FROM memory WHERE session_id NOT IN (
                    SELECT session_id FROM memory
                    GROUP BY session_id
                    ORDER BY MAX(id) DESC
                    LIMIT ?
                )
                """,
                (_MAX_MEMORY_SESSIONS,),
            )

    def get_recent_memory(self, session_id: str, limit: int = 8) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        safe_limit = _clamp_limit(limit, default=8, max_limit=100)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content FROM memory
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id.strip(), safe_limit),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def clear_memory(self, session_id: str) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM memory WHERE session_id = ?",
                (session_id.strip(),),
            )
            return cur.rowcount

    # ---- Expenses ----
    def add_expense(
        self,
        amount: float,
        description: str,
        category: str = "General",
    ) -> dict[str, Any]:
        if isinstance(amount, bool):
            raise ValueError("Expense amount must be a number")
        amt = float(amount)
        if not math.isfinite(amt) or amt <= 0:
            raise ValueError("Expense amount must be positive and finite")
        now = _utc_now_iso()
        clean_cat = category.strip().title() or "General"
        clean_desc = description.strip() or clean_cat
        rounded = round(amt, 2)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO expenses (amount, category, description, created_at) "
                "VALUES (?, ?, ?, ?)",
                (rounded, clean_cat, clean_desc, now),
            )
            row_id = int(cur.lastrowid or 0)
        return {
            "id": row_id,
            "amount": rounded,
            "category": clean_cat,
            "description": clean_desc,
            "created_at": now,
        }

    def list_expenses(self, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = _clamp_limit(limit)
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, amount, category, description, created_at "
                "FROM expenses ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "amount": float(r["amount"]),
                "category": r["category"],
                "description": r["description"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def sum_expenses_since(self, since_iso: str) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(amount), 0.0) AS total FROM expenses WHERE created_at >= ?",
                (since_iso,),
            ).fetchone()
        return round(float(row["total"]) if row is not None else 0.0, 2)

    def delete_expense(self, expense_id: int) -> bool:
        return self._delete_by_id("expenses", expense_id)

    # ---- Creative Studio (Stories, Songs, Ideas) ----
    def add_creation(self, kind: str, title: str, content: str) -> dict[str, Any]:
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Creation content cannot be empty")
        now = _utc_now_iso()
        clean_kind = kind.strip().lower() or "idea"
        clean_title = title.strip()[:120] or clean_kind.title()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO creations (kind, title, content, created_at) VALUES (?, ?, ?, ?)",
                (clean_kind, clean_title, clean_content, now),
            )
            row_id = int(cur.lastrowid or 0)
        return {
            "id": row_id,
            "kind": clean_kind,
            "title": clean_title,
            "content": clean_content,
            "created_at": now,
        }

    def list_creations(
        self,
        *,
        kind: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        safe_limit = _clamp_limit(limit)
        if kind:
            query = (
                "SELECT id, kind, title, content, created_at "
                "FROM creations WHERE kind = ? ORDER BY id DESC LIMIT ?"
            )
            params: tuple[Any, ...] = (kind.strip().lower(), safe_limit)
        else:
            query = (
                "SELECT id, kind, title, content, created_at "
                "FROM creations ORDER BY id DESC LIMIT ?"
            )
            params = (safe_limit,)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            {
                "id": r["id"],
                "kind": r["kind"],
                "title": r["title"],
                "content": r["content"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_creation(self, creation_id: int) -> bool:
        return self._delete_by_id("creations", creation_id)

    # ---- Audit Logs ----
    def add_audit_log(
        self,
        category: str,
        event: str,
        *,
        status: str = "ok",
        detail: str = "",
    ) -> dict[str, Any]:
        clean_cat = category.strip().lower()[:40] or "system"
        clean_event = event.strip()[:80] or "event"
        clean_status = status.strip().lower()
        if clean_status not in ("ok", "warn", "error"):
            clean_status = "ok"
        clean_detail = detail.strip()[:500]
        now = _utc_now_iso()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO audit_logs (category, event, status, detail, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (clean_cat, clean_event, clean_status, clean_detail, now),
            )
            row_id = int(cur.lastrowid or 0)
            self._conn.execute(
                "DELETE FROM audit_logs WHERE id <= "
                "(SELECT COALESCE(MAX(id), 0) - 2000 FROM audit_logs)"
            )
        return {
            "id": row_id,
            "category": clean_cat,
            "event": clean_event,
            "status": clean_status,
            "detail": clean_detail,
            "created_at": now,
        }

    def list_audit_logs(
        self,
        *,
        category: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        safe_limit = _clamp_limit(limit, default=100, max_limit=500)
        clean_cat = category.strip().lower() if category else ""
        if clean_cat and clean_cat != "all":
            query = (
                "SELECT id, category, event, status, detail, created_at "
                "FROM audit_logs WHERE category = ? ORDER BY id DESC LIMIT ?"
            )
            params: tuple[Any, ...] = (clean_cat, safe_limit)
        else:
            query = (
                "SELECT id, category, event, status, detail, created_at "
                "FROM audit_logs ORDER BY id DESC LIMIT ?"
            )
            params = (safe_limit,)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            {
                "id": r["id"],
                "category": r["category"],
                "event": r["event"],
                "status": r["status"],
                "detail": r["detail"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def audit_summary(self) -> dict[str, Any]:
        with self._lock:
            status_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM audit_logs GROUP BY status"
            ).fetchall()
            cat_rows = self._conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM audit_logs GROUP BY category"
            ).fetchall()
        by_status = {str(r["status"]): int(r["cnt"]) for r in status_rows}
        by_category = {str(r["category"]): int(r["cnt"]) for r in cat_rows}
        total = sum(by_status.values())
        return {
            "total": total,
            "ok": by_status.get("ok", 0),
            "warn": by_status.get("warn", 0),
            "error": by_status.get("error", 0),
            "by_category": by_category,
        }
