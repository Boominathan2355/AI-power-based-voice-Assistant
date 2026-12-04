"""Thread-safe SQLite store for assistant state and conversation memory."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_DELETABLE_TABLES = frozenset({"todos", "reminders", "contacts", "notes", "expenses", "creations"})
_DONE_TABLES = frozenset({"todos", "reminders"})
_MAX_MEMORY_ROWS_PER_SESSION = 100


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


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
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    due_at TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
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
                """
            )
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def _delete_by_id(self, table: str, row_id: int) -> bool:
        if table not in _DELETABLE_TABLES:
            raise ValueError(f"Unsupported table: {table}")
        with self._lock:
            cur = self._conn.execute(f"DELETE FROM {table} WHERE id = ?", (row_id,))  # noqa: S608
            self._conn.commit()
            return cur.rowcount > 0

    def _set_done(self, table: str, row_id: int, done: bool) -> bool:
        if table not in _DONE_TABLES:
            raise ValueError(f"Unsupported table: {table}")
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE {table} SET done = ? WHERE id = ?",  # noqa: S608
                (1 if done else 0, row_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ---- Todos ----
    def add_todo(self, title: str) -> dict[str, Any]:
        now = _utc_now_iso()
        clean = title.strip()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO todos (title, done, created_at) VALUES (?, 0, ?)",
                (clean, now),
            )
            self._conn.commit()
            row_id = int(cur.lastrowid or 0)
        return {"id": row_id, "title": clean, "done": False, "created_at": now}

    def list_todos(self, *, include_done: bool = True) -> list[dict[str, Any]]:
        query = "SELECT id, title, done, created_at FROM todos"
        if not include_done:
            query += " WHERE done = 0"
        query += " ORDER BY id DESC"
        with self._lock:
            rows = self._conn.execute(query).fetchall()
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
        with self._lock:
            row = self._conn.execute(
                "SELECT id, title FROM todos WHERE done = 0 AND lower(title) LIKE ? ORDER BY id DESC LIMIT 1",
                (f"%{frag}%",),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute("UPDATE todos SET done = 1 WHERE id = ?", (row["id"],))
            self._conn.commit()
            return {"id": row["id"], "title": row["title"], "done": True}

    def delete_todo(self, todo_id: int) -> bool:
        return self._delete_by_id("todos", todo_id)

    # ---- Reminders ----
    def add_reminder(self, title: str, due_at: str) -> dict[str, Any]:
        now = _utc_now_iso()
        clean = title.strip()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO reminders (title, due_at, done, created_at) VALUES (?, ?, 0, ?)",
                (clean, due_at, now),
            )
            self._conn.commit()
            row_id = int(cur.lastrowid or 0)
        return {
            "id": row_id,
            "title": clean,
            "due_at": due_at,
            "done": False,
            "created_at": now,
        }

    def list_reminders(self, *, include_done: bool = True) -> list[dict[str, Any]]:
        query = "SELECT id, title, due_at, done, created_at FROM reminders"
        if not include_done:
            query += " WHERE done = 0"
        query += " ORDER BY due_at ASC, id DESC"
        with self._lock:
            rows = self._conn.execute(query).fetchall()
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
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO contacts (name, phone) VALUES (?, ?)
                ON CONFLICT(name) DO UPDATE SET phone = excluded.phone
                """,
                (clean_name, clean_phone),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT id, name, phone FROM contacts WHERE name = ?",
                (clean_name,),
            ).fetchone()
        return {"id": int(row["id"]), "name": row["name"], "phone": row["phone"]}

    def find_contact(self, name_query: str) -> dict[str, Any] | None:
        clean = name_query.strip().lower()
        if not clean:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name, phone FROM contacts WHERE lower(name) = ? LIMIT 1",
                (clean,),
            ).fetchone()
            if row is None:
                row = self._conn.execute(
                    "SELECT id, name, phone FROM contacts WHERE lower(name) LIKE ? LIMIT 1",
                    (f"%{clean}%",),
                ).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "name": row["name"], "phone": row["phone"]}

    def list_contacts(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, phone FROM contacts ORDER BY name ASC"
            ).fetchall()
        return [{"id": r["id"], "name": r["name"], "phone": r["phone"]} for r in rows]

    def delete_contact(self, contact_id: int) -> bool:
        return self._delete_by_id("contacts", contact_id)

    # ---- Notes ----
    def add_note(self, content: str) -> dict[str, Any]:
        now = _utc_now_iso()
        clean = content.strip()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO notes (content, created_at) VALUES (?, ?)",
                (clean, now),
            )
            self._conn.commit()
            row_id = int(cur.lastrowid or 0)
        return {"id": row_id, "content": clean, "created_at": now}

    def list_notes(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, content, created_at FROM notes ORDER BY id DESC"
            ).fetchall()
        return [
            {"id": r["id"], "content": r["content"], "created_at": r["created_at"]}
            for r in rows
        ]

    def delete_note(self, note_id: int) -> bool:
        return self._delete_by_id("notes", note_id)

    # ---- Conversation Memory ----
    def append_memory(self, session_id: str, role: str, content: str) -> None:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO memory (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, now),
            )
            self._conn.execute(
                """
                DELETE FROM memory WHERE session_id = ? AND id NOT IN (
                    SELECT id FROM memory WHERE session_id = ? ORDER BY id DESC LIMIT ?
                )
                """,
                (session_id, session_id, _MAX_MEMORY_ROWS_PER_SESSION),
            )
            self._conn.commit()

    def get_recent_memory(self, session_id: str, limit: int = 8) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content FROM memory
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def clear_memory(self, session_id: str) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memory WHERE session_id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount

    # ---- Expenses ----
    def add_expense(
        self,
        amount: float,
        description: str,
        category: str = "General",
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        clean_desc = description.strip() or category
        clean_cat = category.strip().title() or "General"
        rounded = round(float(amount), 2)
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO expenses (amount, category, description, created_at) VALUES (?, ?, ?, ?)",
                (rounded, clean_cat, clean_desc, now),
            )
            self._conn.commit()
            row_id = int(cur.lastrowid or 0)
        return {
            "id": row_id,
            "amount": rounded,
            "category": clean_cat,
            "description": clean_desc,
            "created_at": now,
        }

    def list_expenses(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, amount, category, description, created_at FROM expenses ORDER BY id DESC LIMIT ?",
                (limit,),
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
        now = _utc_now_iso()
        clean_kind = kind.strip().lower() or "idea"
        clean_title = title.strip()[:120] or clean_kind.title()
        clean_content = content.strip()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO creations (kind, title, content, created_at) VALUES (?, ?, ?, ?)",
                (clean_kind, clean_title, clean_content, now),
            )
            self._conn.commit()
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
        if kind:
            query = "SELECT id, kind, title, content, created_at FROM creations WHERE kind = ? ORDER BY id DESC LIMIT ?"
            params: tuple[Any, ...] = (kind.strip().lower(), limit)
        else:
            query = "SELECT id, kind, title, content, created_at FROM creations ORDER BY id DESC LIMIT ?"
            params = (limit,)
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
