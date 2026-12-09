"""SQLite persistence, migrations, reminder tracking, and idempotency for ProductivityPal."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator
from zoneinfo import ZoneInfo

DEFAULT_DB_PATH = os.path.join("data", "tasks.db")
LEGACY_TASKS_FILE = os.path.join("data", "tasks.json")
LEGACY_COMPLETED_FILE = os.path.join("data", "completed_tasks.json")
DEFAULT_TIMEZONE = "Asia/Karachi"

DEFAULT_SETTINGS: dict[str, str] = {
    "timezone": DEFAULT_TIMEZONE,
    "reminder_interval_minutes": "15",
    "reminders_enabled": "true",
    "browser_notifications_enabled": "true",
    "tts_enabled": "true",
    "tts_rate": "1.0",
    "tts_voice": "default",
}


def get_tz(tz_name: str | None = None) -> ZoneInfo:
    """Return a valid ZoneInfo, falling back to Asia/Karachi."""
    name = (tz_name or DEFAULT_TIMEZONE).strip() or DEFAULT_TIMEZONE
    try:
        return ZoneInfo(name)
    except Exception:
        return ZoneInfo(DEFAULT_TIMEZONE)


def now_in_tz(tz_name: str | None = None) -> datetime:
    """Return current timezone-aware datetime."""
    return datetime.now(get_tz(tz_name))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_parent_dir(db_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)


@contextmanager
def get_connection(db_path: str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection configured with safe transaction settings."""
    _ensure_parent_dir(db_path)
    conn = sqlite3.connect(db_path, timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        yield conn
    finally:
        conn.close()


def _compute_due_at(
    due_date: str, due_time: str, tz_name: str = DEFAULT_TIMEZONE
) -> str:
    """Compute an ISO-8601 due_at timestamp from due_date (YYYY-MM-DD) and due_time (HH:MM)."""
    d_str = (due_date or "").strip()
    t_str = (due_time or "").strip()
    if not d_str:
        return ""
    try:
        parsed_date = datetime.strptime(d_str, "%Y-%m-%d").date()
    except ValueError:
        return ""
    if t_str:
        for fmt in ("%H:%M", "%H:%M:%S"):
            try:
                parsed_time = datetime.strptime(t_str, fmt).time()
                break
            except ValueError:
                parsed_time = None
        if parsed_time is None:
            parsed_time = datetime.strptime("09:00", "%H:%M").time()
    else:
        parsed_time = datetime.strptime("09:00", "%H:%M").time()
    dt = datetime.combine(parsed_date, parsed_time, tzinfo=get_tz(tz_name))
    return dt.isoformat()


def _row_to_task(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite task row to a dict compatible with UI and tools."""
    keys = row.keys()
    due_date = row["due_date"] if "due_date" in keys else ""
    due_time = row["due_time"] if "due_time" in keys else ""
    deadline = row["deadline"] if "deadline" in keys else ""
    if not deadline and due_date:
        deadline = f"{due_date} {due_time}".strip() if due_time else due_date

    return {
        "id": int(row["id"]),
        "user_id": row["user_id"] if "user_id" in keys else None,
        "task": row["title"],
        "title": row["title"],
        "description": row["description"] or "",
        "deadline": deadline or "",
        "due_date": due_date or "",
        "due_time": due_time or "",
        "due_at": (row["due_at"] if "due_at" in keys else "") or "",
        "priority": (row["priority"] if "priority" in keys else "medium") or "medium",
        "reminder_at": (row["reminder_at"] if "reminder_at" in keys else "") or "",
        "snoozed_until": (row["snoozed_until"] if "snoozed_until" in keys else "") or "",
        "reminder_status": (row["reminder_status"] if "reminder_status" in keys else "none")
        or "none",
        "last_reminded_at": (row["last_reminded_at"] if "last_reminded_at" in keys else "")
        or "",
        "completed": bool(row["completed"]),
        "request_id": row["request_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _load_legacy_json(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if not content:
            return []
        data = json.loads(content)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _ensure_column(
    conn: sqlite3.Connection, table: str, column: str, definition: str
) -> None:
    cols = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Initialize SQLite schema, run non-destructive migrations, and seed defaults."""
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    deadline TEXT NOT NULL DEFAULT '',
                    due_date TEXT NOT NULL DEFAULT '',
                    due_time TEXT NOT NULL DEFAULT '',
                    due_at TEXT NOT NULL DEFAULT '',
                    priority TEXT NOT NULL DEFAULT 'medium',
                    reminder_at TEXT NOT NULL DEFAULT '',
                    snoozed_until TEXT NOT NULL DEFAULT '',
                    reminder_status TEXT NOT NULL DEFAULT 'none',
                    last_reminded_at TEXT NOT NULL DEFAULT '',
                    completed INTEGER NOT NULL DEFAULT 0,
                    request_id TEXT UNIQUE,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Non-destructive column migrations for existing databases
            _ensure_column(conn, "tasks", "user_id", "INTEGER")
            _ensure_column(conn, "tasks", "due_date", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "tasks", "due_time", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "tasks", "due_at", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "tasks", "priority", "TEXT NOT NULL DEFAULT 'medium'")
            _ensure_column(conn, "tasks", "reminder_at", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "tasks", "snoozed_until", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "tasks", "reminder_status", "TEXT NOT NULL DEFAULT 'none'")
            _ensure_column(conn, "tasks", "last_reminded_at", "TEXT NOT NULL DEFAULT ''")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processed_requests (
                    request_id TEXT PRIMARY KEY,
                    intent TEXT NOT NULL,
                    task_id INTEGER,
                    response TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_preferences (
                    user_id INTEGER NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    PRIMARY KEY (user_id, key)
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminder_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL,
                    scheduled_for TEXT NOT NULL,
                    delivered_at TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending_delivery',
                    dedupe_key TEXT UNIQUE
                );
                """
            )

            for k, v in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO user_settings (key, value) VALUES (?, ?)",
                    (k, v),
                )

            migrated = conn.execute(
                "SELECT value FROM app_meta WHERE key = 'legacy_json_migrated'"
            ).fetchone()

            if not migrated and db_path == DEFAULT_DB_PATH:
                existing_count = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
                if existing_count == 0:
                    now = _utc_now()
                    for item in _load_legacy_json(LEGACY_TASKS_FILE):
                        title = str(item.get("task") or item.get("title") or "").strip()
                        if not title:
                            continue
                        req_id = item.get("request_id")
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO tasks
                            (title, description, deadline, completed, request_id, created_at, updated_at)
                            VALUES (?, ?, ?, 0, ?, ?, ?)
                            """,
                            (
                                title,
                                str(item.get("description") or ""),
                                str(item.get("deadline") or ""),
                                str(req_id) if req_id else None,
                                now,
                                now,
                            ),
                        )
                    for item in _load_legacy_json(LEGACY_COMPLETED_FILE):
                        title = str(item.get("task") or item.get("title") or "").strip()
                        if not title:
                            continue
                        req_id = item.get("request_id")
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO tasks
                            (title, description, deadline, completed, request_id, created_at, updated_at)
                            VALUES (?, ?, ?, 1, ?, ?, ?)
                            """,
                            (
                                title,
                                str(item.get("description") or ""),
                                str(item.get("deadline") or ""),
                                str(req_id) if req_id else None,
                                now,
                                now,
                            ),
                        )
                conn.execute(
                    "INSERT OR REPLACE INTO app_meta (key, value) VALUES ('legacy_json_migrated', '1')"
                )

            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def _hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt_bytes = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt_bytes, 120_000
    )
    return f"{salt_bytes.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored salt$hash string."""
    try:
        salt_hex, hash_hex = stored_hash.split("$", 1)
        expected = _hash_password(password, salt=bytes.fromhex(salt_hex))
        return hmac.compare_digest(expected, f"{salt_hex}${hash_hex}")
    except Exception:
        return False


def register_user(
    username: str, password: str, db_path: str = DEFAULT_DB_PATH
) -> dict[str, Any]:
    """Register a new user account. First user claims any legacy unowned tasks."""
    clean_user = (username or "").strip().lower()
    if len(clean_user) < 3:
        raise ValueError("Username must be at least 3 characters.")
    if len(password or "") < 4:
        raise ValueError("Password must be at least 4 characters.")

    init_db(db_path)
    pw_hash = _hash_password(password)
    now = _utc_now()

    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ?", (clean_user,)
            ).fetchone()
            if existing:
                conn.execute("ROLLBACK;")
                raise ValueError("Username already exists. Please choose another or log in.")

            total_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            cursor = conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (clean_user, pw_hash, now),
            )
            user_id = int(cursor.lastrowid)

            # Attach any legacy pre-auth tasks (user_id IS NULL) to the very first registered user
            if total_users == 0:
                conn.execute(
                    "UPDATE tasks SET user_id = ? WHERE user_id IS NULL",
                    (user_id,),
                )

            conn.execute("COMMIT;")
            return {"id": user_id, "username": clean_user}
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def authenticate_user(
    username: str, password: str, db_path: str = DEFAULT_DB_PATH
) -> dict[str, Any] | None:
    """Authenticate a user by username and password. Returns user dict or None."""
    clean_user = (username or "").strip().lower()
    if not clean_user or not password:
        return None
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (clean_user,),
        ).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            return None
        return {"id": int(row["id"]), "username": row["username"]}


def get_user_by_id(
    user_id: int, db_path: str = DEFAULT_DB_PATH
) -> dict[str, Any] | None:
    """Return public user info by ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, created_at FROM users WHERE id = ?",
            (int(user_id),),
        ).fetchone()
        return dict(row) if row else None


def get_settings(
    user_id: int | None = None, db_path: str = DEFAULT_DB_PATH
) -> dict[str, str]:
    """Return user settings with defaults (per-user if user_id is given)."""
    if isinstance(user_id, str) and db_path == DEFAULT_DB_PATH:
        db_path = user_id
        user_id = None
    init_db(db_path)
    result = dict(DEFAULT_SETTINGS)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM user_settings").fetchall()
        for r in rows:
            result[r["key"]] = r["value"]
        if user_id is not None:
            urows = conn.execute(
                "SELECT key, value FROM user_preferences WHERE user_id = ?",
                (int(user_id),),
            ).fetchall()
            for r in urows:
                result[r["key"]] = r["value"]
    return result


def update_settings(
    updates: dict[str, Any],
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, str]:
    """Persist user settings safely (scoped to user_id when provided)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            for k, v in updates.items():
                if k in DEFAULT_SETTINGS:
                    if user_id is not None:
                        conn.execute(
                            "INSERT OR REPLACE INTO user_preferences (user_id, key, value) VALUES (?, ?, ?)",
                            (int(user_id), k, str(v)),
                        )
                    else:
                        conn.execute(
                            "INSERT OR REPLACE INTO user_settings (key, value) VALUES (?, ?)",
                            (k, str(v)),
                        )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
    return get_settings(user_id=user_id, db_path=db_path)


def get_processed_request(
    request_id: str, db_path: str = DEFAULT_DB_PATH
) -> dict[str, Any] | None:
    """Return cached request execution record if request_id was already processed."""
    if not request_id:
        return None
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT request_id, intent, task_id, response, created_at FROM processed_requests WHERE request_id = ?",
            (str(request_id),),
        ).fetchone()
        if not row:
            return None
        return {
            "request_id": row["request_id"],
            "intent": row["intent"],
            "task_id": row["task_id"],
            "response": row["response"],
            "created_at": row["created_at"],
        }


def record_processed_request(
    request_id: str,
    intent: str,
    response: str,
    task_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Persist a processed request ID and its response for idempotency."""
    if not request_id:
        return
    init_db(db_path)
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                """
                INSERT OR IGNORE INTO processed_requests
                (request_id, intent, task_id, response, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(request_id), intent, task_id, response, now),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def create_task(
    title: str,
    description: str = "",
    deadline: str = "",
    due_date: str = "",
    due_time: str = "",
    priority: str = "medium",
    reminder_at: str = "",
    request_id: str | None = None,
    tz_name: str | None = None,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Create exactly one task inside a transaction, protected by request_id idempotency."""
    clean_title = (title or "").strip()
    if not clean_title:
        raise ValueError("Task title cannot be empty.")

    init_db(db_path)
    settings = get_settings(user_id=user_id, db_path=db_path)
    active_tz = tz_name or settings.get("timezone", DEFAULT_TIMEZONE)
    req_id = str(request_id).strip() if request_id else str(uuid.uuid4())
    now = _utc_now()

    clean_due_date = (due_date or "").strip()
    clean_due_time = (due_time or "").strip()
    clean_deadline = (deadline or "").strip()
    if not clean_deadline and clean_due_date:
        clean_deadline = (
            f"{clean_due_date} {clean_due_time}".strip()
            if clean_due_time
            else clean_due_date
        )

    due_at = _compute_due_at(clean_due_date, clean_due_time, tz_name=active_tz)
    clean_reminder = (reminder_at or "").strip() or due_at
    clean_priority = (priority or "medium").strip().lower()
    if clean_priority not in {"low", "medium", "high"}:
        clean_priority = "medium"
    reminder_status = "scheduled" if clean_reminder else "none"

    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = conn.execute(
                "SELECT * FROM tasks WHERE request_id = ?", (req_id,)
            ).fetchone()
            if existing:
                conn.execute("ROLLBACK;")
                task_dict = _row_to_task(existing)
                return {
                    "created": False,
                    "duplicate": True,
                    "task_id": task_dict["id"],
                    "task": task_dict,
                    "request_id": req_id,
                }

            processed = conn.execute(
                "SELECT task_id FROM processed_requests WHERE request_id = ?",
                (req_id,),
            ).fetchone()
            if processed:
                conn.execute("ROLLBACK;")
                existing_task = (
                    get_task_by_id(processed["task_id"], db_path=db_path)
                    if processed["task_id"] is not None
                    else None
                )
                return {
                    "created": False,
                    "duplicate": True,
                    "task_id": processed["task_id"],
                    "task": existing_task,
                    "request_id": req_id,
                }

            cursor = conn.execute(
                """
                INSERT INTO tasks
                (user_id, title, description, deadline, due_date, due_time, due_at, priority,
                 reminder_at, snoozed_until, reminder_status, last_reminded_at,
                 completed, request_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, '', 0, ?, ?, ?)
                """,
                (
                    int(user_id) if user_id is not None else None,
                    clean_title,
                    (description or "").strip(),
                    clean_deadline,
                    clean_due_date,
                    clean_due_time,
                    due_at,
                    clean_priority,
                    clean_reminder,
                    reminder_status,
                    req_id,
                    now,
                    now,
                ),
            )
            task_id = int(cursor.lastrowid)
            conn.execute(
                """
                INSERT INTO processed_requests
                (request_id, intent, task_id, response, created_at)
                VALUES (?, 'CREATE', ?, ?, ?)
                """,
                (
                    req_id,
                    task_id,
                    f"Task created: '{clean_title}' (ID: {task_id})",
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            conn.execute("COMMIT;")
            task_dict = _row_to_task(row)
            return {
                "created": True,
                "duplicate": False,
                "task_id": task_id,
                "task": task_dict,
                "request_id": req_id,
            }
        except sqlite3.IntegrityError:
            conn.execute("ROLLBACK;")
            existing = conn.execute(
                "SELECT * FROM tasks WHERE request_id = ?", (req_id,)
            ).fetchone()
            task_dict = _row_to_task(existing) if existing else None
            return {
                "created": False,
                "duplicate": True,
                "task_id": task_dict["id"] if task_dict else None,
                "task": task_dict,
                "request_id": req_id,
            }
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def save_task_direct(
    title: str,
    description: str = "",
    due_date: str = "",
    due_time: str = "",
    priority: str = "medium",
    reminder_at: str = "",
    request_id: str | None = None,
    tz_name: str | None = None,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Save a task directly to SQLite without any LLM/AI dependency."""
    return create_task(
        title=title,
        description=description,
        due_date=due_date,
        due_time=due_time,
        priority=priority,
        reminder_at=reminder_at,
        request_id=request_id,
        tz_name=tz_name,
        user_id=user_id,
        db_path=db_path,
    )


def get_tasks(
    completed: bool | None = None,
    deadline_filter: str | None = None,
    search: str | None = None,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch tasks with optional user, completion, deadline/date, and keyword filters."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(int(user_id))
    if completed is not None:
        clauses.append("completed = ?")
        params.append(1 if completed else 0)
    if deadline_filter:
        term = f"%{deadline_filter.strip().lower()}%"
        clauses.append("(LOWER(deadline) LIKE ? OR LOWER(due_date) LIKE ?)")
        params.extend([term, term])
    if search:
        clauses.append(
            "(LOWER(title) LIKE ? OR LOWER(description) LIKE ? OR LOWER(deadline) LIKE ? OR LOWER(due_date) LIKE ?)"
        )
        term = f"%{search.strip().lower()}%"
        params.extend([term, term, term, term])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM tasks {where_sql} ORDER BY id ASC"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [_row_to_task(r) for r in rows]


def search_tasks(
    query: str = "",
    completed: bool | None = False,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Search tasks by title, description, or date and return all matching tasks."""
    clean = (query or "").strip().lower()
    candidates = get_tasks(completed=completed, user_id=user_id, db_path=db_path)
    if not clean:
        return candidates

    exact_matches = [
        t
        for t in candidates
        if clean == t["title"].lower()
    ]
    if exact_matches:
        return exact_matches

    substring_matches = [
        t
        for t in candidates
        if clean in t["title"].lower()
        or clean in t["description"].lower()
        or clean in t["deadline"].lower()
        or clean in t["due_date"].lower()
    ]
    if substring_matches:
        return substring_matches

    # Token-overlap matching for natural phrases like "Python learning task"
    stop_words = {"my", "the", "a", "an", "task", "tasks", "to", "for", "of", "on", "with"}
    tokens = [tok for tok in clean.split() if tok not in stop_words and len(tok) > 1]
    if not tokens:
        return []

    scored: list[tuple[int, dict[str, Any]]] = []
    for t in candidates:
        haystack = f"{t['title']} {t['description']} {t['deadline']} {t['due_date']}".lower()
        score = sum(1 for tok in tokens if tok in haystack)
        if score > 0:
            scored.append((score, t))

    if not scored:
        return []
    max_score = max(s for s, _ in scored)
    return [t for s, t in scored if s == max_score]


def get_task_by_id(
    task_id: int,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Return a single task by ID (scoped to user_id if provided), or None."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if user_id is not None:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ? AND user_id = ?",
                (int(task_id), int(user_id)),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (int(task_id),)
            ).fetchone()
        return _row_to_task(row) if row else None


def find_task_by_query(
    query: str,
    completed: bool | None = False,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Return the first matching task by title/description/date, or None."""
    matches = search_tasks(
        query=query, completed=completed, user_id=user_id, db_path=db_path
    )
    return matches[0] if matches else None


def _parse_iso_dt(value: str, tz_name: str = DEFAULT_TIMEZONE) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=get_tz(tz_name))
        return dt
    except ValueError:
        return None


def get_overdue_tasks(
    tz_name: str | None = None,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return active tasks whose due_at is strictly in the past."""
    settings = get_settings(user_id=user_id, db_path=db_path)
    active_tz = tz_name or settings.get("timezone", DEFAULT_TIMEZONE)
    now = now_in_tz(active_tz)
    overdue: list[dict[str, Any]] = []
    for t in get_tasks(completed=False, user_id=user_id, db_path=db_path):
        due_dt = _parse_iso_dt(t.get("due_at", ""), active_tz)
        if due_dt and due_dt < now:
            overdue.append(t)
    return overdue


def get_upcoming_tasks(
    tz_name: str | None = None,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return active tasks whose due_at is in the future (or today/upcoming)."""
    settings = get_settings(user_id=user_id, db_path=db_path)
    active_tz = tz_name or settings.get("timezone", DEFAULT_TIMEZONE)
    now = now_in_tz(active_tz)
    upcoming: list[dict[str, Any]] = []
    for t in get_tasks(completed=False, user_id=user_id, db_path=db_path):
        due_dt = _parse_iso_dt(t.get("due_at", ""), active_tz)
        if due_dt and due_dt >= now:
            upcoming.append(t)
    return upcoming


def get_due_reminders(
    tz_name: str | None = None,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return active tasks that are due for a reminder right now."""
    settings = get_settings(user_id=user_id, db_path=db_path)
    if settings.get("reminders_enabled", "true").lower() != "true":
        return []
    active_tz = tz_name or settings.get("timezone", DEFAULT_TIMEZONE)
    interval_min = int(settings.get("reminder_interval_minutes", "15") or "15")
    now = now_in_tz(active_tz)

    due_list: list[dict[str, Any]] = []
    for t in get_tasks(completed=False, user_id=user_id, db_path=db_path):
        if t.get("reminder_status") == "stopped":
            continue
        snooze_dt = _parse_iso_dt(t.get("snoozed_until", ""), active_tz)
        if snooze_dt and snooze_dt > now:
            continue

        target_dt = _parse_iso_dt(t.get("reminder_at", "") or t.get("due_at", ""), active_tz)
        if not target_dt or target_dt > now:
            continue

        last_rem = _parse_iso_dt(t.get("last_reminded_at", ""), active_tz)
        if last_rem and (now - last_rem) < timedelta(minutes=interval_min):
            continue

        due_list.append(t)
    return due_list


def mark_reminder_notified(
    task_id: int,
    dedupe_key: str,
    channel: str = "scheduler",
    status: str = "pending_delivery",
    tz_name: str | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> bool:
    """Record a reminder notification idempotently using dedupe_key."""
    init_db(db_path)
    settings = get_settings(db_path=db_path)
    active_tz = tz_name or settings.get("timezone", DEFAULT_TIMEZONE)
    now_iso = now_in_tz(active_tz).isoformat()

    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = conn.execute(
                "SELECT id FROM reminder_logs WHERE dedupe_key = ?", (dedupe_key,)
            ).fetchone()
            if existing:
                conn.execute("ROLLBACK;")
                return False

            task_row = conn.execute(
                "SELECT completed, reminder_at, due_at FROM tasks WHERE id = ?",
                (int(task_id),),
            ).fetchone()
            if not task_row or task_row["completed"]:
                conn.execute("ROLLBACK;")
                return False

            scheduled_for = task_row["reminder_at"] or task_row["due_at"] or now_iso
            conn.execute(
                """
                INSERT INTO reminder_logs
                (task_id, scheduled_for, delivered_at, channel, status, dedupe_key)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (int(task_id), scheduled_for, now_iso, channel, status, dedupe_key),
            )
            conn.execute(
                """
                UPDATE tasks
                SET last_reminded_at = ?, reminder_status = 'notified', updated_at = ?
                WHERE id = ? AND completed = 0
                """,
                (now_iso, _utc_now(), int(task_id)),
            )
            conn.execute("COMMIT;")
            return True
        except sqlite3.IntegrityError:
            conn.execute("ROLLBACK;")
            return False
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_pending_browser_notifications(
    user_id: int | None = None, db_path: str = DEFAULT_DB_PATH
) -> list[dict[str, Any]]:
    """Return reminder_logs that have not yet been delivered to the browser UI."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if user_id is not None:
            rows = conn.execute(
                """
                SELECT rl.id AS log_id, rl.task_id, rl.dedupe_key, rl.delivered_at,
                       t.title, t.due_date, t.due_time, t.deadline, t.priority
                FROM reminder_logs rl
                JOIN tasks t ON t.id = rl.task_id
                WHERE rl.status = 'pending_delivery' AND t.completed = 0 AND t.user_id = ?
                ORDER BY rl.id ASC
                """,
                (int(user_id),),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT rl.id AS log_id, rl.task_id, rl.dedupe_key, rl.delivered_at,
                       t.title, t.due_date, t.due_time, t.deadline, t.priority
                FROM reminder_logs rl
                JOIN tasks t ON t.id = rl.task_id
                WHERE rl.status = 'pending_delivery' AND t.completed = 0
                ORDER BY rl.id ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]


def mark_browser_notifications_delivered(
    log_ids: list[int], db_path: str = DEFAULT_DB_PATH
) -> None:
    """Mark reminder_logs as delivered once sent to the browser."""
    if not log_ids:
        return
    init_db(db_path)
    placeholders = ",".join("?" for _ in log_ids)
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                f"UPDATE reminder_logs SET status = 'delivered' WHERE id IN ({placeholders})",
                [int(i) for i in log_ids],
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def snooze_task_reminder(
    task_id: int,
    minutes: int = 15,
    tz_name: str | None = None,
    request_id: str | None = None,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Snooze a task's reminder by N minutes."""
    init_db(db_path)
    settings = get_settings(user_id=user_id, db_path=db_path)
    active_tz = tz_name or settings.get("timezone", DEFAULT_TIMEZONE)
    now = now_in_tz(active_tz)
    snooze_until = (now + timedelta(minutes=int(minutes))).isoformat()

    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            if user_id is not None:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE id = ? AND user_id = ?",
                    (int(task_id), int(user_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE id = ?", (int(task_id),)
                ).fetchone()
            if not row:
                conn.execute("ROLLBACK;")
                return {"found": False, "updated": False, "task": None}

            conn.execute(
                """
                UPDATE tasks
                SET snoozed_until = ?, reminder_status = 'snoozed', updated_at = ?
                WHERE id = ?
                """,
                (snooze_until, _utc_now(), int(task_id)),
            )
            conn.execute(
                "UPDATE reminder_logs SET status = 'snoozed' WHERE task_id = ? AND status = 'pending_delivery'",
                (int(task_id),),
            )
            if request_id:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO processed_requests
                    (request_id, intent, task_id, response, created_at)
                    VALUES (?, 'SNOOZE', ?, ?, ?)
                    """,
                    (
                        str(request_id),
                        int(task_id),
                        f"Task {task_id} snoozed for {minutes} minutes.",
                        _utc_now(),
                    ),
                )
            updated_row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (int(task_id),)
            ).fetchone()
            conn.execute("COMMIT;")
            return {
                "found": True,
                "updated": True,
                "snoozed_until": snooze_until,
                "task": _row_to_task(updated_row),
            }
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def complete_task_db(
    task_id: int,
    request_id: str | None = None,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Mark a task as completed and stop all future reminders inside a safe transaction."""
    init_db(db_path)
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            if user_id is not None:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE id = ? AND user_id = ?",
                    (int(task_id), int(user_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE id = ?", (int(task_id),)
                ).fetchone()
            if not row:
                conn.execute("ROLLBACK;")
                return {"found": False, "updated": False, "task": None}

            conn.execute(
                """
                UPDATE tasks
                SET completed = 1, reminder_status = 'stopped', snoozed_until = '', updated_at = ?
                WHERE id = ?
                """,
                (now, int(task_id)),
            )
            conn.execute(
                "UPDATE reminder_logs SET status = 'dismissed' WHERE task_id = ? AND status = 'pending_delivery'",
                (int(task_id),),
            )
            updated_row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (int(task_id),)
            ).fetchone()
            task_dict = _row_to_task(updated_row)
            if request_id:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO processed_requests
                    (request_id, intent, task_id, response, created_at)
                    VALUES (?, 'UPDATE', ?, ?, ?)
                    """,
                    (
                        str(request_id),
                        int(task_id),
                        f"Task {task_id} marked as completed.",
                        now,
                    ),
                )
            conn.execute("COMMIT;")
            return {"found": True, "updated": True, "task": task_dict}
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def update_task_db(
    task_id: int,
    title: str | None = None,
    description: str | None = None,
    deadline: str | None = None,
    due_date: str | None = None,
    due_time: str | None = None,
    priority: str | None = None,
    completed: bool | None = None,
    tz_name: str | None = None,
    request_id: str | None = None,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Update fields of an existing task inside a safe transaction."""
    init_db(db_path)
    settings = get_settings(user_id=user_id, db_path=db_path)
    active_tz = tz_name or settings.get("timezone", DEFAULT_TIMEZONE)
    now = _utc_now()

    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            if user_id is not None:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE id = ? AND user_id = ?",
                    (int(task_id), int(user_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE id = ?", (int(task_id),)
                ).fetchone()
            if not row:
                conn.execute("ROLLBACK;")
                return {"found": False, "updated": False, "task": None}

            updates: list[str] = ["updated_at = ?"]
            params: list[Any] = [now]

            if title is not None and title.strip():
                updates.append("title = ?")
                params.append(title.strip())
            if description is not None:
                updates.append("description = ?")
                params.append(description.strip())

            new_due_date = due_date.strip() if due_date is not None else row["due_date"]
            new_due_time = due_time.strip() if due_time is not None else row["due_time"]
            if due_date is not None:
                updates.append("due_date = ?")
                params.append(new_due_date)
            if due_time is not None:
                updates.append("due_time = ?")
                params.append(new_due_time)

            if deadline is not None:
                updates.append("deadline = ?")
                params.append(deadline.strip())
            elif due_date is not None or due_time is not None:
                computed_deadline = (
                    f"{new_due_date} {new_due_time}".strip()
                    if new_due_date
                    else new_due_time
                )
                updates.append("deadline = ?")
                params.append(computed_deadline)

            if due_date is not None or due_time is not None:
                due_at = _compute_due_at(new_due_date, new_due_time, tz_name=active_tz)
                updates.append("due_at = ?")
                params.append(due_at)
                updates.append("reminder_at = ?")
                params.append(due_at)
                if due_at:
                    updates.append("reminder_status = ?")
                    params.append("scheduled")

            if priority is not None and priority.strip().lower() in {"low", "medium", "high"}:
                updates.append("priority = ?")
                params.append(priority.strip().lower())

            if completed is not None:
                updates.append("completed = ?")
                params.append(1 if completed else 0)
                if completed:
                    updates.append("reminder_status = ?")
                    params.append("stopped")

            params.append(int(task_id))
            conn.execute(
                f"UPDATE tasks SET {', '.join(updates)} WHERE id = ?", params
            )
            updated_row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (int(task_id),)
            ).fetchone()
            task_dict = _row_to_task(updated_row)
            if request_id:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO processed_requests
                    (request_id, intent, task_id, response, created_at)
                    VALUES (?, 'UPDATE', ?, ?, ?)
                    """,
                    (str(request_id), int(task_id), f"Task {task_id} updated.", now),
                )
            conn.execute("COMMIT;")
            return {"found": True, "updated": True, "task": task_dict}
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def delete_task_db(
    task_id: int,
    request_id: str | None = None,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Delete a task by ID and clear pending reminder logs inside a safe transaction."""
    init_db(db_path)
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            if user_id is not None:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE id = ? AND user_id = ?",
                    (int(task_id), int(user_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE id = ?", (int(task_id),)
                ).fetchone()
            if not row:
                conn.execute("ROLLBACK;")
                return {"found": False, "deleted": False, "task": None}

            task_dict = _row_to_task(row)
            conn.execute("DELETE FROM reminder_logs WHERE task_id = ?", (int(task_id),))
            conn.execute("DELETE FROM tasks WHERE id = ?", (int(task_id),))
            if request_id:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO processed_requests
                    (request_id, intent, task_id, response, created_at)
                    VALUES (?, 'DELETE', ?, ?, ?)
                    """,
                    (str(request_id), int(task_id), f"Task {task_id} deleted.", now),
                )
            conn.execute("COMMIT;")
            return {"found": True, "deleted": True, "task": task_dict}
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def delete_all_tasks_db(
    completed: bool,
    user_id: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """Delete all active (completed=False) or completed (completed=True) tasks for a user."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            flag = 1 if completed else 0
            if user_id is not None:
                conn.execute(
                    "DELETE FROM reminder_logs WHERE task_id IN (SELECT id FROM tasks WHERE completed = ? AND user_id = ?)",
                    (flag, int(user_id)),
                )
                cursor = conn.execute(
                    "DELETE FROM tasks WHERE completed = ? AND user_id = ?",
                    (flag, int(user_id)),
                )
            else:
                conn.execute(
                    "DELETE FROM reminder_logs WHERE task_id IN (SELECT id FROM tasks WHERE completed = ?)",
                    (flag,),
                )
                cursor = conn.execute(
                    "DELETE FROM tasks WHERE completed = ?", (flag,)
                )
            deleted_count = cursor.rowcount
            conn.execute("COMMIT;")
            return int(deleted_count)
        except Exception:
            conn.execute("ROLLBACK;")
            raise


def get_task_counts(
    user_id: int | None = None, db_path: str = DEFAULT_DB_PATH
) -> dict[str, int]:
    """Return accurate pending, completed, and total task counts."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if user_id is not None:
            pending = conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE completed = 0 AND user_id = ?",
                (int(user_id),),
            ).fetchone()[0]
            completed = conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE completed = 1 AND user_id = ?",
                (int(user_id),),
            ).fetchone()[0]
        else:
            pending = conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE completed = 0"
            ).fetchone()[0]
            completed = conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE completed = 1"
            ).fetchone()[0]
        return {
            "pending": int(pending),
            "completed": int(completed),
            "total": int(pending) + int(completed),
        }
