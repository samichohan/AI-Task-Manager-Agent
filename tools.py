"""Task management tools backed by SQLite with request-level idempotency."""

from __future__ import annotations

import contextvars
import uuid
from typing import Any

from langchain.tools import tool

from database import (
    DEFAULT_DB_PATH,
    complete_task_db,
    create_task,
    delete_task_db,
    find_task_by_query,
    get_task_by_id,
    get_tasks,
    update_task_db,
)

_request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_request_id", default=None
)
_turn_mutated_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "turn_mutated", default=False
)
_db_path_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_db_path", default=DEFAULT_DB_PATH
)
_user_id_var: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "current_user_id", default=None
)


def set_request_context(
    request_id: str | None,
    db_path: str = DEFAULT_DB_PATH,
    user_id: int | None = None,
) -> tuple[contextvars.Token, contextvars.Token, contextvars.Token, contextvars.Token]:
    """Bind request_id, turn mutation flag, db_path, and user_id for the current execution."""
    t1 = _request_id_var.set(request_id)
    t2 = _turn_mutated_var.set(False)
    t3 = _db_path_var.set(db_path)
    t4 = _user_id_var.set(user_id)
    return t1, t2, t3, t4


def reset_request_context(
    tokens: tuple[contextvars.Token, contextvars.Token, contextvars.Token, contextvars.Token],
) -> None:
    """Restore previous request context."""
    t1, t2, t3, t4 = tokens
    _request_id_var.reset(t1)
    _turn_mutated_var.reset(t2)
    _db_path_var.reset(t3)
    _user_id_var.reset(t4)


def format_task_line(t: dict[str, Any]) -> str:
    """Format a single task dict into a readable line."""
    status = "Done" if t.get("completed") else "Pending"
    date_part = ""
    if t.get("due_date"):
        date_part = f" (Due: {t['due_date']} {t.get('due_time', '')})".replace(" )", ")")
    elif t.get("deadline"):
        date_part = f" (Deadline: {t['deadline']})"
    prio = t.get("priority", "medium")
    prio_part = f" [{prio.upper()}]" if prio and prio != "medium" else ""
    desc_part = f" — {t['description']}" if t.get("description") else ""
    return f"{t['task']}{date_part}{prio_part}{desc_part} [{status}] (ID: {t['id']})"


def create_task_action(
    task_description: str,
    description: str = "",
    deadline: str = "",
    due_date: str = "",
    due_time: str = "",
    priority: str = "medium",
    reminder_at: str = "",
    request_id: str | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Deterministic task creation with turn-level and DB-level idempotency."""
    active_req_id = request_id or _request_id_var.get() or str(uuid.uuid4())
    active_db = db_path or _db_path_var.get()

    result = create_task(
        title=task_description,
        description=description,
        deadline=deadline,
        due_date=due_date,
        due_time=due_time,
        priority=priority,
        reminder_at=reminder_at,
        request_id=active_req_id,
        user_id=_user_id_var.get(),
        db_path=active_db,
    )
    _turn_mutated_var.set(True)
    return result


@tool
def add_task(task_description: str, request_id: str | None = None) -> str:
    """Create a single new task in the database."""
    if _turn_mutated_var.get():
        return "A task mutation has already been committed for this request. Do not call add_task again."

    active_req_id = _request_id_var.get() or request_id or str(uuid.uuid4())
    try:
        res = create_task_action(
            task_description=task_description,
            request_id=active_req_id,
        )
        task = res.get("task")
        if res.get("duplicate"):
            if task:
                return f"Task already exists for this request: '{task['task']}' (ID: {task['id']})"
            return f"Request {active_req_id} was already processed."
        return (
            f"Task added successfully: '{task['task']}' "
            f"(ID: {task['id']}, Request ID: {res['request_id']})"
        )
    except Exception as exc:
        return f"Failed to add task: {exc}"


@tool
def view_tasks(query: str = "") -> str:
    """View active/pending tasks, optionally filtered by keyword or deadline."""
    active_db = _db_path_var.get()
    q = (query or "").strip()
    deadline_filter = q if q.lower() in {"today", "tomorrow"} else None
    search = None if deadline_filter or q.lower() in {"", "all", "active", "pending"} else q

    tasks = get_tasks(
        completed=False,
        deadline_filter=deadline_filter,
        search=search,
        user_id=_user_id_var.get(),
        db_path=active_db,
    )
    if not tasks:
        return "No active tasks found. Your task list is empty."
    lines = ["Here are your active tasks:"]
    lines.extend(format_task_line(t) for t in tasks)
    return "\n".join(lines)


@tool
def complete_task(task_id: str) -> str:
    """Mark a task as completed by its numeric ID."""
    if _turn_mutated_var.get():
        return "A task mutation has already been committed for this request."

    active_db = _db_path_var.get()
    active_req_id = _request_id_var.get()
    try:
        numeric_id = int(str(task_id).strip())
    except ValueError:
        return "Please provide a valid numeric task ID."

    res = complete_task_db(
        numeric_id,
        request_id=active_req_id,
        user_id=_user_id_var.get(),
        db_path=active_db,
    )
    if not res["found"]:
        return f"Task ID {numeric_id} not found."
    _turn_mutated_var.set(True)
    task = res["task"]
    return f"Task ID {numeric_id} marked as completed: '{task['task']}'"


@tool
def update_task(
    task_id: int | str,
    title: str | None = None,
    description: str | None = None,
    deadline: str | None = None,
) -> str:
    """Update an existing task's title, description, or deadline by ID."""
    if _turn_mutated_var.get():
        return "A task mutation has already been committed for this request."

    active_db = _db_path_var.get()
    active_req_id = _request_id_var.get()
    try:
        numeric_id = int(str(task_id).strip())
    except ValueError:
        found = find_task_by_query(
            str(task_id),
            completed=False,
            user_id=_user_id_var.get(),
            db_path=active_db,
        )
        if not found:
            return f"Could not find task matching '{task_id}'."
        numeric_id = found["id"]

    res = update_task_db(
        numeric_id,
        title=title,
        description=description,
        deadline=deadline,
        request_id=active_req_id,
        user_id=_user_id_var.get(),
        db_path=active_db,
    )
    if not res["found"]:
        return f"Task ID {numeric_id} not found."
    _turn_mutated_var.set(True)
    return f"Updated task {numeric_id}: {format_task_line(res['task'])}"


@tool
def delete_task(task_id: str) -> str:
    """Delete a task by its numeric ID."""
    if _turn_mutated_var.get():
        return "A task mutation has already been committed for this request."

    active_db = _db_path_var.get()
    active_req_id = _request_id_var.get()
    try:
        numeric_id = int(str(task_id).strip())
    except ValueError:
        return "Please provide a valid numeric task ID."

    res = delete_task_db(
        numeric_id,
        request_id=active_req_id,
        user_id=_user_id_var.get(),
        db_path=active_db,
    )
    if not res["found"]:
        return f"Task ID {numeric_id} not found."
    _turn_mutated_var.set(True)
    return f"Deleted task ID {numeric_id}: '{res['task']['task']}'"


@tool
def view_completed_tasks(query: str = "") -> str:
    """View completed tasks history."""
    active_db = _db_path_var.get()
    completed = get_tasks(
        completed=True, user_id=_user_id_var.get(), db_path=active_db
    )
    if not completed:
        return "No completed tasks yet."
    lines = ["Here are your completed tasks:"]
    lines.extend(format_task_line(t) for t in completed)
    return "\n".join(lines)


def load_tasks(db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    return get_tasks(completed=False, db_path=db_path)


def load_completed_tasks(db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    return get_tasks(completed=True, db_path=db_path)


__all__ = [
    "add_task",
    "view_tasks",
    "complete_task",
    "update_task",
    "delete_task",
    "view_completed_tasks",
    "create_task_action",
    "format_task_line",
    "get_task_by_id",
    "set_request_context",
    "reset_request_context",
    "load_tasks",
    "load_completed_tasks",
]
