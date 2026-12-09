"""Fast, idempotent voice-ready task management agent powered by Groq and SQLite."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timedelta
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from database import (
    DEFAULT_DB_PATH,
    DEFAULT_TIMEZONE,
    complete_task_db,
    create_task,
    delete_task_db,
    get_overdue_tasks,
    get_processed_request,
    get_settings,
    get_task_by_id,
    get_task_counts,
    get_tasks,
    get_tz,
    now_in_tz,
    record_processed_request,
    search_tasks,
    snooze_task_reminder,
    update_task_db,
)
from tools import (
    add_task,
    complete_task,
    delete_task,
    format_task_line,
    reset_request_context,
    set_request_context,
    update_task,
    view_completed_tasks,
    view_tasks,
)

_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(dotenv_path=_ENV_PATH)

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

_NOISE_TOKENS = {
    "",
    ".",
    "..",
    "...",
    "um",
    "uh",
    "hmm",
    "hm",
    "ah",
    "er",
    "oh",
    "ok",
}

_CONFIRM_WORDS = {"yes", "yeah", "yep", "confirm", "delete it", "do it", "proceed", "haan", "yes confirm"}
_CANCEL_WORDS = {"no", "nope", "cancel", "stop", "never mind", "nevermind", "nahi", "dont", "don't"}


def _resolve_groq_api_key() -> str:
    """Resolve GROQ_API_KEY from env, project .env, or Streamlit secrets."""
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if key:
        return key

    if os.path.exists(_ENV_PATH):
        load_dotenv(dotenv_path=_ENV_PATH, override=True)
        key = (os.getenv("GROQ_API_KEY") or "").strip()
        if key:
            return key

    try:
        import streamlit as st

        secret_key = st.secrets.get("GROQ_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass

    return ""


def _build_system_prompt(now_local: datetime, tz_name: str) -> str:
    today_str = now_local.strftime("%Y-%m-%d")
    tomorrow_str = (now_local + timedelta(days=1)).strftime("%Y-%m-%d")
    time_str = now_local.strftime("%H:%M")
    weekday_str = now_local.strftime("%A")

    return f"""You are the intent router and conversational assistant for ProductivityPal, a voice-controlled AI Task Manager.
Current local date/time in {tz_name}: {today_str} ({weekday_str}) {time_str}.
Today is {today_str}. Tomorrow is {tomorrow_str}.

CRITICAL RULES:
1. ONLY inspect the LATEST user message for actions. Chat history is read-only context; NEVER re-execute old requests from history.
2. Intents:
   - "CREATE": User explicitly asks to add/create a new task or reminder with a specific task description.
   - "READ_ACTIVE": User asks to see/show/list current, active, pending, or today's/tomorrow's tasks.
   - "READ_COMPLETED": User asks to see completed/done/finished tasks.
   - "READ_OVERDUE": User asks to see or read overdue tasks.
   - "READ_COUNT": User asks how many tasks are pending/completed/total (e.g., "How many tasks are pending?").
   - "READ_ALL": User asks to see all tasks (both active and completed).
   - "COMPLETE": User asks to mark a task complete/done (e.g., "Complete my Python learning task", "Mark it completed").
   - "UPDATE": User asks to change/edit a task's title, description, due date, due time, or priority (e.g., "Update my AI project deadline to tomorrow").
   - "DELETE": User asks to delete/remove a task (e.g., "Delete my meeting task", "Delete task 3").
   - "SNOOZE": User asks to snooze/postpone a reminder (e.g., "Remind me again in 30 minutes", "Snooze this task", "Snooze for 1 hour").
   - "CLARIFY": User wants to add/update/delete a task but didn't specify what task.
   - "CONVERSATION": Greetings, thanks, general chat, or questions not asking to manage tasks.
3. NEVER classify a READ, COMPLETE, UPDATE, DELETE, SNOOZE, or CONVERSATION message as CREATE.
4. NEVER suggest or execute OS commands or launch applications.
5. For CREATE or UPDATE, resolve relative dates/times using Today={today_str}, Tomorrow={tomorrow_str}:
   - due_date in YYYY-MM-DD format (or "" if no date mentioned)
   - due_time in 24-hour HH:MM format (e.g. "10 AM" -> "10:00", "5:30 PM" -> "17:30", or "" if not mentioned)
   - priority in "low", "medium", or "high" (default "medium")
   - reminder_time in HH:MM format if user specifies a reminder time, else ""
6. Respond with ONLY a single valid JSON object (no markdown, no extra text):
{{
  "intent": "CREATE|READ_ACTIVE|READ_COMPLETED|READ_OVERDUE|READ_COUNT|READ_ALL|COMPLETE|UPDATE|DELETE|SNOOZE|CLARIFY|CONVERSATION",
  "task_title": "short clean task title for CREATE or new title for UPDATE, else empty string",
  "task_description": "optional details, else empty string",
  "due_date": "YYYY-MM-DD or empty string",
  "due_time": "HH:MM or empty string",
  "priority": "low|medium|high",
  "reminder_time": "HH:MM or empty string",
  "task_id": null or integer task ID if explicitly given,
  "target_query": "keyword/title to match an existing task when task_id is not given (use 'IT' if user says 'it' or 'this task'), else empty string",
  "deadline_filter": "YYYY-MM-DD or 'today' or 'tomorrow' for READ_ACTIVE if filtered by date, else empty string",
  "snooze_minutes": 15 or 30 or 60 (for SNOOZE, default 15),
  "reply": "helpful natural response for CONVERSATION or CLARIFY, else empty string"
}}"""


def _extract_json(text: str) -> dict[str, Any]:
    """Extract a JSON object from LLM output."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from model response: {cleaned[:200]}")


def _is_noise_or_empty(text: str) -> bool:
    """Return True if transcript is empty or background-noise filler."""
    cleaned = re.sub(r"[^\w\s]", "", (text or "").strip().lower())
    if not cleaned or len(cleaned) < 2:
        return True
    return cleaned in _NOISE_TOKENS


def _sanitize_intent(user_text: str, data: dict[str, Any]) -> dict[str, Any]:
    """Apply deterministic safety checks so read/update/delete/chat never misroute to CREATE."""
    lower = user_text.strip().lower()
    intent = str(data.get("intent", "CONVERSATION")).upper().strip()

    valid_intents = {
        "CREATE",
        "READ_ACTIVE",
        "READ_COMPLETED",
        "READ_OVERDUE",
        "READ_COUNT",
        "READ_ALL",
        "COMPLETE",
        "UPDATE",
        "DELETE",
        "SNOOZE",
        "CLARIFY",
        "CONVERSATION",
    }
    if intent not in valid_intents:
        intent = "CONVERSATION"

    if intent == "CREATE":
        if "overdue" in lower and any(w in lower for w in ("show", "read", "what", "list")):
            intent = "READ_OVERDUE"
        elif re.match(r"^(how many|count)\b", lower) and "task" in lower:
            intent = "READ_COUNT"
        elif re.match(r"^(show|list|view|get|what|which|read)\b", lower) and "task" in lower:
            intent = "READ_COMPLETED" if "completed" in lower or "done" in lower else "READ_ACTIVE"
        elif re.match(r"^(delete|remove)\b", lower):
            intent = "DELETE"
        elif re.match(r"^(mark|complete|finish)\b", lower):
            intent = "COMPLETE"
        elif re.match(r"^(update|change|edit|reschedule)\b", lower):
            intent = "UPDATE"
        elif re.match(r"^(snooze|remind me again)\b", lower):
            intent = "SNOOZE"

    data["intent"] = intent
    return data


def _format_history(chat_history: list[dict[str, Any]] | None) -> str:
    if not chat_history:
        return "None"
    recent = chat_history[-4:]
    lines = []
    for msg in recent:
        role = msg.get("role", "user")
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content[:200]}")
    return "\n".join(lines) if lines else "None"


def _compute_reminder_at(
    due_date: str, reminder_time: str, due_time: str, tz_name: str
) -> str:
    """Compute ISO reminder_at from due_date and reminder_time/due_time."""
    if not due_date:
        return ""
    target_time = reminder_time or due_time or "09:00"
    try:
        d = datetime.strptime(due_date, "%Y-%m-%d").date()
        t = datetime.strptime(target_time, "%H:%M").time()
        return datetime.combine(d, t, tzinfo=get_tz(tz_name)).isoformat()
    except ValueError:
        return ""


def _format_ai_error(exc: Exception) -> str:
    """Return a clear, user-friendly explanation for Groq/LLM failures."""
    msg = str(exc)
    low = msg.lower()
    if "429" in low or "rate limit" in low or "rate_limit" in low:
        return "Groq rate limit reached. Please wait a moment or use Quick Add Task (No AI Required)."
    if "token" in low and ("limit" in low or "exceed" in low or "too large" in low):
        return "Groq token limit exceeded. Try a shorter message or use Quick Add Task."
    if "quota" in low or "insufficient" in low:
        return "Groq API quota reached. You can still manage tasks with Quick Add Task."
    if "api_key" in low or "groq_api_key" in low or "401" in low or "unauthorized" in low:
        return "Groq API key is missing or invalid. Check .env or enter it in the sidebar."
    return f"AI model temporarily unavailable ({type(exc).__name__})."


def _deterministic_fallback_parse(
    user_input: str, tz_name: str
) -> dict[str, Any] | None:
    """Parse clear task commands deterministically when the LLM is unavailable."""
    text = (user_input or "").strip()
    low = text.lower()
    now_local = now_in_tz(tz_name)
    today_str = now_local.strftime("%Y-%m-%d")
    tomorrow_str = (now_local + timedelta(days=1)).strftime("%Y-%m-%d")

    due_date = ""
    if "tomorrow" in low:
        due_date = tomorrow_str
    elif "today" in low:
        due_date = today_str

    if re.match(r"^(how many|count)\b", low) and "task" in low:
        return {"intent": "READ_COUNT"}

    if "overdue" in low and any(w in low for w in ("show", "read", "list", "what")):
        return {"intent": "READ_OVERDUE"}

    if re.match(r"^(show|list|view|get|what)\b", low) and "task" in low:
        if "completed" in low or "done" in low:
            return {"intent": "READ_COMPLETED"}
        return {
            "intent": "READ_ACTIVE",
            "deadline_filter": "tomorrow" if "tomorrow" in low else ("today" if "today" in low else ""),
        }

    m_create = re.match(
        r"^(?:please\s+)?(?:add|create|make|remind me to)\s+(?:a\s+|one\s+)?(?:task\s+(?:to|for)\s+)?(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_create:
        raw_title = m_create.group(1).strip().rstrip(".")
        clean_title = re.sub(r"\b(?:today|tomorrow)\b", "", raw_title, flags=re.IGNORECASE).strip(" ,.-")
        if not clean_title:
            clean_title = raw_title
        return {
            "intent": "CREATE",
            "task_title": clean_title,
            "task_description": "",
            "due_date": due_date,
            "due_time": "",
            "priority": "medium",
            "reminder_time": "",
        }

    m_complete = re.match(
        r"^(?:complete|mark|finish)\s+(?:my\s+|the\s+)?(.+?)(?:\s+as\s+(?:completed|done))?$",
        text,
        re.IGNORECASE,
    )
    if m_complete:
        target = m_complete.group(1).strip()
        m_id = re.search(r"\btask\s+#?(\d+)\b", target, re.IGNORECASE)
        return {
            "intent": "COMPLETE",
            "task_id": int(m_id.group(1)) if m_id else None,
            "target_query": "" if m_id else target,
        }

    m_delete = re.match(
        r"^(?:delete|remove)\s+(?:my\s+|the\s+)?(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_delete:
        target = m_delete.group(1).strip()
        m_id = re.search(r"\btask\s+#?(\d+)\b", target, re.IGNORECASE)
        return {
            "intent": "DELETE",
            "task_id": int(m_id.group(1)) if m_id else None,
            "target_query": "" if m_id else target,
        }

    if re.match(r"^(?:snooze|remind me again)\b", low):
        mins = 30 if "30" in low else (60 if "60" in low or "hour" in low else 15)
        return {
            "intent": "SNOOZE",
            "target_query": "IT",
            "snooze_minutes": mins,
        }

    return None


class TaskAgentExecutor:
    """Idempotent voice-ready task agent with 1-call routing, NL resolution, and confirmations."""

    def __init__(
        self,
        llm: Any | None = None,
        db_path: str = DEFAULT_DB_PATH,
    ) -> None:
        self._llm = llm
        self.db_path = db_path
        self.tools = [
            add_task,
            view_tasks,
            complete_task,
            update_task,
            delete_task,
            view_completed_tasks,
        ]
        self._lock = threading.Lock()
        self._in_flight: set[str] = set()

    @property
    def llm(self) -> Any:
        if self._llm is None:
            api_key = _resolve_groq_api_key()
            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY is not set. Add GROQ_API_KEY=your_key to "
                    f"{_ENV_PATH} or enter it in the sidebar."
                )
            self._llm = ChatGroq(
                model=MODEL_NAME,
                temperature=0.0,
                api_key=api_key,
                max_retries=1,
            )
        return self._llm

    def _classify_intent(
        self,
        user_input: str,
        chat_history: list[dict[str, Any]] | None,
        tz_name: str,
    ) -> dict[str, Any]:
        now_local = now_in_tz(tz_name)
        sys_prompt = _build_system_prompt(now_local, tz_name)
        history_text = _format_history(chat_history)
        human_msg = (
            f"Read-only recent history (DO NOT execute):\n{history_text}\n\n"
            f"LATEST user message to process:\n{user_input}"
        )
        response = self.llm.invoke(
            [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=human_msg),
            ]
        )
        raw_text = response.content if hasattr(response, "content") else str(response)
        parsed = _extract_json(raw_text)
        return _sanitize_intent(user_input, parsed)

    def _resolve_tasks_for_action(
        self,
        decision: dict[str, Any],
        user_input: str,
        completed: bool | None,
        active_reminder_task_id: int | None,
        user_id: int | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        """Resolve matching tasks without requiring task IDs."""
        raw_id = decision.get("task_id")
        if raw_id is not None:
            try:
                t = get_task_by_id(int(raw_id), user_id=user_id, db_path=self.db_path)
                return ([t] if t else []), f"task {raw_id}"
            except (TypeError, ValueError):
                pass

        m = re.search(r"\btask\s+#?(\d+)\b", user_input, re.IGNORECASE)
        if m:
            tid = int(m.group(1))
            t = get_task_by_id(tid, user_id=user_id, db_path=self.db_path)
            return ([t] if t else []), f"task {tid}"

        target_query = str(decision.get("target_query") or "").strip()
        if (
            target_query.upper() == "IT"
            or re.search(r"\b(it|this task|this reminder|this)\b", user_input.lower())
        ) and active_reminder_task_id is not None:
            t = get_task_by_id(
                int(active_reminder_task_id), user_id=user_id, db_path=self.db_path
            )
            if t:
                return [t], t["title"]

        if target_query and target_query.upper() != "IT":
            matches = search_tasks(
                query=target_query,
                completed=completed,
                user_id=user_id,
                db_path=self.db_path,
            )
            return matches, target_query

        return [], ""

    def _format_disambiguation(self, matches: list[dict[str, Any]], action_label: str) -> str:
        options = []
        for idx, t in enumerate(matches[:5], start=1):
            date_info = t.get("due_date") or t.get("deadline") or "no due date"
            options.append(f"{idx}. {t['title']} ({date_info})")
        joined = "\n".join(options)
        return (
            f"I found {len(matches)} matching tasks to {action_label}. "
            f"Which one did you mean?\n{joined}"
        )

    def _handle_pending_confirmation(
        self,
        user_input: str,
        pending_action: dict[str, Any],
        request_id: str,
        user_id: int | None = None,
    ) -> dict[str, Any] | None:
        cleaned = re.sub(r"[^\w\s]", "", user_input.strip().lower())
        if cleaned in _CANCEL_WORDS or "cancel" in cleaned or "don't" in cleaned:
            return {
                "output": "Okay, I cancelled that action. No tasks were deleted.",
                "request_id": request_id,
                "duplicate": False,
                "intent": "CANCELLED",
                "task_id": None,
                "pending_action": None,
                "pending_disambiguation": None,
            }

        if cleaned in _CONFIRM_WORDS or any(w in cleaned for w in ("confirm", "yes delete", "yes")):
            if pending_action.get("type") == "DELETE":
                tid = int(pending_action["task_id"])
                res = delete_task_db(
                    tid, request_id=request_id, user_id=user_id, db_path=self.db_path
                )
                if not res["found"]:
                    msg = f"Task '{pending_action.get('title', tid)}' was not found."
                else:
                    msg = f"🗑️ Deleted task '{res['task']['title']}'."
                return {
                    "output": msg,
                    "request_id": request_id,
                    "duplicate": False,
                    "intent": "DELETE",
                    "task_id": tid,
                    "pending_action": None,
                    "pending_disambiguation": None,
                }
        return None

    def _handle_pending_disambiguation(
        self,
        user_input: str,
        pending_disambig: dict[str, Any],
        request_id: str,
        tz_name: str,
        user_id: int | None = None,
    ) -> dict[str, Any] | None:
        cleaned = user_input.strip().lower()
        if cleaned in _CANCEL_WORDS:
            return {
                "output": "Okay, cancelled.",
                "request_id": request_id,
                "duplicate": False,
                "intent": "CANCELLED",
                "task_id": None,
                "pending_action": None,
                "pending_disambiguation": None,
            }

        candidates: list[dict[str, Any]] = pending_disambig.get("candidates", [])
        chosen: dict[str, Any] | None = None

        # Match by ordinal ("1", "first", "2", "second")
        ord_map = {"1": 0, "first": 0, "2": 1, "second": 1, "3": 2, "third": 2, "4": 3, "5": 4}
        for key, idx in ord_map.items():
            if re.search(rf"\b{key}\b", cleaned) and idx < len(candidates):
                chosen = candidates[idx]
                break

        # Match by title or date substring
        if chosen is None:
            for c in candidates:
                title_low = str(c.get("title", "")).lower()
                date_low = str(c.get("due_date", "") or c.get("deadline", "")).lower()
                if (title_low and title_low in cleaned) or (date_low and date_low in cleaned):
                    chosen = c
                    break
                # Token overlap
                tokens = [tok for tok in cleaned.split() if len(tok) > 2]
                if tokens and any(tok in f"{title_low} {date_low}" for tok in tokens):
                    chosen = c
                    break

        if chosen is None:
            return None

        action = pending_disambig.get("action", "COMPLETE")
        tid = int(chosen["id"])

        if action == "DELETE":
            return {
                "output": (
                    f"Are you sure you want to delete '{chosen['title']}'? "
                    "Please confirm by saying 'yes, confirm delete'."
                ),
                "request_id": request_id,
                "duplicate": False,
                "intent": "CONFIRM_DELETE",
                "task_id": tid,
                "pending_action": {"type": "DELETE", "task_id": tid, "title": chosen["title"]},
                "pending_disambiguation": None,
            }

        if action == "COMPLETE":
            res = complete_task_db(
                tid, request_id=request_id, user_id=user_id, db_path=self.db_path
            )
            if not res["found"]:
                return {
                    "output": "That task was not found.",
                    "request_id": request_id,
                    "duplicate": False,
                    "intent": "COMPLETE",
                    "task_id": None,
                    "pending_action": None,
                    "pending_disambiguation": None,
                }
            msg = f"✅ Your task '{res['task']['title']}' has been marked as completed."
            return {
                "output": msg,
                "request_id": request_id,
                "duplicate": False,
                "intent": "COMPLETE",
                "task_id": tid,
                "pending_action": None,
                "pending_disambiguation": None,
            }

        if action == "SNOOZE":
            mins = int(pending_disambig.get("snooze_minutes", 15))
            snooze_task_reminder(
                tid,
                minutes=mins,
                tz_name=tz_name,
                request_id=request_id,
                user_id=user_id,
                db_path=self.db_path,
            )
            return {
                "output": f"⏰ Snoozed '{chosen['title']}' for {mins} minutes.",
                "request_id": request_id,
                "duplicate": False,
                "intent": "SNOOZE",
                "task_id": tid,
                "pending_action": None,
                "pending_disambiguation": None,
            }

        if action == "UPDATE":
            upd = pending_disambig.get("updates", {})
            res = update_task_db(
                tid,
                title=upd.get("title"),
                description=upd.get("description"),
                due_date=upd.get("due_date"),
                due_time=upd.get("due_time"),
                priority=upd.get("priority"),
                tz_name=tz_name,
                request_id=request_id,
                user_id=user_id,
                db_path=self.db_path,
            )
            return {
                "output": f"✅ Updated '{res['task']['title']}'.",
                "request_id": request_id,
                "duplicate": False,
                "intent": "UPDATE",
                "task_id": tid,
                "pending_action": None,
                "pending_disambiguation": None,
            }

        return None

    def _execute_decision(
        self,
        decision: dict[str, Any],
        user_input: str,
        request_id: str,
        tz_name: str,
        active_reminder_task_id: int | None,
        user_id: int | None = None,
    ) -> dict[str, Any]:
        intent = decision["intent"]

        if intent == "CREATE":
            title = str(decision.get("task_title") or "").strip()
            description = str(decision.get("task_description") or "").strip()
            due_date = str(decision.get("due_date") or "").strip()
            due_time = str(decision.get("due_time") or "").strip()
            priority = str(decision.get("priority") or "medium").strip().lower()
            reminder_time = str(decision.get("reminder_time") or "").strip()

            if not title:
                return {
                    "output": "What task would you like me to add? Please say the task title.",
                    "intent": "CLARIFY",
                    "task_id": None,
                }

            reminder_at = _compute_reminder_at(due_date, reminder_time, due_time, tz_name)
            res = create_task(
                title=title,
                description=description,
                due_date=due_date,
                due_time=due_time,
                priority=priority,
                reminder_at=reminder_at,
                request_id=request_id,
                tz_name=tz_name,
                user_id=user_id,
                db_path=self.db_path,
            )
            task = res["task"]
            due_note = ""
            if task.get("due_date"):
                due_note = f" for {task['due_date']}" + (
                    f" at {task['due_time']}" if task.get("due_time") else ""
                )
            if res.get("duplicate"):
                return {
                    "output": f"Task already recorded: '{task['task']}'{due_note}.",
                    "intent": "CREATE",
                    "task_id": task["id"],
                }
            return {
                "output": f"✅ Task added: '{task['task']}'{due_note} (ID: {task['id']}).",
                "intent": "CREATE",
                "task_id": task["id"],
            }

        if intent == "READ_COUNT":
            counts = get_task_counts(user_id=user_id, db_path=self.db_path)
            pending = counts["pending"]
            word = "task is" if pending == 1 else "tasks are"
            return {
                "output": f"You have {pending} pending {word} active right now.",
                "intent": "READ_COUNT",
                "task_id": None,
            }

        if intent == "READ_OVERDUE":
            overdue = get_overdue_tasks(
                tz_name=tz_name, user_id=user_id, db_path=self.db_path
            )
            if not overdue:
                return {
                    "output": "You have no overdue tasks.",
                    "intent": "READ_OVERDUE",
                    "task_id": None,
                }
            lines = [f"You have {len(overdue)} overdue task(s):"] + [
                format_task_line(t) for t in overdue
            ]
            return {
                "output": "\n".join(lines),
                "intent": "READ_OVERDUE",
                "task_id": None,
            }

        if intent == "READ_ACTIVE":
            raw_filter = str(decision.get("deadline_filter") or "").strip()
            resolved_filter: str | None = None
            if raw_filter.lower() == "today":
                resolved_filter = now_in_tz(tz_name).strftime("%Y-%m-%d")
            elif raw_filter.lower() == "tomorrow":
                resolved_filter = (now_in_tz(tz_name) + timedelta(days=1)).strftime("%Y-%m-%d")
            elif raw_filter:
                resolved_filter = raw_filter

            tasks = get_tasks(
                completed=False,
                deadline_filter=resolved_filter,
                user_id=user_id,
                db_path=self.db_path,
            )
            if not tasks:
                if resolved_filter:
                    return {
                        "output": f"You have no pending tasks for {raw_filter}.",
                        "intent": "READ_ACTIVE",
                        "task_id": None,
                    }
                return {
                    "output": "You have no pending tasks right now.",
                    "intent": "READ_ACTIVE",
                    "task_id": None,
                }
            lines = [f"You have {len(tasks)} pending task(s):"] + [
                format_task_line(t) for t in tasks
            ]
            return {
                "output": "\n".join(lines),
                "intent": "READ_ACTIVE",
                "task_id": None,
            }

        if intent == "READ_COMPLETED":
            tasks = get_tasks(completed=True, user_id=user_id, db_path=self.db_path)
            if not tasks:
                return {
                    "output": "You have no completed tasks yet.",
                    "intent": "READ_COMPLETED",
                    "task_id": None,
                }
            lines = [f"Here are your {len(tasks)} completed task(s):"] + [
                format_task_line(t) for t in tasks
            ]
            return {
                "output": "\n".join(lines),
                "intent": "READ_COMPLETED",
                "task_id": None,
            }

        if intent == "READ_ALL":
            tasks = get_tasks(completed=None, user_id=user_id, db_path=self.db_path)
            if not tasks:
                return {
                    "output": "Your task list is empty.",
                    "intent": "READ_ALL",
                    "task_id": None,
                }
            lines = [f"Here are all {len(tasks)} task(s):"] + [
                format_task_line(t) for t in tasks
            ]
            return {
                "output": "\n".join(lines),
                "intent": "READ_ALL",
                "task_id": None,
            }

        if intent == "COMPLETE":
            matches, label = self._resolve_tasks_for_action(
                decision,
                user_input,
                completed=False,
                active_reminder_task_id=active_reminder_task_id,
                user_id=user_id,
            )
            if not matches:
                return {
                    "output": f"I couldn't find an active task matching '{label or user_input}'.",
                    "intent": "COMPLETE",
                    "task_id": None,
                }
            if len(matches) > 1:
                return {
                    "output": self._format_disambiguation(matches, "complete"),
                    "intent": "DISAMBIGUATE",
                    "task_id": None,
                    "pending_disambiguation": {
                        "action": "COMPLETE",
                        "candidates": [
                            {
                                "id": t["id"],
                                "title": t["title"],
                                "due_date": t.get("due_date", ""),
                                "deadline": t.get("deadline", ""),
                            }
                            for t in matches[:5]
                        ],
                    },
                }
            tid = int(matches[0]["id"])
            res = complete_task_db(
                tid, request_id=request_id, user_id=user_id, db_path=self.db_path
            )
            return {
                "output": f"✅ Your '{res['task']['title']}' task has been marked as completed.",
                "intent": "COMPLETE",
                "task_id": tid,
            }

        if intent == "UPDATE":
            matches, label = self._resolve_tasks_for_action(
                decision,
                user_input,
                completed=False,
                active_reminder_task_id=active_reminder_task_id,
                user_id=user_id,
            )
            if not matches:
                return {
                    "output": f"I couldn't find a task matching '{label or user_input}'.",
                    "intent": "UPDATE",
                    "task_id": None,
                }
            new_title = str(decision.get("task_title") or "").strip() or None
            new_desc = str(decision.get("task_description") or "").strip() or None
            new_due_date = str(decision.get("due_date") or "").strip() or None
            new_due_time = str(decision.get("due_time") or "").strip() or None
            new_prio = str(decision.get("priority") or "").strip().lower() or None

            if len(matches) > 1:
                return {
                    "output": self._format_disambiguation(matches, "update"),
                    "intent": "DISAMBIGUATE",
                    "task_id": None,
                    "pending_disambiguation": {
                        "action": "UPDATE",
                        "updates": {
                            "title": new_title,
                            "description": new_desc,
                            "due_date": new_due_date,
                            "due_time": new_due_time,
                            "priority": new_prio,
                        },
                        "candidates": [
                            {
                                "id": t["id"],
                                "title": t["title"],
                                "due_date": t.get("due_date", ""),
                                "deadline": t.get("deadline", ""),
                            }
                            for t in matches[:5]
                        ],
                    },
                }

            tid = int(matches[0]["id"])
            res = update_task_db(
                tid,
                title=new_title,
                description=new_desc,
                due_date=new_due_date,
                due_time=new_due_time,
                priority=new_prio,
                tz_name=tz_name,
                request_id=request_id,
                user_id=user_id,
                db_path=self.db_path,
            )
            return {
                "output": f"✅ Updated '{res['task']['title']}'.",
                "intent": "UPDATE",
                "task_id": tid,
            }

        if intent == "DELETE":
            matches, label = self._resolve_tasks_for_action(
                decision,
                user_input,
                completed=None,
                active_reminder_task_id=active_reminder_task_id,
                user_id=user_id,
            )
            if not matches:
                return {
                    "output": f"I couldn't find any task matching '{label or user_input}'.",
                    "intent": "DELETE",
                    "task_id": None,
                }
            if len(matches) > 1:
                return {
                    "output": self._format_disambiguation(matches, "delete"),
                    "intent": "DISAMBIGUATE",
                    "task_id": None,
                    "pending_disambiguation": {
                        "action": "DELETE",
                        "candidates": [
                            {
                                "id": t["id"],
                                "title": t["title"],
                                "due_date": t.get("due_date", ""),
                                "deadline": t.get("deadline", ""),
                            }
                            for t in matches[:5]
                        ],
                    },
                }
            target = matches[0]
            date_info = target.get("due_date") or target.get("deadline")
            date_str = f" (Due: {date_info})" if date_info else ""
            return {
                "output": (
                    f"Are you sure you want to delete '{target['title']}'{date_str}? "
                    "Please say 'yes, confirm delete' or 'no' to cancel."
                ),
                "intent": "CONFIRM_DELETE",
                "task_id": int(target["id"]),
                "pending_action": {
                    "type": "DELETE",
                    "task_id": int(target["id"]),
                    "title": target["title"],
                },
            }

        if intent == "SNOOZE":
            mins = int(decision.get("snooze_minutes") or 15)
            if mins not in {15, 30, 60}:
                mins = 30 if 20 <= mins <= 45 else (60 if mins > 45 else 15)

            matches, label = self._resolve_tasks_for_action(
                decision,
                user_input,
                completed=False,
                active_reminder_task_id=active_reminder_task_id,
                user_id=user_id,
            )
            if not matches:
                return {
                    "output": "Which task reminder would you like me to snooze?",
                    "intent": "SNOOZE",
                    "task_id": None,
                }
            if len(matches) > 1:
                return {
                    "output": self._format_disambiguation(matches, "snooze"),
                    "intent": "DISAMBIGUATE",
                    "task_id": None,
                    "pending_disambiguation": {
                        "action": "SNOOZE",
                        "snooze_minutes": mins,
                        "candidates": [
                            {
                                "id": t["id"],
                                "title": t["title"],
                                "due_date": t.get("due_date", ""),
                                "deadline": t.get("deadline", ""),
                            }
                            for t in matches[:5]
                        ],
                    },
                }
            tid = int(matches[0]["id"])
            res = snooze_task_reminder(
                tid,
                minutes=mins,
                tz_name=tz_name,
                request_id=request_id,
                user_id=user_id,
                db_path=self.db_path,
            )
            return {
                "output": f"⏰ Snoozed '{res['task']['title']}' for {mins} minutes.",
                "intent": "SNOOZE",
                "task_id": tid,
            }

        reply = str(decision.get("reply") or "").strip()
        if not reply:
            reply = (
                "Could you please clarify what you'd like me to do with your tasks?"
                if intent == "CLARIFY"
                else "Hello! I'm ProductivityPal. You can ask me to add, view, complete, update, snooze, or delete tasks."
            )
        return {
            "output": reply,
            "intent": intent,
            "task_id": None,
        }

    def invoke(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Process a single user request with strict request-level idempotency."""
        user_input = str(inputs.get("input") or "").strip()
        request_id = str(inputs.get("request_id") or uuid.uuid4()).strip()
        chat_history = inputs.get("chat_history")
        pending_action = inputs.get("pending_action")
        pending_disambiguation = inputs.get("pending_disambiguation")
        active_reminder_task_id = inputs.get("active_reminder_task_id")
        user_id = inputs.get("user_id")

        if _is_noise_or_empty(user_input):
            return {
                "output": "I didn't catch a clear command. Please try speaking or typing again.",
                "request_id": request_id,
                "duplicate": False,
                "intent": "NOISE_IGNORED",
                "task_id": None,
                "pending_action": pending_action,
                "pending_disambiguation": pending_disambiguation,
            }

        cached = get_processed_request(request_id, db_path=self.db_path)
        if cached is not None:
            return {
                "output": cached["response"],
                "request_id": request_id,
                "duplicate": True,
                "intent": cached["intent"],
                "task_id": cached["task_id"],
                "pending_action": None,
                "pending_disambiguation": None,
            }

        with self._lock:
            if request_id in self._in_flight:
                return {
                    "output": "This request is already being processed.",
                    "request_id": request_id,
                    "duplicate": True,
                    "intent": "IN_FLIGHT",
                    "task_id": None,
                    "pending_action": pending_action,
                    "pending_disambiguation": pending_disambiguation,
                }
            self._in_flight.add(request_id)

        tokens = set_request_context(
            request_id, db_path=self.db_path, user_id=user_id
        )
        try:
            settings = get_settings(user_id=user_id, db_path=self.db_path)
            tz_name = settings.get("timezone", DEFAULT_TIMEZONE)

            if pending_action:
                handled = self._handle_pending_confirmation(
                    user_input, pending_action, request_id, user_id=user_id
                )
                if handled is not None:
                    record_processed_request(
                        request_id=request_id,
                        intent=handled["intent"],
                        response=handled["output"],
                        task_id=handled.get("task_id"),
                        db_path=self.db_path,
                    )
                    return handled

            if pending_disambiguation:
                handled = self._handle_pending_disambiguation(
                    user_input,
                    pending_disambiguation,
                    request_id,
                    tz_name,
                    user_id=user_id,
                )
                if handled is not None:
                    record_processed_request(
                        request_id=request_id,
                        intent=handled["intent"],
                        response=handled["output"],
                        task_id=handled.get("task_id"),
                        db_path=self.db_path,
                    )
                    return handled

            used_fallback = False
            ai_error = None
            try:
                decision = self._classify_intent(user_input, chat_history, tz_name)
            except Exception as exc:
                ai_error = _format_ai_error(exc)
                fallback = _deterministic_fallback_parse(user_input, tz_name)
                if fallback is None:
                    return {
                        "output": f"⚠️ {ai_error}",
                        "request_id": request_id,
                        "duplicate": False,
                        "intent": "AI_UNAVAILABLE",
                        "task_id": None,
                        "tool_executed": "none",
                        "used_fallback": False,
                        "ai_error": ai_error,
                        "pending_action": pending_action,
                        "pending_disambiguation": pending_disambiguation,
                    }
                decision = fallback
                used_fallback = True

            result = self._execute_decision(
                decision,
                user_input,
                request_id,
                tz_name,
                active_reminder_task_id,
                user_id=user_id,
            )
            tool_map = {
                "CREATE": "create_task",
                "READ_ACTIVE": "get_tasks",
                "READ_COMPLETED": "get_tasks",
                "READ_OVERDUE": "get_overdue_tasks",
                "READ_COUNT": "get_task_counts",
                "READ_ALL": "get_tasks",
                "COMPLETE": "complete_task_db",
                "UPDATE": "update_task_db",
                "DELETE": "delete_task_db",
                "CONFIRM_DELETE": "pending_confirmation",
                "SNOOZE": "snooze_task_reminder",
            }
            if used_fallback:
                result["output"] = (
                    f"{result['output']}\n*(Saved/handled via offline fallback: {ai_error})*"
                )
            result["request_id"] = request_id
            result["duplicate"] = False
            result["tool_executed"] = tool_map.get(result["intent"], "none")
            result["used_fallback"] = used_fallback
            result["ai_error"] = ai_error
            result.setdefault("pending_action", None)
            result.setdefault("pending_disambiguation", None)

            record_processed_request(
                request_id=request_id,
                intent=result["intent"],
                response=result["output"],
                task_id=result.get("task_id"),
                db_path=self.db_path,
            )
            return result
        finally:
            reset_request_context(tokens)
            with self._lock:
                self._in_flight.discard(request_id)


agent_executor = TaskAgentExecutor()
