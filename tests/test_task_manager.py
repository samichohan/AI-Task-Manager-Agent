"""Regression and feature tests for ProductivityPal Voice-Controlled AI Assistant."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents import TaskAgentExecutor
from database import (
    create_task,
    get_due_reminders,
    get_pending_browser_notifications,
    get_task_counts,
    get_tasks,
    init_db,
    now_in_tz,
)
from scheduler import run_reminder_cycle
from tools import add_task, reset_request_context, set_request_context


class FakeLLM:
    """Deterministic mock LLM returning structured JSON for voice & text test prompts."""

    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        human_content = messages[-1].content
        latest = human_content.split("LATEST user message to process:\n")[-1].strip()
        lower = latest.lower()
        tomorrow = (now_in_tz("Asia/Karachi") + timedelta(days=1)).strftime("%Y-%m-%d")

        if "work on my ai product tomorrow at 10 am" in lower:
            payload = {
                "intent": "CREATE",
                "task_title": "Work on my AI product",
                "task_description": "",
                "due_date": tomorrow,
                "due_time": "10:00",
                "priority": "high",
                "reminder_time": "10:00",
                "task_id": None,
                "target_query": "",
                "deadline_filter": "",
                "snooze_minutes": 15,
                "reply": "",
            }
        elif "work on my ai product tomorrow" in lower:
            payload = {
                "intent": "CREATE",
                "task_title": "Work on my AI product",
                "task_description": "",
                "due_date": tomorrow,
                "due_time": "",
                "priority": "medium",
                "reminder_time": "",
                "task_id": None,
                "target_query": "",
                "deadline_filter": "",
                "snooze_minutes": 15,
                "reply": "",
            }
        elif "learn python" in lower and ("add" in lower or "create" in lower):
            payload = {
                "intent": "CREATE",
                "task_title": "Learn Python",
                "task_description": "",
                "due_date": "",
                "due_time": "",
                "priority": "medium",
                "reminder_time": "",
                "task_id": None,
                "target_query": "",
                "deadline_filter": "",
                "snooze_minutes": 15,
                "reply": "",
            }
        elif "buy groceries" in lower:
            payload = {
                "intent": "CREATE",
                "task_title": "Buy groceries",
                "task_description": "",
                "due_date": "",
                "due_time": "",
                "priority": "medium",
                "reminder_time": "",
                "task_id": None,
                "target_query": "",
                "deadline_filter": "",
                "snooze_minutes": 15,
                "reply": "",
            }
        elif "how many tasks are pending" in lower:
            payload = {
                "intent": "READ_COUNT",
                "task_title": "",
                "task_description": "",
                "due_date": "",
                "due_time": "",
                "priority": "medium",
                "reminder_time": "",
                "task_id": None,
                "target_query": "",
                "deadline_filter": "",
                "snooze_minutes": 15,
                "reply": "",
            }
        elif "show my active tasks" in lower or "show my tasks" in lower:
            payload = {
                "intent": "READ_ACTIVE",
                "task_title": "",
                "task_description": "",
                "due_date": "",
                "due_time": "",
                "priority": "medium",
                "reminder_time": "",
                "task_id": None,
                "target_query": "",
                "deadline_filter": "",
                "snooze_minutes": 15,
                "reply": "",
            }
        elif "mark task 3 as completed" in lower:
            payload = {
                "intent": "COMPLETE",
                "task_title": "",
                "task_description": "",
                "due_date": "",
                "due_time": "",
                "priority": "medium",
                "reminder_time": "",
                "task_id": 3,
                "target_query": "",
                "deadline_filter": "",
                "snooze_minutes": 15,
                "reply": "",
            }
        elif "complete my python" in lower:
            payload = {
                "intent": "COMPLETE",
                "task_title": "",
                "task_description": "",
                "due_date": "",
                "due_time": "",
                "priority": "medium",
                "reminder_time": "",
                "task_id": None,
                "target_query": "Python",
                "deadline_filter": "",
                "snooze_minutes": 15,
                "reply": "",
            }
        elif "delete my meeting task" in lower:
            payload = {
                "intent": "DELETE",
                "task_title": "",
                "task_description": "",
                "due_date": "",
                "due_time": "",
                "priority": "medium",
                "reminder_time": "",
                "task_id": None,
                "target_query": "meeting",
                "deadline_filter": "",
                "snooze_minutes": 15,
                "reply": "",
            }
        elif "remind me again in 30 minutes" in lower:
            payload = {
                "intent": "SNOOZE",
                "task_title": "",
                "task_description": "",
                "due_date": "",
                "due_time": "",
                "priority": "medium",
                "reminder_time": "",
                "task_id": None,
                "target_query": "IT",
                "deadline_filter": "",
                "snooze_minutes": 30,
                "reply": "",
            }
        else:
            payload = {
                "intent": "CONVERSATION",
                "task_title": "",
                "task_description": "",
                "due_date": "",
                "due_time": "",
                "priority": "medium",
                "reminder_time": "",
                "task_id": None,
                "target_query": "",
                "deadline_filter": "",
                "snooze_minutes": 15,
                "reply": "Hello! How can I help you with your tasks today?",
            }

        return SimpleNamespace(content=json.dumps(payload))


class TaskManagerUpgradeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_tasks.db")
        init_db(self.db_path)
        self.llm = FakeLLM()
        self.executor = TaskAgentExecutor(llm=self.llm, db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_1_create_single_task(self) -> None:
        res = self.executor.invoke(
            {
                "input": "Add one task to work on my AI product tomorrow.",
                "request_id": "req-1",
            }
        )
        tasks = get_tasks(completed=False, db_path=self.db_path)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["task"], "Work on my AI product")
        self.assertEqual(res["task_id"], tasks[0]["id"])
        self.assertEqual(self.llm.calls, 1)

    def test_2_create_task_with_date_and_time(self) -> None:
        self.executor.invoke(
            {
                "input": "Create a task to work on my AI product tomorrow at 10 AM.",
                "request_id": "req-dt-1",
            }
        )
        tasks = get_tasks(completed=False, db_path=self.db_path)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["due_time"], "10:00")
        self.assertTrue(tasks[0]["due_date"])
        self.assertTrue(tasks[0]["reminder_at"])

    def test_3_show_active_tasks_never_creates_task(self) -> None:
        create_task("Existing task", request_id="seed-1", db_path=self.db_path)
        res = self.executor.invoke(
            {"input": "Show my active tasks.", "request_id": "req-2"}
        )
        tasks = get_tasks(completed=None, db_path=self.db_path)
        self.assertEqual(len(tasks), 1)
        self.assertIn("Existing task", res["output"])

    def test_4_complete_task_by_title_without_id(self) -> None:
        create_task("Python learning", request_id="py-1", db_path=self.db_path)
        res = self.executor.invoke(
            {"input": "Complete my Python learning task.", "request_id": "req-comp-1"}
        )
        counts = get_task_counts(db_path=self.db_path)
        self.assertEqual(counts["pending"], 0)
        self.assertEqual(counts["completed"], 1)
        self.assertIn("marked as completed", res["output"].lower())

    def test_5_disambiguate_two_similar_tasks(self) -> None:
        create_task("Python basics", due_date="2026-12-10", request_id="p1", db_path=self.db_path)
        create_task("Python advanced", due_date="2026-12-11", request_id="p2", db_path=self.db_path)

        first = self.executor.invoke(
            {"input": "Complete my Python task.", "request_id": "req-dis-1"}
        )
        self.assertEqual(first["intent"], "DISAMBIGUATE")
        self.assertIsNotNone(first["pending_disambiguation"])

        second = self.executor.invoke(
            {
                "input": "second",
                "request_id": "req-dis-2",
                "pending_disambiguation": first["pending_disambiguation"],
            }
        )
        self.assertEqual(second["intent"], "COMPLETE")
        active = get_tasks(completed=False, db_path=self.db_path)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["title"], "Python basics")

    def test_6_delete_requires_confirmation(self) -> None:
        create_task("Team meeting", request_id="m1", db_path=self.db_path)
        first = self.executor.invoke(
            {"input": "Delete my meeting task.", "request_id": "req-del-1"}
        )
        self.assertEqual(first["intent"], "CONFIRM_DELETE")
        self.assertIsNotNone(first["pending_action"])
        self.assertEqual(len(get_tasks(completed=None, db_path=self.db_path)), 1)

        confirmed = self.executor.invoke(
            {
                "input": "yes, confirm delete",
                "request_id": "req-del-2",
                "pending_action": first["pending_action"],
            }
        )
        self.assertEqual(confirmed["intent"], "DELETE")
        self.assertEqual(len(get_tasks(completed=None, db_path=self.db_path)), 0)

    def test_7_duplicate_request_id_creates_only_one_record(self) -> None:
        first = self.executor.invoke(
            {"input": "Add one task to learn Python.", "request_id": "dup-req-5"}
        )
        second = self.executor.invoke(
            {"input": "Add one task to learn Python.", "request_id": "dup-req-5"}
        )
        self.assertEqual(len(get_tasks(completed=None, db_path=self.db_path)), 1)
        self.assertFalse(first["duplicate"])
        self.assertTrue(second["duplicate"])
        self.assertEqual(self.llm.calls, 1)

    def test_8_due_reminder_snooze_and_stop_on_complete(self) -> None:
        past_dt = (now_in_tz("Asia/Karachi") - timedelta(minutes=10))
        t_res = create_task(
            "Submit report",
            due_date=past_dt.strftime("%Y-%m-%d"),
            due_time=past_dt.strftime("%H:%M"),
            reminder_at=past_dt.isoformat(),
            request_id="rem-seed-1",
            db_path=self.db_path,
        )
        tid = t_res["task_id"]

        triggered_1 = run_reminder_cycle(db_path=self.db_path)
        triggered_2 = run_reminder_cycle(db_path=self.db_path)
        self.assertEqual(len(triggered_1), 1)
        self.assertEqual(len(triggered_2), 0)
        self.assertEqual(len(get_pending_browser_notifications(db_path=self.db_path)), 1)

        # Snooze via voice command
        snooze_res = self.executor.invoke(
            {
                "input": "Remind me again in 30 minutes",
                "request_id": "req-snooze-1",
                "active_reminder_task_id": tid,
            }
        )
        self.assertEqual(snooze_res["intent"], "SNOOZE")
        self.assertEqual(len(get_due_reminders(db_path=self.db_path)), 0)

        # Complete stops reminders
        self.executor.invoke(
            {"input": "Complete my Submit report task.", "request_id": "req-comp-stop"}
        )
        # Fallback direct check if title wasn't in FakeLLM: use task ID
        self.executor.invoke(
            {"input": f"Mark task {tid} as completed.", "request_id": "req-comp-stop-2"}
        )
        self.assertEqual(len(get_due_reminders(db_path=self.db_path)), 0)
        self.assertEqual(len(get_pending_browser_notifications(db_path=self.db_path)), 0)

    def test_9_pending_count_and_noise_filter(self) -> None:
        create_task("Task A", request_id="ta", db_path=self.db_path)
        create_task("Task B", request_id="tb", db_path=self.db_path)

        res = self.executor.invoke(
            {"input": "How many tasks are pending?", "request_id": "req-cnt"}
        )
        self.assertIn("2 pending", res["output"])

        calls_before = self.llm.calls
        noise_res = self.executor.invoke({"input": "um...", "request_id": "req-noise"})
        self.assertEqual(noise_res["intent"], "NOISE_IGNORED")
        self.assertEqual(self.llm.calls, calls_before)

    def test_10_tool_turn_guard(self) -> None:
        tokens = set_request_context("turn-guard-1", db_path=self.db_path)
        try:
            first_msg = add_task.invoke({"task_description": "Single task"})
            second_msg = add_task.invoke({"task_description": "Single task"})
        finally:
            reset_request_context(tokens)

        self.assertEqual(len(get_tasks(completed=None, db_path=self.db_path)), 1)
        self.assertIn("ID:", first_msg)
        self.assertIn("already been committed", second_msg)


if __name__ == "__main__":
    unittest.main()
