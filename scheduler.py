"""Background reminder scheduler for ProductivityPal (independent of Streamlit reruns)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from database import (
    DEFAULT_DB_PATH,
    DEFAULT_TIMEZONE,
    get_due_reminders,
    get_settings,
    init_db,
    mark_reminder_notified,
    now_in_tz,
)

logger = logging.getLogger(__name__)

_scheduler_lock = threading.Lock()
_scheduler_instance: "ReminderScheduler | None" = None


def build_dedupe_key(
    task_id: int, interval_minutes: int, tz_name: str = DEFAULT_TIMEZONE
) -> str:
    """Create a time-bucketed dedupe key so reminders are never duplicated in the same interval."""
    now = now_in_tz(tz_name)
    epoch_minutes = int(now.timestamp() // 60)
    bucket = epoch_minutes // max(1, interval_minutes)
    return f"task:{task_id}:bucket:{bucket}"


def run_reminder_cycle(db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Check due tasks and record pending browser notifications idempotently."""
    init_db(db_path)
    settings = get_settings(db_path=db_path)
    if settings.get("reminders_enabled", "true").lower() != "true":
        return []

    tz_name = settings.get("timezone", DEFAULT_TIMEZONE)
    interval_min = int(settings.get("reminder_interval_minutes", "15") or "15")
    due_tasks = get_due_reminders(tz_name=tz_name, db_path=db_path)

    triggered: list[dict[str, Any]] = []
    for task in due_tasks:
        dedupe_key = build_dedupe_key(task["id"], interval_min, tz_name=tz_name)
        recorded = mark_reminder_notified(
            task_id=task["id"],
            dedupe_key=dedupe_key,
            channel="scheduler",
            status="pending_delivery",
            tz_name=tz_name,
            db_path=db_path,
        )
        if recorded:
            triggered.append(task)
    return triggered


class ReminderScheduler:
    """Daemon background worker that evaluates due reminders on a fixed interval."""

    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        poll_interval_seconds: int = 30,
    ) -> None:
        self.db_path = db_path
        self.poll_interval_seconds = max(5, int(poll_interval_seconds))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="ProductivityPalReminderScheduler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                run_reminder_cycle(db_path=self.db_path)
            except Exception as exc:
                logger.warning("Reminder cycle error: %s", exc)
            self._stop_event.wait(self.poll_interval_seconds)


def start_background_scheduler(
    db_path: str = DEFAULT_DB_PATH,
    poll_interval_seconds: int = 30,
) -> ReminderScheduler:
    """Start the singleton background reminder scheduler if not already running."""
    global _scheduler_instance
    with _scheduler_lock:
        if _scheduler_instance is None:
            _scheduler_instance = ReminderScheduler(
                db_path=db_path,
                poll_interval_seconds=poll_interval_seconds,
            )
            _scheduler_instance.start()
        return _scheduler_instance


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger.info("Starting standalone ProductivityPal reminder worker...")
    worker = ReminderScheduler(poll_interval_seconds=30)
    worker.start()
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        worker.stop()
        logger.info("Reminder worker stopped.")
