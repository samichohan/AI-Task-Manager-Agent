"""Streamlit UI for ProductivityPal — Voice-Controlled AI Personal Assistant."""

import html
import os
import uuid

import streamlit as st

from agents import _resolve_groq_api_key, agent_executor
from database import (
    DEFAULT_TIMEZONE,
    authenticate_user,
    complete_task_db,
    delete_all_tasks_db,
    get_due_reminders,
    get_overdue_tasks,
    get_pending_browser_notifications,
    get_settings,
    get_task_counts,
    get_tasks,
    get_upcoming_tasks,
    init_db,
    mark_browser_notifications_delivered,
    register_user,
    save_task_direct,
    snooze_task_reminder,
    update_settings,
)
from scheduler import run_reminder_cycle, start_background_scheduler
from voice_component import render_voice_assistant

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="ProductivityPal",
    page_icon="🤖",
    layout="wide",
)

# ---------------- DATABASE, SCHEDULER & SETTINGS ---------------- #

init_db()
start_background_scheduler(poll_interval_seconds=30)
run_reminder_cycle()

# ---------------- SESSION STATE ---------------- #

if "auth_user" not in st.session_state:
    st.session_state.auth_user = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_requests" not in st.session_state:
    st.session_state.processed_requests = set()

if "processed_voice_events" not in st.session_state:
    st.session_state.processed_voice_events = set()

if "is_processing" not in st.session_state:
    st.session_state.is_processing = False

if "pending_action" not in st.session_state:
    st.session_state.pending_action = None

if "pending_disambiguation" not in st.session_state:
    st.session_state.pending_disambiguation = None

if "last_tts_text" not in st.session_state:
    st.session_state.last_tts_text = ""

if "last_tts_id" not in st.session_state:
    st.session_state.last_tts_id = ""

if "test_messages" not in st.session_state:
    st.session_state.test_messages = []

if "last_test_execution" not in st.session_state:
    st.session_state.last_test_execution = None

if "manual_form_nonce" not in st.session_state:
    st.session_state.manual_form_nonce = str(uuid.uuid4())

# ---------------- PROFESSIONAL CSS ---------------- #

st.markdown(
    """
<style>
html, body, .stApp {
    background: #09090B;
    color: white;
}

[data-testid="collapsedControl"] {
    color: white !important;
    background: #2563EB !important;
    border-radius: 10px;
    padding: 8px;
    opacity: 1 !important;
}

[data-testid="stChatInput"] {
    background: #111827 !important;
    border: 1px solid #333 !important;
    border-radius: 12px !important;
}

[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] input {
    background-color: #1F2937 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFFFFF !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #9CA3AF !important;
}

div[data-testid="stTextInput"] input {
    background-color: #1F2937 !important;
    color: #FFFFFF !important;
    border: 1px solid #374151 !important;
    border-radius: 10px !important;
    padding: 10px 12px !important;
}

div[data-testid="stTextInput"] input::placeholder {
    color: #9CA3AF !important;
}

div[data-testid="stFormSubmitButton"] button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #222;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

section[data-testid="stSidebar"] button {
    color: white !important;
}

#MainMenu, footer, header {
    background: transparent;
}

.title {
    font-size: 42px;
    font-weight: 700;
    color: white;
}

.subtitle {
    color: #94A3B8;
    font-size: 18px;
}

.card {
    background: #111827;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #333;
    margin-bottom: 16px;
    box-shadow: 0px 0px 20px rgba(0, 0, 0, .35);
    color: white;
}

.metric {
    background: transparent;
    padding: 12px;
    border-radius: 14px;
    text-align: center;
    margin-bottom: 10px;
}

.user {
    background: #2563EB;
    padding: 15px;
    border-radius: 12px;
    margin: 10px 0;
    color: white !important;
}

.bot {
    background: #1F2937;
    padding: 15px;
    border-radius: 12px;
    margin: 10px 0;
    color: white !important;
    border: 1px solid #333;
    white-space: pre-wrap;
}

.task {
    background: #1F2937;
    padding: 12px;
    border-radius: 10px;
    margin-bottom: 10px;
    color: white !important;
    font-size: 15px;
    border: 1px solid #333;
}

.task-overdue {
    border-left: 4px solid #EF4444;
}

.task-upcoming {
    border-left: 4px solid #3B82F6;
}

.task-meta {
    color: #9CA3AF !important;
    font-size: 12px;
    margin-top: 4px;
}

.reminder-banner {
    background: #1E293B;
    border: 1px solid #F59E0B;
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 14px;
}

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-thumb {
    background: transparent;
    border-radius: 20px;
}

h1, h2, h3, h4, h5, h6, p, span, div {
    color: white !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------- HEADER ---------------- #

st.markdown(
    """
<div class="title">
🤖 ProductivityPal
</div>
<div class="subtitle">
Voice-Controlled AI Personal Assistant • LangChain • Groq • SQLite
</div>
""",
    unsafe_allow_html=True,
)

st.write("")
st.divider()

# ---------------- AUTHENTICATION GATE ---------------- #

if st.session_state.auth_user is None:
    _, auth_col, _ = st.columns([1, 1.4, 1])
    with auth_col:
        st.markdown("### 🔐 Sign In or Create an Account")
        st.caption("Your tasks, voice history, and reminders are private to your account.")
        login_tab, signup_tab = st.tabs(["Login", "Sign Up"])

        with login_tab:
            with st.form("login_form"):
                login_user = st.text_input("Username", placeholder="Enter username")
                login_pass = st.text_input("Password", type="password", placeholder="Enter password")
                login_btn = st.form_submit_button("🔓 Login", use_container_width=True)
            if login_btn:
                user = authenticate_user(login_user, login_pass)
                if user:
                    st.session_state.auth_user = user
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        with signup_tab:
            with st.form("signup_form"):
                reg_user = st.text_input("Choose Username", placeholder="At least 3 characters")
                reg_pass = st.text_input("Choose Password", type="password", placeholder="At least 4 characters")
                reg_pass2 = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                reg_btn = st.form_submit_button("✨ Create Account", use_container_width=True)
            if reg_btn:
                if reg_pass != reg_pass2:
                    st.error("Passwords do not match.")
                else:
                    try:
                        user = register_user(reg_user, reg_pass)
                        st.session_state.auth_user = user
                        st.success("Account created! Logging you in...")
                        st.rerun()
                    except ValueError as err:
                        st.error(str(err))
    st.stop()

current_user_id = int(st.session_state.auth_user["id"])
current_username = str(st.session_state.auth_user["username"])

settings = get_settings(user_id=current_user_id)
tz_name = settings.get("timezone", DEFAULT_TIMEZONE)
tts_enabled = settings.get("tts_enabled", "true").lower() == "true"
tts_rate = float(settings.get("tts_rate", "1.0") or "1.0")
tts_voice = settings.get("tts_voice", "default")
reminders_enabled = settings.get("reminders_enabled", "true").lower() == "true"
browser_notif_enabled = (
    settings.get("browser_notifications_enabled", "true").lower() == "true"
)
reminder_interval = int(settings.get("reminder_interval_minutes", "15") or "15")

tasks = get_tasks(completed=False, user_id=current_user_id)
completed = get_tasks(completed=True, user_id=current_user_id)
overdue_tasks = get_overdue_tasks(tz_name=tz_name, user_id=current_user_id)
upcoming_tasks = get_upcoming_tasks(tz_name=tz_name, user_id=current_user_id)
due_reminders = (
    get_due_reminders(tz_name=tz_name, user_id=current_user_id)
    if reminders_enabled
    else []
)
pending_browser_notifs = (
    get_pending_browser_notifications(user_id=current_user_id)
    if browser_notif_enabled
    else []
)
counts = get_task_counts(user_id=current_user_id)
pending = counts["pending"]
completed_count = counts["completed"]
total = counts["total"]
active_reminder_task_id = due_reminders[0]["id"] if due_reminders else None

# ---------------- SIDEBAR ---------------- #

with st.sidebar:
    st.markdown(f"## 👤 {html.escape(current_username)}")
    if st.button("🚪 Logout", use_container_width=True):
        st.session_state.auth_user = None
        st.session_state.messages = []
        st.session_state.test_messages = []
        st.session_state.last_test_execution = None
        st.session_state.processed_requests = set()
        st.session_state.is_processing = False
        st.session_state.pending_action = None
        st.session_state.pending_disambiguation = None
        st.session_state.last_tts_text = ""
        st.session_state.last_tts_id = ""
        st.rerun()
    st.markdown("---")
    st.markdown("## ⚙️ Dashboard")
    if _resolve_groq_api_key():
        st.success("🟢 AI Agent Online")
    else:
        st.warning("🟡 GROQ_API_KEY not found")
        entered_key = st.text_input(
            "Enter Groq API Key",
            type="password",
            placeholder="gsk_...",
        )
        if entered_key:
            os.environ["GROQ_API_KEY"] = entered_key.strip()
            st.rerun()

    st.markdown("### 📊 Statistics")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            f'<div class="metric"><p>Pending</p><h2>{pending}</h2></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="metric"><p>Overdue</p><h2>{len(overdue_tasks)}</h2></div>',
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            f'<div class="metric"><p>Completed</p><h2>{completed_count}</h2></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="metric"><p>Total</p><h2>{total}</h2></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    with st.expander("🎙️ Voice Preferences", expanded=False):
        new_tts_enabled = st.checkbox("Enable Spoken Responses (TTS)", value=tts_enabled)
        new_tts_rate = st.slider(
            "Speech Rate",
            min_value=0.7,
            max_value=1.5,
            value=float(tts_rate),
            step=0.1,
        )
        if new_tts_enabled != tts_enabled or abs(new_tts_rate - tts_rate) > 0.01:
            update_settings(
                {
                    "tts_enabled": "true" if new_tts_enabled else "false",
                    "tts_rate": str(round(new_tts_rate, 2)),
                },
                user_id=current_user_id,
            )
            st.rerun()

    with st.expander("🔔 Reminder Settings", expanded=False):
        new_rem_enabled = st.checkbox("Enable Reminders", value=reminders_enabled)
        new_browser_notif = st.checkbox(
            "Enable Browser Notifications", value=browser_notif_enabled
        )
        interval_options = [5, 15, 30, 60]
        idx_int = (
            interval_options.index(reminder_interval)
            if reminder_interval in interval_options
            else 1
        )
        new_interval = st.selectbox(
            "Reminder Interval (minutes)",
            options=interval_options,
            index=idx_int,
        )
        tz_options = [
            "Asia/Karachi",
            "UTC",
            "Asia/Dubai",
            "Europe/London",
            "America/New_York",
        ]
        tz_idx = tz_options.index(tz_name) if tz_name in tz_options else 0
        new_tz = st.selectbox("Timezone", options=tz_options, index=tz_idx)

        if (
            new_rem_enabled != reminders_enabled
            or new_browser_notif != browser_notif_enabled
            or new_interval != reminder_interval
            or new_tz != tz_name
        ):
            update_settings(
                {
                    "reminders_enabled": "true" if new_rem_enabled else "false",
                    "browser_notifications_enabled": (
                        "true" if new_browser_notif else "false"
                    ),
                    "reminder_interval_minutes": str(new_interval),
                    "timezone": new_tz,
                },
                user_id=current_user_id,
            )
            st.rerun()

    st.markdown("---")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.processed_requests = set()
        st.session_state.is_processing = False
        st.session_state.pending_action = None
        st.session_state.pending_disambiguation = None
        st.session_state.last_tts_text = ""
        st.session_state.last_tts_id = ""
        st.rerun()

    if st.button("❌ Delete Completed"):
        delete_all_tasks_db(completed=True, user_id=current_user_id)
        st.rerun()

    if st.button("🗑️ Delete Active Tasks"):
        delete_all_tasks_db(completed=False, user_id=current_user_id)
        st.rerun()

# ---------------- MAIN LAYOUT ---------------- #

left, right = st.columns([3, 2])

# ================= LEFT (AI ASSISTANT + VOICE) ================= #

with left:
    st.subheader("💬 AI Assistant")

    if due_reminders:
        top_rem = due_reminders[0]
        rem_title = html.escape(str(top_rem["title"]))
        rem_due = html.escape(str(top_rem.get("deadline") or "Now"))
        st.markdown(
            f'<div class="reminder-banner">⏰ <strong>Reminder Due:</strong> {rem_title} ({rem_due})</div>',
            unsafe_allow_html=True,
        )
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            if st.button("✅ Complete", key=f"rem_done_{top_rem['id']}"):
                complete_task_db(top_rem["id"], user_id=current_user_id)
                st.rerun()
        with r2:
            if st.button("⏰ 15m", key=f"rem_15_{top_rem['id']}"):
                snooze_task_reminder(
                    top_rem["id"], minutes=15, tz_name=tz_name, user_id=current_user_id
                )
                st.rerun()
        with r3:
            if st.button("⏰ 30m", key=f"rem_30_{top_rem['id']}"):
                snooze_task_reminder(
                    top_rem["id"], minutes=30, tz_name=tz_name, user_id=current_user_id
                )
                st.rerun()
        with r4:
            if st.button("⏰ 1h", key=f"rem_60_{top_rem['id']}"):
                snooze_task_reminder(
                    top_rem["id"], minutes=60, tz_name=tz_name, user_id=current_user_id
                )
                st.rerun()

    if st.session_state.messages:
        chat_box = st.container(height=320, border=True)
        with chat_box:
            for msg in st.session_state.messages:
                safe_content = html.escape(str(msg["content"]))
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="user">👤 {safe_content}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="bot">🤖 {safe_content}</div>',
                        unsafe_allow_html=True,
                    )
    else:
        st.info("Type a command on the left or click Speak Command on the right.")

    # Inline Command Bar: Chat Box right next to Speak Command
    chat_col, voice_col = st.columns([3, 2], vertical_alignment="top")

    with chat_col:
        with st.form("main_chat_form", clear_on_submit=True):
            in_col, btn_col = st.columns([4, 1], vertical_alignment="center")
            with in_col:
                main_text = st.text_input(
                    "Ask your AI agent...",
                    placeholder="Type a task or command (e.g., Add a task tomorrow at 10 AM)...",
                    disabled=st.session_state.is_processing,
                    label_visibility="collapsed",
                )
            with btn_col:
                main_send = st.form_submit_button(
                    "Send",
                    use_container_width=True,
                    disabled=st.session_state.is_processing,
                )
        prompt = main_text if main_send and main_text.strip() else None

    with voice_col:
        voice_event = render_voice_assistant(
            tts_text=st.session_state.last_tts_text,
            tts_id=st.session_state.last_tts_id,
            tts_enabled=tts_enabled,
            tts_rate=tts_rate,
            tts_voice=tts_voice,
            is_processing=st.session_state.is_processing,
            notifications=pending_browser_notifs,
            browser_notifications_enabled=browser_notif_enabled,
            key="voice_assistant_widget",
        )

    if pending_browser_notifs:
        mark_browser_notifications_delivered(
            [int(n["log_id"]) for n in pending_browser_notifs]
        )

    # ---------------- MANUAL TASK CREATION (NO AI REQUIRED) ---------------- #
    with st.expander("➕ Quick Add Task (No AI Required)", expanded=False):
        with st.form("manual_task_form", clear_on_submit=True):
            m_title = st.text_input("Task Title *", placeholder="e.g., Study Python")
            m_desc = st.text_input("Description (optional)", placeholder="Details...")
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                m_due_date = st.date_input("Due Date", value=None)
            with mc2:
                m_due_time = st.time_input("Due Time", value=None)
            with mc3:
                m_priority = st.selectbox("Priority", ["medium", "high", "low"])
            submitted_manual = st.form_submit_button("💾 Save Task Directly")

        if submitted_manual:
            if not m_title.strip():
                st.warning("Please enter a task title.")
            else:
                res = save_task_direct(
                    title=m_title.strip(),
                    description=m_desc.strip(),
                    due_date=m_due_date.strftime("%Y-%m-%d") if m_due_date else "",
                    due_time=m_due_time.strftime("%H:%M") if m_due_time else "",
                    priority=m_priority,
                    request_id=f"manual-{st.session_state.manual_form_nonce}",
                    tz_name=tz_name,
                    user_id=current_user_id,
                )
                st.session_state.manual_form_nonce = str(uuid.uuid4())
                saved = res["task"]
                st.success(f"Saved directly: '{saved['title']}' (ID: {saved['id']})")
                st.rerun()

    # ---------------- AI ASSISTANT TESTING BOX ---------------- #
    with st.expander("🧪 AI Assistant Testing (Chatbot + Voice)", expanded=False):
        st.caption("Test task creation, listing, updates, fallback handling, and voice output independently.")

        for tmsg in st.session_state.test_messages:
            safe_t = html.escape(str(tmsg["content"]))
            if tmsg["role"] == "user":
                st.markdown(f'<div class="user">🧪 You: {safe_t}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="bot">🤖 AI: {safe_t}</div>', unsafe_allow_html=True)

        with st.form("chatbot_test_form", clear_on_submit=True):
            tc1, tc2 = st.columns([4, 1])
            with tc1:
                test_input = st.text_input(
                    "Test Command",
                    placeholder="e.g., Add a task to test ProductivityPal tomorrow",
                    label_visibility="collapsed",
                )
            with tc2:
                test_send = st.form_submit_button("Send", use_container_width=True)

        if test_send and test_input.strip():
            test_req_id = f"test-{uuid.uuid4()}"
            st.session_state.test_messages.append({"role": "user", "content": test_input.strip()})
            with st.spinner("Testing AI response..."):
                test_res = agent_executor.invoke(
                    {
                        "input": test_input.strip(),
                        "request_id": test_req_id,
                        "chat_history": st.session_state.test_messages[:-1],
                        "active_reminder_task_id": active_reminder_task_id,
                        "user_id": current_user_id,
                    }
                )
            st.session_state.test_messages.append({"role": "assistant", "content": test_res["output"]})
            st.session_state.last_test_execution = test_res
            st.rerun()

        if st.session_state.last_test_execution:
            exec_info = st.session_state.last_test_execution
            if exec_info.get("ai_error"):
                st.warning(f"Model Status: {exec_info['ai_error']}")
            st.json(
                {
                    "intent": exec_info.get("intent"),
                    "tool_executed": exec_info.get("tool_executed"),
                    "task_id": exec_info.get("task_id"),
                    "used_fallback": exec_info.get("used_fallback", False),
                    "duplicate_guard": exec_info.get("duplicate", False),
                }
            )

        vc1, vc2 = st.columns(2)
        with vc1:
            if st.button("🔊 Test Spoken Response (TTS)", key="test_tts_btn"):
                sample_tts = "Voice output is working. You currently have " + str(pending) + " pending tasks."
                st.session_state.last_tts_text = sample_tts
                st.session_state.last_tts_id = f"tts-test-{uuid.uuid4()}"
                st.rerun()
        with vc2:
            if st.button("🧹 Clear Test Box", key="clear_test_btn"):
                st.session_state.test_messages = []
                st.session_state.last_test_execution = None
                st.rerun()

# ================= RIGHT (DASHBOARD) ================= #


def _render_task_card(task_obj: dict, extra_class: str = "", icon: str = "⏳") -> None:
    safe_title = html.escape(str(task_obj["task"]))
    meta_parts = []
    if task_obj.get("due_date"):
        dt_str = f"{task_obj['due_date']} {task_obj.get('due_time', '')}".strip()
        meta_parts.append(f"Due: {html.escape(dt_str)}")
    elif task_obj.get("deadline"):
        meta_parts.append(f"Deadline: {html.escape(str(task_obj['deadline']))}")
    if task_obj.get("priority") and task_obj["priority"] != "medium":
        meta_parts.append(f"Priority: {html.escape(str(task_obj['priority']).upper())}")
    if task_obj.get("description"):
        meta_parts.append(html.escape(str(task_obj["description"])))
    meta_html = (
        f'<div class="task-meta">{" • ".join(meta_parts)}</div>'
        if meta_parts
        else ""
    )
    st.markdown(
        f'<div class="task {extra_class}">{icon} {safe_title}{meta_html}</div>',
        unsafe_allow_html=True,
    )


with right:
    if due_reminders:
        st.markdown(
            '<div class="card"><h3>🔔 Pending Reminders</h3>',
            unsafe_allow_html=True,
        )
        for t in due_reminders:
            _render_task_card(t, extra_class="task-overdue", icon="⏰")
        st.markdown("</div>", unsafe_allow_html=True)

    if overdue_tasks:
        st.markdown(
            '<div class="card"><h3>🚨 Overdue Tasks</h3>',
            unsafe_allow_html=True,
        )
        for t in overdue_tasks:
            _render_task_card(t, extra_class="task-overdue", icon="⚠️")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="card"><h3>📅 Upcoming Tasks</h3>',
        unsafe_allow_html=True,
    )
    if not upcoming_tasks:
        st.info("No Upcoming Scheduled Tasks")
    else:
        for t in upcoming_tasks:
            _render_task_card(t, extra_class="task-upcoming", icon="📅")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="card"><h3>📋 All Active Tasks</h3>',
        unsafe_allow_html=True,
    )
    if pending == 0:
        st.info("No Active Tasks")
    else:
        for task in tasks:
            _render_task_card(task, icon="⏳")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="card"><h3>✅ Completed Tasks</h3>',
        unsafe_allow_html=True,
    )
    if completed_count == 0:
        st.info("No Completed Tasks")
    else:
        for task in completed:
            _render_task_card(task, icon="✅")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- UNIFIED VOICE + TEXT REQUEST HANDLER ---------------- #

incoming_text = None
incoming_request_id = None

if (
    isinstance(voice_event, dict)
    and voice_event.get("transcript")
    and voice_event.get("event_id")
):
    ev_id = str(voice_event["event_id"])
    if ev_id not in st.session_state.processed_voice_events:
        st.session_state.processed_voice_events.add(ev_id)
        incoming_text = str(voice_event["transcript"]).strip()
        incoming_request_id = ev_id
elif prompt:
    incoming_text = prompt.strip()
    incoming_request_id = str(uuid.uuid4())

if incoming_text and incoming_request_id:
    if st.session_state.is_processing:
        st.warning("Already processing a request. Please wait for it to complete.")
    elif incoming_request_id not in st.session_state.processed_requests:
        st.session_state.is_processing = True
        history_snapshot = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": incoming_text})

        try:
            with left:
                with st.spinner("Processing your request..."):
                    response = agent_executor.invoke(
                        {
                            "input": incoming_text,
                            "request_id": incoming_request_id,
                            "chat_history": history_snapshot,
                            "pending_action": st.session_state.pending_action,
                            "pending_disambiguation": st.session_state.pending_disambiguation,
                            "active_reminder_task_id": active_reminder_task_id,
                            "user_id": current_user_id,
                        }
                    )
            answer = response["output"]
            st.session_state.pending_action = response.get("pending_action")
            st.session_state.pending_disambiguation = response.get(
                "pending_disambiguation"
            )
            st.session_state.processed_requests.add(incoming_request_id)
        except Exception as exc:
            answer = f"❌ Error: {exc}"
        finally:
            st.session_state.is_processing = False

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.last_tts_text = answer
        st.session_state.last_tts_id = incoming_request_id
        st.rerun()

# ---------------- FOOTER ---------------- #

st.write("")
st.divider()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("📋 Pending", pending)
with col2:
    st.metric("⚠️ Overdue", len(overdue_tasks))
with col3:
    st.metric("✅ Completed", completed_count)
with col4:
    st.metric("📊 Total", total)

st.write("")
st.divider()

st.markdown(
    """
<center>

### 🤖 ProductivityPal

Voice-Controlled AI Personal Assistant

Built with ❤️ using **LangChain • Groq • Web Speech API • SQLite • Streamlit**

</center>
""",
    unsafe_allow_html=True,
)
