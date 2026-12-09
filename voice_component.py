"""Bidirectional Streamlit component wrapper for Web Speech STT/TTS and Browser Notifications."""

from __future__ import annotations

import os
from typing import Any

import streamlit.components.v1 as components

_COMPONENT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "components",
    "voice_assistant",
)

_voice_component = components.declare_component(
    "voice_assistant",
    path=_COMPONENT_DIR,
)


def render_voice_assistant(
    tts_text: str = "",
    tts_id: str = "",
    tts_enabled: bool = True,
    tts_rate: float = 1.0,
    tts_voice: str = "default",
    is_processing: bool = False,
    notifications: list[dict[str, Any]] | None = None,
    browser_notifications_enabled: bool = True,
    key: str = "voice_assistant_widget",
) -> dict[str, Any] | None:
    """Render the voice control bar and return any newly recognized speech event."""
    return _voice_component(
        tts_text=tts_text,
        tts_id=tts_id,
        tts_enabled=tts_enabled,
        tts_rate=tts_rate,
        tts_voice=tts_voice,
        is_processing=is_processing,
        notifications=notifications or [],
        browser_notifications_enabled=browser_notifications_enabled,
        key=key,
        default=None,
    )
