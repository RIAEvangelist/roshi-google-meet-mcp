"""Roshi's Google Meet MCP — 100% local multi-AI Google Meet presence, live voice, hand-raise, captions, chat & local real-time lip-sync avatar studio."""

from __future__ import annotations

__version__ = "0.2.0"
VERSION = __version__

SERVICE_ID = "roshi-google-meet-mcp"
SERVICE_NAME = "Roshi's Google Meet MCP"
STUDIO_NAME = "Roshi's Google Meet Studio"
CANONICAL_HOSTNAME = "roshi.meet.local"
CANONICAL_URL = f"https://{CANONICAL_HOSTNAME}"
DEFAULT_DASHBOARD_PORT = 8807
DEFAULT_MCP_HTTP_PORT = 8857

PARTICIPATION_MODES: tuple[str, ...] = (
    "whisper_approval",
    "raise_hand_queue",
    "live_conversational",
)

VIDEO_MODES: tuple[str, ...] = (
    "auto",
    "neural_lipsync",
    "portrait_viseme",
    "camera_off",
)

LIPSYNC_BACKENDS: tuple[str, ...] = (
    "musetalk",
    "faster_liveportrait",
    "ditto",
    "wav2lip_onnx",
    "portrait_viseme",
)

MEET_REACTIONS: dict[str, str] = {
    "thumbs_up": "👍",
    "clap": "👏",
    "heart": "💖",
    "laugh": "😂",
    "tada": "🎉",
    "wow": "😮",
    "sad": "😢",
    "thinking": "🤔",
    "thumbs_down": "👎",
}
