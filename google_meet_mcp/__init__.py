"""Roshi's Google Meet MCP — 100% local multi-AI Google Meet presence, live voice, hand-raise, captions, chat & local real-time lip-sync avatar studio."""

from __future__ import annotations

__version__ = "0.3.0"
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
    "discrete_gpu",
    "igpu_npu",
    "no_gpu",
    "neural_lipsync",
    "portrait_viseme",
    "camera_off",
)

VIDEO_TIERS: tuple[str, ...] = (
    "tier1_no_gpu",
    "tier2_igpu_npu",
    "tier3_discrete_gpu",
    "camera_off",
)

LIPSYNC_BACKENDS: tuple[str, ...] = (
    "liveportrait_onnx",
    "wav2lip_onnx",
    "musetalk",
    "faster_liveportrait",
    "ditto",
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
