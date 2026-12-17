"""CLI-lockable Safety, Privacy & Meeting Etiquette Policy for Roshi's Google Meet MCP.

Security & etiquette invariants:
  - Joining a live meeting defaults to preview (`require_confirm_before_join=True`).
  - Speaking aloud in a live meeting defaults to `whisper_approval` (`require_confirm_before_speak=True`).
  - Honest AI disclosure is enabled by default (`ai_disclosure_required=True`).
  - Recording/audio capture is OFF by default (`allow_audio_recording=False`) to respect meeting consent.
  - When `cli_locked=True` (toggled via CLI `roshi-meet-cli policy lock`), MCP tools cannot weaken
    safety rules, remove ignore filters, or lift confirmation gates (`PolicyLockedError`).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import ensure_private_dir, get_default_config_dir, tighten_file_permissions

_LOCK = threading.Lock()
POLICY_FILENAME = "policy.json"


class PolicyLockedError(PermissionError):
    """Raised when an MCP tool attempts to weaken a CLI-locked privacy/safety policy."""


class PolicyViolationError(PermissionError):
    """Raised when an action violates the active Google Meet privacy/safety policy."""


@dataclass
class MeetPolicy:
    require_confirm_before_join: bool = True
    require_confirm_before_speak: bool = True
    allow_live_conversational: bool = False
    allow_chat_send: bool = True
    allow_reactions_and_hand_raise: bool = True
    allow_start_meetings: bool = True
    allow_rsvp_invites: bool = True
    allow_auto_accept_invites: bool = False
    allow_auto_join_scheduled: bool = False
    allow_audio_recording: bool = False
    allow_face_recognition: bool = False
    allow_voice_recognition: bool = False
    allow_shared_memory_bridge: bool = True
    require_memory_for_local_llm: bool = True
    ai_disclosure_required: bool = True
    barge_in_auto_mute: bool = True
    max_utterance_chars: int = 800
    trusted_organizers: list[str] = field(default_factory=list)
    ignored_meeting_codes: list[str] = field(default_factory=list)
    ignored_domains: list[str] = field(default_factory=list)
    ignored_participants: list[str] = field(default_factory=list)
    redaction_patterns: list[str] = field(default_factory=list)
    cli_locked: bool = False
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MeetPolicy":
        defaults = cls().to_dict()
        merged = {k: data.get(k, v) for k, v in defaults.items()}
        for list_key in (
            "trusted_organizers",
            "ignored_meeting_codes",
            "ignored_domains",
            "ignored_participants",
            "redaction_patterns",
        ):
            val = merged.get(list_key)
            merged[list_key] = [str(x).strip() for x in (val or []) if str(x).strip()]
        merged["max_utterance_chars"] = max(80, min(4000, int(merged.get("max_utterance_chars") or 800)))
        return cls(**merged)

    def is_organizer_trusted(self, organizer_email: str) -> bool:
        clean = str(organizer_email or "").strip().lower()
        if not clean:
            return False
        for entry in self.trusted_organizers:
            e = entry.strip().lower()
            if not e:
                continue
            if e == "*" or e == clean or (e.startswith("@") and clean.endswith(e)):
                return True
        return False

    def normalize_meeting_code(self, meeting_url_or_code: str) -> str:
        raw = str(meeting_url_or_code or "").strip().lower()
        m = re.search(r"([a-z]{3}-[a-z]{4}-[a-z]{3})", raw)
        if m:
            return m.group(1)
        return raw.rstrip("/").split("/")[-1].split("?")[0]

    def check_meeting_allowed(self, meeting_url_or_code: str) -> None:
        code = self.normalize_meeting_code(meeting_url_or_code)
        for blocked in self.ignored_meeting_codes:
            if code and code == self.normalize_meeting_code(blocked):
                raise PolicyViolationError(f"Meeting '{code}' is blocked by local Meet privacy policy.")
        raw_lower = str(meeting_url_or_code or "").lower()
        for dom in self.ignored_domains:
            if dom.lower() in raw_lower:
                raise PolicyViolationError(f"Domain '{dom}' is blocked by local Meet privacy policy.")

    def is_participant_ignored(self, name_or_email: str) -> bool:
        target = str(name_or_email or "").strip().lower()
        if not target:
            return False
        return any(item.lower() in target for item in self.ignored_participants)

    def redact_text(self, text: str) -> str:
        out = str(text or "")
        for pat in self.redaction_patterns:
            try:
                out = re.sub(pat, "[REDACTED]", out, flags=re.IGNORECASE)
            except re.error:
                if pat:
                    out = out.replace(pat, "[REDACTED]")
        return out


def policy_path(config_dir: Path | None = None) -> Path:
    return ensure_private_dir(Path(config_dir or get_default_config_dir())) / POLICY_FILENAME


def load_policy(config_dir: Path | None = None) -> MeetPolicy:
    p = policy_path(config_dir)
    with _LOCK:
        if not p.is_file():
            return MeetPolicy()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return MeetPolicy.from_dict(raw)
        except Exception:
            pass
    return MeetPolicy()


def save_policy(
    policy: MeetPolicy,
    config_dir: Path | None = None,
    *,
    allow_unlock_from_cli: bool = False,
) -> MeetPolicy:
    p = policy_path(config_dir)
    with _LOCK:
        current = MeetPolicy()
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    current = MeetPolicy.from_dict(raw)
            except Exception:
                pass
        if current.cli_locked and not allow_unlock_from_cli:
            raise PolicyLockedError(
                "Google Meet privacy & safety policy is CLI-locked. "
                "Unlock via CLI (`roshi-meet-cli policy unlock`) to modify policy rules."
            )
        policy.updated_at = dt.datetime.now(dt.timezone.utc).isoformat()
        tmp = p.with_suffix(f".json.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(policy.to_dict(), indent=2) + "\n", encoding="utf-8")
        tighten_file_permissions(tmp)
        os.replace(tmp, p)
        tighten_file_permissions(p)
    return policy


def set_policy_cli_lock(locked: bool, config_dir: Path | None = None) -> MeetPolicy:
    pol = load_policy(config_dir)
    pol.cli_locked = bool(locked)
    return save_policy(pol, config_dir, allow_unlock_from_cli=True)
