"""Multi-AI Identity Registry for Roshi's Google Meet MCP.

Zero PII is hardcoded in source code. Every AI (or human) persona is registered at runtime in
`<TWiN/Roshi-MCP>/google-meet/state/identities.json`, binding:
  - `identity_id` (slug, e.g. `assistant-alpha`)
  - `display_name` (human-visible name shown in Studio & optional AI badge)
  - `email` (the AI's own Google account email — auto-matched to its isolated Chrome profile)
  - `browser_id` & `profile_directory` (Chromium profile directory, e.g. `Profile 3`)
  - `voice_profile` (`roshi-speech-mcp` locked voice profile name)
  - `avatar_image_path` (path to the AI's canonical identity portrait PNG/JPG/WebP)
  - `idle_loop_path` (optional pre-rendered looping idle video/frames for Phase 2 lip-sync)
  - `accent_color` (hex color matching the AI's dark-theme/identity palette)
  - `video_mode` (`auto` | `neural_lipsync` | `portrait_viseme` | `camera_off`)
  - `participation_mode` (`whisper_approval` | `raise_hand_queue` | `live_conversational`)
  - `ai_disclosure_badge` (e.g. `AI Partner`, rendered cleanly when AI disclosure is enabled)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

from . import PARTICIPATION_MODES, SERVICE_ID, VIDEO_MODES
from .browser_profiles import discover_browser_profiles, resolve_profile_for_account
from .config import ensure_private_dir, get_default_config_dir, tighten_file_permissions

_LOCK = threading.Lock()
IDENTITIES_FILENAME = "identities.json"
_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def normalize_identity_id(raw: str) -> str:
    slug = _SLUG_RE.sub("-", str(raw or "").strip().lower()).strip("-_")
    if not slug:
        raise ValueError("identity_id must contain at least one letter or digit.")
    return slug[:64]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def identities_path(config_dir: Path | None = None) -> Path:
    return ensure_private_dir(Path(config_dir or get_default_config_dir())) / IDENTITIES_FILENAME


def _default_store() -> dict[str, Any]:
    return {
        "version": 1,
        "default_identity_id": "",
        "identities": {},
        "updated_at": "",
    }


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    ensure_private_dir(path.parent)
    tmp = path.with_suffix(f".json.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tighten_file_permissions(tmp)
    os.replace(tmp, path)
    tighten_file_permissions(path)


def _load_store(config_dir: Path | None = None) -> dict[str, Any]:
    path = identities_path(config_dir)
    if not path.is_file():
        return _default_store()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            store = _default_store()
            store.update(raw)
            if not isinstance(store.get("identities"), dict):
                store["identities"] = {}
            return store
    except Exception:
        pass
    return _default_store()


def _save_store(store: dict[str, Any], config_dir: Path | None = None) -> dict[str, Any]:
    store["updated_at"] = _now_iso()
    _atomic_write(identities_path(config_dir), store)
    return store


def _resolve_chrome_profile(browser_id: str, email: str, explicit_profile: str) -> dict[str, Any]:
    if explicit_profile:
        return {"profile_directory": explicit_profile, "resolved_by": "explicit"}
    if not email:
        return {"profile_directory": "", "resolved_by": "none"}
    try:
        res = resolve_profile_for_account(browser_id=browser_id, account_hint=email, mcp_id=SERVICE_ID)
        if isinstance(res, dict) and res.get("profile_directory"):
            return {"profile_directory": str(res["profile_directory"]), "resolved_by": "local_state_match"}
        if isinstance(res, str) and res:
            return {"profile_directory": res, "resolved_by": "local_state_match"}
    except Exception:
        pass
    try:
        for prof in discover_browser_profiles(browser_id):
            if str(prof.get("email") or "").strip().lower() == email.strip().lower():
                return {
                    "profile_directory": str(prof.get("profile_directory") or ""),
                    "resolved_by": "discovered_email",
                }
    except Exception:
        pass
    return {"profile_directory": "", "resolved_by": "unmatched"}


def _enrich_identity(rec: dict[str, Any], default_id: str) -> dict[str, Any]:
    out = dict(rec)
    out["is_default"] = bool(default_id and rec.get("identity_id") == default_id)
    avatar_raw = str(rec.get("avatar_image_path") or "").strip()
    avatar_p = Path(avatar_raw).expanduser() if avatar_raw else None
    out["avatar_exists"] = bool(avatar_p and avatar_p.is_file())
    if out["avatar_exists"] and avatar_p is not None and not out.get("avatar_sha256"):
        try:
            out["avatar_sha256"] = _sha256_file(avatar_p)
        except OSError:
            out["avatar_sha256"] = ""
    idle_raw = str(rec.get("idle_loop_path") or "").strip()
    idle_p = Path(idle_raw).expanduser() if idle_raw else None
    out["idle_loop_exists"] = bool(idle_p and idle_p.is_file())
    return out


def list_identities(config_dir: Path | None = None) -> dict[str, Any]:
    with _LOCK:
        store = _load_store(config_dir)
    default_id = str(store.get("default_identity_id") or "")
    items = [
        _enrich_identity(v, default_id)
        for v in sorted(store["identities"].values(), key=lambda x: str(x.get("identity_id") or ""))
    ]
    return {
        "count": len(items),
        "default_identity_id": default_id,
        "identities": items,
    }


def get_identity(identity_id: str | None = None, config_dir: Path | None = None) -> dict[str, Any] | None:
    with _LOCK:
        store = _load_store(config_dir)
    identities: dict[str, dict[str, Any]] = store.get("identities", {})
    default_id = str(store.get("default_identity_id") or "")
    key = normalize_identity_id(identity_id) if identity_id else default_id
    if not key and identities:
        key = sorted(identities.keys())[0]
    rec = identities.get(key)
    if not rec:
        return None
    return _enrich_identity(rec, default_id)


def upsert_identity(
    *,
    identity_id: str,
    display_name: str = "",
    email: str = "",
    browser_id: str = "chrome",
    profile_directory: str = "",
    voice_profile: str = "",
    avatar_image_path: str = "",
    idle_loop_path: str = "",
    accent_color: str = "#38bdf8",
    video_mode: str = "auto",
    participation_mode: str = "whisper_approval",
    ai_disclosure_badge: str = "AI",
    bio: str = "",
    default_muted: bool = True,
    default_camera_on: bool = True,
    set_as_default: bool = False,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    iid = normalize_identity_id(identity_id)
    v_mode = str(video_mode or "auto").strip().lower()
    if v_mode not in VIDEO_MODES:
        raise ValueError(f"Invalid video_mode '{v_mode}'. Expected one of: {', '.join(VIDEO_MODES)}")
    p_mode = str(participation_mode or "whisper_approval").strip().lower()
    if p_mode not in PARTICIPATION_MODES:
        raise ValueError(f"Invalid participation_mode '{p_mode}'. Expected one of: {', '.join(PARTICIPATION_MODES)}")
    color = str(accent_color or "#38bdf8").strip()
    if not _HEX_COLOR_RE.match(color):
        color = "#38bdf8"

    with _LOCK:
        store = _load_store(config_dir)
        existing = dict(store["identities"].get(iid) or {})
        now = _now_iso()

        eff_email = str(email if email != "" else existing.get("email", "")).strip()
        eff_browser = str(browser_id or existing.get("browser_id") or "chrome").strip().lower()
        eff_profile = str(profile_directory if profile_directory != "" else existing.get("profile_directory", "")).strip()
        resolved_profile = _resolve_chrome_profile(eff_browser, eff_email, eff_profile)
        if not eff_profile and resolved_profile.get("profile_directory"):
            eff_profile = str(resolved_profile["profile_directory"])

        eff_avatar = str(avatar_image_path if avatar_image_path != "" else existing.get("avatar_image_path", "")).strip()
        avatar_sha = existing.get("avatar_sha256", "")
        if eff_avatar:
            ap = Path(eff_avatar).expanduser()
            if ap.is_file():
                try:
                    avatar_sha = _sha256_file(ap)
                except OSError:
                    avatar_sha = ""

        rec: dict[str, Any] = {
            "identity_id": iid,
            "display_name": str(display_name or existing.get("display_name") or iid).strip(),
            "email": eff_email,
            "browser_id": eff_browser,
            "profile_directory": eff_profile,
            "profile_resolution": resolved_profile.get("resolved_by", "none"),
            "voice_profile": str(voice_profile if voice_profile != "" else existing.get("voice_profile", "")).strip(),
            "avatar_image_path": eff_avatar,
            "avatar_sha256": avatar_sha,
            "idle_loop_path": str(idle_loop_path if idle_loop_path != "" else existing.get("idle_loop_path", "")).strip(),
            "accent_color": color,
            "video_mode": v_mode,
            "participation_mode": p_mode,
            "ai_disclosure_badge": str(ai_disclosure_badge or existing.get("ai_disclosure_badge") or "AI").strip()[:32],
            "bio": str(bio if bio != "" else existing.get("bio", "")).strip()[:400],
            "default_muted": bool(default_muted),
            "default_camera_on": bool(default_camera_on),
            "created_at": existing.get("created_at") or now,
            "updated_at": now,
        }
        store["identities"][iid] = rec
        if set_as_default or not store.get("default_identity_id"):
            store["default_identity_id"] = iid
        _save_store(store, config_dir)
        default_id = str(store.get("default_identity_id") or "")

    return _enrich_identity(rec, default_id)


def delete_identity(identity_id: str, config_dir: Path | None = None) -> dict[str, Any]:
    iid = normalize_identity_id(identity_id)
    with _LOCK:
        store = _load_store(config_dir)
        existed = iid in store["identities"]
        if existed:
            del store["identities"][iid]
            if store.get("default_identity_id") == iid:
                remaining = sorted(store["identities"].keys())
                store["default_identity_id"] = remaining[0] if remaining else ""
            _save_store(store, config_dir)
    return {
        "deleted": existed,
        "identity_id": iid,
        "default_identity_id": store.get("default_identity_id", ""),
    }


def set_default_identity(identity_id: str, config_dir: Path | None = None) -> dict[str, Any]:
    iid = normalize_identity_id(identity_id)
    with _LOCK:
        store = _load_store(config_dir)
        if iid not in store["identities"]:
            raise KeyError(f"Unknown identity_id: {iid}")
        store["default_identity_id"] = iid
        _save_store(store, config_dir)
        rec = _enrich_identity(store["identities"][iid], iid)
    return {"default_identity_id": iid, "identity": rec}
