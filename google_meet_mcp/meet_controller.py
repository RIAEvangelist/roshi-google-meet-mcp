"""Multi-AI Live Google Meet Session Controller (TWiN's Bridge MV3 First + WebRTC Media Injection).

Supports multiple simultaneous AI identities on the same machine (each running in its own
Google account / isolated Chrome profile, with its own locked voice profile and canonical
identity avatar), coordinated via `MeetVault`, `MeetPolicy`, `lipsync_engine`, `roshi-speech-mcp`,
`roshi-model-manager-mcp`, and `roshi-agent-board-mcp`.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from . import MEET_REACTIONS, PARTICIPATION_MODES, SERVICE_ID, SERVICE_NAME
from .browser_profiles import discover_browser_profiles, find_browser_executable
from .config import ensure_private_dir, get_default_audio_dir, get_default_avatars_dir, get_default_config_dir
from .identities import get_identity, list_identities
from .lipsync_engine import (
    ensure_identity_neural_rig,
    extract_viseme_timeline,
    get_avatar_data_uri,
    load_identity_neural_rig_payload,
    prepare_identity_avatar,
    probe_gpu,
    probe_lipsync_capabilities,
    resolve_effective_video_tier,
)
from .meet_bridge_js import build_bootstrap_call_js, build_preload_media_hook_js
from .policy import MeetPolicy, PolicyViolationError, load_policy
from .roshi_ecosystem import (
    get_ecosystem_status,
    notify_speech,
    publish_agent_board_event,
    synthesize_via_speech_daemon,
)
from .twin_bridge_client import (
    TwinBridgeClient,
    TwinBridgeInstalledButUnavailableError,
    ensure_twin_bridge_session,
    get_twin_bridge_status,
)
from .vault import MeetVault
from .voice_loop import MeetVoiceLoopManager

_LOCK = threading.Lock()
_MEET_CODE_RE = re.compile(r"([a-z]{3}-[a-z]{4}-[a-z]{3})", re.IGNORECASE)


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalize_meet_url(meeting_url_or_code: str) -> tuple[str, str]:
    """Return `(meeting_code, canonical_meet_url)` from a full URL or `abc-defg-hij` code."""
    raw = str(meeting_url_or_code or "").strip()
    if not raw:
        raise ValueError("meeting_url_or_code is required (e.g., https://meet.google.com/abc-defg-hij or abc-defg-hij).")
    m = _MEET_CODE_RE.search(raw)
    if m:
        code = m.group(1).lower()
        return code, f"https://meet.google.com/{code}"
    if raw.startswith("https://meet.google.com/"):
        slug = raw.split("https://meet.google.com/", 1)[1].split("?", 1)[0].strip("/")
        if slug:
            return slug.lower(), f"https://meet.google.com/{slug}"
    clean = re.sub(r"[^a-zA-Z0-9_-]", "", raw)
    if not clean:
        raise ValueError(f"Could not parse a valid Google Meet URL or code from: {meeting_url_or_code}")
    return clean.lower(), f"https://meet.google.com/{clean}"


def get_browser_diagnostics(*, browser_id: str = "chrome", profile_directory: str = "") -> dict[str, Any]:
    browsers = [
        {"id": bid, "name": label, "installed": bool(find_browser_executable(bid))}
        for bid, label in (("chrome", "Google Chrome"), ("edge", "Microsoft Edge"), ("brave", "Brave"), ("chromium", "Chromium"))
        if find_browser_executable(bid)
    ] or [{"id": "chrome", "name": "Google Chrome", "installed": False}]
    profiles = discover_browser_profiles(browser_id)
    bridge = get_twin_bridge_status(
        browser_id=browser_id,
        profile_directory=profile_directory or None,
        mcp_id=SERVICE_ID,
    )
    return {
        "preferred_browser": browser_id,
        "installed_browsers": browsers,
        "profiles": profiles,
        "twin_bridge": {
            "server_manager_online": bool(bridge.get("server_manager_online")),
            "extension_installed": bool(bridge.get("extension_installed")),
            "connected": bool(bridge.get("connected")),
            "active_session_count": int(bridge.get("active_session_count") or 0),
        },
        "cdp_idle_detach_sec": int(os.environ.get("ROSHI_CDP_IDLE_DETACH_SEC") or 20),
    }


class MeetController:
    """Orchestrates live Google Meet tabs, media injection, voice synthesis, captions & safety gates."""

    def __init__(
        self,
        *,
        vault: MeetVault | None = None,
        config_dir: Path | None = None,
        vault_dir: Path | None = None,
        avatars_dir: Path | None = None,
        audio_dir: Path | None = None,
    ) -> None:
        self.config_dir = config_dir
        self.vault = vault or MeetVault(vault_dir=vault_dir, config_dir=config_dir)
        self.avatars_dir = avatars_dir
        self.audio_dir = audio_dir
        self._active_tabs: dict[str, dict[str, Any]] = {}
        self.voice_loops = MeetVoiceLoopManager(self)

    def _policy(self) -> MeetPolicy:
        return load_policy(self.config_dir)

    def _get_identity_or_raise(self, identity_id: str | None) -> dict[str, Any]:
        ident = get_identity(identity_id, config_dir=self.config_dir)
        if not ident:
            raise ValueError(
                "No AI identity is configured yet. Create one first with `manage_identity(action='create', ...)` "
                "using the AI's own email, display name, voice profile, and canonical avatar portrait."
            )
        return ident

    def _connect_bridge_for_identity(self, identity: dict[str, Any], target_url: str = "https://meet.google.com/") -> TwinBridgeClient:
        browser_id = str(identity.get("browser_id") or "chrome").strip().lower()
        profile_dir = str(identity.get("profile_directory") or "").strip() or None
        email = str(identity.get("email") or "").strip() or None
        session = ensure_twin_bridge_session(
            target_url,
            browser_id=browser_id,
            profile_directory=profile_dir,
            account_hint=email,
            mcp_id=SERVICE_ID,
            raise_if_installed=True,
        )
        if not session:
            raise TwinBridgeInstalledButUnavailableError(
                f"TWiN's Bridge session not ready for {browser_id} ({profile_dir or email or 'default'})."
            )
        return TwinBridgeClient(
            session_id=str(session.get("session_id") or ""),
            browser_id=browser_id,
            profile_directory=profile_dir or "",
            account_hint=email or "",
            mcp_id=SERVICE_ID,
        )

    @staticmethod
    def _eval_tab(
        client: TwinBridgeClient,
        tab_id: int,
        js_expr: str,
        *,
        timeout: float = 12.0,
        user_gesture: bool = False,
    ) -> Any:
        if user_gesture:
            try:
                res = client.dispatch(
                    "cdp.command",
                    {
                        "tabId": int(tab_id),
                        "method": "Runtime.evaluate",
                        "params": {
                            "expression": js_expr,
                            "awaitPromise": True,
                            "returnByValue": True,
                            "userGesture": True,
                        },
                    },
                    timeout=timeout,
                )
                return (((res or {}).get("result") or {}).get("result") or {}).get("value")
            except Exception:
                pass
        res = client.dispatch(
            "cdp.evaluate",
            {"tabId": int(tab_id), "expression": js_expr, "awaitPromise": True},
            timeout=timeout,
        )
        return (res or {}).get("value") if isinstance(res, dict) else res

    @staticmethod
    def _unlock_tab_audio(client: TwinBridgeClient, tab_id: int) -> None:
        """Send a trusted Chrome mouse gesture via CDP so Web Audio `AudioContext` transitions out of `suspended`."""
        try:
            for ev_type in ("mousePressed", "mouseReleased"):
                client.dispatch(
                    "cdp.command",
                    {
                        "tabId": int(tab_id),
                        "method": "Input.dispatchMouseEvent",
                        "params": {"type": ev_type, "x": 28, "y": 140, "button": "left", "clickCount": 1},
                    },
                    timeout=5.0,
                )
        except Exception:
            pass

    @classmethod
    def _list_open_tabs(cls, client: TwinBridgeClient, *, timeout: float = 6.0) -> list[dict[str, Any]]:
        try:
            res = client.dispatch("tabs.list", {}, timeout=timeout)
            tabs = (res or {}).get("tabs") if isinstance(res, dict) else res
            return [t for t in (tabs or []) if isinstance(t, dict)]
        except Exception:
            return []

    def _open_prehooked_meet_tab(
        self,
        client: TwinBridgeClient,
        *,
        target_url: str,
        match_prefixes: list[str] | None,
        boot_js: str,
        display_name: str = "AI",
        always_new: bool = False,
        wait_for_ready_sec: float = 16.0,
    ) -> tuple[int, dict[str, Any], bool]:
        """Open or attach to a Google Meet tab with `getUserMedia` hooked BEFORE Meet loads.

        For fresh tabs, opens a clean Meet landing staging tab (`https://meet.google.com/`),
        registers ONLY the tiny (~2.5 KB) top-frame-only `preload_media_hook_js` via CDP
        `Page.addScriptToEvaluateOnNewDocument`, navigates to `target_url`, waits for the
        pre-join/in-call UI to finish loading, and then evaluates the full `boot_js` which
        seamlessly attaches to the live `window.__roshiMeetMedia` canvas + masterAudioBus.
        """
        import time

        if not always_new and match_prefixes:
            for t in self._list_open_tabs(client):
                t_url = str(t.get("url") or "")
                t_status = str(t.get("status") or "").lower()
                if t_status == "unloaded":
                    continue
                if any(t_url.startswith(p) for p in match_prefixes):
                    tab_id = int(t["id"])
                    try:
                        client.ensure_tab(
                            target_url,
                            match_prefixes=match_prefixes,
                            activate=True,
                            timeout=15.0,
                        )
                    except Exception:
                        pass
                    boot_res = self._eval_tab(client, tab_id, boot_js, timeout=15.0, user_gesture=True)
                    return tab_id, (boot_res if isinstance(boot_res, dict) else {"installed": True, "reused": True}), True

        # Fresh tab: stage on meet.google.com landing page, install tiny document_start media hook, then navigate
        tab_info, _ = client.ensure_tab(
            "https://meet.google.com/",
            match_prefixes=["__roshi_meet_preload_staging__"],
            activate=True,
            timeout=25.0,
        )
        tab_id = int(tab_info["id"])
        preloaded = False
        preload_js = build_preload_media_hook_js(display_name=display_name)
        try:
            client.dispatch("cdp.command", {"tabId": tab_id, "method": "Page.enable", "params": {}}, timeout=8.0)
            client.dispatch(
                "cdp.command",
                {"tabId": tab_id, "method": "Page.addScriptToEvaluateOnNewDocument", "params": {"source": preload_js}},
                timeout=10.0,
            )
            preloaded = True
            client.dispatch(
                "cdp.command",
                {"tabId": tab_id, "method": "Page.navigate", "params": {"url": target_url}},
                timeout=10.0,
            )
        except Exception:
            tab_info, _ = client.ensure_tab(
                target_url,
                match_prefixes=match_prefixes or ["__always_new_meet__"],
                activate=True,
                timeout=25.0,
            )
            tab_id = int(tab_info["id"])

        # Wait until Meet finishes loading its pre-join or in-call controls before evaluating full boot_js
        deadline = time.time() + max(4.0, float(wait_for_ready_sec))
        while time.time() < deadline:
            time.sleep(0.6)
            try:
                probe = self._eval_tab(
                    client,
                    tab_id,
                    """(() => {
                      const btns = Array.from(document.querySelectorAll('button, [role="button"]'))
                        .filter(x => x.offsetParent !== null)
                        .map(x => ((x.getAttribute('aria-label')||'') + ' ' + (x.innerText||'')).trim());
                      const hasJoin = btns.some(t => /join now|ask to join|switch here/i.test(t));
                      const inCall = btns.some(t => /leave call/i.test(t));
                      return {
                        url: location.href,
                        readyState: document.readyState,
                        preHooked: !!(window.__roshiMeetMedia && window.__roshiMeetMedia.hooked),
                        hasJoin,
                        inCall
                      };
                    })()""",
                    timeout=5.0,
                )
                if isinstance(probe, dict) and (probe.get("hasJoin") or probe.get("inCall")):
                    break
            except Exception:
                continue

        eval_res = self._eval_tab(client, tab_id, boot_js, timeout=15.0, user_gesture=True)
        boot_res = eval_res if isinstance(eval_res, dict) else {"installed": True}
        boot_res["preloaded"] = preloaded
        return tab_id, boot_res, False

    def _eval_session(
        self,
        session_id: str,
        js_expr: str,
        *,
        timeout: float = 12.0,
        user_gesture: bool = False,
    ) -> Any:
        with _LOCK:
            handle = self._active_tabs.get(session_id)
        if not handle:
            return {"offline_session": True, "note": "No live browser tab attached to this session_id."}
        client: TwinBridgeClient = handle["client"]
        tab_id = int(handle["tab_id"])
        return self._eval_tab(client, tab_id, js_expr, timeout=timeout, user_gesture=user_gesture)

    def _push_neural_rig_to_tab(
        self,
        client: TwinBridgeClient,
        tab_id: int,
        identity: dict[str, Any],
        tier_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Push Tier 2/3 LivePortrait 15-pose neural rig into the live Meet tab in compact MV3-safe chunks."""
        active_tier = str(tier_info.get("tier") or "tier1_no_gpu")
        if active_tier not in ("tier2_igpu_npu", "tier3_discrete_gpu"):
            return {"pushed": False, "tier": active_tier, "reason": "tier1_or_camera_off"}
        payload = load_identity_neural_rig_payload(identity, avatars_dir=self.avatars_dir)
        if not payload:
            built = ensure_identity_neural_rig(identity, tier=active_tier, avatars_dir=self.avatars_dir)
            if not built.get("ok"):
                return {"pushed": False, "tier": "tier1_no_gpu", "error": built.get("error", "rig_build_failed")}
            payload = load_identity_neural_rig_payload(identity, avatars_dir=self.avatars_dir)
        if not payload:
            return {"pushed": False, "tier": "tier1_no_gpu", "reason": "rig_payload_missing"}

        manifest = payload["manifest"]
        frames_b64 = payload["frames_b64"]
        meta_small = {
            "tier": active_tier,
            "backend": manifest.get("backend", "liveportrait_onnx"),
            "device_name": manifest.get("device_name", ""),
            "mouth_mask": manifest.get("mouth_mask"),
            "width": manifest.get("width", 480),
            "height": manifest.get("height", 360),
        }
        self._eval_tab(
            client,
            tab_id,
            f"window.__roshiMeetBridge && window.__roshiMeetBridge.loadNeuralRigMeta({json.dumps(meta_small)})",
            timeout=10.0,
        )
        # Stream 4 frames per chunk (~130 KB base64 each, well below Chrome MV3 1 MB cap)
        items = list(frames_b64.items())
        for i in range(0, len(items), 4):
            chunk = dict(items[i : i + 4])
            self._eval_tab(
                client,
                tab_id,
                f"window.__roshiMeetBridge && window.__roshiMeetBridge.loadNeuralRigFrames({json.dumps(chunk)})",
                timeout=12.0,
            )
        return {
            "pushed": True,
            "tier": active_tier,
            "device_name": manifest.get("device_name", ""),
            "frame_count": len(frames_b64),
            "mouth_mask": manifest.get("mouth_mask"),
        }

    def doctor(self) -> dict[str, Any]:
        pol = self._policy()
        idents = list_identities(self.config_dir)
        lipsync = probe_lipsync_capabilities()
        browser = get_browser_diagnostics()
        eco = get_ecosystem_status()
        vault_stats = self.vault.stats()
        return {
            "service_id": SERVICE_ID,
            "service_name": SERVICE_NAME,
            "status": "ok",
            "identities_count": idents["count"],
            "default_identity_id": idents["default_identity_id"],
            "active_live_tabs": len(self._active_tabs),
            "policy": {
                "require_confirm_before_join": pol.require_confirm_before_join,
                "require_confirm_before_speak": pol.require_confirm_before_speak,
                "ai_disclosure_required": pol.ai_disclosure_required,
                "allow_audio_recording": pol.allow_audio_recording,
                "cli_locked": pol.cli_locked,
            },
            "lipsync": {
                "tiers": lipsync["tiers"],
                "tier1_ready": lipsync["tier1_ready"],
                "tier2_ready": lipsync["tier2_ready"],
                "tier3_ready": lipsync["tier3_ready"],
                "recommended_tier": lipsync["recommended_tier"],
                "recommended_backend": lipsync["recommended_backend"],
                "recommended_device": lipsync["recommended_device"],
                "gpu": lipsync["gpu"],
                "igpu_npu": lipsync["igpu_npu"],
                "ffmpeg_available": lipsync["ffmpeg_available"],
                "pillow_available": lipsync["pillow_available"],
            },
            "browser": browser,
            "ecosystem": eco,
            "vault": vault_stats,
        }

    def join_meeting(
        self,
        *,
        meeting_url_or_code: str,
        identity_id: str | None = None,
        participation_mode: str = "",
        video_mode: str = "",
        title: str = "",
        muted: bool = True,
        camera_on: bool = True,
        dry_run: bool = True,
        confirm_join: bool = False,
        force_rejoin: bool = False,
    ) -> dict[str, Any]:
        """Preview (`dry_run=True`) or join a Google Meet session as a specific AI identity."""
        pol = self._policy()
        code, url = normalize_meet_url(meeting_url_or_code)
        pol.check_meeting_allowed(url)

        ident = self._get_identity_or_raise(identity_id)
        eff_mode = str(participation_mode or ident.get("participation_mode") or "whisper_approval").strip().lower()
        if eff_mode not in PARTICIPATION_MODES:
            raise ValueError(f"Invalid participation_mode: {eff_mode}")
        if eff_mode == "live_conversational" and not pol.allow_live_conversational:
            raise PolicyViolationError(
                "live_conversational mode is disabled by local policy. Enable `allow_live_conversational` in policy or use `whisper_approval` / `raise_hand_queue`."
            )

        eff_video = str(video_mode or ident.get("video_mode") or "auto").strip().lower()
        tier_info = resolve_effective_video_tier(requested_mode=eff_video)

        preview = {
            "meeting_code": code,
            "meeting_url": url,
            "title": title or f"Google Meet {code}",
            "identity_id": ident["identity_id"],
            "identity_name": ident["display_name"],
            "identity_email": ident["email"],
            "browser_id": ident["browser_id"],
            "profile_directory": ident["profile_directory"],
            "voice_profile": ident["voice_profile"],
            "avatar_exists": ident["avatar_exists"],
            "participation_mode": eff_mode,
            "video_tier": tier_info["tier"],
            "video_backend": tier_info["backend"],
            "video_fallback_reason": tier_info.get("fallback_reason", ""),
            "muted": bool(muted),
            "camera_on": bool(camera_on) and tier_info["tier"] != "camera_off",
            "ai_disclosure_required": pol.ai_disclosure_required,
        }

        if dry_run or (pol.require_confirm_before_join and not confirm_join):
            return {
                "dry_run": True,
                "status": "preview",
                "message": (
                    f"Dry-run preview to join Google Meet `{code}` as {ident['display_name']} ({ident['email'] or 'no email set'}). "
                    "Pass dry_run=False and confirm_join=True once authorized to open the AI's Chrome profile and join."
                ),
                "preview": preview,
            }

        # Prepare avatar cache on first join if portrait exists
        avatar_uri = get_avatar_data_uri(ident, avatars_dir=self.avatars_dir)
        if not avatar_uri and ident.get("avatar_exists"):
            prepare_identity_avatar(ident, avatars_dir=self.avatars_dir)
            avatar_uri = get_avatar_data_uri(ident, avatars_dir=self.avatars_dir)

        # Single-owner tab guard: reuse an already-active session for the same (meeting_code, identity_id)
        # so two AI threads never create colliding sessions fighting over mute/unmute on the same tab.
        existing_active = [
            m
            for m in self.vault.list_meetings(status="active", limit=30)
            if str(m.get("meeting_code") or "").lower() == code
            and str(m.get("identity_id") or "") == str(ident["identity_id"])
        ]

        # Open tab via TWiN's Bridge in the AI's exact Chrome profile
        sid = ""
        try:
            import time

            client = self._connect_bridge_for_identity(ident, target_url=url)
            open_tabs = self._list_open_tabs(client)
            open_meet_tabs_by_id = {
                int(t["id"]): t
                for t in open_tabs
                if str(t.get("status") or "").lower() != "unloaded"
                and str(t.get("url") or "").startswith(f"https://meet.google.com/{code}")
            }

            if existing_active and not force_rejoin:
                for prev in existing_active:
                    prev_tid = int(prev.get("tab_id") or 0)
                    if prev_tid and prev_tid in open_meet_tabs_by_id:
                        prev_sid = str(prev["session_id"])
                        boot_js = build_bootstrap_call_js(
                            {
                                "sessionId": prev_sid,
                                "identityId": ident["identity_id"],
                                "displayName": ident["display_name"],
                                "aiBadge": ident.get("ai_disclosure_badge") or "AI",
                                "accentColor": ident.get("accent_color") or "#38bdf8",
                                "avatarDataUri": avatar_uri,
                                "width": 480,
                                "height": 360,
                                "fps": 24,
                                "videoTier": tier_info["tier"],
                                "aiDisclosure": pol.ai_disclosure_required,
                                "bargeInAutoMute": pol.barge_in_auto_mute,
                                "participationMode": eff_mode,
                            }
                        )
                        boot_res = self._eval_tab(client, prev_tid, boot_js, timeout=12.0, user_gesture=True)
                        rig_res = self._push_neural_rig_to_tab(client, prev_tid, ident, tier_info)
                        audio_st = self._eval_tab(
                            client,
                            prev_tid,
                            "window.__roshiMeetBridge && window.__roshiMeetBridge.getAudioStatus ? window.__roshiMeetBridge.getAudioStatus() : null",
                            timeout=6.0,
                        )
                        with _LOCK:
                            self._active_tabs[prev_sid] = {
                                "client": client,
                                "tab_id": prev_tid,
                                "identity_id": ident["identity_id"],
                                "meeting_code": code,
                            }
                        return {
                            "dry_run": False,
                            "status": "reused_active",
                            "message": f"Reused active Google Meet session `{prev_sid}` already open on tab {prev_tid} for {ident['display_name']}.",
                            "session": prev,
                            "browser_result": {
                                "tab_id": prev_tid,
                                "bootstrap": boot_res,
                                "neural_rig": rig_res,
                                "audio_status": audio_st,
                            },
                        }
                    # Mark stale vault rows whose tab no longer exists as ended
                    self.vault.update_meeting(str(prev["session_id"]), status="ended", ended_at=_now_iso())

            meeting_rec = self.vault.create_meeting(
                meeting_code=code,
                meeting_url=url,
                identity_id=ident["identity_id"],
                identity_email=ident["email"],
                identity_name=ident["display_name"],
                title=preview["title"],
                participation_mode=eff_mode,
                video_tier=tier_info["tier"],
                status="joining",
                muted=preview["muted"],
                camera_on=preview["camera_on"],
                meta={"video_backend": tier_info["backend"], "browser_id": ident["browser_id"], "profile_directory": ident["profile_directory"]},
            )
            sid = meeting_rec["session_id"]

            boot_js = build_bootstrap_call_js(
                {
                    "sessionId": sid,
                    "identityId": ident["identity_id"],
                    "displayName": ident["display_name"],
                    "aiBadge": ident.get("ai_disclosure_badge") or "AI",
                    "accentColor": ident.get("accent_color") or "#38bdf8",
                    "avatarDataUri": avatar_uri,
                    "width": 480,
                    "height": 360,
                    "fps": 24,
                    "videoTier": tier_info["tier"],
                    "aiDisclosure": pol.ai_disclosure_required,
                    "bargeInAutoMute": pol.barge_in_auto_mute,
                    "participationMode": eff_mode,
                }
            )
            tab_id, boot_res, reused_tab = self._open_prehooked_meet_tab(
                client,
                target_url=url,
                match_prefixes=[f"https://meet.google.com/{code}"],
                boot_js=boot_js,
                display_name=ident["display_name"],
                always_new=bool(force_rejoin),
            )
            rig_res = self._push_neural_rig_to_tab(client, tab_id, ident, tier_info)
            self._unlock_tab_audio(client, tab_id)
            if not preview["muted"]:
                self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('unmute')", timeout=5.0, user_gesture=True)
            if preview["camera_on"]:
                self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('camera_on')", timeout=5.0, user_gesture=True)
            join_res = self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('join')", timeout=10.0, user_gesture=True)
            if isinstance(join_res, dict) and join_res.get("clicked"):
                time.sleep(2.0)
                self._unlock_tab_audio(client, tab_id)
            if preview["muted"]:
                self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('mute')", timeout=5.0, user_gesture=True)
            else:
                self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('unmute')", timeout=5.0, user_gesture=True)
            if not preview["camera_on"]:
                self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('camera_off')", timeout=5.0, user_gesture=True)
            self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('enable_captions')", timeout=5.0, user_gesture=True)
            audio_st = self._eval_tab(
                client,
                tab_id,
                "window.__roshiMeetBridge && window.__roshiMeetBridge.getAudioStatus ? window.__roshiMeetBridge.getAudioStatus() : null",
                timeout=6.0,
            )

            with _LOCK:
                self._active_tabs[sid] = {
                    "client": client,
                    "tab_id": tab_id,
                    "identity_id": ident["identity_id"],
                    "meeting_code": code,
                }
            meeting_rec = self.vault.update_meeting(sid, status="active", tab_id=tab_id) or meeting_rec
            self.vault.record_action(
                session_id=sid,
                identity_id=ident["identity_id"],
                action="join_meeting",
                detail={"tab_id": tab_id, "reused_tab": reused_tab, "boot": boot_res, "join": join_res, "audio_status": audio_st},
            )
            publish_agent_board_event(
                subject=f"{ident['display_name']} joined Google Meet {code}",
                body=f"Session {sid} active in {eff_mode} mode ({tier_info['tier']}).",
                topic="meet.joined",
            )
            return {
                "dry_run": False,
                "status": "joined",
                "session": meeting_rec,
                "browser_result": {
                    "tab_id": tab_id,
                    "bootstrap": boot_res,
                    "neural_rig": rig_res,
                    "join_click": join_res,
                    "audio_status": audio_st,
                },
            }
        except TwinBridgeInstalledButUnavailableError as exc:
            if sid:
                self.vault.update_meeting(sid, status="needs_browser_session")
            notify_speech(
                f"Google Meet MCP needs {ident['browser_id']} open with account {ident['email'] or ident['display_name']} to join {code}.",
                priority="high",
            )
            return {
                "dry_run": False,
                "status": "needs_browser_session",
                "session": self.vault.get_meeting(sid) if sid else None,
                "required_browser": ident["browser_id"],
                "required_account": ident["email"] or ident["display_name"],
                "profile_directory": ident["profile_directory"],
                "error": str(exc),
            }
        except Exception as exc:
            if sid:
                self.vault.update_meeting(sid, status="attach_failed")
            return {
                "dry_run": False,
                "status": "attach_failed",
                "session": self.vault.get_meeting(sid) if sid else None,
                "required_browser": ident["browser_id"],
                "required_account": ident["email"] or ident["display_name"],
                "error": str(exc),
            }

    def start_instant_meeting(
        self,
        *,
        identity_id: str | None = None,
        title: str = "",
        participation_mode: str = "",
        video_mode: str = "",
        muted: bool = True,
        camera_on: bool = True,
        dry_run: bool = True,
        confirm_start: bool = False,
    ) -> dict[str, Any]:
        """Preview (`dry_run=True` default) or start a brand-new instant Google Meet call via `meet.google.com/new`."""
        pol = self._policy()
        if not pol.allow_start_meetings:
            raise PolicyViolationError("Starting new Google Meet calls is disabled by local policy.")
        ident = self._get_identity_or_raise(identity_id)
        eff_mode = str(participation_mode or ident.get("participation_mode") or "whisper_approval").strip().lower()
        if eff_mode not in PARTICIPATION_MODES:
            raise ValueError(f"Invalid participation_mode: {eff_mode}")
        eff_video = str(video_mode or ident.get("video_mode") or "auto").strip().lower()
        tier_info = resolve_effective_video_tier(requested_mode=eff_video)

        preview = {
            "mode": "instant",
            "launch_url": "https://meet.google.com/new",
            "title": title or f"{ident['display_name']} Instant Meet",
            "identity_id": ident["identity_id"],
            "identity_name": ident["display_name"],
            "identity_email": ident["email"],
            "browser_id": ident["browser_id"],
            "profile_directory": ident["profile_directory"],
            "participation_mode": eff_mode,
            "video_tier": tier_info["tier"],
            "muted": bool(muted),
            "camera_on": bool(camera_on) and tier_info["tier"] != "camera_off",
        }
        if dry_run or not confirm_start:
            return {
                "dry_run": True,
                "status": "preview",
                "message": (
                    f"Dry-run preview to start a new instant Google Meet call (`https://meet.google.com/new`) "
                    f"as {ident['display_name']} ({ident['email'] or 'no email'}). Pass dry_run=False and confirm_start=True to start."
                ),
                "preview": preview,
            }

        avatar_uri = get_avatar_data_uri(ident, avatars_dir=self.avatars_dir)
        if not avatar_uri and ident.get("avatar_exists"):
            prepare_identity_avatar(ident, avatars_dir=self.avatars_dir)
            avatar_uri = get_avatar_data_uri(ident, avatars_dir=self.avatars_dir)

        try:
            import time

            client = self._connect_bridge_for_identity(ident, target_url="https://meet.google.com/new")
            preload_js = build_bootstrap_call_js(
                {
                    "sessionId": "pending-instant",
                    "identityId": ident["identity_id"],
                    "displayName": ident["display_name"],
                    "aiBadge": ident.get("ai_disclosure_badge") or "AI",
                    "accentColor": ident.get("accent_color") or "#38bdf8",
                    "avatarDataUri": avatar_uri,
                    "width": 480,
                    "height": 360,
                    "fps": 24,
                    "videoTier": tier_info["tier"],
                    "aiDisclosure": pol.ai_disclosure_required,
                    "bargeInAutoMute": pol.barge_in_auto_mute,
                    "participationMode": eff_mode,
                }
            )
            tab_id, boot_res, _ = self._open_prehooked_meet_tab(
                client,
                target_url="https://meet.google.com/new",
                match_prefixes=None,
                boot_js=preload_js,
                display_name=ident["display_name"],
                always_new=True,
                wait_for_ready_sec=16.0,
            )
            live_url = ""
            code = ""
            for _ in range(20):
                cur = str(
                    self._eval_tab(client, tab_id, "(location.href || '') + ' ' + (document.title || '')", timeout=5.0)
                    or ""
                )
                m = _MEET_CODE_RE.search(cur)
                if m:
                    code = m.group(1).lower()
                    live_url = f"https://meet.google.com/{code}"
                    break
                time.sleep(0.5)
            if not code:
                code = f"new-{uuid.uuid4().hex[:6]}"
                live_url = str(self._eval_tab(client, tab_id, "location.href", timeout=5.0) or "https://meet.google.com/new")

            meeting_rec = self.vault.create_meeting(
                meeting_code=code,
                meeting_url=live_url,
                identity_id=ident["identity_id"],
                identity_email=ident["email"],
                identity_name=ident["display_name"],
                title=preview["title"],
                participation_mode=eff_mode,
                video_tier=tier_info["tier"],
                tab_id=tab_id,
                status="active",
                muted=preview["muted"],
                camera_on=preview["camera_on"],
                meta={"started_by_ai": True, "mode": "instant"},
            )
            sid = meeting_rec["session_id"]
            self._eval_tab(
                client,
                tab_id,
                f"window.__roshiMeetBridge && window.__roshiMeetBridge.updateConfig({json.dumps({'sessionId': sid})})",
                timeout=6.0,
            )
            rig_res = self._push_neural_rig_to_tab(client, tab_id, ident, tier_info)
            self._unlock_tab_audio(client, tab_id)
            join_res = self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('join')", timeout=10.0, user_gesture=True)
            if isinstance(join_res, dict) and join_res.get("clicked"):
                time.sleep(2.0)
                self._unlock_tab_audio(client, tab_id)
            if preview["muted"]:
                self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('mute')", timeout=5.0, user_gesture=True)
            else:
                self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('unmute')", timeout=5.0, user_gesture=True)
            if not preview["camera_on"]:
                self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('camera_off')", timeout=5.0, user_gesture=True)
            self._eval_tab(client, tab_id, "window.__roshiMeetBridge.action('enable_captions')", timeout=5.0, user_gesture=True)
            audio_st = self._eval_tab(
                client,
                tab_id,
                "window.__roshiMeetBridge && window.__roshiMeetBridge.getAudioStatus ? window.__roshiMeetBridge.getAudioStatus() : null",
                timeout=6.0,
            )

            with _LOCK:
                self._active_tabs[sid] = {
                    "client": client,
                    "tab_id": tab_id,
                    "identity_id": ident["identity_id"],
                    "meeting_code": code,
                }
            self.vault.record_action(
                session_id=sid,
                identity_id=ident["identity_id"],
                action="start_instant_meeting",
                detail={"tab_id": tab_id, "meeting_url": live_url, "boot": boot_res},
            )
            publish_agent_board_event(
                subject=f"{ident['display_name']} started Google Meet {code}",
                body=f"Live Meet link: {live_url} (Session {sid})",
                topic="meet.started",
            )
            return {
                "dry_run": False,
                "status": "started",
                "meeting_code": code,
                "meeting_url": live_url,
                "neural_rig": rig_res,
                "audio_status": audio_st,
                "session": self.vault.get_meeting(sid),
            }
        except Exception as exc:
            return {
                "dry_run": False,
                "status": "start_failed",
                "required_browser": ident["browser_id"],
                "required_account": ident["email"] or ident["display_name"],
                "error": str(exc),
            }

    def leave_meeting(self, session_id: str) -> dict[str, Any]:
        meeting = self.vault.get_meeting(session_id)
        if not meeting:
            raise KeyError(f"Unknown session_id: {session_id}")
        try:
            self.voice_loops.stop_loop(session_id)
        except Exception:
            pass

    @classmethod
    def _list_open_tabs(cls, client: TwinBridgeClient, *, timeout: float = 6.0) -> list[dict[str, Any]]:
        try:
            res = client.dispatch("tabs.list", {}, timeout=timeout)
            tabs = (res or {}).get("tabs") if isinstance(res, dict) else res
            return [t for t in (tabs or []) if isinstance(t, dict)]
        except Exception:
            return []

    def _open_prehooked_meet_tab(
        self,
        client: TwinBridgeClient,
        *,
        target_url: str,
        match_prefixes: list[str] | None,
        boot_js: str,
        display_name: str = "AI",
        always_new: bool = False,
        wait_for_ready_sec: float = 16.0,
    ) -> tuple[int, dict[str, Any], bool]:
        """Open or attach to a Google Meet tab with `getUserMedia` hooked BEFORE Meet loads.

        For fresh tabs, opens a clean Meet landing staging tab (`https://meet.google.com/`),
        registers ONLY the tiny (~2.5 KB) top-frame-only `preload_media_hook_js` via CDP
        `Page.addScriptToEvaluateOnNewDocument`, navigates to `target_url`, waits for the
        pre-join/in-call UI to finish loading, and then evaluates the full `boot_js` which
        seamlessly attaches to the live `window.__roshiMeetMedia` canvas + masterAudioBus.
        """
        import time

        if not always_new and match_prefixes:
            for t in self._list_open_tabs(client):
                t_url = str(t.get("url") or "")
                t_status = str(t.get("status") or "").lower()
                if t_status == "unloaded":
                    continue
                if any(t_url.startswith(p) for p in match_prefixes):
                    tab_id = int(t["id"])
                    try:
                        client.ensure_tab(
                            target_url,
                            match_prefixes=match_prefixes,
                            activate=True,
                            timeout=15.0,
                        )
                    except Exception:
                        pass
                    boot_res = self._eval_tab(client, tab_id, boot_js, timeout=15.0, user_gesture=True)
                    return tab_id, (boot_res if isinstance(boot_res, dict) else {"installed": True, "reused": True}), True

        # Fresh tab: stage on meet.google.com landing page, install tiny document_start media hook, then navigate
        tab_info, _ = client.ensure_tab(
            "https://meet.google.com/",
            match_prefixes=["__roshi_meet_preload_staging__"],
            activate=True,
            timeout=25.0,
        )
        tab_id = int(tab_info["id"])
        preloaded = False
        preload_js = build_preload_media_hook_js(display_name=display_name)
        try:
            client.dispatch("cdp.command", {"tabId": tab_id, "method": "Page.enable", "params": {}}, timeout=8.0)
            client.dispatch(
                "cdp.command",
                {"tabId": tab_id, "method": "Page.addScriptToEvaluateOnNewDocument", "params": {"source": preload_js}},
                timeout=10.0,
            )
            preloaded = True
            client.dispatch(
                "cdp.command",
                {"tabId": tab_id, "method": "Page.navigate", "params": {"url": target_url}},
                timeout=10.0,
            )
        except Exception:
            tab_info, _ = client.ensure_tab(
                target_url,
                match_prefixes=match_prefixes or ["__always_new_meet__"],
                activate=True,
                timeout=25.0,
            )
            tab_id = int(tab_info["id"])

        # Wait until Meet finishes loading its pre-join or in-call controls before evaluating full boot_js
        deadline = time.time() + max(4.0, float(wait_for_ready_sec))
        while time.time() < deadline:
            time.sleep(0.6)
            try:
                probe = self._eval_tab(
                    client,
                    tab_id,
                    """(() => {
                      const btns = Array.from(document.querySelectorAll('button, [role="button"]'))
                        .filter(x => x.offsetParent !== null)
                        .map(x => ((x.getAttribute('aria-label')||'') + ' ' + (x.innerText||'')).trim());
                      const hasJoin = btns.some(t => /join now|ask to join|switch here/i.test(t));
                      const inCall = btns.some(t => /leave call/i.test(t));
                      return {
                        url: location.href,
                        readyState: document.readyState,
                        preHooked: !!(window.__roshiMeetMedia && window.__roshiMeetMedia.hooked),
                        hasJoin,
                        inCall
                      };
                    })()""",
                    timeout=5.0,
                )
                if isinstance(probe, dict) and (probe.get("hasJoin") or probe.get("inCall")):
                    break
            except Exception:
                continue

        eval_res = self._eval_tab(client, tab_id, boot_js, timeout=15.0, user_gesture=True)
        boot_res = eval_res if isinstance(eval_res, dict) else {"installed": True}
        boot_res["preloaded"] = preloaded
        return tab_id, boot_res, False
        leave_res: Any = {}
        with _LOCK:
            handle = self._active_tabs.pop(session_id, None)
        if handle:
            try:
                client: TwinBridgeClient = handle["client"]
                tab_id = int(handle["tab_id"])
                leave_res = self._eval_tab(
                    client,
                    tab_id,
                    "(() => { const r = window.__roshiMeetBridge ? window.__roshiMeetBridge.action('leave') : {}; if (window.__roshiMeetBridge) window.__roshiMeetBridge.detach(); return r; })()",
                    timeout=8.0,
                )
            except Exception as exc:
                leave_res = {"error": str(exc)}
        updated = self.vault.update_meeting(session_id, status="ended", ended_at=_now_iso(), hand_raised=False, muted=True)
        self.vault.record_action(session_id=session_id, identity_id=meeting["identity_id"], action="leave_meeting", detail={"result": leave_res})
        return {"status": "left", "session": updated, "browser_result": leave_res}

    def set_participation_mode(self, session_id: str, mode: str) -> dict[str, Any]:
        clean = str(mode or "").strip().lower()
        if clean not in PARTICIPATION_MODES:
            raise ValueError(f"Invalid participation_mode '{clean}'. Expected: {', '.join(PARTICIPATION_MODES)}")
        pol = self._policy()
        if clean == "live_conversational" and not pol.allow_live_conversational:
            raise PolicyViolationError("live_conversational mode is blocked by local policy.")
        updated = self.vault.update_meeting(session_id, participation_mode=clean)
        if not updated:
            raise KeyError(f"Unknown session_id: {session_id}")
        self._eval_session(session_id, f"window.__roshiMeetBridge && window.__roshiMeetBridge.updateConfig({json.dumps({'participationMode': clean})})")
        self.vault.record_action(session_id=session_id, identity_id=updated["identity_id"], action="set_participation_mode", detail={"mode": clean})
        return {"status": "updated", "session": updated}

    def meeting_action(self, session_id: str, action: str, *, reaction: str = "") -> dict[str, Any]:
        meeting = self.vault.get_meeting(session_id)
        if not meeting:
            raise KeyError(f"Unknown session_id: {session_id}")
        pol = self._policy()
        act = str(action or "").strip().lower()
        valid = {"raise_hand", "lower_hand", "mute", "unmute", "camera_on", "camera_off", "react", "stop_speaking", "toggle_captions", "enable_captions", "admit_guests", "mute_tab_speakers", "unmute_tab_speakers"}
        if act not in valid:
            raise ValueError(f"Unknown action '{act}'. Valid: {', '.join(sorted(valid))}")
        if act in ("raise_hand", "lower_hand", "react") and not pol.allow_reactions_and_hand_raise:
            raise PolicyViolationError("Hand-raise and emoji reactions are disabled by local policy.")

        arg = MEET_REACTIONS.get(reaction.strip().lower(), reaction.strip() or "👍") if act == "react" else ""
        res = self._eval_session(
            session_id,
            f"window.__roshiMeetBridge ? window.__roshiMeetBridge.action({json.dumps(act)}, {json.dumps(arg)}) : {{error:'bridge_not_loaded'}}",
        )
        updates: dict[str, Any] = {}
        if act == "raise_hand":
            updates["hand_raised"] = True
        elif act == "lower_hand":
            updates["hand_raised"] = False
        elif act == "mute":
            updates["muted"] = True
        elif act == "unmute":
            updates["muted"] = False
        elif act == "camera_on":
            updates["camera_on"] = True
        elif act == "camera_off":
            updates["camera_on"] = False
        if updates:
            self.vault.update_meeting(session_id, **updates)
        self.vault.record_action(session_id=session_id, identity_id=meeting["identity_id"], action=act, detail={"arg": arg, "result": res})
        return {"status": "ok", "action": act, "arg": arg, "browser_result": res, "session": self.vault.get_meeting(session_id)}

    def queue_or_speak(
        self,
        *,
        session_id: str,
        text: str,
        raise_hand_first: bool = False,
        dry_run: bool = True,
        confirm_speak: bool = False,
        fast_kokoro: bool | None = None,
        kokoro_voice: str = "af_heart",
        requested_by: str = "agent",
    ) -> dict[str, Any]:
        """Draft an utterance to the approval queue or synthesize & speak it live with lip-sync."""
        meeting = self.vault.get_meeting(session_id)
        if not meeting:
            raise KeyError(f"Unknown session_id: {session_id}")
        pol = self._policy()
        clean_text = pol.redact_text(text).strip()
        if not clean_text:
            raise ValueError("Utterance text cannot be empty.")
        if len(clean_text) > pol.max_utterance_chars:
            raise PolicyViolationError(f"Utterance exceeds max_utterance_chars ({pol.max_utterance_chars}).")

        ident = self._get_identity_or_raise(meeting["identity_id"])
        tier_info = resolve_effective_video_tier(requested_mode=ident.get("video_mode") or "auto")
        mode = meeting.get("participation_mode") or "whisper_approval"

        if dry_run:
            return {
                "dry_run": True,
                "status": "preview",
                "session_id": session_id,
                "identity_id": ident["identity_id"],
                "identity_name": ident["display_name"],
                "voice_profile": ident["voice_profile"],
                "participation_mode": mode,
                "video_tier": tier_info["tier"],
                "text": clean_text,
                "raise_hand_first": bool(raise_hand_first),
                "requires_approval": bool(mode != "live_conversational" or pol.require_confirm_before_speak),
            }

        # Queue for approval when in whisper_approval or raise_hand_queue unless explicitly confirmed
        needs_approval = (mode != "live_conversational" or pol.require_confirm_before_speak) and not confirm_speak
        if needs_approval:
            queued = self.vault.enqueue_speech(
                session_id=session_id,
                identity_id=ident["identity_id"],
                text=clean_text,
                voice_profile=ident["voice_profile"],
                status="pending_approval",
                video_tier=tier_info["tier"],
                requested_by=requested_by,
            )
            if raise_hand_first or mode == "raise_hand_queue":
                self.meeting_action(session_id, "raise_hand")
            return {
                "dry_run": False,
                "status": "queued_for_approval",
                "utterance": queued,
                "message": "Staged in Meet Studio speech queue. Approve via `approve_queued_speech` or click Approve & Speak in https://roshi.meet.local/.",
            }

        # Approved / live speak path: enqueue + execute TTS + inject audio & viseme lip-sync
        item = self.vault.enqueue_speech(
            session_id=session_id,
            identity_id=ident["identity_id"],
            text=clean_text,
            voice_profile=ident["voice_profile"],
            status="approved",
            video_tier=tier_info["tier"],
            requested_by=requested_by,
        )
        return self._deliver_utterance(
            item["utterance_id"],
            lower_hand_after=True,
            fast_kokoro=fast_kokoro,
            kokoro_voice=kokoro_voice,
        )

    def approve_queued_speech(self, utterance_id: str, *, approve: bool = True, edited_text: str = "") -> dict[str, Any]:
        item = self.vault.get_speech_item(utterance_id)
        if not item:
            raise KeyError(f"Unknown utterance_id: {utterance_id}")
        if not approve:
            updated = self.vault.update_speech_item(utterance_id, status="rejected")
            return {"status": "rejected", "utterance": updated}
        if edited_text.strip():
            self.vault.update_speech_item(utterance_id, text=edited_text.strip())
        self.vault.update_speech_item(utterance_id, status="approved")
        return self._deliver_utterance(utterance_id, lower_hand_after=True)

    def _deliver_utterance(
        self,
        utterance_id: str,
        *,
        lower_hand_after: bool = True,
        fast_kokoro: bool | None = None,
        kokoro_voice: str = "af_heart",
    ) -> dict[str, Any]:
        item = self.vault.get_speech_item(utterance_id)
        if not item:
            raise KeyError(f"Unknown utterance_id: {utterance_id}")
        sid = item["session_id"]
        ident = self._get_identity_or_raise(item["identity_id"])
        audio_dir = ensure_private_dir(Path(self.audio_dir or get_default_audio_dir()))
        out_audio = audio_dir / f"{utterance_id}.mp3"

        # Auto-select fast zero-RTX Kokoro-82M (~0.6s, zero stutter!) when discrete GPU is saturated (>= 80%)
        if fast_kokoro is None:
            gpu = probe_gpu()
            use_fast = bool(gpu.get("discrete_gpu_busy"))
        else:
            use_fast = bool(fast_kokoro)

        synth = synthesize_via_speech_daemon(
            item["text"],
            voice_profile=item.get("voice_profile") or ident.get("voice_profile") or "",
            output_path=out_audio,
            audio_format="mp3",
            fast_kokoro=use_fast,
            kokoro_voice=kokoro_voice,
        )
        if not synth.get("ok"):
            updated = self.vault.update_speech_item(utterance_id, status="tts_unavailable", error=str(synth.get("error") or "TTS failed"))
            return {
                "status": "tts_unavailable",
                "utterance": updated,
                "tts_result": synth,
                "message": "Could not synthesize audio via roshi-speech-mcp (https://roshi.speech.local/). Start roshi-speech-mcp daemon or test in Studio preview.",
            }

        audio_file = Path(str(synth["output_path"]))
        sha = _sha256_file(audio_file)
        timeline = extract_viseme_timeline(audio_file, fps=20)
        b64 = base64.b64encode(audio_file.read_bytes()).decode("ascii")
        mime = "audio/wav" if audio_file.suffix.lower() == ".wav" else "audio/mpeg"

        self.meeting_action(sid, "unmute")
        # Self-heal virtual mic if Meet ended the previous audio track while muted
        audio_st = self._eval_session(
            sid,
            "window.__roshiMeetBridge && window.__roshiMeetBridge.getAudioStatus ? window.__roshiMeetBridge.getAudioStatus() : null",
            timeout=6.0,
        )
        if isinstance(audio_st, dict) and (audio_st.get("domMuted") or int(audio_st.get("liveTrackCount") or 0) == 0):
            import time

            with _LOCK:
                handle = self._active_tabs.get(sid)
            if handle:
                self._unlock_tab_audio(handle["client"], int(handle["tab_id"]))
            if not audio_st.get("domMuted"):
                self.meeting_action(sid, "mute")
                time.sleep(0.45)
            self.meeting_action(sid, "unmute")
            time.sleep(0.65)
            audio_st = self._eval_session(
                sid,
                "window.__roshiMeetBridge && window.__roshiMeetBridge.getAudioStatus ? window.__roshiMeetBridge.getAudioStatus() : null",
                timeout=6.0,
            )

        play_res = self._eval_session(
            sid,
            f"window.__roshiMeetBridge ? window.__roshiMeetBridge.playAudioBase64({json.dumps(b64)}, {json.dumps(mime)}, {json.dumps(timeline)}) : {{error:'bridge_not_loaded'}}",
            timeout=20.0,
            user_gesture=True,
        )
        if lower_hand_after:
            meeting = self.vault.get_meeting(sid)
            if meeting and meeting.get("hand_raised"):
                self.meeting_action(sid, "lower_hand")

        updated = self.vault.update_speech_item(
            utterance_id,
            status="spoken",
            audio_path=str(audio_file),
            audio_sha256=sha,
            duration_sec=float(timeline.get("duration_sec") or 0.0),
            spoken_at=_now_iso(),
        )
        self.vault.record_action(
            session_id=sid,
            identity_id=ident["identity_id"],
            action="speak_utterance",
            detail={"utterance_id": utterance_id, "duration_sec": timeline.get("duration_sec"), "audio_sha256": sha, "audio_status": audio_st},
        )
        return {
            "status": "spoken",
            "utterance": updated,
            "viseme_frame_count": timeline.get("frame_count", 0),
            "duration_sec": timeline.get("duration_sec", 0.0),
            "audio_status": audio_st,
            "browser_result": play_res,
        }

    def poll_meeting_state(self, session_id: str) -> dict[str, Any]:
        meeting = self.vault.get_meeting(session_id)
        if not meeting:
            raise KeyError(f"Unknown session_id: {session_id}")
        live = self._eval_session(
            session_id,
            "window.__roshiMeetBridge ? window.__roshiMeetBridge.pollState() : {offline_session:true}",
        )
        new_caps = []
        if isinstance(live, dict) and not live.get("offline_session"):
            for cap in live.get("newCaptions") or []:
                saved = self.vault.add_caption(
                    session_id=session_id,
                    speaker=str(cap.get("speaker") or "Speaker"),
                    text=str(cap.get("text") or ""),
                    observed_at=str(cap.get("observed_at") or ""),
                )
                if saved:
                    new_caps.append(saved)
            parts = [{"display_name": n} for n in (live.get("participants") or []) if isinstance(n, str)]
            if parts:
                self.vault.upsert_participants(session_id, parts)
        return {
            "session": self.vault.get_meeting(session_id),
            "live": live,
            "new_captions_count": len(new_caps),
            "recent_captions": self.vault.list_captions(session_id, limit=25),
            "participants": self.vault.list_participants(session_id),
            "speech_queue": self.vault.list_speech_queue(session_id, limit=20),
        }

    def send_chat(
        self,
        *,
        session_id: str,
        text: str,
        dry_run: bool = True,
        confirm_send: bool = False,
    ) -> dict[str, Any]:
        meeting = self.vault.get_meeting(session_id)
        if not meeting:
            raise KeyError(f"Unknown session_id: {session_id}")
        pol = self._policy()
        if not pol.allow_chat_send:
            raise PolicyViolationError("Sending in-call Meet chat messages is disabled by local policy.")
        clean_text = pol.redact_text(text).strip()
        if not clean_text:
            raise ValueError("Chat message text cannot be empty.")
        if dry_run or not confirm_send:
            return {
                "dry_run": True,
                "status": "preview",
                "session_id": session_id,
                "identity_name": meeting["identity_name"],
                "text": clean_text,
                "message": "Dry-run preview for in-call Meet chat. Pass dry_run=False and confirm_send=True to send.",
            }
        res = self._eval_session(
            session_id,
            f"window.__roshiMeetBridge ? window.__roshiMeetBridge.sendChat({json.dumps(clean_text)}) : {{error:'bridge_not_loaded'}}",
            user_gesture=True,
        )
        # Reliable CDP Input.insertText + Enter fallback if Google Meet's React textarea didn't submit on .click()
        if isinstance(res, dict) and not res.get("sent"):
            with _LOCK:
                handle = self._active_tabs.get(session_id)
            if handle:
                try:
                    client: TwinBridgeClient = handle["client"]
                    tab_id = int(handle["tab_id"])
                    self._eval_tab(client, tab_id, "window.__roshiMeetBridge && window.__roshiMeetBridge.openChatPanel()", user_gesture=True)
                    self._eval_tab(client, tab_id, "(() => { const b = document.querySelector('textarea[aria-label*=\"Send a message\"], textarea[name=\"chatTextInput\"]'); if (b) { b.focus(); b.value = ''; } })()", user_gesture=True)
                    client.dispatch("cdp.command", {"tabId": tab_id, "method": "Input.insertText", "params": {"text": clean_text}}, timeout=6.0)
                    for et in ("keyDown", "keyUp"):
                        client.dispatch("cdp.command", {"tabId": tab_id, "method": "Input.dispatchKeyEvent", "params": {"type": et, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13}}, timeout=6.0)
                    res = {"sent": True, "method": "cdp_insert_text_enter"}
                except Exception:
                    pass
        saved = self.vault.add_chat_message(
            session_id=session_id,
            sender=meeting["identity_name"] or meeting["identity_id"],
            text=clean_text,
            is_outgoing=True,
        )
        self.vault.record_action(session_id=session_id, identity_id=meeting["identity_id"], action="send_chat", detail={"result": res})
        return {"dry_run": False, "status": "sent", "message": saved, "browser_result": res}

    def read_chat(self, session_id: str, *, sync_live: bool = True, limit: int = 50) -> dict[str, Any]:
        meeting = self.vault.get_meeting(session_id)
        if not meeting:
            raise KeyError(f"Unknown session_id: {session_id}")
        if sync_live:
            live_msgs = self._eval_session(
                session_id,
                "window.__roshiMeetBridge ? window.__roshiMeetBridge.readChat() : []",
            )
            if isinstance(live_msgs, list):
                existing = {m["text"] for m in self.vault.list_chat_messages(session_id, limit=200)}
                for row in live_msgs:
                    txt = str((row or {}).get("text") or "").strip()
                    if txt and txt not in existing:
                        self.vault.add_chat_message(session_id=session_id, sender="Participant", text=txt, is_outgoing=False)
                        existing.add(txt)
        return {"session_id": session_id, "messages": self.vault.list_chat_messages(session_id, limit=limit)}

    def listen_for_incoming_event(
        self,
        session_id: str,
        *,
        timeout_sec: float = 45.0,
        pause_sec: float = 0.9,
        poll_sec: float = 0.25,
    ) -> dict[str, Any]:
        """Direct Real-Agent Pipe: long-poll live Meet captions AND in-call chat for the next human utterance or chat message.

        Perks the AI's ears (`triggerEarPerk()`) the instant someone starts speaking, waits for them
        to finish (~0.9s pause), records the event in MeetVault, and returns it straight to the REAL AI agent!
        """
        import time

        meeting = self.vault.get_meeting(session_id)
        if not meeting:
            raise KeyError(f"Unknown session_id: {session_id}")

        def _snap_caps() -> list[dict[str, Any]]:
            val = self._eval_session(
                session_id,
                "window.__roshiMeetBridge ? window.__roshiMeetBridge.readCaptionBlocks().filter(b => !b.isSelf) : []",
                timeout=6.0,
            )
            return val if isinstance(val, list) else []

        def _snap_chat() -> list[str]:
            val = self._eval_session(
                session_id,
                "window.__roshiMeetBridge ? window.__roshiMeetBridge.readChat().map(x => x.text) : []",
                timeout=6.0,
            )
            return [str(x) for x in val] if isinstance(val, list) else []

        base_caps = _snap_caps()
        base_cap_tail = str(base_caps[-1]["text"]) if base_caps else ""
        base_cap_sig = json.dumps(base_caps)
        base_chat = _snap_chat()
        base_chat_set = set(base_chat)

        last_cap_sig = base_cap_sig
        pending_speech: dict[str, str] | None = None
        last_speech_change = 0.0
        deadline = time.monotonic() + max(2.0, min(180.0, float(timeout_sec)))

        while time.monotonic() < deadline:
            now = time.monotonic()
            # 1. Check live speech captions
            caps = _snap_caps()
            sig = json.dumps(caps)
            if caps and sig != last_cap_sig:
                newest = caps[-1]
                ntext = str(newest.get("text") or "").strip()
                if ntext and ntext != base_cap_tail:
                    delta = ntext[len(base_cap_tail) :].strip() if (base_cap_tail and ntext.startswith(base_cap_tail)) else ntext
                    if delta:
                        if pending_speech is None:
                            self._eval_session(
                                session_id,
                                "window.__roshiMeetBridge && window.__roshiMeetBridge.triggerEarPerk('ear_perk')",
                                timeout=2.0,
                            )
                        pending_speech = {"speaker": str(newest.get("speaker") or "Speaker"), "text": delta}
                        last_speech_change = now
                last_cap_sig = sig

            if pending_speech and (now - last_speech_change) >= max(0.4, float(pause_sec)):
                try:
                    self.vault.add_caption(session_id=session_id, speaker=pending_speech["speaker"], text=pending_speech["text"])
                except Exception:
                    pass
                return {
                    "event": "speech",
                    "session_id": session_id,
                    "speaker": pending_speech["speaker"],
                    "text": pending_speech["text"],
                }

            # 2. Check in-call chat messages
            chat_now = _snap_chat()
            new_chats = [m for m in chat_now if m not in base_chat_set]
            if new_chats:
                joined = " | ".join(new_chats[-3:])
                try:
                    self.vault.add_chat_message(session_id=session_id, sender="Participant", text=joined, is_outgoing=False)
                except Exception:
                    pass
                return {
                    "event": "chat",
                    "session_id": session_id,
                    "speaker": "Participant",
                    "text": joined,
                    "messages": new_chats,
                }

            time.sleep(max(0.15, float(poll_sec)))

        return {"event": "timeout", "session_id": session_id}
