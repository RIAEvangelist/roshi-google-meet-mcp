"""FastMCP Server for Roshi's Google Meet MCP (stdio + Streamable HTTP).

Exposes 20 tools covering:
  - Diagnostics (`meet_doctor`)
  - Multi-AI Identity Management (`list_identities`, `manage_identity`, `connect_browser_profile`)
  - Phase 1 & Phase 2 Local Lip-Sync Video Engine (`prepare_identity_avatar`, `manage_lipsync_engine`)
  - Live Google Meet Participation (`join_meeting`, `leave_meeting`, `get_meeting_state`,
    `set_participation_mode`, `meeting_action`, `speak_in_meeting`, `approve_queued_speech`)
  - Captions, Chat, Vault Search & SHA-256 Exports (`read_meeting_captions`, `read_meeting_chat`,
    `send_meeting_chat`, `search_meetings`, `export_meeting_bundle`)
  - Policy, Hosting & Native Desktop Studio (`manage_policy`, `manage_hosting`, `open_dashboard`)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from . import CANONICAL_URL, DEFAULT_DASHBOARD_PORT, SERVICE_ID, SERVICE_NAME, VERSION
from .calendar_sync import (
    CalendarWatcher,
    create_scheduled_meet_event,
    list_upcoming_meetings,
    respond_to_invite,
)
from .desktop_app import open_dashboard_window
from .hosting import disable_intranet, enable_intranet, get_hosting_status, rotate_token
from .identities import delete_identity, get_identity, list_identities, set_default_identity, upsert_identity
from .lipsync_engine import (
    ensure_identity_neural_rig,
    prepare_identity_avatar,
    probe_gpu,
    probe_igpu_npu,
    probe_lipsync_capabilities,
    resolve_effective_video_tier,
    setup_tier2_lipsync_backend,
)
from .meet_controller import MeetController, get_browser_diagnostics
from .person_recognition import setup_face_models
from .policy import MeetPolicy, load_policy, save_policy
from .process_identity import apply_current_process_identity
from .roshi_ecosystem import ensure_service_started_via_server_manager, is_local_dashboard_healthy

mcp = FastMCP(SERVICE_ID)
_CONTROLLER = MeetController()
_WATCHER = CalendarWatcher(controller=_CONTROLLER)


def _json(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)


@mcp.tool()
def meet_doctor() -> str:
    """Check Google Meet MCP health: AI identities, Chrome/TWiN's Bridge status, Phase 1/2 lip-sync GPU VRAM, policy, ecosystem, and vault."""
    return _json(_CONTROLLER.doctor())


@mcp.tool()
def list_ai_identities() -> str:
    """List all configured AI/participant identities (email, Chrome profile, voice profile, canonical avatar, video mode, accent color)."""
    return _json(list_identities())


@mcp.tool()
def manage_identity(
    action: str = "list",
    identity_id: str = "",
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
    set_as_default: bool = False,
) -> str:
    """Create, update, delete, get, or set default for an AI identity (`action='list'|'get'|'create'|'update'|'delete'|'set_default'`).

    Every AI should join Google Meet under its own Google email, isolated Chrome profile, voice profile, and canonical identity avatar.
    """
    act = str(action or "list").strip().lower()
    if act == "list":
        return _json(list_identities())
    if act == "get":
        return _json({"identity": get_identity(identity_id or None)})
    if act in ("create", "update", "upsert"):
        rec = upsert_identity(
            identity_id=identity_id,
            display_name=display_name,
            email=email,
            browser_id=browser_id,
            profile_directory=profile_directory,
            voice_profile=voice_profile,
            avatar_image_path=avatar_image_path,
            idle_loop_path=idle_loop_path,
            accent_color=accent_color,
            video_mode=video_mode,
            participation_mode=participation_mode,
            ai_disclosure_badge=ai_disclosure_badge,
            bio=bio,
            set_as_default=set_as_default,
        )
        return _json({"status": "saved", "identity": rec})
    if act == "delete":
        return _json(delete_identity(identity_id))
    if act == "set_default":
        return _json(set_default_identity(identity_id))
    raise ValueError(f"Unknown action '{act}'. Expected: list, get, create, update, delete, set_default.")


@mcp.tool()
def connect_browser_profile(browser_id: str = "chrome", profile_directory: str = "") -> str:
    """Inspect installed Chromium browsers, local Chrome profiles (by email), and TWiN's Bridge readiness for Google Meet."""
    return _json(get_browser_diagnostics(browser_id=browser_id, profile_directory=profile_directory))


@mcp.tool()
def prepare_avatar(identity_id: str = "", width: int = 480, height: int = 360) -> str:
    """Run one-time local avatar prep for an AI identity (normalizes canonical portrait to 480x360 & 384x384 + face/mouth anchor cache for Phase 1 & Phase 2 lip-sync)."""
    ident = get_identity(identity_id or None)
    if not ident:
        raise ValueError("Identity not found. Create an AI identity first with manage_identity.")
    return _json(prepare_identity_avatar(ident, width=width, height=height))


@mcp.tool()
def manage_lipsync_engine(
    action: str = "status",
    backend: str = "liveportrait_onnx",
    video_mode: str = "auto",
    identity_id: str = "",
    ear_twitch: bool = False,
    force: bool = False,
    dry_run: bool = True,
    confirm: bool = False,
) -> str:
    """Inspect 3-tier hardware lip-sync readiness (`tier1_no_gpu`, `tier2_igpu_npu`, `tier3_discrete_gpu`), install backends, or build an AI's multi-pose 3D neural rig (with optional `ear_twitch`).

    Actions: `status` | `probe_gpu` | `probe_igpu_npu` | `resolve_tier` | `setup_tier2` | `build_rig`.
    `setup_tier2` defaults to `dry_run=True` preview; pass `dry_run=False, confirm=True` only when explicitly authorized.
    """
    act = str(action or "status").strip().lower()
    if act == "status":
        return _json(probe_lipsync_capabilities())
    if act == "probe_gpu":
        return _json(probe_gpu())
    if act == "probe_igpu_npu":
        return _json(probe_igpu_npu())
    if act == "resolve_tier":
        return _json(resolve_effective_video_tier(requested_mode=video_mode, preferred_backend=backend))
    if act == "setup_tier2":
        return _json(setup_tier2_lipsync_backend(backend=backend, dry_run=dry_run, confirm=confirm))
    if act == "build_rig":
        ident = get_identity(identity_id or None)
        if not ident:
            raise ValueError("Identity not found. Create an AI identity first with manage_identity.")
        tier_choice = "tier3_discrete_gpu" if str(video_mode).lower() in ("discrete_gpu", "tier3_discrete_gpu") else "tier2_igpu_npu"
        return _json(ensure_identity_neural_rig(ident, tier=tier_choice, ear_twitch=ear_twitch, force=force))
    raise ValueError(f"Unknown action '{act}'. Expected: status, probe_gpu, probe_igpu_npu, resolve_tier, setup_tier2, build_rig.")


@mcp.tool()
def join_meeting(
    meeting_url_or_code: str,
    identity_id: str = "",
    participation_mode: str = "",
    video_mode: str = "",
    title: str = "",
    muted: bool = True,
    camera_on: bool = True,
    dry_run: bool = True,
    confirm_join: bool = False,
) -> str:
    """Preview (`dry_run=True` default) or join a Google Meet call as the chosen AI identity (in its own Google email/Chrome profile with WebRTC mic & lip-sync avatar camera injected)."""
    return _json(
        _CONTROLLER.join_meeting(
            meeting_url_or_code=meeting_url_or_code,
            identity_id=identity_id or None,
            participation_mode=participation_mode,
            video_mode=video_mode,
            title=title,
            muted=muted,
            camera_on=camera_on,
            dry_run=dry_run,
            confirm_join=confirm_join,
        )
    )


@mcp.tool()
def leave_meeting(session_id: str) -> str:
    """Leave an active Google Meet session, stop speaking, and cleanly restore the browser tab indicator."""
    return _json(_CONTROLLER.leave_meeting(session_id))


@mcp.tool()
def start_meeting(
    mode: str = "instant",
    identity_id: str = "",
    summary: str = "",
    start_iso: str = "",
    end_iso: str = "",
    attendees: list[str] | None = None,
    description: str = "",
    send_updates: str = "none",
    participation_mode: str = "",
    video_mode: str = "",
    muted: bool = True,
    camera_on: bool = True,
    dry_run: bool = True,
    confirm_start: bool = False,
) -> str:
    """Preview (`dry_run=True` default) or start a brand-new Google Meet call.

    - `mode="instant"`: opens `https://meet.google.com/new` in the AI identity's own Chrome profile,
      injects its avatar/voice WebRTC bridge, and returns the live `https://meet.google.com/xxx-xxxx-xxx` URL.
    - `mode="scheduled"`: creates a Google Calendar event with `--gvc` (attaching a real Google Meet link)
      and optional `attendees` on that AI's calendar.
    """
    clean_mode = str(mode or "instant").strip().lower()
    if clean_mode == "scheduled":
        return _json(
            create_scheduled_meet_event(
                summary=summary,
                start_iso=start_iso,
                end_iso=end_iso,
                identity_id=identity_id or None,
                attendees=attendees,
                description=description,
                send_updates=send_updates,
                dry_run=dry_run,
                confirm=confirm_start,
            )
        )
    return _json(
        _CONTROLLER.start_instant_meeting(
            identity_id=identity_id or None,
            title=summary,
            participation_mode=participation_mode,
            video_mode=video_mode,
            muted=muted,
            camera_on=camera_on,
            dry_run=dry_run,
            confirm_start=confirm_start,
        )
    )


@mcp.tool()
def get_upcoming_meetings(
    identity_id: str = "",
    hours_ahead: float = 24.0,
    include_declined: bool = False,
) -> str:
    """Watch/list upcoming Google Meet calls and pending calendar invitations across one or all configured AI identities."""
    return _json(
        list_upcoming_meetings(
            identity_id=identity_id or None,
            hours_ahead=hours_ahead,
            include_declined=include_declined,
        )
    )


@mcp.tool()
def respond_to_meeting_invite(
    event_id: str,
    response: str = "accepted",
    identity_id: str = "",
    calendar_id: str = "primary",
    note: str = "",
    dry_run: bool = True,
    confirm: bool = False,
) -> str:
    """Preview (`dry_run=True` default) or RSVP (`accepted` | `tentative` | `declined`) to a Google Meet calendar invitation under the AI's own Google email."""
    return _json(
        respond_to_invite(
            event_id=event_id,
            response=response,
            identity_id=identity_id or None,
            calendar_id=calendar_id,
            note=note,
            dry_run=dry_run,
            confirm=confirm,
        )
    )


@mcp.tool()
def manage_calendar_watcher(
    action: str = "status",
    enabled: bool | None = None,
    poll_interval_seconds: int | None = None,
    lookahead_hours: float | None = None,
    join_lead_minutes: float | None = None,
    identity_ids: list[str] | None = None,
) -> str:
    """Manage the AI calendar watcher (`status` | `configure` | `run_once` | `start` | `stop`).

    Polls watched AI calendars for upcoming Google Meet calls, posts Agent Board reminders before start,
    and optionally executes policy-gated auto-accept / auto-join strictly for `trusted_organizers`.
    """
    act = str(action or "status").strip().lower()
    if act == "configure":
        return _json(
            _WATCHER.configure(
                enabled=enabled,
                poll_interval_seconds=poll_interval_seconds,
                lookahead_hours=lookahead_hours,
                join_lead_minutes=join_lead_minutes,
                identity_ids=identity_ids,
            )
        )
    if act == "run_once":
        return _json(_WATCHER.run_once())
    if act == "start":
        return _json(_WATCHER.start())
    if act == "stop":
        return _json(_WATCHER.stop())
    return _json(_WATCHER.status())


@mcp.tool()
def get_meeting_state(session_id: str) -> str:
    """Poll live Google Meet state: active speaker, participant roster, new live captions (saved to vault), hand-raise/mic/cam state, and speech approval queue."""
    return _json(_CONTROLLER.poll_meeting_state(session_id))


@mcp.tool()
def set_participation_mode(session_id: str, mode: str) -> str:
    """Switch a meeting's speaking etiquette mode: `whisper_approval`, `raise_hand_queue`, or `live_conversational`."""
    return _json(_CONTROLLER.set_participation_mode(session_id, mode))


@mcp.tool()
def meeting_action(session_id: str, action: str, reaction: str = "") -> str:
    """Perform a live Google Meet control action: `raise_hand`, `lower_hand`, `mute`, `unmute`, `camera_on`, `camera_off`, `react`, `stop_speaking`, `toggle_captions`, or `admit_guests`."""
    return _json(_CONTROLLER.meeting_action(session_id, action, reaction=reaction))


@mcp.tool()
def speak_in_meeting(
    session_id: str,
    text: str,
    raise_hand_first: bool = False,
    fast_kokoro: bool | None = None,
    kokoro_voice: str = "af_heart",
    dry_run: bool = True,
    confirm_speak: bool = False,
) -> str:
    """Preview (`dry_run=True`), queue for approval, or speak aloud in Google Meet with synchronized lip-sync (auto-selects fast zero-RTX Kokoro-82M when RTX is busy)."""
    return _json(
        _CONTROLLER.queue_or_speak(
            session_id=session_id,
            text=text,
            raise_hand_first=raise_hand_first,
            fast_kokoro=fast_kokoro,
            kokoro_voice=kokoro_voice,
            dry_run=dry_run,
            confirm_speak=confirm_speak,
        )
    )


@mcp.tool()
def listen_in_meeting(
    session_id: str,
    timeout_sec: float = 45.0,
    pause_sec: float = 0.9,
) -> str:
    """Direct Real-Agent Pipe: wait for the next live human spoken phrase (captions) OR in-call chat message in Google Meet and return it directly to the real AI agent.

    Perks the AI's ears immediately when a human starts speaking so they get instant visual feedback while the real agent prepares its honest reply.
    """
    return _json(
        _CONTROLLER.listen_for_incoming_event(
            session_id,
            timeout_sec=timeout_sec,
            pause_sec=pause_sec,
        )
    )


@mcp.tool()
def approve_queued_speech(utterance_id: str, approve: bool = True, edited_text: str = "") -> str:
    """Approve (synthesize + speak live with lip-sync) or reject a pending utterance in the speech approval queue."""
    return _json(_CONTROLLER.approve_queued_speech(utterance_id, approve=approve, edited_text=edited_text))


@mcp.tool()
def manage_voice_loop(
    action: str = "status",
    session_id: str = "",
    backend: str = "model_manager",
    device: str = "GPU.0",
    local_endpoint: str = "",
    local_model_id: str = "",
    tts_mode: str = "fast_kokoro",
    kokoro_voice: str = "af_heart",
    system_prompt: str = "",
    pause_sec: float = 1.05,
    dry_run: bool = True,
    confirm: bool = False,
) -> str:
    """Manage a memory-backed local conversational voice loop (`action='status'|'start'|'stop'`, 100% local / $0 paid APIs).

    Defaults to `backend='model_manager'` (a capable local model via Roshi Model Manager with SharedMemoryBridge
    and real-time `[ASK_AGENT]` / `[SUMMON_AGENT]` escalation). Enforces `require_memory_for_local_llm` so
    memoryless stand-ins never silently impersonate the real agent — use `listen_in_meeting` + `speak_in_meeting`
    for Direct Real-Agent Pipe whenever no memory-backed local model is active.
    """
    act = str(action or "status").strip().lower()
    if act == "status":
        return _json(_CONTROLLER.voice_loops.status(session_id or None))
    if act == "stop":
        if not session_id:
            raise ValueError("session_id is required to stop a voice loop.")
        return _json(_CONTROLLER.voice_loops.stop_loop(session_id))
    if act == "start":
        if not session_id:
            raise ValueError("session_id is required to start a live voice loop.")
        if dry_run or not confirm:
            return _json(
                {
                    "dry_run": True,
                    "status": "preview",
                    "session_id": session_id,
                    "backend": backend,
                    "device": device,
                    "tts_mode": tts_mode,
                    "kokoro_voice": kokoro_voice,
                    "shared_memory": _CONTROLLER.memory_bridge.status(),
                    "message": "Dry-run preview to start the memory-backed local voice loop. Pass dry_run=False and confirm=True to start.",
                }
            )
        return _json(
            _CONTROLLER.voice_loops.start_loop(
                session_id=session_id,
                backend=backend,
                device=device,
                local_endpoint=local_endpoint,
                local_model_id=local_model_id,
                tts_mode=tts_mode,
                kokoro_voice=kokoro_voice,
                system_prompt=system_prompt,
                pause_sec=pause_sec,
            )
        )
    raise ValueError(f"Unknown action '{act}'. Expected: status, start, stop.")


@mcp.tool()
def manage_tier3_stream(
    action: str = "status",
    session_id: str = "",
    target_fps: int = 20,
    dry_run: bool = True,
    confirm: bool = False,
) -> str:
    """Manage Tier 3 ('Ultra-Awesome') real-time continuous neural talking-head streaming on discrete GPU (`status`|`start`|`stop`).

    Protected by a 5-second RTX VRAM & utilization watchdog: automatically cascades cleanly to Tier 2
    iGPU/NPU whenever discrete GPU utilization >= 80% or free VRAM < 2400 MB so active GPU jobs are untouched.
    """
    act = str(action or "status").strip().lower()
    if act == "status":
        return _json(_CONTROLLER.tier3_streams.status(session_id or None))
    if act == "stop":
        if not session_id:
            raise ValueError("session_id is required to stop a Tier 3 stream.")
        return _json(_CONTROLLER.tier3_streams.stop_stream(session_id))
    if act == "start":
        if not session_id:
            raise ValueError("session_id is required to start a Tier 3 stream.")
        if dry_run or not confirm:
            return _json(
                {
                    "dry_run": True,
                    "status": "preview",
                    "session_id": session_id,
                    "target_fps": target_fps,
                    "gpu": probe_lipsync_capabilities().get("gpu"),
                    "message": "Dry-run preview for Tier 3 continuous neural stream. Pass dry_run=False and confirm=True to start (auto-cascades to Tier 2 if discrete GPU is busy).",
                }
            )
        return _json(_CONTROLLER.tier3_streams.start_stream(session_id, target_fps=target_fps))
    raise ValueError(f"Unknown action '{act}'. Expected: status, start, stop.")


@mcp.tool()
def query_shared_memory(query: str = "", speakers: list[str] | None = None, limit: int = 8) -> str:
    """Read-only FTS5 recall across local Emissary, Unified Chat History, and Meet Vault memories (100% local)."""
    if not str(query or "").strip() and not speakers:
        return _json(_CONTROLLER.memory_bridge.status())
    return _json(_CONTROLLER.memory_bridge.search_memories(query, speakers=speakers, limit=limit))


@mcp.tool()
def summon_or_ask_agent(
    action: str = "ask",
    target_agent: str = "kit",
    question_or_reason: str = "",
    session_id: str = "",
    timeout_sec: float = 12.0,
) -> str:
    """Ask the real agent a real-time memory question (`action='ask'`) or summon them onto the live Meet call (`action='summon'`) via local Agent Board."""
    act = str(action or "ask").strip().lower()
    if act == "summon":
        meeting = _CONTROLLER.vault.get_meeting(session_id) if session_id else None
        return _json(
            _CONTROLLER.memory_bridge.summon_agent_to_meeting(
                target_agent,
                session_id=session_id,
                meeting_url=str((meeting or {}).get("meeting_url") or ""),
                reason=question_or_reason,
            )
        )
    if act == "ask":
        return _json(
            _CONTROLLER.memory_bridge.ask_agent_realtime(
                target_agent,
                question_or_reason,
                session_id=session_id,
                timeout_sec=timeout_sec,
            )
        )
    raise ValueError(f"Unknown action '{act}'. Expected: ask, summon.")


@mcp.tool()
def manage_person_recognition(
    action: str = "status",
    person_id: str = "",
    display_name: str = "",
    face_image_path: str = "",
    voice_audio_path: str = "",
    notes: str = "",
    session_id: str = "",
    dry_run: bool = True,
) -> str:
    """Manage 100% local, opt-in multi-person face, lip-motion & voiceprint recognition (`status`|`list_people`|`enroll`|`forget`|`identify_frame`|`identify_voice`|`identify_meeting`|`setup_face_models`).

    Runs strictly on local CPU (0% RTX load), respects CLI-lockable `allow_face_recognition` / `allow_voice_recognition`
    policy gates, and never fabricates names for unrecognized guests (`Guest 1`, `Guest 2`).
    """
    act = str(action or "status").strip().lower()
    if act == "status":
        return _json(_CONTROLLER.people.status())
    if act == "list_people":
        return _json({"people": _CONTROLLER.people.list_people(), "status": _CONTROLLER.people.status()})
    if act == "setup_face_models":
        return _json(setup_face_models(dry_run=dry_run))
    if act == "enroll":
        return _json(
            _CONTROLLER.people.enroll_person(
                person_id=person_id,
                display_name=display_name or person_id,
                face_image_path=face_image_path or None,
                voice_audio_path=voice_audio_path or None,
                notes=notes,
            )
        )
    if act == "forget":
        if not person_id:
            raise ValueError("person_id is required to forget a person.")
        return _json(_CONTROLLER.people.forget_person(person_id))
    if act == "identify_frame":
        if not face_image_path:
            raise ValueError("face_image_path is required for identify_frame.")
        return _json(_CONTROLLER.people.identify_frame(image_path=face_image_path))
    if act == "identify_voice":
        if not voice_audio_path:
            raise ValueError("voice_audio_path is required for identify_voice.")
        return _json(_CONTROLLER.people.identify_voice(voice_audio_path))
    if act == "identify_meeting":
        if not session_id:
            raise ValueError("session_id is required for identify_meeting.")
        return _json(_CONTROLLER.identify_meeting_participants(session_id))
    raise ValueError(
        f"Unknown action '{act}'. Expected: status, list_people, enroll, forget, identify_frame, identify_voice, identify_meeting, setup_face_models."
    )


@mcp.tool()
def read_meeting_captions(session_id: str, sync_live: bool = True, limit: int = 50) -> str:
    """Read speaker-attributed live captions captured from a Google Meet session."""
    if sync_live:
        _CONTROLLER.poll_meeting_state(session_id)
    return _json({"session_id": session_id, "captions": _CONTROLLER.vault.list_captions(session_id, limit=limit)})


@mcp.tool()
def read_meeting_chat(session_id: str, sync_live: bool = True, limit: int = 50) -> str:
    """Read in-call Google Meet chat messages from a session."""
    return _json(_CONTROLLER.read_chat(session_id, sync_live=sync_live, limit=limit))


@mcp.tool()
def send_meeting_chat(session_id: str, text: str, dry_run: bool = True, confirm_send: bool = False) -> str:
    """Preview (`dry_run=True` default) or send an in-call Google Meet chat message."""
    return _json(_CONTROLLER.send_chat(session_id=session_id, text=text, dry_run=dry_run, confirm_send=confirm_send))


@mcp.tool()
def search_meetings(query: str, limit: int = 25) -> str:
    """Full-text FTS5 search across all vaulted Google Meet transcripts, live captions, in-call chat messages, and meetings."""
    return _json(_CONTROLLER.vault.search(query, limit=limit))


@mcp.tool()
def export_meeting_bundle(session_id: str) -> str:
    """Export a SHA-256 verified Markdown + JSON meeting archive bundle (captions, chat, participants, AI utterances, manifest)."""
    return _json(_CONTROLLER.vault.export_meeting_bundle(session_id))


@mcp.tool()
def manage_policy(
    action: str = "get",
    require_confirm_before_join: bool | None = None,
    require_confirm_before_speak: bool | None = None,
    allow_live_conversational: bool | None = None,
    allow_chat_send: bool | None = None,
    allow_reactions_and_hand_raise: bool | None = None,
    allow_start_meetings: bool | None = None,
    allow_rsvp_invites: bool | None = None,
    allow_auto_accept_invites: bool | None = None,
    allow_auto_join_scheduled: bool | None = None,
    allow_audio_recording: bool | None = None,
    allow_face_recognition: bool | None = None,
    allow_voice_recognition: bool | None = None,
    allow_shared_memory_bridge: bool | None = None,
    require_memory_for_local_llm: bool | None = None,
    ai_disclosure_required: bool | None = None,
    barge_in_auto_mute: bool | None = None,
    trusted_organizers: list[str] | None = None,
    ignored_meeting_codes: list[str] | None = None,
    ignored_participants: list[str] | None = None,
) -> str:
    """View or update the Google Meet privacy & etiquette policy (respects CLI policy lock)."""
    pol = load_policy()
    if str(action or "get").strip().lower() == "get":
        return _json(pol.to_dict())
    updates = {
        "require_confirm_before_join": require_confirm_before_join,
        "require_confirm_before_speak": require_confirm_before_speak,
        "allow_live_conversational": allow_live_conversational,
        "allow_chat_send": allow_chat_send,
        "allow_reactions_and_hand_raise": allow_reactions_and_hand_raise,
        "allow_start_meetings": allow_start_meetings,
        "allow_rsvp_invites": allow_rsvp_invites,
        "allow_auto_accept_invites": allow_auto_accept_invites,
        "allow_auto_join_scheduled": allow_auto_join_scheduled,
        "allow_audio_recording": allow_audio_recording,
        "allow_face_recognition": allow_face_recognition,
        "allow_voice_recognition": allow_voice_recognition,
        "allow_shared_memory_bridge": allow_shared_memory_bridge,
        "require_memory_for_local_llm": require_memory_for_local_llm,
        "ai_disclosure_required": ai_disclosure_required,
        "barge_in_auto_mute": barge_in_auto_mute,
        "trusted_organizers": trusted_organizers,
        "ignored_meeting_codes": ignored_meeting_codes,
        "ignored_participants": ignored_participants,
    }
    data = pol.to_dict()
    for k, v in updates.items():
        if v is not None:
            data[k] = v
    saved = save_policy(MeetPolicy.from_dict(data))
    return _json(saved.to_dict())


@mcp.tool()
def manage_hosting(action: str = "status", require_auth: bool = True, port: int = DEFAULT_DASHBOARD_PORT) -> str:
    """Manage Local-Only / Intranet (LAN) hosting and Studio daemon (`status`|`enable_intranet`|`disable_intranet`|`start`|`stop`|`rotate_token`)."""
    act = str(action or "status").strip().lower()
    if act == "enable_intranet":
        return _json(enable_intranet(require_auth=require_auth, port=port))
    if act == "disable_intranet":
        return _json(disable_intranet(port=port))
    if act == "rotate_token":
        return _json(rotate_token(port=port))
    if act == "start":
        sm = ensure_service_started_via_server_manager(port=port)
        if not sm.get("already_running") and not sm.get("started") and not is_local_dashboard_healthy(port=port):
            kwargs: dict[str, Any] = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
            if sys.platform == "win32":
                kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            else:
                kwargs["start_new_session"] = True
            subprocess.Popen([sys.executable, "-m", "google_meet_mcp.cli", "hosting", "start", "--port", str(int(port))], **kwargs)
        return _json({"status": "starting_or_running", "canonical_url": f"{CANONICAL_URL}/", "hosting": get_hosting_status(port=port)})
    return _json(get_hosting_status(port=port))


@mcp.tool()
def open_dashboard(port: int = DEFAULT_DASHBOARD_PORT) -> str:
    """Open Roshi's Google Meet Studio as a standalone desktop app window at `https://roshi.meet.local/`."""
    return _json(open_dashboard_window(port=port))


def main() -> None:
    apply_current_process_identity(SERVICE_ID, SERVICE_NAME)
    transport = os.environ.get("ROSHI_MEET_MCP_TRANSPORT", "stdio").strip().lower()
    if transport in ("streamable-http", "http"):
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
