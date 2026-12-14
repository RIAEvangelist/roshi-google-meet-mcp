---
name: roshi-google-meet-mcp
description: 100% local multi-AI Google Meet MCP — per-AI Google email/Chrome profile/canonical identity avatar, WebRTC mic & camera injection, raise hand, reactions, live captions, in-call chat, SHA-256 FTS5 vault, and Phase 1 + Phase 2 local real-time lip-sync studio (`https://roshi.meet.local/`). Use when configuring an AI identity for Google Meet, joining/participating in a Google Meet call, raising hand, speaking with lip-sync, capturing live captions/chat, or searching past meeting archives.
---

# Roshi's Google Meet MCP

**100% local, multi-AI Google Meet presence and lip-sync avatar studio** (`https://roshi.meet.local/`) for **Hermes**, **OpenClaw**, **Antigravity**, **Codex**, **Claude Code**, **VS Code**, and local scripts.

## 1. Per-AI Identity Setup (Own Email, Chrome Profile, Voice & Avatar)
- Call `manage_identity(action="create", identity_id="...", display_name="...", email="...", voice_profile="...", avatar_image_path="...", accent_color="#38bdf8", video_mode="auto", participation_mode="whisper_approval")`.
- Auto-matches the AI's `email` to its isolated Chrome `--profile-directory` via `connect_browser_profile()`.
- Call `prepare_avatar(identity_id="...")` once per AI to normalize its canonical portrait (`480x360` + `384x384`) and cache face/mouth anchors under `<TWiN/Roshi-MCP>/google-meet/vault/avatars/<identity_id>/`.

## 2. Phase 1 & Phase 2 Local Real-Time Lip-Sync Video
- **Tier 1 (`tier1_portrait_viseme`)**: Always ready, **0 MB VRAM**, `< 20 ms` latency, `20 fps` live viseme mouth animation + natural blinking + breathing sway + speaking aura + raised-hand badge directly on `<canvas>` via WebRTC `canvas.captureStream(20)`.
- **Tier 2 (`tier2_neural_lipsync`)**: Zero-shot per-identity real-time neural lip-sync (**MuseTalk 1.5**, **FasterLivePortrait + JoyVASA**, **Ditto-TalkingHead**, **Wav2Lip-ONNX**) sharing one GPU worker across multiple AIs on the same machine, coordinated with `roshi-model-manager-mcp` (`https://roshi.models.local/`). Auto-falls back to Tier 1 if VRAM is busy.
- Inspect status with `manage_lipsync_engine(action="status")` and preview Tier 2 setup with `manage_lipsync_engine(action="setup_tier2", backend="musetalk", dry_run=True)`.

## 3. Start Calls, Watch Calendars, Accept Invites & Safe Live Participation
- **Start a call**: `start_meeting(mode="instant", identity_id="...", dry_run=True)` opens `meet.google.com/new` in the AI's Chrome profile, or `start_meeting(mode="scheduled", summary="...", start_iso="...", end_iso="...", attendees=[...], dry_run=True)` creates a Google Calendar event with a live Google Meet conference link.
- **Watch calendars & RSVP**: `get_upcoming_meetings(identity_id="...", hours_ahead=24)` lists upcoming Meet calls and pending invites; `respond_to_meeting_invite(event_id="...", response="accepted"|"tentative"|"declined", dry_run=True)` RSVPs under the AI's own email; `manage_calendar_watcher(action="status"|"configure"|"run_once"|"start"|"stop")` monitors upcoming calls and enforces `trusted_organizers` allowlists for opt-in auto-accept / auto-join.
- Always preview joins first: `join_meeting(meeting_url_or_code="...", identity_id="...", dry_run=True)`. Only pass `dry_run=False, confirm_join=True` once authorized.
- Etiquette modes:
  1. `whisper_approval` (default): `speak_in_meeting(...)` stages utterances in the speech queue until approved (`approve_queued_speech` or click **Approve & Speak** in `https://roshi.meet.local/`).
  2. `raise_hand_queue`: Raises hand in Meet and stages utterance until called on/approved.
  3. `live_conversational`: Opt-in automatic turn-taking with instant barge-in auto-mute.
- Live controls: `meeting_action(session_id, action="raise_hand"|"lower_hand"|"mute"|"unmute"|"camera_on"|"camera_off"|"react"|"stop_speaking"|"toggle_captions", reaction="thumbs_up")`.
- Captions, chat & archives: `get_meeting_state`, `read_meeting_captions`, `read_meeting_chat`, `send_meeting_chat(dry_run=True)`, `search_meetings`, and `export_meeting_bundle` (SHA-256 verified Markdown + JSON + manifest).

## 4. Ecosystem & Hosting (`https://roshi.meet.local/`)
- Canonical URL: `https://roshi.meet.local/` (default port `8807`, `auto_start=False`, registered on-demand with `roshi-server-manager-mcp` at `https://roshi.servers.local/`).
- Local-Only (`127.0.0.1`) by default; opt-in Intranet (LAN) hosting with Bearer auth + offline QR via `manage_hosting(action="enable_intranet")` or `roshi-meet-cli hosting enable-intranet`.
- Voice synthesis delegated cleanly to `roshi-speech-mcp` (`https://roshi.speech.local/`); cross-AI coordination via `roshi-agent-board-mcp` (`https://roshi.board.local/`).
