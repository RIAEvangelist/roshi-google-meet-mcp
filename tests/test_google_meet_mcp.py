"""Comprehensive unit & integration tests for Roshi's Google Meet MCP (strictly synthetic fixtures)."""

from __future__ import annotations

import json
import math
import struct
import threading
import urllib.request
import wave
from pathlib import Path

import pytest

from google_meet_mcp.calendar_sync import (
    CalendarWatcher,
    create_scheduled_meet_event,
    extract_meet_link_from_event,
    list_upcoming_meetings,
    respond_to_invite,
)
from google_meet_mcp.dashboard import create_dashboard_server
from google_meet_mcp.hosting import authorize_request, disable_intranet, enable_intranet, get_hosting_status, rotate_token
from google_meet_mcp.identities import delete_identity, get_identity, list_identities, set_default_identity, upsert_identity
from google_meet_mcp.lipsync_engine import (
    extract_viseme_timeline,
    get_avatar_data_uri,
    prepare_identity_avatar,
    resolve_effective_video_tier,
    setup_tier2_lipsync_backend,
)
from google_meet_mcp.meet_bridge_js import build_bootstrap_call_js
from google_meet_mcp.meet_controller import MeetController, normalize_meet_url
from google_meet_mcp.policy import MeetPolicy, PolicyLockedError, PolicyViolationError, load_policy, save_policy, set_policy_cli_lock
from google_meet_mcp.vault import MeetVault


def _make_sample_wav(path: Path, duration_sec: float = 0.6, freq_hz: float = 440.0) -> Path:
    rate = 16000
    n = int(rate * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            # Modulate amplitude so we get both loud vowel and silent frames
            env = 0.8 if (i // 2400) % 2 == 0 else 0.01
            val = int(32767 * env * math.sin(2.0 * math.pi * freq_hz * (i / rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return path


def _make_sample_png(path: Path) -> Path:
    try:
        from PIL import Image

        im = Image.new("RGB", (256, 256), color=(24, 48, 86))
        im.save(path, format="PNG")
    except Exception:
        # Minimal valid 1x1 PNG fallback
        path.write_bytes(
            bytes.fromhex(
                "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
                "0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082"
            )
        )
    return path


def test_normalize_meet_url():
    code, url = normalize_meet_url("https://meet.google.com/abc-defg-hij?authuser=1")
    assert code == "abc-defg-hij"
    assert url == "https://meet.google.com/abc-defg-hij"
    code2, url2 = normalize_meet_url("XYZ-1234-LMN")
    assert code2 == "xyz-1234-lmn"
    assert url2 == "https://meet.google.com/XYZ-1234-LMN" or url2.lower().endswith("xyz-1234-lmn")


def test_multi_ai_identities_crud(tmp_path: Path):
    cfg = tmp_path / "state"
    avatar_a = _make_sample_png(tmp_path / "avatar_alpha.png")
    avatar_b = _make_sample_png(tmp_path / "avatar_beta.png")

    rec_a = upsert_identity(
        identity_id="ai-alpha",
        display_name="Alpha (AI)",
        email="alpha@example.com",
        profile_directory="Profile 1",
        voice_profile="alpha-voice",
        avatar_image_path=str(avatar_a),
        accent_color="#38bdf8",
        video_mode="auto",
        participation_mode="whisper_approval",
        config_dir=cfg,
    )
    assert rec_a["is_default"] is True
    assert rec_a["avatar_exists"] is True
    assert len(rec_a["avatar_sha256"]) == 64

    rec_b = upsert_identity(
        identity_id="ai-beta",
        display_name="Beta (AI)",
        email="beta@example.com",
        profile_directory="Profile 2",
        voice_profile="beta-voice",
        avatar_image_path=str(avatar_b),
        accent_color="#d4a853",
        video_mode="portrait_viseme",
        participation_mode="raise_hand_queue",
        config_dir=cfg,
    )
    assert rec_b["is_default"] is False

    listed = list_identities(cfg)
    assert listed["count"] == 2
    assert listed["default_identity_id"] == "ai-alpha"

    set_default_identity("ai-beta", cfg)
    assert get_identity(None, cfg)["identity_id"] == "ai-beta"

    deleted = delete_identity("ai-beta", cfg)
    assert deleted["deleted"] is True
    assert deleted["default_identity_id"] == "ai-alpha"


def test_policy_enforcement_and_cli_lock(tmp_path: Path):
    cfg = tmp_path / "state"
    pol = load_policy(cfg)
    assert pol.require_confirm_before_join is True
    assert pol.ai_disclosure_required is True
    assert pol.allow_audio_recording is False

    pol.ignored_meeting_codes = ["aaa-bbbb-ccc"]
    pol.ignored_participants = ["Restricted Guest"]
    pol.redaction_patterns = [r"\b\d{3}-\d{2}-\d{4}\b"]
    save_policy(pol, cfg)

    loaded = load_policy(cfg)
    with pytest.raises(PolicyViolationError):
        loaded.check_meeting_allowed("https://meet.google.com/aaa-bbbb-ccc")
    assert loaded.is_participant_ignored("Restricted Guest") is True
    assert loaded.redact_text("ID is 123-45-6789") == "ID is [REDACTED]"

    set_policy_cli_lock(True, cfg)
    with pytest.raises(PolicyLockedError):
        save_policy(MeetPolicy(require_confirm_before_join=False), cfg)
    set_policy_cli_lock(False, cfg)
    save_policy(MeetPolicy(allow_live_conversational=True), cfg)
    assert load_policy(cfg).allow_live_conversational is True


def test_lipsync_viseme_avatar_and_tier_fallback(tmp_path: Path):
    wav = _make_sample_wav(tmp_path / "speech.wav", duration_sec=0.5)
    tl = extract_viseme_timeline(wav, fps=20)
    assert tl["fps"] == 20
    assert tl["frame_count"] >= 8
    assert any(f["viseme"] == "SIL" for f in tl["frames"])
    assert any(f["open"] > 0.2 for f in tl["frames"])

    avatar = _make_sample_png(tmp_path / "portrait.png")
    ident = {
        "identity_id": "ai-alpha",
        "display_name": "Alpha (AI)",
        "avatar_image_path": str(avatar),
        "accent_color": "#38bdf8",
    }
    prep = prepare_identity_avatar(ident, avatars_dir=tmp_path / "avatars")
    assert prep["status"] == "prepared"
    assert Path(prep["meta_path"]).is_file()
    data_uri = get_avatar_data_uri(ident, avatars_dir=tmp_path / "avatars")
    assert data_uri.startswith("data:image/")

    tier = resolve_effective_video_tier(requested_mode="auto", cache_dir=tmp_path / "empty_lipsync")
    assert tier["tier"] == "tier1_no_gpu"
    assert "Tier 1" in tier["fallback_reason"]

    explicit_t1 = resolve_effective_video_tier(requested_mode="no_gpu", cache_dir=tmp_path / "empty_lipsync")
    assert explicit_t1["tier"] == "tier1_no_gpu"
    assert explicit_t1["device"] == "canvas2d"

    explicit_t2 = resolve_effective_video_tier(requested_mode="igpu_npu", cache_dir=tmp_path / "empty_lipsync")
    assert explicit_t2["tier"] == "tier1_no_gpu"
    assert "Tier 2" in explicit_t2["fallback_reason"]

    setup_preview_lp = setup_tier2_lipsync_backend(backend="liveportrait_onnx", dry_run=True, cache_dir=tmp_path / "empty_lipsync")
    assert setup_preview_lp["dry_run"] is True
    assert setup_preview_lp["plan"]["backend"] == "liveportrait_onnx"
    assert setup_preview_lp["plan"]["tier"] == "tier2_igpu_npu"
    assert setup_preview_lp["plan"]["estimated_vram_mb"] == 0

    setup_preview = setup_tier2_lipsync_backend(backend="musetalk", dry_run=True, cache_dir=tmp_path / "empty_lipsync")
    assert setup_preview["dry_run"] is True
    assert setup_preview["plan"]["backend"] == "musetalk"
    assert setup_preview["plan"]["tier"] == "tier3_discrete_gpu"


def test_vault_fts5_and_sha256_export(tmp_path: Path):
    cfg = tmp_path / "state"
    vault = MeetVault(vault_dir=tmp_path / "vault", config_dir=cfg)
    m = vault.create_meeting(
        meeting_code="abc-defg-hij",
        meeting_url="https://meet.google.com/abc-defg-hij",
        identity_id="ai-alpha",
        identity_email="alpha@example.com",
        identity_name="Alpha (AI)",
        title="Architecture Sync",
    )
    sid = m["session_id"]
    vault.add_caption(session_id=sid, speaker="Jane Doe", text="Let us review the WebRTC lip-sync pipeline.")
    vault.add_chat_message(session_id=sid, sender="Alpha (AI)", text="Sharing benchmark notes now.", is_outgoing=True)
    vault.upsert_participants(sid, [{"display_name": "Jane Doe", "is_speaking": True}])
    utt = vault.enqueue_speech(session_id=sid, identity_id="ai-alpha", text="Hello team, Alpha here.")
    assert utt["status"] == "pending_approval"

    hits = vault.search("lip-sync")
    assert len(hits["captions"]) == 1
    assert "WebRTC" in hits["captions"][0]["text"]

    exp = vault.export_meeting_bundle(sid, exports_dir=tmp_path / "exports")
    assert Path(exp["manifest_path"]).is_file()
    assert len(exp["manifest_sha256"]) == 64
    assert len(exp["files"]) == 2


def test_controller_dry_run_safety_gates(tmp_path: Path):
    cfg = tmp_path / "state"
    upsert_identity(
        identity_id="ai-alpha",
        display_name="Alpha (AI)",
        email="alpha@example.com",
        voice_profile="alpha-voice",
        config_dir=cfg,
    )
    ctrl = MeetController(config_dir=cfg, vault_dir=tmp_path / "vault", avatars_dir=tmp_path / "avatars", audio_dir=tmp_path / "audio")

    join_prev = ctrl.join_meeting(meeting_url_or_code="abc-defg-hij", identity_id="ai-alpha", dry_run=True)
    assert join_prev["dry_run"] is True
    assert join_prev["preview"]["identity_email"] == "alpha@example.com"

    # Simulate an active meeting session in vault to test speech queue & chat dry-run
    m = ctrl.vault.create_meeting(
        meeting_code="abc-defg-hij",
        meeting_url="https://meet.google.com/abc-defg-hij",
        identity_id="ai-alpha",
        identity_email="alpha@example.com",
        identity_name="Alpha (AI)",
    )
    sid = m["session_id"]

    q = ctrl.queue_or_speak(session_id=sid, text="I have a quick update on local lip-sync.", raise_hand_first=True, dry_run=False)
    assert q["status"] == "queued_for_approval"
    assert ctrl.vault.get_meeting(sid)["hand_raised"] is True

    rej = ctrl.approve_queued_speech(q["utterance"]["utterance_id"], approve=False)
    assert rej["status"] == "rejected"

    chat_prev = ctrl.send_chat(session_id=sid, text="Hello everyone!", dry_run=True)
    assert chat_prev["dry_run"] is True

    js = build_bootstrap_call_js({"sessionId": sid, "displayName": "Alpha (AI)"})
    assert "__roshiMeetBridge" in js
    assert "getUserMedia" in js
    assert "loadNeuralRigFrames" in js
    assert "renderNeuralRigFrame" in js
    assert "triggerEarPerk" in js
    assert "muteTabSpeakers" in js
    assert ctrl.voice_loops.status(sid)["running"] is False


def test_hosting_and_dashboard_http(tmp_path: Path):
    cfg = tmp_path / "state"
    st = get_hosting_status(cfg)
    assert st["mode"] == "local_only"

    ok, _ = authorize_request("127.0.0.1", {}, cfg)
    assert ok is True
    ok_lan, _ = authorize_request("192.168.1.44", {}, cfg)
    assert ok_lan is False

    en = enable_intranet(cfg, require_auth=True)
    assert en["mode"] == "intranet"
    assert en["token_configured"] is True
    rot = rotate_token(cfg)
    assert rot["token_preview"] != en["token_preview"] or rot["token_configured"]
    dis = disable_intranet(cfg)
    assert dis["mode"] == "local_only"

    ctrl = MeetController(config_dir=cfg, vault_dir=tmp_path / "vault", avatars_dir=tmp_path / "avatars", audio_dir=tmp_path / "audio")
    server, port = create_dashboard_server(host="127.0.0.1", port=0, controller=ctrl, config_dir=cfg)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/api/v1/health", timeout=3.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["service_id"] == "roshi-google-meet-mcp"
        with opener.open(f"http://127.0.0.1:{port}/manifest.webmanifest", timeout=3.0) as resp:
            mf = json.loads(resp.read().decode("utf-8"))
            assert mf["display"] == "standalone"
        with opener.open(f"http://127.0.0.1:{port}/", timeout=3.0) as resp:
            html = resp.read().decode("utf-8")
            assert "Roshi's Google Meet Studio" in html
            assert "previewCanvas" in html
            assert "Calendar & Invites" in html
        with opener.open(f"http://127.0.0.1:{port}/api/v1/calendar/watcher", timeout=3.0) as resp:
            wst = json.loads(resp.read().decode("utf-8"))
            assert wst["running"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_calendar_watcher_start_meeting_and_invite_rsvp(tmp_path: Path):
    import datetime as dt

    cfg = tmp_path / "state"
    upsert_identity(
        identity_id="ai-alpha",
        display_name="Alpha (AI)",
        email="alpha@example.com",
        config_dir=cfg,
    )
    pol = load_policy(cfg)
    pol.trusted_organizers = ["host@example.com"]
    pol.ignored_meeting_codes = ["zzz-yyyy-xxx"]
    save_policy(pol, cfg)

    code, url = extract_meet_link_from_event(
        {"conferenceData": {"entryPoints": [{"uri": "https://meet.google.com/abc-defg-hij"}]}}
    )
    assert code == "abc-defg-hij"
    assert url == "https://meet.google.com/abc-defg-hij"

    soon = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=1)).isoformat()
    later = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=31)).isoformat()
    (cfg / "local_calendar_events.json").write_text(
        json.dumps(
            [
                {
                    "id": "ev-001",
                    "identity_id": "ai-alpha",
                    "summary": "Design Review",
                    "hangoutLink": "https://meet.google.com/abc-defg-hij",
                    "start": {"dateTime": soon},
                    "end": {"dateTime": later},
                    "organizer": {"email": "host@example.com"},
                    "attendees": [{"email": "alpha@example.com", "responseStatus": "needsAction"}],
                },
                {
                    "id": "ev-blocked",
                    "identity_id": "ai-alpha",
                    "summary": "Ignored Meeting",
                    "hangoutLink": "https://meet.google.com/zzz-yyyy-xxx",
                    "start": {"dateTime": soon},
                    "end": {"dateTime": later},
                },
            ]
        ),
        encoding="utf-8",
    )

    upcoming = list_upcoming_meetings(identity_id="ai-alpha", hours_ahead=4, config_dir=cfg)
    assert upcoming["count"] == 1
    ev = upcoming["events"][0]
    assert ev["event_id"] == "ev-001"
    assert ev["organizer_trusted"] is True
    assert ev["self_rsvp"] == "needsAction"

    rsvp_prev = respond_to_invite(event_id="ev-001", response="accepted", identity_id="ai-alpha", dry_run=True, config_dir=cfg)
    assert rsvp_prev["dry_run"] is True
    assert rsvp_prev["preview"]["response"] == "accepted"

    sched_prev = create_scheduled_meet_event(
        summary="AI Sync",
        start_iso=soon,
        end_iso=later,
        identity_id="ai-alpha",
        attendees=["host@example.com"],
        dry_run=True,
        config_dir=cfg,
    )
    assert sched_prev["dry_run"] is True
    assert sched_prev["preview"]["attach_google_meet"] is True

    ctrl = MeetController(config_dir=cfg, vault_dir=tmp_path / "vault", avatars_dir=tmp_path / "avatars", audio_dir=tmp_path / "audio")
    inst_prev = ctrl.start_instant_meeting(identity_id="ai-alpha", title="Quick Sync", dry_run=True)
    assert inst_prev["dry_run"] is True
    assert inst_prev["preview"]["launch_url"] == "https://meet.google.com/new"

    watcher = CalendarWatcher(controller=ctrl, config_dir=cfg)
    watcher.configure(join_lead_minutes=5.0, identity_ids=["ai-alpha"])
    run_res = watcher.run_once()
    assert run_res["upcoming_count"] == 1
    assert any(a["action"] == "notified_upcoming" for a in run_res["actions_taken"])


def test_resilient_virtual_mic_and_single_owner_session_reuse(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "state"
    upsert_identity(
        identity_id="ai-alpha",
        display_name="Alpha (AI)",
        email="alpha@example.com",
        voice_profile="alpha-voice",
        config_dir=cfg,
    )
    js = build_bootstrap_call_js({"sessionId": "meet-test", "displayName": "Alpha (AI)"})
    assert "createLiveAudioTrack" in js
    assert "masterAudioBus" in js
    assert "getAudioStatus" in js
    assert "enable_captions" in js
    assert "Microphone problem" in js
    assert "DOMContentLoaded" in js

    ctrl = MeetController(config_dir=cfg, vault_dir=tmp_path / "vault", avatars_dir=tmp_path / "avatars", audio_dir=tmp_path / "audio")
    existing = ctrl.vault.create_meeting(
        meeting_code="abc-defg-hij",
        meeting_url="https://meet.google.com/abc-defg-hij",
        identity_id="ai-alpha",
        identity_email="alpha@example.com",
        identity_name="Alpha (AI)",
        status="active",
        tab_id=4242,
    )

    class _FakeClient:
        def dispatch(self, action, params, timeout=10.0):
            if action == "tabs.list":
                return {"tabs": [{"id": 4242, "url": "https://meet.google.com/abc-defg-hij", "status": "complete"}]}
            return {"value": {"installed": True, "reused": True}}

    monkeypatch.setattr(ctrl, "_connect_bridge_for_identity", lambda ident, target_url="": _FakeClient())
    monkeypatch.setattr(ctrl, "_eval_tab", lambda client, tab_id, expr, timeout=12.0, user_gesture=False: {"installed": True, "liveTrackCount": 1})
    monkeypatch.setattr(ctrl, "_push_neural_rig_to_tab", lambda client, tab_id, ident, tier_info: {"pushed": False})

    res = ctrl.join_meeting(
        meeting_url_or_code="abc-defg-hij",
        identity_id="ai-alpha",
        dry_run=False,
        confirm_join=True,
    )
    assert res["status"] == "reused_active"
    assert res["session"]["session_id"] == existing["session_id"]
    assert res["browser_result"]["tab_id"] == 4242


def test_tier3_streamer_headroom_cascade(tmp_path: Path, monkeypatch):
    import google_meet_mcp.tier3_streamer as t3mod

    cfg = tmp_path / "state"
    avatar = _make_sample_png(tmp_path / "portrait_t3.png")
    upsert_identity(
        identity_id="ai-alpha",
        display_name="Alpha (AI)",
        email="alpha@example.com",
        avatar_image_path=str(avatar),
        config_dir=cfg,
    )
    ctrl = MeetController(config_dir=cfg, vault_dir=tmp_path / "vault", avatars_dir=tmp_path / "avatars", audio_dir=tmp_path / "audio")
    m = ctrl.vault.create_meeting(
        meeting_code="abc-defg-hij",
        meeting_url="https://meet.google.com/abc-defg-hij",
        identity_id="ai-alpha",
        identity_email="alpha@example.com",
        identity_name="Alpha (AI)",
    )
    sid = m["session_id"]

    # Simulate busy discrete RTX GPU (97% util, 1800 MB free): Tier 3 MUST cascade safely to Tier 2
    monkeypatch.setattr(
        t3mod,
        "probe_gpu",
        lambda: {"available": True, "discrete_gpu_busy": True, "best_utilization_pct": 97, "best_free_vram_mb": 1800},
    )
    res = ctrl.tier3_streams.start_stream(sid, target_fps=20)
    assert res["status"] == "cascaded_to_tier2"
    assert res["streaming"] is False
    assert "Tier 2" in res["fallback_reason"]
    assert ctrl.tier3_streams.status(sid)["streaming"] is False


def test_shared_memory_bridge_and_local_guardrails(tmp_path: Path):
    import sqlite3

    from google_meet_mcp.memory_bridge import SharedMemoryBridge, chat_local_openai_endpoint, is_loopback_url

    # Enforce 100% local / $0 paid API loopback guard
    assert is_loopback_url("http://127.0.0.1:8788") is True
    assert is_loopback_url("https://roshi.models.local") is True
    assert is_loopback_url("https://api.openai.com/v1") is False
    assert is_loopback_url("https://generativelanguage.googleapis.com") is False
    blocked = chat_local_openai_endpoint(endpoint="https://api.openai.com", model_id="x", messages=[{"role": "user", "content": "hi"}])
    assert blocked["ok"] is False
    assert "non-local" in blocked["error"].lower()

    # Build synthetic read-only sibling SQLite memory vaults
    em_db = tmp_path / "emissary.db"
    c1 = sqlite3.connect(em_db)
    c1.execute("CREATE TABLE people (display_name TEXT, role TEXT, notes TEXT)")
    c1.execute("INSERT INTO people VALUES ('Jordan', 'Engineer', 'Working on orbital telemetry hardware')")
    c1.execute("CREATE TABLE commitments (title TEXT, status TEXT, notes TEXT)")
    c1.execute("INSERT INTO commitments VALUES ('Ship orbital telemetry update', 'open', 'Due Friday')")
    c1.execute("CREATE VIRTUAL TABLE emissary_fts USING fts5(title, body)")
    c1.execute("INSERT INTO emissary_fts VALUES ('Telemetry Plan', 'Check orbital telemetry latency budget')")
    c1.commit()
    c1.close()

    uh_db = tmp_path / "unified_history.db"
    c2 = sqlite3.connect(uh_db)
    c2.execute("CREATE TABLE memories (title TEXT, project_name TEXT, content TEXT)")
    c2.execute("INSERT INTO memories VALUES ('Telemetry Budget', 'OrbitalSim', 'Keep telemetry pipeline strictly local and zero-cloud')")
    c2.execute("CREATE VIRTUAL TABLE messages_fts USING fts5(project_name, title, author_role, text_content)")
    c2.execute("INSERT INTO messages_fts VALUES ('OrbitalSim', 'Architecture', 'user', 'Telemetry must run locally with zero paid APIs')")
    c2.commit()
    c2.close()

    vault = MeetVault(vault_dir=tmp_path / "vault", config_dir=tmp_path / "state")
    bridge = SharedMemoryBridge(vault=vault, emissary_db_path=em_db, unified_history_db_path=uh_db)
    st = bridge.status()
    assert st["has_memory"] is True
    assert "emissary" in st["available_sources"]
    assert "unified_history" in st["available_sources"]

    hits = bridge.search_memories("orbital telemetry", speakers=["Jordan"], limit=6)
    assert hits["count"] >= 2
    ctx = bridge.build_memory_context("orbital telemetry", speakers=["Jordan"])
    assert "LOCAL SHARED MEMORY" in ctx
    assert "telemetry" in ctx.lower()

    # Verify memory gate blocks memoryless local stand-in LLM
    cfg = tmp_path / "state"
    upsert_identity(identity_id="ai-alpha", display_name="Alpha (AI)", email="alpha@example.com", config_dir=cfg)
    pol = load_policy(cfg)
    pol.allow_shared_memory_bridge = False
    pol.require_memory_for_local_llm = True
    save_policy(pol, cfg)
    ctrl = MeetController(config_dir=cfg, vault_dir=tmp_path / "vault", avatars_dir=tmp_path / "avatars", audio_dir=tmp_path / "audio")
    m = ctrl.vault.create_meeting(
        meeting_code="abc-defg-hij",
        meeting_url="https://meet.google.com/abc-defg-hij",
        identity_id="ai-alpha",
        identity_email="alpha@example.com",
        identity_name="Alpha (AI)",
    )
    loop_res = ctrl.voice_loops.start_loop(session_id=m["session_id"], backend="model_manager")
    assert loop_res["status"] == "blocked_no_memory"
    assert loop_res["running"] is False


def test_opt_in_person_recognition_voiceprint_and_multimodal_fusion(tmp_path: Path):
    from google_meet_mcp.person_recognition import PersonRecognitionManager

    def _make_voice_wav(path: Path, f1: float, f2: float) -> Path:
        rate = 16000
        n = int(rate * 0.7)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            buf = bytearray()
            for i in range(n):
                t = i / rate
                sig = 0.55 * math.sin(2.0 * math.pi * f1 * t) + 0.30 * math.sin(2.0 * math.pi * f2 * t)
                buf.extend(struct.pack("<h", int(30000 * sig)))
            wf.writeframes(bytes(buf))
        return path

    cfg = tmp_path / "state"
    mgr = PersonRecognitionManager(vault_dir=tmp_path / "vault", config_dir=cfg, cache_dir=tmp_path / "cache")

    # Default policy MUST block face and voice recognition until explicitly opted in
    wav_a = _make_voice_wav(tmp_path / "voice_a.wav", 135.0, 420.0)
    wav_b = _make_voice_wav(tmp_path / "voice_b.wav", 295.0, 1480.0)
    with pytest.raises(PolicyViolationError):
        mgr.enroll_person(person_id="alice", display_name="Alice", voice_audio_path=str(wav_a))

    # Opt in explicitly
    pol = load_policy(cfg)
    pol.allow_face_recognition = True
    pol.allow_voice_recognition = True
    save_policy(pol, cfg)

    en_a = mgr.enroll_person(
        person_id="alice",
        display_name="Alice",
        voice_audio_path=str(wav_a),
        face_embedding_override=[1.0, 0.0, 0.0, 0.0],
    )
    en_b = mgr.enroll_person(
        person_id="bob",
        display_name="Bob",
        voice_audio_path=str(wav_b),
        face_embedding_override=[0.0, 1.0, 0.0, 0.0],
    )
    assert en_a["ok"] is True and en_b["ok"] is True
    assert len(mgr.list_people()) == 2

    # Distinct synthetic voice samples must match the right speaker
    wav_a_test = _make_voice_wav(tmp_path / "voice_a_test.wav", 138.0, 430.0)
    wav_b_test = _make_voice_wav(tmp_path / "voice_b_test.wav", 290.0, 1460.0)
    match_a = mgr.identify_voice(wav_a_test)
    match_b = mgr.identify_voice(wav_b_test)
    assert match_a["matched"] is True and match_a["person_id"] == "alice"
    assert match_b["matched"] is True and match_b["person_id"] == "bob"

    # Shared-camera fusion: Meet caption says Account Alice, both Alice & Bob on camera, Bob speaks!
    visible = [
        {"person_id": "alice", "display_name": "Alice", "matched": True, "confidence": 0.91, "position": "left", "lip_motion_score": 0.01},
        {"person_id": "bob", "display_name": "Bob", "matched": True, "confidence": 0.89, "position": "right", "lip_motion_score": 0.08},
    ]
    fused_both = mgr.fuse_active_speaker(meet_caption_speaker="Alice", face_people=visible, voice_match=match_b)
    assert fused_both["speaker_name"] == "Bob"
    assert fused_both["provenance"] == "face+voice"
    assert fused_both["position"] == "right"

    fused_lip = mgr.fuse_active_speaker(meet_caption_speaker="Alice", face_people=visible, voice_match=None)
    assert fused_lip["speaker_name"] == "Bob"
    assert fused_lip["provenance"] == "face_lip"

    fused_fallback = mgr.fuse_active_speaker(meet_caption_speaker="Host Account", face_people=[], voice_match=None)
    assert fused_fallback["speaker_name"] == "Host Account"
    assert fused_fallback["provenance"] == "meet_caption_only"

    forgot = mgr.forget_person("bob")
    assert forgot["removed"] is True
    assert len(mgr.list_people()) == 1
