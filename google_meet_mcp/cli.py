"""Standalone CLI for Roshi's Google Meet MCP (`roshi-meet-cli`).

Designed for Hermes, OpenClaw, goose, scripts, and terminal power users alongside MCP hosts.
Includes CLI-only `policy lock` and `policy unlock` commands.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import DEFAULT_DASHBOARD_PORT, SERVICE_ID, SERVICE_NAME, VERSION
from .calendar_sync import (
    CalendarWatcher,
    create_scheduled_meet_event,
    list_upcoming_meetings,
    respond_to_invite,
)
from .dashboard import run_dashboard_server
from .desktop_app import open_dashboard_window
from .hosting import disable_intranet, enable_intranet, get_hosting_status, rotate_token
from .identities import delete_identity, list_identities, set_default_identity, upsert_identity
from .lipsync_engine import (
    ensure_identity_neural_rig,
    prepare_identity_avatar,
    probe_lipsync_capabilities,
    setup_tier2_lipsync_backend,
)
from .meet_controller import MeetController
from .person_recognition import setup_face_models
from .policy import load_policy, set_policy_cli_lock


def _dump(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="roshi-meet-cli", description=f"{SERVICE_NAME} v{VERSION} CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect identities, browser profiles, GPU lip-sync & ecosystem health")

    # identities
    pi = sub.add_parser("identity", help="Manage per-AI Google Meet identities")
    isub = pi.add_subparsers(dest="icmd", required=True)
    isub.add_parser("list", help="List all AI identities")
    ic = isub.add_parser("upsert", help="Create or update an AI identity")
    ic.add_argument("--id", required=True)
    ic.add_argument("--name", default="")
    ic.add_argument("--email", default="")
    ic.add_argument("--browser", default="chrome")
    ic.add_argument("--profile", default="")
    ic.add_argument("--voice", default="")
    ic.add_argument("--avatar", default="")
    ic.add_argument("--accent", default="#38bdf8")
    ic.add_argument("--video-mode", default="auto")
    ic.add_argument("--participation-mode", default="whisper_approval")
    ic.add_argument("--default", action="store_true")
    idel = isub.add_parser("delete", help="Delete an AI identity")
    idel.add_argument("--id", required=True)
    idef = isub.add_parser("set-default", help="Set default AI identity")
    idef.add_argument("--id", required=True)
    iprep = isub.add_parser("prepare-avatar", help="Prepare local avatar cache for an AI identity")
    iprep.add_argument("--id", required=True)

    # lipsync
    pl = sub.add_parser("lipsync", help="Inspect & configure 3-tier local lip-sync engine (No-GPU / iGPU+NPU / Discrete GPU)")
    lsub = pl.add_subparsers(dest="lcmd", required=True)
    lsub.add_parser("status", help="Probe 3-tier No-GPU / iGPU+NPU / Discrete GPU readiness")
    ls_set = lsub.add_parser("setup", help="Preview or install a Tier 2 (iGPU/NPU) or Tier 3 (Discrete GPU) neural backend")
    ls_set.add_argument("--backend", default="liveportrait_onnx")
    ls_set.add_argument("--execute", action="store_true", help="Actually install (default is dry-run preview)")
    ls_rig = lsub.add_parser("build-rig", help="Build a 15-pose LivePortrait 3D neural rig for an AI identity on iGPU/NPU")
    ls_rig.add_argument("--id", required=True, help="AI identity_id")
    ls_rig.add_argument("--tier", default="tier2_igpu_npu", choices=["tier2_igpu_npu", "tier3_discrete_gpu"])
    ls_rig.add_argument("--force", action="store_true")

    # policy
    pp = sub.add_parser("policy", help="Inspect or CLI-lock Google Meet privacy & etiquette policy")
    psub = pp.add_subparsers(dest="pcmd", required=True)
    psub.add_parser("show", help="Show active policy")
    psub.add_parser("lock", help="Lock policy via CLI so MCP tools cannot weaken safety rules")
    psub.add_parser("unlock", help="Unlock policy via CLI")

    # calendar & invites
    pc = sub.add_parser("calendar", help="Watch calendars, list upcoming Meet calls, and RSVP to invites")
    csub = pc.add_subparsers(dest="ccmd", required=True)
    cl = csub.add_parser("upcoming", help="List upcoming Google Meet calls for an AI identity (or all)")
    cl.add_argument("--identity", default="")
    cl.add_argument("--hours", type=float, default=24.0)
    cr = csub.add_parser("rsvp", help="RSVP to a Google Meet calendar invite")
    cr.add_argument("event_id")
    cr.add_argument("--status", default="accepted", choices=["accepted", "tentative", "declined"])
    cr.add_argument("--identity", default="")
    cr.add_argument("--note", default="")
    cr.add_argument("--confirm", action="store_true", help="Actually send RSVP (default is dry-run preview)")
    cw = csub.add_parser("watch", help="Run calendar watcher once or inspect status")
    cw.add_argument("--run-once", action="store_true")

    # start meeting
    pst = sub.add_parser("start", help="Start an instant or scheduled Google Meet call")
    pst.add_argument("--mode", default="instant", choices=["instant", "scheduled"])
    pst.add_argument("--identity", default="")
    pst.add_argument("--summary", default="")
    pst.add_argument("--start", dest="start_iso", default="")
    pst.add_argument("--end", dest="end_iso", default="")
    pst.add_argument("--attendee", action="append", default=[])
    pst.add_argument("--send-updates", default="none")
    pst.add_argument("--confirm", action="store_true", help="Actually start/schedule (default is dry-run preview)")

    # search & export
    ps = sub.add_parser("search", help="FTS5 search across vaulted meetings, captions, and chat")
    ps.add_argument("query")
    pe = sub.add_parser("export", help="Export SHA-256 verified meeting bundle")
    pe.add_argument("session_id")

    # tier3, memory, people (v0.5.0)
    pt3 = sub.add_parser("tier3", help="Inspect Tier 3 continuous discrete-GPU neural streamer status & RTX headroom")
    t3sub = pt3.add_subparsers(dest="t3cmd", required=True)
    t3sub.add_parser("status", help="Show active Tier 3 streams and live RTX headroom")

    pm = sub.add_parser("memory", help="Query local read-only Shared Memory Bridge (Emissary + Unified Chat + Meet Vault)")
    msub = pm.add_subparsers(dest="mcmd", required=True)
    msub.add_parser("status", help="Show discovered local memory vaults")
    ms = msub.add_parser("search", help="Search local shared memories")
    ms.add_argument("query")
    ms.add_argument("--limit", type=int, default=8)

    ppl = sub.add_parser("people", help="Manage opt-in local multi-person face & voiceprint recognition (0% RTX)")
    pplsub = ppl.add_subparsers(dest="pplcmd", required=True)
    pplsub.add_parser("status", help="Show face/voice recognition policy & model readiness")
    pplsub.add_parser("list", help="List enrolled people")
    pple = pplsub.add_parser("enroll", help="Enroll a person's face photo and/or voice sample locally")
    pple.add_argument("--id", required=True)
    pple.add_argument("--name", required=True)
    pple.add_argument("--face", default="")
    pple.add_argument("--voice", default="")
    pple.add_argument("--notes", default="")
    pplf = pplsub.add_parser("forget", help="Remove an enrolled person")
    pplf.add_argument("--id", required=True)
    ppls = pplsub.add_parser("setup-models", help="Preview or download tiny OpenCV YuNet + SFace models (~37 MB CPU)")
    ppls.add_argument("--execute", action="store_true")

    # hosting
    ph = sub.add_parser("hosting", help="Manage Local-Only / Intranet hosting and Studio daemon")
    hsub = ph.add_subparsers(dest="hcmd", required=True)
    hsub.add_parser("status", help="Show hosting status")
    hst = hsub.add_parser("start", help="Run the Google Meet Studio HTTP daemon")
    hst.add_argument("--host", default=None)
    hst.add_argument("--port", type=int, default=DEFAULT_DASHBOARD_PORT)
    hen = hsub.add_parser("enable-intranet", help="Enable LAN access with Bearer token auth")
    hen.add_argument("--port", type=int, default=DEFAULT_DASHBOARD_PORT)
    hdis = hsub.add_parser("disable-intranet", help="Restrict back to Local Only (127.0.0.1)")
    hdis.add_argument("--port", type=int, default=DEFAULT_DASHBOARD_PORT)
    hrot = hsub.add_parser("rotate-token", help="Rotate Intranet Bearer token")
    hrot.add_argument("--port", type=int, default=DEFAULT_DASHBOARD_PORT)
    hop = hsub.add_parser("open-dashboard", help="Open https://roshi.meet.local/ as desktop app")
    hop.add_argument("--port", type=int, default=DEFAULT_DASHBOARD_PORT)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ctrl = MeetController()

    if args.cmd == "doctor":
        _dump(ctrl.doctor())
        return 0

    if args.cmd == "identity":
        if args.icmd == "list":
            _dump(list_identities())
        elif args.icmd == "upsert":
            _dump(
                upsert_identity(
                    identity_id=args.id,
                    display_name=args.name,
                    email=args.email,
                    browser_id=args.browser,
                    profile_directory=args.profile,
                    voice_profile=args.voice,
                    avatar_image_path=args.avatar,
                    accent_color=args.accent,
                    video_mode=args.video_mode,
                    participation_mode=args.participation_mode,
                    set_as_default=args.default,
                )
            )
        elif args.icmd == "delete":
            _dump(delete_identity(args.id))
        elif args.icmd == "set-default":
            _dump(set_default_identity(args.id))
        elif args.icmd == "prepare-avatar":
            from .identities import get_identity

            ident = get_identity(args.id)
            if not ident:
                raise SystemExit(f"Unknown identity: {args.id}")
            _dump(prepare_identity_avatar(ident))
        return 0

    if args.cmd == "lipsync":
        if args.lcmd == "status":
            _dump(probe_lipsync_capabilities())
        elif args.lcmd == "setup":
            _dump(setup_tier2_lipsync_backend(backend=args.backend, dry_run=not args.execute, confirm=bool(args.execute)))
        elif args.lcmd == "build-rig":
            from .identities import get_identity

            ident = get_identity(args.id)
            if not ident:
                raise SystemExit(f"Unknown identity: {args.id}")
            _dump(ensure_identity_neural_rig(ident, tier=args.tier, force=bool(args.force)))
        return 0

    if args.cmd == "policy":
        if args.pcmd == "show":
            _dump(load_policy().to_dict())
        elif args.pcmd == "lock":
            _dump(set_policy_cli_lock(True).to_dict())
        elif args.pcmd == "unlock":
            _dump(set_policy_cli_lock(False).to_dict())
        return 0

    if args.cmd == "calendar":
        if args.ccmd == "upcoming":
            _dump(list_upcoming_meetings(identity_id=args.identity or None, hours_ahead=args.hours))
        elif args.ccmd == "rsvp":
            _dump(
                respond_to_invite(
                    event_id=args.event_id,
                    response=args.status,
                    identity_id=args.identity or None,
                    note=args.note,
                    dry_run=not args.confirm,
                    confirm=bool(args.confirm),
                )
            )
        elif args.ccmd == "watch":
            w = CalendarWatcher(controller=ctrl)
            _dump(w.run_once() if args.run_once else w.status())
        return 0

    if args.cmd == "start":
        if args.mode == "scheduled":
            _dump(
                create_scheduled_meet_event(
                    summary=args.summary,
                    start_iso=args.start_iso,
                    end_iso=args.end_iso,
                    identity_id=args.identity or None,
                    attendees=args.attendee,
                    send_updates=args.send_updates,
                    dry_run=not args.confirm,
                    confirm=bool(args.confirm),
                )
            )
        else:
            _dump(
                ctrl.start_instant_meeting(
                    identity_id=args.identity or None,
                    title=args.summary,
                    dry_run=not args.confirm,
                    confirm_start=bool(args.confirm),
                )
            )
        return 0

    if args.cmd == "search":
        _dump(ctrl.vault.search(args.query))
        return 0

    if args.cmd == "export":
        _dump(ctrl.vault.export_meeting_bundle(args.session_id))
        return 0

    if args.cmd == "tier3":
        if args.t3cmd == "status":
            _dump({"streams": ctrl.tier3_streams.status(), "gpu": probe_lipsync_capabilities().get("gpu")})
        return 0

    if args.cmd == "memory":
        if args.mcmd == "status":
            _dump(ctrl.memory_bridge.status())
        elif args.mcmd == "search":
            _dump(ctrl.memory_bridge.search_memories(args.query, limit=args.limit))
        return 0

    if args.cmd == "people":
        if args.pplcmd == "status":
            _dump(ctrl.people.status())
        elif args.pplcmd == "list":
            _dump({"people": ctrl.people.list_people()})
        elif args.pplcmd == "enroll":
            _dump(
                ctrl.people.enroll_person(
                    person_id=args.id,
                    display_name=args.name,
                    face_image_path=args.face or None,
                    voice_audio_path=args.voice or None,
                    notes=args.notes,
                )
            )
        elif args.pplcmd == "forget":
            _dump(ctrl.people.forget_person(args.id))
        elif args.pplcmd == "setup-models":
            _dump(setup_face_models(dry_run=not args.execute))
        return 0

    if args.cmd == "hosting":
        if args.hcmd == "status":
            _dump(get_hosting_status())
        elif args.hcmd == "start":
            run_dashboard_server(host=args.host, port=args.port)
        elif args.hcmd == "enable-intranet":
            _dump(enable_intranet(port=args.port))
        elif args.hcmd == "disable-intranet":
            _dump(disable_intranet(port=args.port))
        elif args.hcmd == "rotate-token":
            _dump(rotate_token(port=args.port))
        elif args.hcmd == "open-dashboard":
            _dump(open_dashboard_window(port=args.port))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
