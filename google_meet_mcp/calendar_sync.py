"""Calendar Watching, Invite RSVP & Meeting Creation for Roshi's Google Meet MCP.

Enables every configured AI identity (under its own Google email & Chrome profile) to:
  1. **Watch Calendars (`list_upcoming_meetings`)**: Discover upcoming Google Meet calls & pending
     invites via `gcalendar` CLI (`AGY_ACCOUNT=<identity_email>`), live Google Calendar web
     (TWiN's Bridge MV3 fallback), or local `.ics`/JSON schedules.
  2. **Accept / Tentative / Decline Invites (`respond_to_invite`)**: RSVP cleanly to Google Meet
     invitations sent to that AI's email (dry-run preview by default).
  3. **Start New Google Meet Calls (`start_meeting`)**:
       - `mode="instant"`: Opens `https://meet.google.com/new` in the AI's own Chrome profile,
         installs the WebRTC avatar & mic injector, and returns the live Meet URL.
       - `mode="scheduled"`: Creates a Google Calendar event with `--gvc` (attaching a real
         Google Meet conference link) and optional attendees (`dry_run=True` default).
  4. **Background Calendar Watcher (`CalendarWatcher`)**: Periodically checks watched AI calendars,
     publishes Agent Board heads-up alerts before calls begin, and optionally runs policy-gated
     auto-accept / auto-join strictly for `trusted_organizers`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .config import ensure_private_dir, get_default_config_dir, tighten_file_permissions
from .identities import get_identity, list_identities
from .policy import MeetPolicy, PolicyViolationError, load_policy
from .roshi_ecosystem import publish_agent_board_event

_LOCK = threading.Lock()
_MEET_URL_RE = re.compile(r"https://meet\.google\.com/([a-z]{3}-[a-z]{4}-[a-z]{3})", re.IGNORECASE)
WATCHER_CONFIG_FILENAME = "calendar_watcher.json"
LOCAL_EVENTS_FILENAME = "local_calendar_events.json"
VALID_RSVP_STATUSES = ("accepted", "tentative", "declined")


def _now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _now_iso() -> str:
    return _now_utc().isoformat()


def _parse_iso(ts: str) -> dt.datetime | None:
    raw = str(ts or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except ValueError:
        return None


def extract_meet_link_from_event(event: dict[str, Any]) -> tuple[str, str]:
    """Extract `(meeting_code, meeting_url)` from a Google Calendar event JSON dict."""
    candidates: list[str] = []
    for k in ("hangoutLink", "meet_url", "meeting_url", "location", "description"):
        val = event.get(k)
        if isinstance(val, str) and val.strip():
            candidates.append(val)
    conf = event.get("conferenceData") or {}
    if isinstance(conf, dict):
        for ep in conf.get("entryPoints") or []:
            if isinstance(ep, dict) and ep.get("uri"):
                candidates.append(str(ep["uri"]))
    for text in candidates:
        m = _MEET_URL_RE.search(text)
        if m:
            code = m.group(1).lower()
            return code, f"https://meet.google.com/{code}"
    return "", ""


def _extract_self_rsvp(event: dict[str, Any], identity_email: str) -> str:
    target = str(identity_email or "").strip().lower()
    attendees = event.get("attendees") or []
    if isinstance(attendees, list):
        for att in attendees:
            if not isinstance(att, dict):
                continue
            email = str(att.get("email") or "").strip().lower()
            if att.get("self") or (target and email == target):
                return str(att.get("responseStatus") or "needsAction")
    return str(event.get("self_rsvp") or "accepted")


def normalize_calendar_event(event: dict[str, Any], *, identity: dict[str, Any], source: str) -> dict[str, Any] | None:
    code, url = extract_meet_link_from_event(event)
    if not url:
        return None

    start_raw = event.get("start")
    if isinstance(start_raw, dict):
        start_str = str(start_raw.get("dateTime") or start_raw.get("date") or "")
    else:
        start_str = str(start_raw or "")

    end_raw = event.get("end")
    if isinstance(end_raw, dict):
        end_str = str(end_raw.get("dateTime") or end_raw.get("date") or "")
    else:
        end_str = str(end_raw or "")

    start_dt = _parse_iso(start_str)
    starts_in_min: float | None = None
    if start_dt is not None:
        starts_in_min = round((start_dt - _now_utc()).total_seconds() / 60.0, 1)

    org = event.get("organizer") or {}
    org_email = str(org.get("email") if isinstance(org, dict) else org or "").strip()
    org_name = str(org.get("displayName") if isinstance(org, dict) else "").strip()

    attendees = []
    for att in event.get("attendees") or []:
        if isinstance(att, dict):
            attendees.append(
                {
                    "email": str(att.get("email") or ""),
                    "display_name": str(att.get("displayName") or ""),
                    "status": str(att.get("responseStatus") or ""),
                    "self": bool(att.get("self")),
                }
            )
        elif isinstance(att, str):
            attendees.append({"email": att, "display_name": "", "status": "", "self": False})

    return {
        "event_id": str(event.get("id") or event.get("event_id") or ""),
        "summary": str(event.get("summary") or event.get("title") or f"Google Meet {code}"),
        "meeting_code": code,
        "meeting_url": url,
        "start": start_str,
        "end": end_str,
        "starts_in_minutes": starts_in_min,
        "organizer_email": org_email,
        "organizer_name": org_name,
        "self_rsvp": _extract_self_rsvp(event, str(identity.get("email") or "")),
        "attendees": attendees,
        "identity_id": str(identity.get("identity_id") or ""),
        "identity_email": str(identity.get("email") or ""),
        "identity_name": str(identity.get("display_name") or ""),
        "source": source,
        "html_link": str(event.get("htmlLink") or ""),
    }


def _run_gcalendar(args: list[str], *, account_email: str = "", timeout: float = 15.0) -> dict[str, Any]:
    exe = shutil.which("gcalendar")
    if not exe:
        return {"ok": False, "available": False, "error": "gcalendar CLI not found on PATH."}
    env = dict(os.environ)
    if account_email:
        env["AGY_ACCOUNT"] = account_email
    try:
        proc = subprocess.run(
            [exe, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        if proc.returncode != 0:
            return {
                "ok": False,
                "available": True,
                "returncode": proc.returncode,
                "stdout": stdout,
                "error": stderr or stdout or f"gcalendar exited with code {proc.returncode}",
            }
        parsed: Any = None
        if stdout:
            try:
                parsed = json.loads(stdout)
            except json.JSONDecodeError:
                parsed = stdout
        return {"ok": True, "available": True, "data": parsed, "stdout": stdout}
    except Exception as exc:
        return {"ok": False, "available": True, "error": str(exc)}


def _load_local_calendar_events(config_dir: Path | None = None) -> list[dict[str, Any]]:
    path = Path(config_dir or get_default_config_dir()) / LOCAL_EVENTS_FILENAME
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [x for x in raw if isinstance(x, dict)]
        if isinstance(raw, dict) and isinstance(raw.get("events"), list):
            return [x for x in raw["events"] if isinstance(x, dict)]
    except Exception:
        pass
    return []


def list_upcoming_meetings(
    *,
    identity_id: str | None = None,
    hours_ahead: float = 24.0,
    include_declined: bool = False,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """List upcoming Google Meet calls & invites for one AI identity (or all configured identities)."""
    pol = load_policy(config_dir)
    if identity_id:
        ident = get_identity(identity_id, config_dir)
        targets = [ident] if ident else []
    else:
        targets = list_identities(config_dir).get("identities") or []

    now = _now_utc()
    start_iso = (now - dt.timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end_iso = (now + dt.timedelta(hours=max(0.5, float(hours_ahead)))).strftime("%Y-%m-%dT%H:%M:%SZ")

    events: list[dict[str, Any]] = []
    sources_checked: list[dict[str, Any]] = []
    local_raw = _load_local_calendar_events(config_dir)

    for ident in targets:
        if not ident:
            continue
        email = str(ident.get("email") or "").strip()
        # 1. Try gcalendar CLI for this identity's own Google email
        if email:
            res = _run_gcalendar(
                ["readonly", "events", "--start", start_iso, "--end", end_iso, "--max", "50", "--json"],
                account_email=email,
            )
            sources_checked.append(
                {
                    "identity_id": ident["identity_id"],
                    "email": email,
                    "source": "gcalendar",
                    "ok": bool(res.get("ok")),
                    "error": "" if res.get("ok") else str(res.get("error") or ""),
                }
            )
            if res.get("ok"):
                raw_data = res.get("data")
                raw_items = (
                    raw_data
                    if isinstance(raw_data, list)
                    else (raw_data.get("items") or raw_data.get("events") or [] if isinstance(raw_data, dict) else [])
                )
                for ev in raw_items:
                    if not isinstance(ev, dict):
                        continue
                    norm = normalize_calendar_event(ev, identity=ident, source="gcalendar")
                    if not norm:
                        continue
                    if not include_declined and norm["self_rsvp"] == "declined":
                        continue
                    try:
                        pol.check_meeting_allowed(norm["meeting_url"])
                    except PolicyViolationError:
                        continue
                    norm["organizer_trusted"] = pol.is_organizer_trusted(norm["organizer_email"])
                    events.append(norm)

        # 2. Check optional local calendar feed entries for this identity
        for ev in local_raw:
            ev_ident = str(ev.get("identity_id") or "").strip()
            if ev_ident and ev_ident != ident["identity_id"]:
                continue
            norm = normalize_calendar_event(ev, identity=ident, source="local_calendar")
            if not norm:
                continue
            if not include_declined and norm["self_rsvp"] == "declined":
                continue
            try:
                pol.check_meeting_allowed(norm["meeting_url"])
            except PolicyViolationError:
                continue
            norm["organizer_trusted"] = pol.is_organizer_trusted(norm["organizer_email"])
            events.append(norm)

    events.sort(key=lambda x: (x["starts_in_minutes"] is None, x["starts_in_minutes"] if x["starts_in_minutes"] is not None else 999999))
    return {
        "checked_at": _now_iso(),
        "hours_ahead": float(hours_ahead),
        "count": len(events),
        "events": events,
        "sources": sources_checked,
    }


def respond_to_invite(
    *,
    event_id: str,
    response: str = "accepted",
    identity_id: str | None = None,
    calendar_id: str = "primary",
    note: str = "",
    dry_run: bool = True,
    confirm: bool = False,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Preview (`dry_run=True` default) or RSVP (`accepted`|`tentative`|`declined`) to a Google Meet invite as an AI identity."""
    pol = load_policy(config_dir)
    if not pol.allow_rsvp_invites:
        raise PolicyViolationError("Calendar invite RSVP is disabled by local Meet policy.")
    status = str(response or "accepted").strip().lower()
    if status not in VALID_RSVP_STATUSES:
        raise ValueError(f"Invalid response '{status}'. Expected one of: {', '.join(VALID_RSVP_STATUSES)}")
    ev_id = str(event_id or "").strip()
    if not ev_id:
        raise ValueError("event_id is required to respond to a calendar invite.")
    ident = get_identity(identity_id, config_dir)
    if not ident:
        raise ValueError("No AI identity configured. Create one first with manage_identity.")
    email = str(ident.get("email") or "").strip()

    preview = {
        "event_id": ev_id,
        "calendar_id": calendar_id,
        "response": status,
        "note": note,
        "identity_id": ident["identity_id"],
        "identity_name": ident["display_name"],
        "identity_email": email,
    }
    if dry_run or not confirm:
        return {
            "dry_run": True,
            "status": "preview",
            "message": (
                f"Dry-run preview to RSVP `{status}` to event `{ev_id}` as {ident['display_name']} ({email or 'no email'}). "
                "Pass dry_run=False and confirm=True to send the RSVP."
            ),
            "preview": preview,
        }

    args = ["mutate", "rsvp", ev_id, "--status", status, "--cal", calendar_id, "--json"]
    if note.strip():
        args.extend(["--note", note.strip()])
    res = _run_gcalendar(args, account_email=email)
    if not res.get("ok"):
        return {
            "dry_run": False,
            "status": "error",
            "preview": preview,
            "error": res.get("error") or "Failed to send RSVP via gcalendar CLI.",
        }
    return {
        "dry_run": False,
        "status": "rsvp_sent",
        "preview": preview,
        "result": res.get("data") or res.get("stdout"),
    }


def create_scheduled_meet_event(
    *,
    summary: str,
    start_iso: str,
    end_iso: str,
    identity_id: str | None = None,
    attendees: list[str] | None = None,
    description: str = "",
    send_updates: str = "none",
    dry_run: bool = True,
    confirm: bool = False,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Preview (`dry_run=True` default) or schedule a new Google Meet event on an AI identity's Google Calendar (`--gvc`)."""
    pol = load_policy(config_dir)
    if not pol.allow_start_meetings:
        raise PolicyViolationError("Starting/scheduling meetings is disabled by local Meet policy.")
    clean_summary = str(summary or "").strip()
    if not clean_summary:
        raise ValueError("summary is required when scheduling a Google Meet call.")
    ident = get_identity(identity_id, config_dir)
    if not ident:
        raise ValueError("No AI identity configured. Create one first with manage_identity.")
    email = str(ident.get("email") or "").strip()
    clean_attendees = [str(a).strip() for a in (attendees or []) if str(a).strip()]
    eff_updates = send_updates if send_updates in ("all", "externalOnly", "none") else "none"

    preview = {
        "mode": "scheduled",
        "summary": clean_summary,
        "start": start_iso,
        "end": end_iso,
        "attendees": clean_attendees,
        "description": description,
        "send_updates": eff_updates,
        "attach_google_meet": True,
        "identity_id": ident["identity_id"],
        "identity_name": ident["display_name"],
        "identity_email": email,
    }
    if dry_run or not confirm:
        return {
            "dry_run": True,
            "status": "preview",
            "message": (
                f"Dry-run preview to schedule Google Meet '{clean_summary}' ({start_iso} -> {end_iso}) "
                f"as {ident['display_name']} ({email or 'no email'}) with attendees={clean_attendees}, send_updates={eff_updates}. "
                "Pass dry_run=False and confirm=True to create the calendar event and Meet link."
            ),
            "preview": preview,
        }

    args = [
        "mutate",
        "create",
        "--summary",
        clean_summary,
        "--start",
        start_iso,
        "--end",
        end_iso,
        "--gvc",
        "--send-updates",
        eff_updates,
        "--json",
    ]
    if description.strip():
        args.extend(["--description", description.strip()])
    for att in clean_attendees:
        args.extend(["--attendee", att])

    res = _run_gcalendar(args, account_email=email)
    if not res.get("ok"):
        return {
            "dry_run": False,
            "status": "error",
            "preview": preview,
            "error": res.get("error") or "Failed to create Google Meet calendar event via gcalendar.",
        }
    data = res.get("data")
    code, url = extract_meet_link_from_event(data) if isinstance(data, dict) else ("", "")
    if not url and isinstance(res.get("stdout"), str):
        m = _MEET_URL_RE.search(res["stdout"])
        if m:
            code = m.group(1).lower()
            url = f"https://meet.google.com/{code}"
    return {
        "dry_run": False,
        "status": "scheduled",
        "meeting_code": code,
        "meeting_url": url,
        "preview": preview,
        "event": data or res.get("stdout"),
    }


def _watcher_config_path(config_dir: Path | None = None) -> Path:
    return ensure_private_dir(Path(config_dir or get_default_config_dir())) / WATCHER_CONFIG_FILENAME


def _default_watcher_config() -> dict[str, Any]:
    return {
        "enabled": False,
        "poll_interval_seconds": 60,
        "lookahead_hours": 12.0,
        "join_lead_minutes": 2.0,
        "identity_ids": [],
        "updated_at": "",
    }


def load_watcher_config(config_dir: Path | None = None) -> dict[str, Any]:
    p = _watcher_config_path(config_dir)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg = _default_watcher_config()
                cfg.update(raw)
                return cfg
        except Exception:
            pass
    return _default_watcher_config()


def save_watcher_config(cfg: dict[str, Any], config_dir: Path | None = None) -> dict[str, Any]:
    merged = _default_watcher_config()
    merged.update(cfg)
    merged["poll_interval_seconds"] = max(15, min(3600, int(merged.get("poll_interval_seconds") or 60)))
    merged["lookahead_hours"] = max(0.5, min(168.0, float(merged.get("lookahead_hours") or 12.0)))
    merged["join_lead_minutes"] = max(0.0, min(30.0, float(merged.get("join_lead_minutes") or 2.0)))
    merged["updated_at"] = _now_iso()
    path = _watcher_config_path(config_dir)
    tmp = path.with_suffix(f".json.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    tighten_file_permissions(tmp)
    os.replace(tmp, path)
    tighten_file_permissions(path)
    return merged


class CalendarWatcher:
    """Policy-gated background calendar watcher for upcoming Google Meet invites & scheduled calls."""

    def __init__(self, *, controller: Any, config_dir: Path | None = None) -> None:
        self.controller = controller
        self.config_dir = config_dir
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._notified_keys: set[str] = set()
        self._joined_keys: set[str] = set()
        self._last_run: dict[str, Any] = {}

    def status(self) -> dict[str, Any]:
        cfg = load_watcher_config(self.config_dir)
        return {
            "running": bool(self._thread and self._thread.is_alive()),
            "config": cfg,
            "last_run": self._last_run,
        }

    def configure(
        self,
        *,
        enabled: bool | None = None,
        poll_interval_seconds: int | None = None,
        lookahead_hours: float | None = None,
        join_lead_minutes: float | None = None,
        identity_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        cfg = load_watcher_config(self.config_dir)
        if enabled is not None:
            cfg["enabled"] = bool(enabled)
        if poll_interval_seconds is not None:
            cfg["poll_interval_seconds"] = int(poll_interval_seconds)
        if lookahead_hours is not None:
            cfg["lookahead_hours"] = float(lookahead_hours)
        if join_lead_minutes is not None:
            cfg["join_lead_minutes"] = float(join_lead_minutes)
        if identity_ids is not None:
            cfg["identity_ids"] = [str(x).strip() for x in identity_ids if str(x).strip()]
        saved = save_watcher_config(cfg, self.config_dir)
        return {"status": "configured", "config": saved}

    def run_once(self) -> dict[str, Any]:
        cfg = load_watcher_config(self.config_dir)
        pol = load_policy(self.config_dir)
        target_ids = cfg.get("identity_ids") or []
        all_events: list[dict[str, Any]] = []
        if target_ids:
            for iid in target_ids:
                res = list_upcoming_meetings(identity_id=iid, hours_ahead=cfg["lookahead_hours"], config_dir=self.config_dir)
                all_events.extend(res.get("events") or [])
        else:
            res = list_upcoming_meetings(hours_ahead=cfg["lookahead_hours"], config_dir=self.config_dir)
            all_events.extend(res.get("events") or [])

        actions_taken: list[dict[str, Any]] = []
        lead = float(cfg.get("join_lead_minutes") or 2.0)

        for ev in all_events:
            ev_key = f"{ev['identity_id']}::{ev['event_id'] or ev['meeting_code']}::{ev['start']}"
            trusted = bool(ev.get("organizer_trusted"))
            rsvp = str(ev.get("self_rsvp") or "")
            starts_in = ev.get("starts_in_minutes")

            # 1. Policy-gated auto-accept for trusted organizers
            if rsvp == "needsAction" and pol.allow_auto_accept_invites and trusted and ev.get("event_id"):
                r = respond_to_invite(
                    event_id=ev["event_id"],
                    response="accepted",
                    identity_id=ev["identity_id"],
                    dry_run=False,
                    confirm=True,
                    config_dir=self.config_dir,
                )
                actions_taken.append({"action": "auto_accept_invite", "event": ev["summary"], "result": r.get("status")})

            # 2. Starting-soon alert & policy-gated auto-join
            if starts_in is not None and -10.0 <= float(starts_in) <= lead:
                if ev_key not in self._notified_keys:
                    self._notified_keys.add(ev_key)
                    publish_agent_board_event(
                        subject=f"Upcoming Google Meet for {ev['identity_name']}: {ev['summary']}",
                        body=f"Starts in {starts_in} min — {ev['meeting_url']} (RSVP: {rsvp}, organizer: {ev['organizer_email']})",
                        topic="meet.calendar_upcoming",
                    )
                    actions_taken.append({"action": "notified_upcoming", "event": ev["summary"], "meeting_code": ev["meeting_code"]})

                if (
                    pol.allow_auto_join_scheduled
                    and trusted
                    and rsvp != "declined"
                    and ev_key not in self._joined_keys
                ):
                    self._joined_keys.add(ev_key)
                    j = self.controller.join_meeting(
                        meeting_url_or_code=ev["meeting_url"],
                        identity_id=ev["identity_id"],
                        title=ev["summary"],
                        muted=True,
                        camera_on=True,
                        dry_run=False,
                        confirm_join=True,
                    )
                    actions_taken.append({"action": "auto_join", "event": ev["summary"], "status": j.get("status")})

        summary = {
            "checked_at": _now_iso(),
            "upcoming_count": len(all_events),
            "actions_taken": actions_taken,
            "events": all_events,
        }
        self._last_run = summary
        return summary

    def start(self) -> dict[str, Any]:
        with _LOCK:
            if self._thread and self._thread.is_alive():
                return {"status": "already_running", **self.status()}
            self._stop_evt.clear()
            self.configure(enabled=True)

            def _loop() -> None:
                while not self._stop_evt.is_set():
                    try:
                        self.run_once()
                    except Exception:
                        pass
                    cfg = load_watcher_config(self.config_dir)
                    self._stop_evt.wait(float(cfg.get("poll_interval_seconds") or 60))

            self._thread = threading.Thread(target=_loop, name="roshi-meet-cal-watcher", daemon=True)
            self._thread.start()
        return {"status": "started", **self.status()}

    def stop(self) -> dict[str, Any]:
        with _LOCK:
            self._stop_evt.set()
            self.configure(enabled=False)
        return {"status": "stopped", **self.status()}
