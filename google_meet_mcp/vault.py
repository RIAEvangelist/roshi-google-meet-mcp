"""SQLite FTS5 Meeting Vault with SHA-256 Chain-of-Custody for Roshi's Google Meet MCP.

Stores:
  - `meetings`: joined/previewed Google Meet sessions (code, URL, title, identity, mode, status, timestamps)
  - `caption_events`: real-time speaker-attributed live captions (deduplicated & redacted per policy)
  - `chat_messages`: in-call chat messages (incoming & outgoing)
  - `participants`: observed meeting roster + join/leave timestamps
  - `speech_queue`: queued / approved / spoken AI utterances with audio path, SHA-256, and lip-sync tier
  - `action_events`: raise/lower hand, reactions, mute/unmute, camera, barge-ins, join/leave audit
  - `audit_log`: append-only security/etiquette trail
  - FTS5 indexes (`captions_fts`, `chat_fts`) for fast full-text recall across all past meetings.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from .config import ensure_private_dir, get_default_exports_dir, get_default_vault_dir
from .policy import MeetPolicy, load_policy

_LOCK = threading.Lock()


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class MeetVault:
    def __init__(self, *, vault_dir: Path | None = None, config_dir: Path | None = None) -> None:
        self.vault_dir = ensure_private_dir(Path(vault_dir or get_default_vault_dir()))
        self.config_dir = config_dir
        self.db_path = self.vault_dir / "meet_vault.db"
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with _LOCK, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meetings (
                    session_id TEXT PRIMARY KEY,
                    meeting_code TEXT NOT NULL,
                    meeting_url TEXT NOT NULL,
                    title TEXT DEFAULT '',
                    identity_id TEXT NOT NULL,
                    identity_email TEXT DEFAULT '',
                    identity_name TEXT DEFAULT '',
                    participation_mode TEXT DEFAULT 'whisper_approval',
                    video_tier TEXT DEFAULT 'tier1_portrait_viseme',
                    status TEXT DEFAULT 'active',
                    tab_id INTEGER DEFAULT 0,
                    hand_raised INTEGER DEFAULT 0,
                    muted INTEGER DEFAULT 1,
                    camera_on INTEGER DEFAULT 1,
                    started_at TEXT NOT NULL,
                    ended_at TEXT DEFAULT '',
                    summary TEXT DEFAULT '',
                    meta_json TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS caption_events (
                    caption_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    speaker TEXT NOT NULL,
                    text TEXT NOT NULL,
                    is_final INTEGER DEFAULT 1,
                    observed_at TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES meetings(session_id)
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    chat_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    text TEXT NOT NULL,
                    is_outgoing INTEGER DEFAULT 0,
                    observed_at TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES meetings(session_id)
                );

                CREATE TABLE IF NOT EXISTS participants (
                    session_id TEXT NOT NULL,
                    participant_key TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    role TEXT DEFAULT '',
                    is_speaking INTEGER DEFAULT 0,
                    hand_raised INTEGER DEFAULT 0,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, participant_key),
                    FOREIGN KEY(session_id) REFERENCES meetings(session_id)
                );

                CREATE TABLE IF NOT EXISTS speech_queue (
                    utterance_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    identity_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    voice_profile TEXT DEFAULT '',
                    status TEXT DEFAULT 'pending_approval',
                    video_tier TEXT DEFAULT '',
                    audio_path TEXT DEFAULT '',
                    audio_sha256 TEXT DEFAULT '',
                    duration_sec REAL DEFAULT 0.0,
                    requested_by TEXT DEFAULT 'agent',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    spoken_at TEXT DEFAULT '',
                    error TEXT DEFAULT '',
                    FOREIGN KEY(session_id) REFERENCES meetings(session_id)
                );

                CREATE TABLE IF NOT EXISTS action_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    identity_id TEXT DEFAULT '',
                    action TEXT NOT NULL,
                    detail_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES meetings(session_id)
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS captions_fts USING fts5(
                    caption_id UNINDEXED,
                    session_id UNINDEXED,
                    speaker,
                    text
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chat_fts USING fts5(
                    chat_id UNINDEXED,
                    session_id UNINDEXED,
                    sender,
                    text
                );
                """
            )

    def _policy(self) -> MeetPolicy:
        return load_policy(self.config_dir)

    def create_meeting(
        self,
        *,
        meeting_code: str,
        meeting_url: str,
        identity_id: str,
        identity_email: str = "",
        identity_name: str = "",
        title: str = "",
        participation_mode: str = "whisper_approval",
        video_tier: str = "tier1_portrait_viseme",
        tab_id: int = 0,
        status: str = "active",
        muted: bool = True,
        camera_on: bool = True,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sid = f"meet-{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        with _LOCK, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO meetings (
                    session_id, meeting_code, meeting_url, title, identity_id,
                    identity_email, identity_name, participation_mode, video_tier,
                    status, tab_id, hand_raised, muted, camera_on, started_at, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    sid,
                    meeting_code,
                    meeting_url,
                    title,
                    identity_id,
                    identity_email,
                    identity_name,
                    participation_mode,
                    video_tier,
                    status,
                    int(tab_id or 0),
                    1 if muted else 0,
                    1 if camera_on else 0,
                    now,
                    json.dumps(meta or {}),
                ),
            )
        return self.get_meeting(sid) or {"session_id": sid}

    def update_meeting(self, session_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "title",
            "participation_mode",
            "video_tier",
            "status",
            "tab_id",
            "hand_raised",
            "muted",
            "camera_on",
            "ended_at",
            "summary",
            "meta_json",
        }
        updates: list[str] = []
        values: list[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k in ("hand_raised", "muted", "camera_on"):
                v = 1 if bool(v) else 0
            elif k == "meta_json" and isinstance(v, dict):
                v = json.dumps(v)
            updates.append(f"{k} = ?")
            values.append(v)
        if not updates:
            return self.get_meeting(session_id)
        values.append(session_id)
        with _LOCK, self._connect() as conn:
            conn.execute(f"UPDATE meetings SET {', '.join(updates)} WHERE session_id = ?", values)
        return self.get_meeting(session_id)

    def get_meeting(self, session_id: str) -> dict[str, Any] | None:
        with _LOCK, self._connect() as conn:
            row = conn.execute("SELECT * FROM meetings WHERE session_id = ?", (session_id,)).fetchone()
        return self._row_to_meeting(row) if row else None

    def list_meetings(self, *, status: str = "", limit: int = 50) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM meetings WHERE status = ? ORDER BY started_at DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM meetings ORDER BY started_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [self._row_to_meeting(r) for r in rows]

    @staticmethod
    def _row_to_meeting(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["hand_raised"] = bool(d.get("hand_raised"))
        d["muted"] = bool(d.get("muted"))
        d["camera_on"] = bool(d.get("camera_on"))
        try:
            d["meta"] = json.loads(d.pop("meta_json", "{}") or "{}")
        except Exception:
            d["meta"] = {}
        return d

    def add_caption(
        self,
        *,
        session_id: str,
        speaker: str,
        text: str,
        is_final: bool = True,
        observed_at: str = "",
    ) -> dict[str, Any] | None:
        pol = self._policy()
        if pol.is_participant_ignored(speaker):
            return None
        clean_text = pol.redact_text(text).strip()
        if not clean_text:
            return None
        cid = f"cap-{uuid.uuid4().hex[:12]}"
        ts = observed_at or _now_iso()
        digest = _sha256_text(f"{session_id}|{speaker}|{clean_text}|{ts}")
        with _LOCK, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO caption_events (caption_id, session_id, speaker, text, is_final, observed_at, sha256)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, session_id, speaker.strip() or "Unknown", clean_text, 1 if is_final else 0, ts, digest),
            )
            conn.execute(
                "INSERT INTO captions_fts (caption_id, session_id, speaker, text) VALUES (?, ?, ?, ?)",
                (cid, session_id, speaker.strip() or "Unknown", clean_text),
            )
        return {
            "caption_id": cid,
            "session_id": session_id,
            "speaker": speaker.strip() or "Unknown",
            "text": clean_text,
            "is_final": bool(is_final),
            "observed_at": ts,
            "sha256": digest,
        }

    def list_captions(self, session_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM caption_events WHERE session_id = ? ORDER BY observed_at DESC LIMIT ?",
                (session_id, int(limit)),
            ).fetchall()
        out = [dict(r) for r in reversed(rows)]
        for item in out:
            item["is_final"] = bool(item.get("is_final"))
        return out

    def add_chat_message(
        self,
        *,
        session_id: str,
        sender: str,
        text: str,
        is_outgoing: bool = False,
        observed_at: str = "",
    ) -> dict[str, Any] | None:
        pol = self._policy()
        if not is_outgoing and pol.is_participant_ignored(sender):
            return None
        clean_text = pol.redact_text(text).strip()
        if not clean_text:
            return None
        mid = f"msg-{uuid.uuid4().hex[:12]}"
        ts = observed_at or _now_iso()
        digest = _sha256_text(f"{session_id}|{sender}|{clean_text}|{ts}")
        with _LOCK, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (chat_id, session_id, sender, text, is_outgoing, observed_at, sha256)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, session_id, sender.strip() or "Unknown", clean_text, 1 if is_outgoing else 0, ts, digest),
            )
            conn.execute(
                "INSERT INTO chat_fts (chat_id, session_id, sender, text) VALUES (?, ?, ?, ?)",
                (mid, session_id, sender.strip() or "Unknown", clean_text),
            )
        return {
            "chat_id": mid,
            "session_id": session_id,
            "sender": sender.strip() or "Unknown",
            "text": clean_text,
            "is_outgoing": bool(is_outgoing),
            "observed_at": ts,
            "sha256": digest,
        }

    def list_chat_messages(self, session_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY observed_at DESC LIMIT ?",
                (session_id, int(limit)),
            ).fetchall()
        out = [dict(r) for r in reversed(rows)]
        for item in out:
            item["is_outgoing"] = bool(item.get("is_outgoing"))
        return out

    def upsert_participants(self, session_id: str, participants: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ts = _now_iso()
        pol = self._policy()
        with _LOCK, self._connect() as conn:
            for p in participants:
                name = str(p.get("display_name") or p.get("name") or "").strip()
                if not name or pol.is_participant_ignored(name):
                    continue
                pkey = name.lower()
                conn.execute(
                    """
                    INSERT INTO participants (
                        session_id, participant_key, display_name, role, is_speaking, hand_raised, first_seen_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, participant_key) DO UPDATE SET
                        display_name=excluded.display_name,
                        role=excluded.role,
                        is_speaking=excluded.is_speaking,
                        hand_raised=excluded.hand_raised,
                        last_seen_at=excluded.last_seen_at
                    """,
                    (
                        session_id,
                        pkey,
                        name,
                        str(p.get("role") or ""),
                        1 if p.get("is_speaking") else 0,
                        1 if p.get("hand_raised") else 0,
                        ts,
                        ts,
                    ),
                )
            rows = conn.execute(
                "SELECT * FROM participants WHERE session_id = ? ORDER BY display_name ASC",
                (session_id,),
            ).fetchall()
        out = [dict(r) for r in rows]
        for item in out:
            item["is_speaking"] = bool(item.get("is_speaking"))
            item["hand_raised"] = bool(item.get("hand_raised"))
        return out

    def list_participants(self, session_id: str) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM participants WHERE session_id = ? ORDER BY display_name ASC",
                (session_id,),
            ).fetchall()
        out = [dict(r) for r in rows]
        for item in out:
            item["is_speaking"] = bool(item.get("is_speaking"))
            item["hand_raised"] = bool(item.get("hand_raised"))
        return out

    def enqueue_speech(
        self,
        *,
        session_id: str,
        identity_id: str,
        text: str,
        voice_profile: str = "",
        status: str = "pending_approval",
        video_tier: str = "",
        audio_path: str = "",
        audio_sha256: str = "",
        duration_sec: float = 0.0,
        requested_by: str = "agent",
    ) -> dict[str, Any]:
        uid = f"utt-{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        with _LOCK, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO speech_queue (
                    utterance_id, session_id, identity_id, text, voice_profile, status,
                    video_tier, audio_path, audio_sha256, duration_sec, requested_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    session_id,
                    identity_id,
                    text.strip(),
                    voice_profile,
                    status,
                    video_tier,
                    audio_path,
                    audio_sha256,
                    float(duration_sec or 0.0),
                    requested_by,
                    now,
                    now,
                ),
            )
        return self.get_speech_item(uid) or {"utterance_id": uid}

    def update_speech_item(self, utterance_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {"status", "video_tier", "audio_path", "audio_sha256", "duration_sec", "spoken_at", "error", "text"}
        updates = ["updated_at = ?"]
        values: list[Any] = [_now_iso()]
        for k, v in fields.items():
            if k in allowed:
                updates.append(f"{k} = ?")
                values.append(v)
        values.append(utterance_id)
        with _LOCK, self._connect() as conn:
            conn.execute(f"UPDATE speech_queue SET {', '.join(updates)} WHERE utterance_id = ?", values)
        return self.get_speech_item(utterance_id)

    def get_speech_item(self, utterance_id: str) -> dict[str, Any] | None:
        with _LOCK, self._connect() as conn:
            row = conn.execute("SELECT * FROM speech_queue WHERE utterance_id = ?", (utterance_id,)).fetchone()
        return dict(row) if row else None

    def list_speech_queue(self, session_id: str, *, status: str = "", limit: int = 50) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM speech_queue WHERE session_id = ? AND status = ? ORDER BY created_at DESC LIMIT ?",
                    (session_id, status, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM speech_queue WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                    (session_id, int(limit)),
                ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def record_action(
        self,
        *,
        session_id: str,
        action: str,
        identity_id: str = "",
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        eid = f"act-{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        with _LOCK, self._connect() as conn:
            conn.execute(
                "INSERT INTO action_events (event_id, session_id, identity_id, action, detail_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (eid, session_id, identity_id, action, json.dumps(detail or {}), now),
            )
        return {"event_id": eid, "session_id": session_id, "action": action, "detail": detail or {}, "created_at": now}

    def list_actions(self, session_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM action_events WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, int(limit)),
            ).fetchall()
        out = []
        for r in reversed(rows):
            d = dict(r)
            try:
                d["detail"] = json.loads(d.pop("detail_json", "{}") or "{}")
            except Exception:
                d["detail"] = {}
            out.append(d)
        return out

    def search(self, query: str, *, limit: int = 25) -> dict[str, Any]:
        q = str(query or "").strip()
        if not q:
            return {"query": "", "captions": [], "chat": [], "meetings": []}
        fts_q = " OR ".join(f'"{tok}"' for tok in q.replace('"', " ").split() if tok)
        with _LOCK, self._connect() as conn:
            cap_rows = conn.execute(
                """
                SELECT c.* FROM captions_fts f
                JOIN caption_events c ON c.caption_id = f.caption_id
                WHERE captions_fts MATCH ?
                ORDER BY c.observed_at DESC LIMIT ?
                """,
                (fts_q, int(limit)),
            ).fetchall()
            chat_rows = conn.execute(
                """
                SELECT m.* FROM chat_fts f
                JOIN chat_messages m ON m.chat_id = f.chat_id
                WHERE chat_fts MATCH ?
                ORDER BY m.observed_at DESC LIMIT ?
                """,
                (fts_q, int(limit)),
            ).fetchall()
            like = f"%{q}%"
            meet_rows = conn.execute(
                """
                SELECT * FROM meetings
                WHERE meeting_code LIKE ? OR title LIKE ? OR identity_name LIKE ? OR summary LIKE ?
                ORDER BY started_at DESC LIMIT ?
                """,
                (like, like, like, like, int(limit)),
            ).fetchall()
        return {
            "query": q,
            "captions": [dict(r) for r in cap_rows],
            "chat": [dict(r) for r in chat_rows],
            "meetings": [self._row_to_meeting(r) for r in meet_rows],
        }

    def stats(self) -> dict[str, Any]:
        with _LOCK, self._connect() as conn:
            counts = {}
            for tbl in ("meetings", "caption_events", "chat_messages", "participants", "speech_queue", "action_events"):
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            active = int(conn.execute("SELECT COUNT(*) FROM meetings WHERE status = 'active'").fetchone()[0])
        return {"db_path": str(self.db_path), "active_meetings": active, "counts": counts}

    def export_meeting_bundle(self, session_id: str, *, exports_dir: Path | None = None) -> dict[str, Any]:
        meeting = self.get_meeting(session_id)
        if not meeting:
            raise KeyError(f"Unknown session_id: {session_id}")
        captions = self.list_captions(session_id, limit=5000)
        chat = self.list_chat_messages(session_id, limit=2000)
        participants = self.list_participants(session_id)
        speech = self.list_speech_queue(session_id, limit=1000)
        actions = self.list_actions(session_id, limit=2000)

        out_root = ensure_private_dir(Path(exports_dir or get_default_exports_dir()))
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bundle_dir = ensure_private_dir(out_root / f"{meeting['meeting_code']}_{session_id}_{stamp}")

        md_lines = [
            f"# Google Meet Transcript & Archive — {meeting.get('title') or meeting['meeting_code']}",
            "",
            f"- **Session ID**: `{session_id}`",
            f"- **Meeting Code**: `{meeting['meeting_code']}`",
            f"- **Identity**: `{meeting['identity_name']}` (`{meeting['identity_email']}`)",
            f"- **Started**: `{meeting['started_at']}`",
            f"- **Ended**: `{meeting.get('ended_at') or 'active'}`",
            f"- **Participants ({len(participants)})**: " + (", ".join(p["display_name"] for p in participants) or "None logged"),
            "",
            "## Live Captions",
            "",
        ]
        for c in captions:
            md_lines.append(f"- **[{c['observed_at']}] {c['speaker']}**: {c['text']}")
        if not captions:
            md_lines.append("_No captions captured._")

        md_lines += ["", "## In-Call Chat", ""]
        for m in chat:
            tag = " (AI)" if m["is_outgoing"] else ""
            md_lines.append(f"- **[{m['observed_at']}] {m['sender']}{tag}**: {m['text']}")
        if not chat:
            md_lines.append("_No chat messages captured._")

        md_lines += ["", "## AI Spoken Utterances", ""]
        for s in speech:
            md_lines.append(f"- **[{s['created_at']}] ({s['status']}, {s['video_tier'] or 'default'})**: {s['text']}")
        if not speech:
            md_lines.append("_No AI utterances queued or spoken._")

        transcript_md = bundle_dir / "transcript.md"
        transcript_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        bundle_json = bundle_dir / "meeting_archive.json"
        bundle_json.write_text(
            json.dumps(
                {
                    "meeting": meeting,
                    "participants": participants,
                    "captions": captions,
                    "chat": chat,
                    "speech_queue": speech,
                    "actions": actions,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        files = [transcript_md, bundle_json]
        manifest = {
            "session_id": session_id,
            "meeting_code": meeting["meeting_code"],
            "exported_at": _now_iso(),
            "files": [
                {"name": f.name, "size_bytes": f.stat().st_size, "sha256": _sha256_file(f)}
                for f in files
            ],
        }
        manifest_path = bundle_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return {
            "bundle_dir": str(bundle_dir),
            "manifest_path": str(manifest_path),
            "manifest_sha256": _sha256_file(manifest_path),
            "files": manifest["files"],
        }
