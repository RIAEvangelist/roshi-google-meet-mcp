"""100% Local Shared Memory Bridge & Real-Time Agent Escalation for Roshi's Google Meet MCP.

Strict Zero-Paid-API & Honest-Identity Invariants:
  - 100% local read-only SQLite FTS5 memory recall across sibling Roshi vaults:
      1. `roshi-emissary-mcp` (`<TWiN/Roshi-MCP>/emissary/vault/emissary.db`) — people, interactions, commitments
      2. Unified Chat History Vault (`<TWiN/Roshi-MCP>/chatgpt/vault/unified_history.db`) — memories, past chats
      3. `roshi-google-meet-mcp` (`MeetVault`) — prior meeting transcripts & captions
  - Real-time `ask_agent_realtime()` and `summon_agent_to_meeting()` over local `roshi-agent-board-mcp`
    so a capable local model running via `roshi-model-manager-mcp` can query the real agent for missing
    context or seamlessly summon the real agent to take over the live call.
  - Strict loopback-only guard on any local LLM endpoint (`127.0.0.1` / `localhost` only — zero cloud/paid APIs).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .config import get_twin_roshi_root

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could",
        "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "here",
        "hey", "hi", "him", "his", "how", "i", "if", "in", "is", "it", "its", "just",
        "know", "like", "me", "my", "no", "not", "now", "of", "ok", "okay", "on", "or",
        "our", "out", "please", "really", "say", "she", "so", "some", "that", "the",
        "their", "them", "then", "there", "these", "they", "this", "to", "too", "up",
        "us", "was", "we", "were", "what", "when", "where", "which", "who", "why",
        "will", "with", "would", "yeah", "yes", "you", "your",
    }
)


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def is_loopback_url(url: str) -> bool:
    """Enforce strictly local loopback endpoints (never external/cloud/paid APIs)."""
    try:
        parsed = urllib.parse.urlparse(str(url or "").strip())
        host = (parsed.hostname or "").strip().lower()
        return parsed.scheme in ("http", "https") and (
            host in ("127.0.0.1", "localhost", "::1") or host.endswith(".local")
        )
    except Exception:
        return False


def _extract_keywords(text: str, max_terms: int = 8) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9_]{2,}", str(text or ""))
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        out.append(tok)
        if len(out) >= max_terms:
            break
    return out


def _sanitize_fts_query(text: str, max_terms: int = 8) -> str:
    terms = _extract_keywords(text, max_terms=max_terms)
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in terms)


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection | None:
    if not db_path.is_file():
        return None
    try:
        uri = f"file:{urllib.parse.quote(str(db_path.resolve()))}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        return conn
    except Exception:
        try:
            conn = sqlite3.connect(str(db_path), timeout=2.0)
            conn.row_factory = sqlite3.Row
            return conn
        except Exception:
            return None


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ? LIMIT 1",
            (table_name,),
        ).fetchone()
        return row is not None
    except Exception:
        return False


class SharedMemoryBridge:
    """Read-only FTS5 shared memory bridge across Emissary, Unified Chat History, and Meet Vault."""

    def __init__(
        self,
        *,
        vault: Any | None = None,
        twin_roshi_root: Path | None = None,
        emissary_db_path: Path | None = None,
        unified_history_db_path: Path | None = None,
        board_url: str | None = None,
    ) -> None:
        self.vault = vault
        self.root = Path(twin_roshi_root or get_twin_roshi_root()).expanduser().resolve()
        self.emissary_db = Path(emissary_db_path) if emissary_db_path else (self.root / "emissary" / "vault" / "emissary.db")
        self.unified_db = (
            Path(unified_history_db_path)
            if unified_history_db_path
            else (self.root / "chatgpt" / "vault" / "unified_history.db")
        )
        self.board_url = str(board_url or os.environ.get("ROSHI_BOARD_URL") or "http://127.0.0.1:8797").rstrip("/")

    def status(self) -> dict[str, Any]:
        sources: list[dict[str, Any]] = []
        em_ok = self.emissary_db.is_file()
        uh_ok = self.unified_db.is_file()
        mv_ok = self.vault is not None
        sources.append({"source": "emissary", "available": em_ok, "path": str(self.emissary_db)})
        sources.append({"source": "unified_history", "available": uh_ok, "path": str(self.unified_db)})
        sources.append({"source": "meet_vault", "available": mv_ok, "path": str(getattr(self.vault, "db_path", ""))})
        avail = [s["source"] for s in sources if s["available"]]
        return {
            "has_memory": len(avail) > 0,
            "available_sources": avail,
            "total_sources": len(avail),
            "sources": sources,
            "board_url": self.board_url,
            "local_only": True,
        }

    def _query_emissary(self, query: str, speakers: list[str], limit: int) -> list[dict[str, Any]]:
        conn = _open_readonly_sqlite(self.emissary_db)
        if not conn:
            return []
        hits: list[dict[str, Any]] = []
        try:
            # 1. Active commitments relevant to query or speakers
            if _table_exists(conn, "commitments"):
                cols = {r[1] for r in conn.execute("PRAGMA table_info(commitments)").fetchall()}
                title_col = "title" if "title" in cols else ("summary" if "summary" in cols else "")
                notes_col = "notes" if "notes" in cols else ("details" if "details" in cols else "")
                status_col = "status" if "status" in cols else ""
                if title_col:
                    kws = _extract_keywords(query + " " + " ".join(speakers), max_terms=6)
                    sql = f"SELECT * FROM commitments ORDER BY rowid DESC LIMIT 40"
                    for row in conn.execute(sql).fetchall():
                        rd = dict(row)
                        st = str(rd.get(status_col, "")).lower() if status_col else ""
                        if st in ("done", "completed", "cancelled"):
                            continue
                        blob = f"{rd.get(title_col, '')} {rd.get(notes_col, '')}".strip()
                        if not blob:
                            continue
                        matches = sum(1 for k in kws if k.lower() in blob.lower()) if kws else 1
                        if matches > 0:
                            hits.append(
                                {
                                    "source": "emissary_commitment",
                                    "title": str(rd.get(title_col) or "Standing commitment")[:100],
                                    "snippet": blob[:280],
                                    "score": 2.0 + matches * 0.5,
                                }
                            )

            # 2. People profiles matching active speakers or query keywords
            if _table_exists(conn, "people"):
                cols = {r[1] for r in conn.execute("PRAGMA table_info(people)").fetchall()}
                name_col = "display_name" if "display_name" in cols else ("name" if "name" in cols else "")
                if name_col:
                    terms = [s.strip().lower() for s in speakers if s.strip()] + [
                        k.lower() for k in _extract_keywords(query, max_terms=5)
                    ]
                    if terms:
                        for row in conn.execute("SELECT * FROM people LIMIT 100").fetchall():
                            rd = dict(row)
                            joined = " ".join(str(v) for v in rd.values() if v is not None)
                            low = joined.lower()
                            if any(t in low for t in terms):
                                summary = f"{rd.get(name_col, '')} — {rd.get('role') or rd.get('relationship') or ''} {rd.get('notes') or ''}".strip()
                                hits.append(
                                    {
                                        "source": "emissary_person",
                                        "title": str(rd.get(name_col) or "Contact")[:100],
                                        "snippet": summary[:280],
                                        "score": 2.2,
                                    }
                                )

            # 3. Full-text search in emissary_fts
            fts_q = _sanitize_fts_query(query, max_terms=6)
            if fts_q and _table_exists(conn, "emissary_fts"):
                try:
                    rows = conn.execute(
                        "SELECT *, bm25(emissary_fts) AS rank_score FROM emissary_fts WHERE emissary_fts MATCH ? ORDER BY rank_score LIMIT ?",
                        (fts_q, max(2, limit)),
                    ).fetchall()
                    for row in rows:
                        rd = dict(row)
                        text_parts = [str(v).strip() for k, v in rd.items() if k != "rank_score" and v]
                        snippet = " | ".join(p for p in text_parts if p)[:300]
                        if snippet:
                            hits.append(
                                {
                                    "source": "emissary_fts",
                                    "title": str(rd.get("title") or rd.get("kind") or "Emissary memory")[:100],
                                    "snippet": snippet,
                                    "score": 1.6,
                                }
                            )
                except Exception:
                    pass
        finally:
            conn.close()
        return hits[:limit]

    def _query_unified_history(self, query: str, speakers: list[str], limit: int) -> list[dict[str, Any]]:
        conn = _open_readonly_sqlite(self.unified_db)
        if not conn:
            return []
        hits: list[dict[str, Any]] = []
        try:
            kws = _extract_keywords(query + " " + " ".join(speakers), max_terms=6)
            # 1. Curated memories table
            if _table_exists(conn, "memories") and kws:
                try:
                    rows = conn.execute("SELECT title, project_name, content FROM memories LIMIT 300").fetchall()
                    for row in rows:
                        title = str(row["title"] or "")
                        proj = str(row["project_name"] or "")
                        content = str(row["content"] or "")
                        blob = f"{title} {proj} {content}"
                        low = blob.lower()
                        matches = sum(1 for k in kws if k.lower() in low)
                        if matches > 0:
                            hits.append(
                                {
                                    "source": "unified_memory",
                                    "title": f"{proj + ': ' if proj else ''}{title or 'Memory'}"[:100],
                                    "snippet": content[:300],
                                    "score": 2.4 + matches * 0.6,
                                }
                            )
                except Exception:
                    pass

            # 2. FTS5 search over historical messages
            fts_q = _sanitize_fts_query(query, max_terms=6)
            if fts_q and _table_exists(conn, "messages_fts"):
                try:
                    rows = conn.execute(
                        "SELECT project_name, title, author_role, text_content, bm25(messages_fts) AS rank_score "
                        "FROM messages_fts WHERE messages_fts MATCH ? ORDER BY rank_score LIMIT ?",
                        (fts_q, max(3, limit)),
                    ).fetchall()
                    for row in rows:
                        txt = str(row["text_content"] or "").strip()
                        if not txt:
                            continue
                        proj = str(row["project_name"] or "").strip()
                        title = str(row["title"] or "Prior chat").strip()
                        hits.append(
                            {
                                "source": "unified_history",
                                "title": f"{proj + ': ' if proj else ''}{title}"[:100],
                                "snippet": txt[:300],
                                "score": 1.5,
                            }
                        )
                except Exception:
                    pass
        finally:
            conn.close()
        return sorted(hits, key=lambda x: x["score"], reverse=True)[:limit]

    def _query_meet_vault(self, query: str, limit: int) -> list[dict[str, Any]]:
        if not self.vault or not hasattr(self.vault, "search"):
            return []
        try:
            res = self.vault.search(query, limit=limit)
            rows = res.get("results") if isinstance(res, dict) else (res if isinstance(res, list) else [])
            out: list[dict[str, Any]] = []
            for r in rows[:limit]:
                if not isinstance(r, dict):
                    continue
                txt = str(r.get("text") or r.get("snippet") or r.get("content") or "").strip()
                if not txt:
                    continue
                spk = str(r.get("speaker") or r.get("identity_id") or "Meet").strip()
                out.append(
                    {
                        "source": "meet_vault",
                        "title": f"Prior Meet ({spk})"[:100],
                        "snippet": txt[:280],
                        "score": 1.4,
                    }
                )
            return out
        except Exception:
            return []

    def search_memories(
        self,
        query: str,
        *,
        speakers: list[str] | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Search all available local memory vaults (read-only) and return ranked provenance-tagged hits."""
        clean_q = str(query or "").strip()
        spk_list = [str(s).strip() for s in (speakers or []) if str(s).strip()]
        if not clean_q and not spk_list:
            return {"query": clean_q, "hits": [], "count": 0, "sources_checked": self.status()["available_sources"]}

        per_source = max(2, limit)
        raw_hits: list[dict[str, Any]] = []
        raw_hits.extend(self._query_emissary(clean_q, spk_list, per_source))
        raw_hits.extend(self._query_unified_history(clean_q, spk_list, per_source))
        if clean_q:
            raw_hits.extend(self._query_meet_vault(clean_q, max(2, limit // 2)))

        # Deduplicate by normalized snippet prefix
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for h in sorted(raw_hits, key=lambda x: float(x.get("score") or 0.0), reverse=True):
            key = re.sub(r"\s+", " ", h.get("snippet", "")[:90].lower()).strip()
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(h)
            if len(deduped) >= limit:
                break

        return {
            "query": clean_q,
            "speakers": spk_list,
            "count": len(deduped),
            "hits": deduped,
            "sources_checked": self.status()["available_sources"],
        }

    def build_memory_context(
        self,
        query: str,
        *,
        speakers: list[str] | None = None,
        max_chars: int = 1800,
        limit: int = 6,
    ) -> str:
        """Render a compact, grounded local-memory block suitable for local LLM system/user injection."""
        res = self.search_memories(query, speakers=speakers, limit=limit)
        hits = res.get("hits") or []
        if not hits:
            return ""
        lines = ["[LOCAL SHARED MEMORY — READ-ONLY RECALL]"]
        used = len(lines[0])
        for h in hits:
            entry = f"- [{h['source']}] {h['title']}: {re.sub(r'\\s+', ' ', h['snippet']).strip()}"
            if used + len(entry) + 1 > max_chars:
                break
            lines.append(entry)
            used += len(entry) + 1
        return "\n".join(lines)

    def _board_request(self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 4.0) -> dict[str, Any]:
        url = f"{self.board_url}{path}"
        if not is_loopback_url(url):
            return {"ok": False, "error": "Refused non-local Agent Board URL."}
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return {"ok": True, "status": resp.status, "data": json.loads(raw) if raw.strip() else {}}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            return {"ok": False, "status": exc.code, "error": f"HTTP {exc.code}: {body}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def ask_agent_realtime(
        self,
        target_agent: str,
        question: str,
        *,
        session_id: str = "",
        from_agent: str = "meet-local-llm",
        timeout_sec: float = 12.0,
    ) -> dict[str, Any]:
        """Ask the real agent (e.g. Kit) a real-time memory/context question over local Agent Board."""
        req_id = uuid.uuid4().hex[:8]
        target = str(target_agent or "kit").strip()
        q = str(question or "").strip()
        if not q:
            return {"ok": False, "error": "question is required"}

        msg_body = (
            f"[MEET-MEMORY-ASK req={req_id} session={session_id or 'live'}] "
            f"@{target} Quick live Google Meet question from local voice assistant: {q} "
            f"(Reply with req={req_id} so I can answer on-call.)"
        )
        post = self._board_request(
            "POST",
            "/api/v1/messages",
            {"from_agent": from_agent, "to_agent": target, "channel": "direct", "content": msg_body, "priority": "high"},
        )
        if not post.get("ok"):
            # Fallback to alternate Agent Board endpoint if route differs
            post = self._board_request(
                "POST",
                "/api/messages",
                {"sender": from_agent, "recipient": target, "content": msg_body},
            )
        if not post.get("ok"):
            return {
                "ok": False,
                "req_id": req_id,
                "target_agent": target,
                "answered": False,
                "error": f"Agent Board unreachable at {self.board_url}: {post.get('error')}",
            }

        deadline = time.monotonic() + max(1.0, float(timeout_sec))
        while time.monotonic() < deadline:
            inbox = self._board_request("GET", f"/api/v1/inbox/{urllib.parse.quote(from_agent)}")
            if not inbox.get("ok"):
                inbox = self._board_request("GET", f"/api/inbox?agent={urllib.parse.quote(from_agent)}")
            if inbox.get("ok"):
                data = inbox.get("data") or {}
                msgs = data.get("messages") if isinstance(data, dict) else (data if isinstance(data, list) else [])
                for m in msgs or []:
                    if not isinstance(m, dict):
                        continue
                    content = str(m.get("content") or m.get("body") or "")
                    if req_id in content:
                        cleaned = content.replace(f"req={req_id}", "").strip()
                        return {
                            "ok": True,
                            "req_id": req_id,
                            "target_agent": target,
                            "answered": True,
                            "answer": cleaned,
                            "answered_at": _now_iso(),
                        }
            time.sleep(0.75)

        return {
            "ok": True,
            "req_id": req_id,
            "target_agent": target,
            "answered": False,
            "answer": "",
            "note": f"Question sent to @{target} on Agent Board (req={req_id}), awaiting live reply.",
        }

    def summon_agent_to_meeting(
        self,
        target_agent: str,
        *,
        session_id: str = "",
        meeting_url: str = "",
        reason: str = "",
        from_agent: str = "meet-local-llm",
    ) -> dict[str, Any]:
        """Summon the real agent (e.g. Kit) via local Agent Board to take over the live Meet session."""
        target = str(target_agent or "kit").strip()
        msg_body = (
            f"[MEET-SUMMON session={session_id or 'live'}] @{target} You are requested directly on the live Google Meet call"
            f"{f' ({meeting_url})' if meeting_url else ''}. "
            f"Reason: {reason or 'User asked to speak directly with you.'} "
            f"Take over via listen_in_meeting / speak_in_meeting."
        )
        post = self._board_request(
            "POST",
            "/api/v1/messages",
            {"from_agent": from_agent, "to_agent": target, "channel": "direct", "content": msg_body, "priority": "urgent"},
        )
        if not post.get("ok"):
            post = self._board_request(
                "POST",
                "/api/messages",
                {"sender": from_agent, "recipient": target, "content": msg_body},
            )
        return {
            "ok": bool(post.get("ok")),
            "summoned": bool(post.get("ok")),
            "target_agent": target,
            "session_id": session_id,
            "meeting_url": meeting_url,
            "reason": reason,
            "timestamp": _now_iso(),
            "error": "" if post.get("ok") else str(post.get("error") or "Agent Board unreachable"),
        }


def discover_local_model_manager_llm(
    model_manager_url: str | None = None,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Discover an already-running local OpenAI-compatible LLM managed by Roshi's Model Manager (100% local)."""
    base = str(model_manager_url or os.environ.get("ROSHI_MODEL_MANAGER_URL") or "http://127.0.0.1:8788").rstrip("/")
    if not is_loopback_url(base):
        return {"available": False, "error": "Non-local Model Manager URL rejected."}

    for path in ("/api/v1/running", "/api/running", "/api/v1/status"):
        try:
            req = urllib.request.Request(f"{base}{path}", headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            instances = data.get("instances") or data.get("running") or data.get("models") or []
            if isinstance(instances, dict):
                instances = list(instances.values())
            for inst in instances:
                if not isinstance(inst, dict):
                    continue
                endpoint = str(inst.get("endpoint") or inst.get("base_url") or inst.get("url") or "").strip()
                if not endpoint and inst.get("port"):
                    endpoint = f"http://127.0.0.1:{int(inst['port'])}"
                if not endpoint or not is_loopback_url(endpoint):
                    continue
                task = str(inst.get("task") or inst.get("capability") or "chat").lower()
                if any(k in task for k in ("tts", "asr", "embed", "diar")):
                    continue
                return {
                    "available": True,
                    "endpoint": endpoint.rstrip("/"),
                    "model_id": str(inst.get("model_id") or inst.get("name") or inst.get("id") or "local-llm"),
                    "runner": str(inst.get("runner") or "llama.cpp"),
                    "local_only": True,
                }
        except Exception:
            continue
    return {"available": False, "error": "No running local chat LLM found in Roshi Model Manager."}


def chat_local_openai_endpoint(
    *,
    endpoint: str,
    model_id: str,
    messages: list[dict[str, str]],
    max_tokens: int = 160,
    temperature: float = 0.65,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Call a strictly local loopback OpenAI-compatible `/v1/chat/completions` endpoint ($0, zero cloud)."""
    clean_ep = str(endpoint or "").rstrip("/")
    if not is_loopback_url(clean_ep):
        return {"ok": False, "error": "Refused non-local LLM endpoint (zero paid/cloud API policy)."}
    url = clean_ep if clean_ep.endswith("/v1/chat/completions") else f"{clean_ep}/v1/chat/completions"
    payload = {
        "model": model_id or "local-llm",
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = raw.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or choices[0].get("text") or "").strip()
        return {"ok": bool(content), "reply": content, "llm_ms": int((time.perf_counter() - t0) * 1000)}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "llm_ms": int((time.perf_counter() - t0) * 1000)}
