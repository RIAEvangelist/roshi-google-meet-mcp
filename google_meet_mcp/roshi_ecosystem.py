"""Zero-dependency Roshi / TWiN ecosystem discovery & sibling MCP integration for Google Meet MCP.

Integrates cleanly with:
  - `roshi-server-manager-mcp` (https://roshi.servers.local) — registers `roshi-google-meet-mcp`
    at `https://roshi.meet.local` (`port=8807`, `auto_start=False`).
  - `roshi-model-manager-mcp` (https://roshi.models.local) & `roshi-environment-mcp`
    (https://roshi.env.local) — coordinates shared GPU VRAM leases for Phase 2 neural lip-sync
    and discovers running local LLMs for meeting summarization / drafting.
  - `roshi-speech-mcp` (https://roshi.speech.local) — synthesizes each AI's locked voice profile
    to WAV/MP3 for Meet WebRTC mic injection and sends concise spoken alerts.
  - `roshi-transcription-mcp` (https://roshi.transcription.local) — optional post-call diarization.
  - `roshi-agent-board-mcp` (https://roshi.board.local) — publishes live meeting events and accepts
    whispered coordination across local AI threads.
"""

from __future__ import annotations

import json
import os
import socket
import ssl
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from . import CANONICAL_HOSTNAME, CANONICAL_URL, DEFAULT_DASHBOARD_PORT, SERVICE_ID, SERVICE_NAME

SERVER_MANAGER_URL = os.environ.get("ROSHI_SERVER_MANAGER_URL", "https://roshi.servers.local").rstrip("/")
MODEL_MANAGER_URL = os.environ.get("ROSHI_MODEL_MANAGER_URL", "https://roshi.models.local").rstrip("/")
SPEECH_DAEMON_URL = os.environ.get("ROSHI_SPEECH_DAEMON_URL", "https://roshi.speech.local").rstrip("/")
AGENT_BOARD_URL = os.environ.get("ROSHI_AGENT_BOARD_URL", "https://roshi.board.local").rstrip("/")
ENVIRONMENT_URL = os.environ.get("ROSHI_ENVIRONMENT_URL", "https://roshi.env.local").rstrip("/")
TRANSCRIPTION_URL = os.environ.get("ROSHI_TRANSCRIPTION_URL", "https://roshi.transcription.local").rstrip("/")

ROSHI_LOCAL_CA_PATH = Path.home() / ".roshi-server-manager-mcp" / "certs" / "roshi-local-ca.crt"

_INTERNAL_FALLBACK_PORTS: dict[str, int] = {
    "roshi.servers.local": 8790,
    "roshi.models.local": 8780,
    "roshi.board.local": 8785,
    "roshi.speech.local": 8765,
    "roshi.env.local": 8795,
    "roshi.meet.local": DEFAULT_DASHBOARD_PORT,
}

_LOCAL_OPENER_CACHE: tuple[float | None, urllib.request.OpenerDirector] | None = None


def _build_local_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    if ROSHI_LOCAL_CA_PATH.exists():
        try:
            ctx.load_verify_locations(cafile=str(ROSHI_LOCAL_CA_PATH))
        except Exception:
            pass
    return ctx


def get_local_opener() -> urllib.request.OpenerDirector:
    global _LOCAL_OPENER_CACHE
    try:
        mtime: float | None = ROSHI_LOCAL_CA_PATH.stat().st_mtime if ROSHI_LOCAL_CA_PATH.exists() else None
    except OSError:
        mtime = None
    if _LOCAL_OPENER_CACHE is None or _LOCAL_OPENER_CACHE[0] != mtime:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=_build_local_ssl_context()),
        )
        _LOCAL_OPENER_CACHE = (mtime, opener)
    return _LOCAL_OPENER_CACHE[1]


def _fallback_loopback_url(url: str) -> str | None:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in _INTERNAL_FALLBACK_PORTS:
        return None
    port = _INTERNAL_FALLBACK_PORTS[host]
    path = parsed.path or ""
    query = f"?{parsed.query}" if parsed.query else ""
    return f"http://127.0.0.1:{port}{path}{query}"


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 0.8,
) -> dict[str, Any] | None:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    opener = get_local_opener()
    urls = [url]
    fallback = _fallback_loopback_url(url)
    if fallback:
        urls.append(fallback)
    for target in urls:
        req = urllib.request.Request(target, data=data, headers=headers, method=method)
        try:
            with opener.open(req, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {"status": "ok"}
        except Exception:
            continue
    return None


def _http_bytes(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> tuple[bytes | None, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    opener = get_local_opener()
    urls = [url]
    fallback = _fallback_loopback_url(url)
    if fallback:
        urls.append(fallback)
    for target in urls:
        req = urllib.request.Request(target, data=data, headers=headers, method=method)
        try:
            with opener.open(req, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    ctype = resp.headers.get("Content-Type", "application/octet-stream")
                    return resp.read(), ctype
        except Exception:
            continue
    return None, ""


def is_server_manager_running() -> bool:
    res = _http_json("GET", f"{SERVER_MANAGER_URL}/api/v1/health", timeout=0.45)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def is_model_manager_running() -> bool:
    res = _http_json("GET", f"{MODEL_MANAGER_URL}/api/v1/health", timeout=0.45)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def is_environment_running() -> bool:
    res = _http_json("GET", f"{ENVIRONMENT_URL}/api/v1/health", timeout=0.45)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def is_agent_board_running() -> bool:
    res = _http_json("GET", f"{AGENT_BOARD_URL}/api/health", timeout=0.45)
    return bool(isinstance(res, dict) and (res.get("status") == "ok" or res.get("ok") is True))


def is_speech_daemon_running() -> bool:
    res = _http_json("GET", f"{SPEECH_DAEMON_URL}/health", timeout=0.45)
    return bool(isinstance(res, dict) and (res.get("status") == "ok" or res.get("ok") is True))


def get_model_manager_vram_status() -> dict[str, Any]:
    """Query Roshi Model Manager / Environment for live GPU VRAM & active leases."""
    for url in (f"{MODEL_MANAGER_URL}/api/v1/running", f"{ENVIRONMENT_URL}/api/v1/models/status"):
        res = _http_json("GET", url, timeout=0.7)
        if isinstance(res, dict):
            return {"online": True, "data": res}
    return {"online": False, "data": {}}


def synthesize_via_speech_daemon(
    text: str,
    *,
    voice_profile: str = "",
    output_path: Path,
    audio_format: str = "wav",
    speed: float = 1.0,
    fast_kokoro: bool = False,
    kokoro_voice: str = "af_heart",
) -> dict[str, Any]:
    """Synthesize speech locally via `roshi-speech-mcp` trigger daemon (`https://roshi.speech.local/`).

    When `fast_kokoro=True`, uses ultra-fast zero-RTX Kokoro-82M ONNX (`/v1/audio/speech`, ~650 ms,
    0% discrete GPU load) for real-time live Meet voice loops. Otherwise prefers `/generate` with
    the AI identity's locked `voice_profile`, falling back cleanly to `/v1/audio/speech`.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        return {"ok": False, "error": "Text is empty."}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 0. Fast zero-RTX Kokoro-82M path for real-time live voice loops (~650 ms, 0% RTX load!)
    if fast_kokoro:
        fast_payload: dict[str, Any] = {
            "model": "kokoro",
            "engine": "kokoro",
            "input": clean_text,
            "voice": str(kokoro_voice or "af_heart"),
            "response_format": audio_format,
            "speed": float(speed),
        }
        raw_bytes, ctype = _http_bytes("POST", f"{SPEECH_DAEMON_URL}/v1/audio/speech", payload=fast_payload, timeout=15.0)
        if raw_bytes and len(raw_bytes) > 44:
            output_path.write_bytes(raw_bytes)
            return {
                "ok": True,
                "source": "roshi-speech-mcp:kokoro_fast",
                "output_path": str(output_path),
                "voice_profile": str(kokoro_voice or "af_heart"),
                "content_type": ctype,
                "audio_format": audio_format,
            }

    # 1. Try roshi-speech-mcp native /generate endpoint (supports voice_profile directly)
    gen_payload: dict[str, Any] = {
        "text": clean_text,
        "audio_format": audio_format,
        "output_path": str(output_path),
        "play": False,
    }
    if voice_profile:
        gen_payload["voice_profile"] = voice_profile
    res = _http_json("POST", f"{SPEECH_DAEMON_URL}/generate", payload=gen_payload, timeout=30.0)
    if isinstance(res, dict):
        out_p = Path(str(res.get("output_path") or res.get("path") or output_path))
        if out_p.is_file() and out_p.stat().st_size > 44:
            return {
                "ok": True,
                "source": "roshi-speech-mcp:/generate",
                "output_path": str(out_p),
                "voice_profile": voice_profile,
                "audio_format": out_p.suffix.lstrip(".") or audio_format,
            }

    # 2. Try OpenAI-compatible /v1/audio/speech endpoint
    oai_payload: dict[str, Any] = {
        "model": "kokoro",
        "input": clean_text,
        "voice": voice_profile or "default",
        "response_format": audio_format,
        "speed": float(speed),
    }
    raw_bytes, ctype = _http_bytes("POST", f"{SPEECH_DAEMON_URL}/v1/audio/speech", payload=oai_payload, timeout=30.0)
    if raw_bytes and len(raw_bytes) > 44:
        output_path.write_bytes(raw_bytes)
        return {
            "ok": True,
            "source": "roshi-speech-mcp:/v1/audio/speech",
            "output_path": str(output_path),
            "voice_profile": voice_profile,
            "content_type": ctype,
            "audio_format": audio_format,
        }

    return {
        "ok": False,
        "speech_daemon_online": is_speech_daemon_running(),
        "error": "Could not synthesize audio via roshi-speech-mcp daemon (https://roshi.speech.local/).",
    }


def _resolve_managed_launch_spec(port: int = DEFAULT_DASHBOARD_PORT) -> dict[str, Any]:
    pkg_root = Path(__file__).resolve().parent.parent
    installed_plugin = Path.home() / ".gemini" / "config" / "plugins" / SERVICE_ID
    cwd = installed_plugin if installed_plugin.exists() else pkg_root

    venv_dir = Path.home() / ".cache" / SERVICE_ID / "venv"
    branded_exe: Path | None = None
    extra_env: dict[str, str] = {}
    if venv_dir.exists():
        try:
            from .process_identity import ensure_branded_launcher

            logo_png = cwd / "assets" / "logo.png"
            cand, extra = ensure_branded_launcher(
                plugin_id=SERVICE_ID,
                display_name=SERVICE_NAME,
                venv_dir=venv_dir,
                logo_png_path=logo_png if logo_png.exists() else None,
            )
            if cand.exists():
                branded_exe = cand
                extra_env.update(extra)
        except Exception:
            pass

    cmd = str(branded_exe) if branded_exe else sys.executable
    env = {"PYTHONPATH": str(cwd), **extra_env}
    return {
        "command": cmd,
        "args": ["-m", "google_meet_mcp.cli", "hosting", "start", "--port", str(int(port))],
        "cwd": str(cwd),
        "env": env,
    }


def register_with_server_manager(
    *,
    port: int = DEFAULT_DASHBOARD_PORT,
    expected_exposure: str = "local_only",
    local_hostname: str = CANONICAL_HOSTNAME,
) -> dict[str, Any]:
    """Register Roshi's Google Meet MCP with Server Manager (`managed=True`, `auto_start=False`)."""
    canonical_url = f"https://{local_hostname}"
    if not is_server_manager_running():
        return {"registered": False, "server_manager_online": False, "opted_out_ok": True, "url": canonical_url}

    launch = _resolve_managed_launch_spec(port=port)
    payload: dict[str, Any] = {
        "server_id": SERVICE_ID,
        "name": SERVICE_NAME,
        "blurb": "100% local multi-AI Google Meet MCP — per-AI email/profile/avatar identity, WebRTC mic & camera injection, live captions, raise hand, reactions, chat, and Phase 1 + Phase 2 local real-time lip-sync studio.",
        "local_hostname": local_hostname,
        "port": int(port),
        "bind_host": "127.0.0.1",
        "expected_exposure": expected_exposure,
        "category": "communications",
        "avatar_kind": "preset",
        "avatar_value": "video-meet",
        "health_url": f"{canonical_url}/api/v1/health",
        "command": launch["command"],
        "args": launch["args"],
        "cwd": launch["cwd"],
        "env": launch["env"],
        "tags": [
            "roshi-mcp",
            "twin",
            "google-meet",
            "meet",
            "webrtc",
            "lipsync",
            "avatar",
            "voice",
            "on-demand-wake",
        ],
        "managed": True,
        "auto_start": False,
        "auto_restart": False,
        "allow_port_conflict": True,
    }
    res = _http_json("POST", f"{SERVER_MANAGER_URL}/api/v1/servers", payload=payload, timeout=1.5)
    return {
        "registered": bool(res and (res.get("status") == "ok" or res.get("ok") is True)),
        "server_manager_online": True,
        "url": canonical_url,
        "local_hostname": local_hostname,
        "response": res,
    }


def is_local_dashboard_healthy(port: int = DEFAULT_DASHBOARD_PORT, timeout: float = 0.6) -> bool:
    res = _http_json("GET", f"http://127.0.0.1:{int(port)}/api/v1/health", timeout=timeout)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def ensure_service_started_via_server_manager(
    *,
    port: int = DEFAULT_DASHBOARD_PORT,
    expected_exposure: str = "local_only",
    wait_seconds: float = 8.0,
) -> dict[str, Any]:
    import time

    if is_local_dashboard_healthy(port=port):
        register_with_server_manager(port=port, expected_exposure=expected_exposure)
        return {
            "started": False,
            "already_running": True,
            "managed_by": "server_manager" if is_server_manager_running() else "standalone",
            "canonical_url": f"{CANONICAL_URL}/",
        }

    if not is_server_manager_running():
        return {
            "started": False,
            "already_running": False,
            "server_manager_online": False,
            "canonical_url": f"{CANONICAL_URL}/",
        }

    register_with_server_manager(port=port, expected_exposure=expected_exposure)
    start_res = _http_json(
        "POST",
        f"{SERVER_MANAGER_URL}/api/v1/servers/{SERVICE_ID}/start",
        payload={},
        timeout=3.0,
    )
    deadline = time.monotonic() + max(1.0, float(wait_seconds))
    while time.monotonic() < deadline:
        if is_local_dashboard_healthy(port=port, timeout=0.5):
            return {
                "started": True,
                "already_running": False,
                "managed_by": "server_manager",
                "canonical_url": f"{CANONICAL_URL}/",
                "server_manager_response": start_res,
            }
        time.sleep(0.25)

    return {
        "started": False,
        "already_running": False,
        "server_manager_online": True,
        "managed_by": "server_manager",
        "canonical_url": f"{CANONICAL_URL}/",
        "server_manager_response": start_res,
    }


def ensure_canonical_hostname_viable(
    *,
    hostname: str = CANONICAL_HOSTNAME,
    port: int = DEFAULT_DASHBOARD_PORT,
    health_path: str = "/api/v1/health",
    timeout: float = 1.5,
) -> dict[str, Any]:
    url = f"https://{hostname}{health_path}"
    dns_ok = False
    try:
        socket.getaddrinfo(hostname, 443)
        dns_ok = True
    except OSError:
        dns_ok = False

    if not dns_ok:
        register_with_server_manager(port=port, local_hostname=hostname)
        try:
            socket.getaddrinfo(hostname, 443)
            dns_ok = True
        except OSError:
            dns_ok = False

    https_ok = False
    error = ""
    if dns_ok:
        try:
            req = urllib.request.Request(url, method="GET")
            with get_local_opener().open(req, timeout=timeout) as resp:
                https_ok = 200 <= resp.status < 300
        except Exception as exc:
            error = str(exc)

    return {
        "viable": bool(dns_ok and https_ok),
        "hostname": hostname,
        "canonical_url": f"https://{hostname}/",
        "dns_resolved": dns_ok,
        "https_healthy": https_ok,
        "error": error,
    }


def notify_speech(text: str, *, priority: str = "normal", title: str = SERVICE_NAME) -> dict[str, Any]:
    if not is_speech_daemon_running():
        return {"spoken": False, "speech_online": False}
    res = _http_json(
        "POST",
        f"{SPEECH_DAEMON_URL}/notify",
        payload={"message": text, "title": title, "priority": priority},
        timeout=1.2,
    )
    return {"spoken": bool(res), "speech_online": True}


def publish_agent_board_event(
    *,
    subject: str,
    body: str,
    topic: str = "meet.activity",
    channel_name: str = "announcements",
    priority: str = "normal",
) -> dict[str, Any]:
    if not is_agent_board_running():
        return {"published": False, "agent_board_online": False}
    res = _http_json(
        "POST",
        f"{AGENT_BOARD_URL}/api/messages",
        payload={
            "scope": "channel",
            "channel_name": channel_name,
            "topic": topic,
            "priority": priority,
            "subject": subject,
            "body": body,
        },
        timeout=1.2,
    )
    return {"published": bool(res), "agent_board_online": True}


_ECO_CACHE: tuple[float, dict[str, Any]] | None = None


def get_ecosystem_status(*, max_age_sec: float = 5.0) -> dict[str, Any]:
    global _ECO_CACHE
    import concurrent.futures
    import time

    now = time.monotonic()
    if _ECO_CACHE is not None and (now - _ECO_CACHE[0]) < max_age_sec:
        return dict(_ECO_CACHE[1])

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        f_sm = pool.submit(is_server_manager_running)
        f_env = pool.submit(is_environment_running)
        f_mm = pool.submit(is_model_manager_running)
        f_ab = pool.submit(is_agent_board_running)
        f_sp = pool.submit(is_speech_daemon_running)
        out = {
            "service_id": SERVICE_ID,
            "canonical_url": f"{CANONICAL_URL}/",
            "auto_start": False,
            "server_manager_online": f_sm.result(),
            "environment_online": f_env.result(),
            "model_manager_online": f_mm.result(),
            "agent_board_online": f_ab.result(),
            "speech_daemon_online": f_sp.result(),
        }
    _ECO_CACHE = (now, out)
    return dict(out)
