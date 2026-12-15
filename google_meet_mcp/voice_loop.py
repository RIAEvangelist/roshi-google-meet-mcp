"""Real-Time In-Daemon Live Conversational Voice Loop (Intel `GPU.0` / `NPU` + Fast Kokoro TTS).

Eliminates per-turn agent/cold-start overhead during live Google Meet calls by running a warm
OpenVINO GenAI conversational LLM directly on **Intel Graphics (`GPU.0`, ~410 ms/reply)** or
**Intel AI Boost (`NPU`, 0% discrete RTX load)** paired with **Kokoro-82M ONNX TTS (~660 ms)**
and our 24 FPS LivePortrait 3D neural rig (with attentive ear-perk triggers!).
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .config import ensure_private_dir, get_default_audio_dir, get_lipsync_cache_dir
from .lipsync_engine import extract_viseme_timeline
from .roshi_ecosystem import synthesize_via_speech_daemon
from .voice_loop_worker import DEFAULT_OV_MODEL_ID, DEFAULT_OV_MODEL_SUBDIR


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _lipsync_venv_python(cache_dir: Path | None = None) -> Path:
    root = Path(cache_dir or get_lipsync_cache_dir()) / "venv"
    return (root / "Scripts" / "python.exe") if sys.platform == "win32" else (root / "bin" / "python")


_READ_CAPTION_BLOCKS_JS = r"""
(() => {
  const reg = document.querySelector('[role="region"][aria-label*="Caption" i]');
  if (!reg) return [];
  const out = [];
  for (const ch of Array.from(reg.children)) {
    const lines = (ch.innerText || '').split('\n').map(x => x.trim()).filter(Boolean);
    if (lines.length >= 2) {
      const speaker = lines[0];
      const text = lines.slice(1).join(' ').trim();
      if (text && speaker.toLowerCase() !== 'you') {
        out.push({speaker, text});
      }
    }
  }
  return out;
})()
"""


class LiveVoiceLoopSession:
    """Single active real-time voice conversation loop attached to one live Meet session."""

    def __init__(
        self,
        *,
        controller: Any,
        session_id: str,
        identity: dict[str, Any],
        device: str = "GPU.0",
        tts_mode: str = "fast_kokoro",
        kokoro_voice: str = "af_heart",
        system_prompt: str = "",
        pause_sec: float = 1.05,
        poll_sec: float = 0.30,
        cache_dir: Path | None = None,
    ) -> None:
        self.controller = controller
        self.session_id = session_id
        self.identity = dict(identity)
        self.requested_device = str(device or "GPU.0").strip().upper()
        self.active_device = self.requested_device
        self.tts_mode = str(tts_mode or "fast_kokoro").strip().lower()
        self.kokoro_voice = str(kokoro_voice or "af_heart").strip()
        self.system_prompt = system_prompt
        self.pause_sec = max(0.5, float(pause_sec))
        self.poll_sec = max(0.2, float(poll_sec))
        self.cache_dir = Path(cache_dir or get_lipsync_cache_dir())

        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._proc_lock = threading.Lock()

        self.status: str = "starting"
        self.error: str = ""
        self.started_at: str = _now_iso()
        self.turns_count: int = 0
        self.last_heard: str = ""
        self.last_reply: str = ""
        self.last_llm_ms: int = 0
        self.last_tts_ms: int = 0
        self.last_total_ms: int = 0
        self.load_sec: float = 0.0

    def start(self) -> dict[str, Any]:
        venv_py = _lipsync_venv_python(self.cache_dir)
        if not venv_py.is_file():
            self.status = "error"
            self.error = "Lip-sync/OpenVINO venv not found. Run setup_tier2_lipsync_backend(backend='liveportrait_onnx') first."
            return self.to_dict()

        worker_script = Path(__file__).resolve().parent / "voice_loop_worker.py"
        model_dir = self.cache_dir / "models" / DEFAULT_OV_MODEL_SUBDIR
        cmd = [
            str(venv_py),
            str(worker_script),
            "--model-dir",
            str(model_dir),
            "--repo-id",
            DEFAULT_OV_MODEL_ID,
            "--device",
            self.requested_device,
            "--identity-name",
            str(self.identity.get("display_name") or self.identity.get("identity_id") or "AI"),
        ]
        if self.system_prompt.strip():
            cmd.extend(["--system-prompt", self.system_prompt.strip()])

        env = dict(os.environ)
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
            env.pop(k, None)

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        # Wait for the worker's single-line JSON readiness announcement
        ready_line = self._proc.stdout.readline().strip() if self._proc.stdout else ""
        if not ready_line:
            err = self._proc.stderr.read().strip()[-400:] if self._proc.stderr else "worker exited before ready"
            self.status = "error"
            self.error = err
            self.stop()
            return self.to_dict()
        try:
            ready = json.loads(ready_line)
        except Exception as exc:
            self.status = "error"
            self.error = f"Bad worker ready line: {exc} ({ready_line[:120]})"
            self.stop()
            return self.to_dict()

        if not ready.get("ready"):
            self.status = "error"
            self.error = str(ready.get("error") or "Worker failed to initialize OpenVINO GenAI pipeline.")
            self.stop()
            return self.to_dict()

        self.active_device = str(ready.get("device") or self.requested_device)
        self.load_sec = float(ready.get("load_sec") or 0.0)
        self.status = "listening"
        self._thread = threading.Thread(target=self._run_loop, name=f"meet-voice-{self.session_id}", daemon=True)
        self._thread.start()
        return self.to_dict()

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        with self._proc_lock:
            proc = self._proc
            self._proc = None
        if proc:
            try:
                if proc.stdin:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._thread and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        if self.status != "error":
            self.status = "stopped"
        return self.to_dict()

    def _ask_llm(self, speaker: str, text: str) -> dict[str, Any]:
        with self._proc_lock:
            proc = self._proc
            if not proc or not proc.stdin or not proc.stdout or proc.poll() is not None:
                return {"ok": False, "error": "Voice LLM worker is not running."}
            proc.stdin.write(json.dumps({"cmd": "chat", "speaker": speaker, "text": text}) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline().strip()
        if not line:
            return {"ok": False, "error": "Empty reply from voice worker."}
        try:
            return json.loads(line)
        except Exception as exc:
            return {"ok": False, "error": f"Invalid JSON from voice worker: {exc}"}

    def _read_blocks(self) -> list[dict[str, str]]:
        res = self.controller._eval_session(self.session_id, _READ_CAPTION_BLOCKS_JS, timeout=6.0)
        return res if isinstance(res, list) else []

    def _run_loop(self) -> None:
        # Capture baseline non-You caption blocks so we don't reply to historical captions
        base_blocks = self._read_blocks()
        last_sig = json.dumps(base_blocks)
        processed_tail = base_blocks[-1]["text"] if base_blocks else ""
        pending_block: dict[str, str] | None = None
        last_change_mono = 0.0
        mute_until_mono = 0.0

        while not self._stop_evt.is_set():
            now_mono = time.monotonic()
            if now_mono < mute_until_mono:
                time.sleep(self.poll_sec)
                continue

            try:
                blocks = self._read_blocks()
            except Exception:
                time.sleep(0.6)
                continue

            sig = json.dumps(blocks)
            if blocks and sig != last_sig:
                newest = blocks[-1]
                ntext = str(newest.get("text") or "").strip()
                if ntext and ntext != processed_tail:
                    # Extract only newly appended words if Google Meet kept extending the same speaker block!
                    if processed_tail and ntext.startswith(processed_tail):
                        delta = ntext[len(processed_tail) :].strip()
                    else:
                        delta = ntext
                    if delta:
                        if pending_block is None:
                            # Perk Kit's ears the moment someone starts speaking!
                            try:
                                self.controller._eval_session(
                                    self.session_id,
                                    "window.__roshiMeetBridge && window.__roshiMeetBridge.triggerEarPerk('ear_perk')",
                                    timeout=2.0,
                                )
                            except Exception:
                                pass
                        pending_block = {"speaker": str(newest.get("speaker") or "Speaker"), "text": delta, "full": ntext}
                        last_change_mono = now_mono
                last_sig = sig

            if pending_block and (now_mono - last_change_mono) >= self.pause_sec:
                heard = pending_block
                pending_block = None
                processed_tail = heard["full"]
                dur = self._respond_to_phrase(heard["speaker"], heard["text"])
                # Re-sync caption snapshot after our reply finishes so we stay cleanly locked
                mute_until_mono = time.monotonic() + max(0.8, dur + 0.45)

            time.sleep(self.poll_sec)

    def _respond_to_phrase(self, speaker: str, text: str) -> float:
        t0 = time.perf_counter()
        self.status = "thinking"
        self.last_heard = text
        try:
            self.controller.vault.add_caption(session_id=self.session_id, speaker=speaker, text=text)
        except Exception:
            pass

        # Execute natural voice-triggered Meet actions when explicitly asked aloud!
        low = text.lower()
        if "raise your hand" in low or "raising your hand" in low:
            try:
                self.controller.meeting_action(self.session_id, "raise_hand")
            except Exception:
                pass
        elif "lower your hand" in low or "put your hand down" in low:
            try:
                self.controller.meeting_action(self.session_id, "lower_hand")
            except Exception:
                pass

        llm_res = self._ask_llm(speaker, text)
        if not llm_res.get("ok") or not str(llm_res.get("reply") or "").strip():
            self.status = "listening"
            return 0.0

        reply = str(llm_res["reply"]).strip()
        self.last_llm_ms = int(llm_res.get("llm_ms") or 0)
        self.last_reply = reply
        self.status = "speaking"

        # Synthesize speech via fast Kokoro-82M (~660 ms, 0% RTX 5090!) or identity voice profile
        t_tts = time.perf_counter()
        audio_dir = ensure_private_dir(Path(self.controller.audio_dir or get_default_audio_dir()))
        out_mp3 = audio_dir / f"live-{uuid.uuid4().hex[:10]}.mp3"
        use_fast = self.tts_mode != "identity_voice"
        synth = synthesize_via_speech_daemon(
            reply,
            voice_profile=str(self.identity.get("voice_profile") or ""),
            output_path=out_mp3,
            audio_format="mp3",
            fast_kokoro=use_fast,
            kokoro_voice=self.kokoro_voice,
        )
        self.last_tts_ms = int((time.perf_counter() - t_tts) * 1000)
        if not synth.get("ok"):
            self.status = "listening"
            return 0.0

        audio_file = Path(str(synth["output_path"]))
        timeline = extract_viseme_timeline(audio_file, fps=20)
        b64 = base64.b64encode(audio_file.read_bytes()).decode("ascii")
        play_res = self.controller._eval_session(
            self.session_id,
            f"window.__roshiMeetBridge ? window.__roshiMeetBridge.playAudioBase64({json.dumps(b64)}, 'audio/mpeg', {json.dumps(timeline)}) : {{error:'bridge_not_loaded'}}",
            timeout=15.0,
            user_gesture=True,
        )
        self.last_total_ms = int((time.perf_counter() - t0) * 1000)
        self.turns_count += 1
        dur = float((play_res or {}).get("durationSec") or timeline.get("duration_sec") or 2.0) if isinstance(play_res, dict) else 2.0
        try:
            self.controller.vault.enqueue_speech(
                session_id=self.session_id,
                identity_id=str(self.identity.get("identity_id") or "ai"),
                text=reply,
                voice_profile=self.kokoro_voice if use_fast else str(self.identity.get("voice_profile") or ""),
                status="spoken",
                video_tier="tier2_igpu_npu",
                requested_by="live_voice_loop",
            )
        except Exception:
            pass
        self.status = "listening"
        return dur

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "identity_id": self.identity.get("identity_id", ""),
            "identity_name": self.identity.get("display_name", ""),
            "status": self.status,
            "running": self.status in ("starting", "listening", "thinking", "speaking"),
            "requested_device": self.requested_device,
            "active_device": self.active_device,
            "tts_mode": self.tts_mode,
            "kokoro_voice": self.kokoro_voice,
            "touches_discrete_gpu": False,
            "load_sec": self.load_sec,
            "turns_count": self.turns_count,
            "last_heard": self.last_heard,
            "last_reply": self.last_reply,
            "last_llm_ms": self.last_llm_ms,
            "last_tts_ms": self.last_tts_ms,
            "last_total_ms": self.last_total_ms,
            "started_at": self.started_at,
            "error": self.error,
        }


class MeetVoiceLoopManager:
    """Manages active real-time OpenVINO GPU.0 / NPU voice loops across Meet sessions."""

    def __init__(self, controller: Any) -> None:
        self.controller = controller
        self._lock = threading.Lock()
        self._loops: dict[str, LiveVoiceLoopSession] = {}

    def start_loop(
        self,
        *,
        session_id: str,
        device: str = "GPU.0",
        tts_mode: str = "fast_kokoro",
        kokoro_voice: str = "af_heart",
        system_prompt: str = "",
        pause_sec: float = 1.05,
    ) -> dict[str, Any]:
        meeting = self.controller.vault.get_meeting(session_id)
        if not meeting:
            raise KeyError(f"Unknown session_id: {session_id}")
        ident = self.controller._get_identity_or_raise(meeting["identity_id"])

        with self._lock:
            existing = self._loops.pop(session_id, None)
        if existing:
            existing.stop()

        loop = LiveVoiceLoopSession(
            controller=self.controller,
            session_id=session_id,
            identity=ident,
            device=device,
            tts_mode=tts_mode,
            kokoro_voice=kokoro_voice,
            system_prompt=system_prompt,
            pause_sec=pause_sec,
        )
        res = loop.start()
        if res.get("running"):
            with self._lock:
                self._loops[session_id] = loop
        return res

    def stop_loop(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            loop = self._loops.pop(session_id, None)
        if not loop:
            return {"session_id": session_id, "status": "stopped", "running": False}
        return loop.stop()

    def status(self, session_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if session_id:
                loop = self._loops.get(session_id)
                return loop.to_dict() if loop else {"session_id": session_id, "status": "stopped", "running": False}
            return {
                "active_count": len(self._loops),
                "loops": {sid: lp.to_dict() for sid, lp in self._loops.items()},
            }
