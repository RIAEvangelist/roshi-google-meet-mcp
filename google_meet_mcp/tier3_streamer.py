"""Tier 3 ("Ultra-Awesome") Real-Time Continuous Neural Talking-Head Streamer & RTX VRAM Governor.

Runs continuous frame-by-frame LivePortrait ONNX 3D neural rendering on a dedicated discrete GPU
(`CUDAExecutionProvider` or `DmlExecutionProvider` dGPU adapter) at 20–30 FPS and pushes live
JPEG frames directly into Google Meet via `window.__roshiMeetBridge.pushNeuralFrameBase64(...)`.

Safety & Auto-Cascade Invariant:
  - Strictly checks `probe_gpu()` before starting AND every 5 seconds while streaming.
  - Refuses to start (and cleanly yields back to Tier 2 iGPU/NPU) whenever discrete GPU
    utilization >= `MAX_DGPU_UTIL_FOR_TIER3` (80%) or free VRAM < `MIN_VRAM_FREE_MB_FOR_TIER3`
    (2400 MB) so heavy workloads like KEMPO or local LLMs are NEVER interrupted or OOM'd.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .config import get_lipsync_cache_dir
from .lipsync_engine import (
    MAX_DGPU_UTIL_FOR_TIER3,
    MIN_VRAM_FREE_MB_FOR_TIER3,
    probe_gpu,
)


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _lipsync_venv_python(cache_dir: Path | None = None) -> Path:
    root = Path(cache_dir or get_lipsync_cache_dir()) / "venv"
    return (root / "Scripts" / "python.exe") if sys.platform == "win32" else (root / "bin" / "python")


class Tier3LiveStreamSession:
    """Manages one continuous real-time Tier 3 discrete-GPU neural frame stream for a Meet session."""

    def __init__(
        self,
        *,
        controller: Any,
        session_id: str,
        identity: dict[str, Any],
        target_fps: int = 20,
        width: int = 480,
        height: int = 360,
        jpeg_quality: int = 84,
        cache_dir: Path | None = None,
    ) -> None:
        self.controller = controller
        self.session_id = session_id
        self.identity = dict(identity)
        self.target_fps = max(8, min(30, int(target_fps)))
        self.width = int(width)
        self.height = int(height)
        self.jpeg_quality = max(60, min(95, int(jpeg_quality)))
        self.cache_dir = Path(cache_dir or get_lipsync_cache_dir())

        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._proc_lock = threading.Lock()
        self._viseme_lock = threading.Lock()
        self._active_viseme_timeline: dict[str, Any] | None = None
        self._speech_start_mono: float = 0.0

        self.status: str = "idle"
        self.device_name: str = ""
        self.provider: str = ""
        self.started_at: str = _now_iso()
        self.frames_pushed: int = 0
        self.avg_frame_ms: float = 0.0
        self.last_gpu_util_pct: int = 0
        self.last_free_vram_mb: int = 0
        self.fallback_reason: str = ""
        self.error: str = ""

    def set_speaking_timeline(self, timeline: dict[str, Any] | None) -> None:
        """Synchronize live continuous Tier 3 lip articulation with the active spoken audio clip."""
        with self._viseme_lock:
            self._active_viseme_timeline = timeline
            self._speech_start_mono = time.monotonic()

    def _check_rtx_headroom(self) -> tuple[bool, str]:
        gpu = probe_gpu()
        self.last_gpu_util_pct = int(gpu.get("best_utilization_pct") or 0)
        self.last_free_vram_mb = int(gpu.get("best_free_vram_mb") or 0)
        if not gpu.get("available"):
            return False, "No discrete NVIDIA GPU detected; staying on Tier 2 iGPU/NPU."
        if gpu.get("discrete_gpu_busy"):
            return (
                False,
                f"Discrete GPU busy ({self.last_gpu_util_pct}% util, {self.last_free_vram_mb} MB free; "
                f"requires < {MAX_DGPU_UTIL_FOR_TIER3}% util and >= {MIN_VRAM_FREE_MB_FOR_TIER3} MB free). "
                "Staying safely on Tier 2 iGPU/NPU without disturbing active GPU jobs.",
            )
        return True, ""

    def start(self) -> dict[str, Any]:
        ok_gpu, reason = self._check_rtx_headroom()
        if not ok_gpu:
            self.status = "cascaded_to_tier2"
            self.fallback_reason = reason
            return self.to_dict()

        portrait = str(self.identity.get("avatar_image_path") or "").strip()
        if not portrait or not Path(portrait).expanduser().is_file():
            self.status = "error"
            self.error = "No canonical portrait file found for identity."
            return self.to_dict()

        venv_py = _lipsync_venv_python(self.cache_dir)
        model_dir = self.cache_dir / "models" / "liveportrait-onnx"
        if not venv_py.is_file() or not (model_dir / "warping_spade.onnx").is_file():
            self.status = "cascaded_to_tier2"
            self.fallback_reason = "LivePortrait ONNX models not installed yet; staying on Tier 1/2."
            return self.to_dict()

        worker_script = Path(__file__).resolve().parent / "lipsync_worker.py"
        cmd = [
            str(venv_py),
            str(worker_script),
            "stream-tier3",
            "--portrait",
            str(Path(portrait).expanduser().resolve()),
            "--model-dir",
            str(model_dir),
            "--width",
            str(self.width),
            "--height",
            str(self.height),
            "--quality",
            str(self.jpeg_quality),
            "--crop-y",
            "0.14",
        ]
        if self.identity.get("ear_twitch"):
            cmd.append("--ear-twitch")

        self.status = "starting"
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        ready_line = self._proc.stdout.readline().strip() if self._proc.stdout else ""
        if not ready_line:
            err = self._proc.stderr.read().strip()[-400:] if self._proc.stderr else "Tier 3 worker exited before ready"
            self.status = "error"
            self.error = err
            self.stop()
            return self.to_dict()
        try:
            ready = json.loads(ready_line)
        except Exception as exc:
            self.status = "error"
            self.error = f"Bad Tier 3 ready line: {exc}"
            self.stop()
            return self.to_dict()

        if not ready.get("ready"):
            self.status = "error"
            self.error = str(ready.get("error") or "Tier 3 worker failed to initialize.")
            self.stop()
            return self.to_dict()

        self.device_name = str(ready.get("device_name") or "Discrete GPU")
        self.provider = str(ready.get("provider") or "")
        self.status = "streaming"
        self._thread = threading.Thread(target=self._stream_loop, name=f"meet-tier3-{self.session_id}", daemon=True)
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
        if self.status not in ("error", "cascaded_to_tier2"):
            self.status = "stopped"
        return self.to_dict()

    def _current_lip_params(self, now_mono: float) -> tuple[float, float, bool]:
        with self._viseme_lock:
            tl = self._active_viseme_timeline
            t0 = self._speech_start_mono
        if not tl or not tl.get("frames"):
            return 0.0, 0.0, False
        elapsed = max(0.0, now_mono - t0)
        dur = float(tl.get("duration_sec") or 0.0)
        if dur > 0 and elapsed > dur + 0.15:
            with self._viseme_lock:
                self._active_viseme_timeline = None
            return 0.0, 0.0, False
        fps = float(tl.get("fps") or 20.0)
        frames = tl["frames"]
        idx = min(len(frames) - 1, int(elapsed * fps))
        f = frames[idx]
        return float(f.get("open") or 0.0), float(f.get("wide") or 0.0), True

    def _stream_loop(self) -> None:
        frame_interval = 1.0 / float(self.target_fps)
        next_gpu_check = time.monotonic() + 5.0
        next_blink = time.monotonic() + 3.4
        blink_start = 0.0
        ema_ms = 0.0

        while not self._stop_evt.is_set():
            t_loop = time.monotonic()
            # Periodic RTX headroom governor — auto-cascade to Tier 2 if another GPU job launches!
            if t_loop >= next_gpu_check:
                next_gpu_check = t_loop + 5.0
                ok_gpu, reason = self._check_rtx_headroom()
                if not ok_gpu:
                    self.status = "cascaded_to_tier2"
                    self.fallback_reason = reason
                    self._stop_evt.set()
                    break

            lip_open, lip_wide, speaking = self._current_lip_params(t_loop)

            # Smooth organic continuous 3D head motion, gaze drift, and eyelid blink curve
            d_yaw = math.sin(t_loop * 0.42) * (1.4 if speaking else 2.8)
            d_pitch = math.cos(t_loop * 0.55) * (1.2 if speaking else 1.8) + (lip_open * 1.4 if speaking else 0.0)
            d_roll = math.sin(t_loop * 0.31) * (1.0 if speaking else 1.8)

            eye_blink = 0.0
            if t_loop >= next_blink:
                blink_start = t_loop
                next_blink = t_loop + 3.6 + (self.frames_pushed % 5) * 0.45
            if blink_start and (t_loop - blink_start) < 0.19:
                eye_blink = math.sin(((t_loop - blink_start) / 0.19) * math.pi)

            req = {
                "cmd": "frame",
                "d_pitch": round(d_pitch, 3),
                "d_yaw": round(d_yaw, 3),
                "d_roll": round(d_roll, 3),
                "gaze_x": round(math.sin(t_loop * 0.29) * (0.25 if speaking else 0.55), 3),
                "eye_blink": round(eye_blink, 3),
                "lip_open": round(lip_open, 3),
                "lip_wide": round(lip_wide, 3),
            }
            with self._proc_lock:
                proc = self._proc
                if not proc or not proc.stdin or not proc.stdout or proc.poll() is not None:
                    self.status = "stopped"
                    break
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline().strip()

            if not line:
                break
            try:
                res = json.loads(line)
            except Exception:
                continue

            if res.get("ok") and res.get("jpeg_b64"):
                render_ms = float(res.get("render_ms") or 0.0)
                ema_ms = render_ms if ema_ms == 0.0 else (ema_ms * 0.8 + render_ms * 0.2)
                self.avg_frame_ms = round(ema_ms, 1)
                self.frames_pushed += 1
                ttl = max(350, int(frame_interval * 1000 * 3))
                self.controller._eval_session(
                    self.session_id,
                    f"window.__roshiMeetBridge && window.__roshiMeetBridge.pushNeuralFrameBase64({json.dumps(res['jpeg_b64'])}, {ttl})",
                    timeout=3.0,
                )

            elapsed = time.monotonic() - t_loop
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

        with self._proc_lock:
            proc = self._proc
            self._proc = None
        if proc:
            try:
                proc.terminate()
            except Exception:
                pass

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "identity_id": self.identity.get("identity_id", ""),
            "status": self.status,
            "streaming": self.status == "streaming",
            "device_name": self.device_name,
            "provider": self.provider,
            "target_fps": self.target_fps,
            "frames_pushed": self.frames_pushed,
            "avg_frame_ms": self.avg_frame_ms,
            "last_gpu_util_pct": self.last_gpu_util_pct,
            "last_free_vram_mb": self.last_free_vram_mb,
            "fallback_reason": self.fallback_reason,
            "error": self.error,
            "started_at": self.started_at,
        }


class Tier3StreamManager:
    """Manages active Tier 3 continuous real-time neural video streams across Meet sessions."""

    def __init__(self, controller: Any) -> None:
        self.controller = controller
        self._lock = threading.Lock()
        self._streams: dict[str, Tier3LiveStreamSession] = {}

    def start_stream(self, session_id: str, *, target_fps: int = 20) -> dict[str, Any]:
        meeting = self.controller.vault.get_meeting(session_id)
        if not meeting:
            raise KeyError(f"Unknown session_id: {session_id}")
        ident = self.controller._get_identity_or_raise(meeting["identity_id"])

        with self._lock:
            old = self._streams.pop(session_id, None)
        if old:
            old.stop()

        sess = Tier3LiveStreamSession(
            controller=self.controller,
            session_id=session_id,
            identity=ident,
            target_fps=target_fps,
        )
        res = sess.start()
        if res.get("streaming"):
            with self._lock:
                self._streams[session_id] = sess
        return res

    def notify_speech(self, session_id: str, timeline: dict[str, Any] | None) -> None:
        with self._lock:
            sess = self._streams.get(session_id)
        if sess:
            sess.set_speaking_timeline(timeline)

    def stop_stream(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            sess = self._streams.pop(session_id, None)
        if not sess:
            return {"session_id": session_id, "status": "stopped", "streaming": False}
        return sess.stop()

    def status(self, session_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if session_id:
                sess = self._streams.get(session_id)
                return sess.to_dict() if sess else {"session_id": session_id, "status": "stopped", "streaming": False}
            return {
                "active_count": len(self._streams),
                "streams": {sid: s.to_dict() for sid, s in self._streams.items()},
            }
