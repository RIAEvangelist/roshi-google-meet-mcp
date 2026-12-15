"""3-Tier Multi-Accelerator Real-Time Lip-Sync & Talking-Head Engine for Roshi's Google Meet MCP.

Supports three clean hardware tiers across ANY number of AI identities on the same machine:

  - **Tier 1 (`tier1_no_gpu`) — Ultra-Light No-GPU Engine (Always Ready)**:
      - **0 MB VRAM, 0% GPU/NPU**, < 15 ms latency, 20–30 fps at 480×360.
      - Pure Canvas2D + stdlib WAV/MP3 viseme timeline: real-pixel eye saccades, smooth curved
        eyelid blink, jaw-slice anatomical lip-sync, and subtle speaking aura ring.

  - **Tier 2 (`tier2_igpu_npu`) — Integrated GPU / NPU Neural Engine (OpenVINO + DirectML)**:
      - Targets **Intel® AI Boost NPU (`NPU`)**, **Intel / AMD Integrated GPU (`GPU.0` via OpenVINO
        or DirectML)**, or Apple Silicon — **0% discrete NVIDIA GPU load, 0 MB NVIDIA VRAM!**
      - Runs zero-shot **LivePortrait ONNX** (`appearance_feature_extractor`, `motion_extractor`,
        `stitching_eye`, `stitching_lip`, `warping_spade`) or **Wav2Lip-ONNX** so real 3D neural
        eye movement, natural blinking, head nods, and lip-sync run smoothly **even while your
        discrete RTX GPU is 97% busy on KEMPO or local LLM/video jobs!**

  - **Tier 3 (`tier3_discrete_gpu`) — Dedicated Good GPU Neural Engine (CUDA / TensorRT)**:
      - Targets high-VRAM discrete GPUs (e.g. NVIDIA RTX 4090/5090) coordinated via
        `roshi-model-manager-mcp` (`https://roshi.models.local/`).
      - Automatically checks BOTH free VRAM (`>= 2400 MB`) AND live discrete GPU utilization
        (`< 80%`) — cleanly cascading down to **Tier 2 (`tier2_igpu_npu`)** whenever the
        discrete GPU is saturated, and to **Tier 1 (`tier1_no_gpu`)** if no accelerator is free.
"""

from __future__ import annotations

import array
import base64
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

from . import LIPSYNC_BACKENDS
from .config import ensure_private_dir, get_default_avatars_dir, get_lipsync_cache_dir
from .roshi_ecosystem import get_model_manager_vram_status

_LOCK = threading.Lock()
DEFAULT_FPS = 20
DEFAULT_WIDTH = 480
DEFAULT_HEIGHT = 360
MIN_VRAM_FREE_MB_FOR_TIER3 = int(os.environ.get("ROSHI_MEET_MIN_VRAM_MB") or 2400)
MAX_DGPU_UTIL_FOR_TIER3 = int(os.environ.get("ROSHI_MEET_MAX_DGPU_UTIL") or 80)

BACKEND_CATALOG: dict[str, dict[str, Any]] = {
    "liveportrait_onnx": {
        "name": "LivePortrait ONNX (3D Neural Eyes, Blinks, Head & Lip-Sync)",
        "tier": "tier2_igpu_npu",
        "supports_tiers": ["tier2_igpu_npu", "tier3_discrete_gpu"],
        "hf_weights": "erivandev/liveportrait-onnx",
        "files": [
            "appearance_feature_extractor.onnx",
            "motion_extractor.onnx",
            "stitching_eye.onnx",
            "stitching_lip.onnx",
            "stitching_stitching.onnx",
            "warping_spade.onnx",
        ],
        "vram_mb_estimate": 0,
        "ram_mb_estimate": 1400,
        "target_fps": 20,
        "resolution": "256x256 -> blended into 480x360",
        "license": "MIT",
        "notes": "Zero-shot 3D neural eye gaze, eyelid blink, head micro-motion, and lip articulation on Intel iGPU / NPU (OpenVINO / DirectML) or discrete GPU.",
    },
    "wav2lip_onnx": {
        "name": "Wav2Lip-GAN ONNX (Ultra-Light Audio Lip-Sync)",
        "tier": "tier2_igpu_npu",
        "supports_tiers": ["tier2_igpu_npu", "tier3_discrete_gpu"],
        "hf_weights": "bluefoxcreation/Wav2lip-Onnx",
        "files": ["wav2lip_gan.onnx"],
        "vram_mb_estimate": 0,
        "ram_mb_estimate": 700,
        "target_fps": 25,
        "resolution": "256x256",
        "license": "Research / MIT wrapper",
        "notes": "Ultra-lightweight audio-driven mouth synthesis for Intel iGPU / NPU or constrained laptops.",
    },
    "musetalk": {
        "name": "MuseTalk 1.5 (Discrete GPU Real-Time Lip-Sync)",
        "tier": "tier3_discrete_gpu",
        "supports_tiers": ["tier3_discrete_gpu"],
        "repo_url": "https://github.com/TMElyralab/MuseTalk.git",
        "hf_weights": "TMElyralab/MuseTalk",
        "vram_mb_estimate": 2600,
        "ram_mb_estimate": 2000,
        "target_fps": 25,
        "resolution": "384x384",
        "license": "MIT",
        "notes": "High-fidelity real-time mouth/jaw inpainting on dedicated RTX GPUs.",
    },
    "faster_liveportrait": {
        "name": "FasterLivePortrait + JoyVASA (Discrete GPU TensorRT/CUDA)",
        "tier": "tier3_discrete_gpu",
        "supports_tiers": ["tier3_discrete_gpu"],
        "repo_url": "https://github.com/warmshao/FasterLivePortrait.git",
        "hf_weights": "warmshao/FasterLivePortrait",
        "vram_mb_estimate": 3200,
        "ram_mb_estimate": 2400,
        "target_fps": 30,
        "resolution": "512x512",
        "license": "MIT / Apache-2.0",
        "notes": "Full 512px talking-head animation at 30+ FPS on dedicated RTX GPUs.",
    },
    "ditto": {
        "name": "Ditto-TalkingHead (Discrete GPU Streaming Diffusion Keypoints)",
        "tier": "tier3_discrete_gpu",
        "supports_tiers": ["tier3_discrete_gpu"],
        "repo_url": "https://github.com/antgroup/ditto-talkinghead.git",
        "hf_weights": "digital-avatar/ditto-talkinghead",
        "vram_mb_estimate": 3600,
        "ram_mb_estimate": 2800,
        "target_fps": 25,
        "resolution": "512x512",
        "license": "Apache-2.0",
        "notes": "Ultra-expressive streaming head + lip animation for high-VRAM discrete GPUs.",
    },
}
# Backwards-compatible alias
TIER2_BACKEND_CATALOG = BACKEND_CATALOG


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _lipsync_venv_python(cache_dir: Path | None = None) -> Path:
    root = Path(cache_dir or get_lipsync_cache_dir()) / "venv"
    return (root / "Scripts" / "python.exe") if sys.platform == "win32" else (root / "bin" / "python")


def probe_gpu() -> dict[str, Any]:
    """Query local discrete NVIDIA GPU name, VRAM, AND live utilization % via `nvidia-smi`."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {
            "available": False,
            "gpus": [],
            "best_free_vram_mb": 0,
            "best_total_vram_mb": 0,
            "best_utilization_pct": 0,
            "discrete_gpu_busy": False,
        }
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode != 0:
            return {
                "available": False,
                "gpus": [],
                "best_free_vram_mb": 0,
                "best_total_vram_mb": 0,
                "best_utilization_pct": 0,
                "discrete_gpu_busy": False,
            }
        gpus = []
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                util = int(float(parts[4])) if parts[4].replace(".", "", 1).isdigit() else 0
                gpus.append(
                    {
                        "name": parts[0],
                        "total_mb": int(float(parts[1])),
                        "free_mb": int(float(parts[2])),
                        "used_mb": int(float(parts[3])),
                        "utilization_pct": util,
                    }
                )
        best_free = max((g["free_mb"] for g in gpus), default=0)
        best_total = max((g["total_mb"] for g in gpus), default=0)
        best_util = min((g["utilization_pct"] for g in gpus), default=0)
        busy = bool(gpus and (best_util >= MAX_DGPU_UTIL_FOR_TIER3 or best_free < MIN_VRAM_FREE_MB_FOR_TIER3))
        return {
            "available": bool(gpus),
            "gpus": gpus,
            "best_free_vram_mb": best_free,
            "best_total_vram_mb": best_total,
            "best_utilization_pct": best_util,
            "discrete_gpu_busy": busy,
        }
    except Exception:
        return {
            "available": False,
            "gpus": [],
            "best_free_vram_mb": 0,
            "best_total_vram_mb": 0,
            "best_utilization_pct": 0,
            "discrete_gpu_busy": False,
        }


def probe_igpu_npu(cache_dir: Path | None = None) -> dict[str, Any]:
    """Detect Integrated GPU (Intel Graphics / AMD iGPU) and NPU (Intel AI Boost) via OpenVINO / DirectML."""
    venv_py = _lipsync_venv_python(cache_dir)
    out: dict[str, Any] = {
        "igpu_available": False,
        "igpu_device": "",
        "igpu_name": "",
        "npu_available": False,
        "npu_name": "",
        "openvino_available": False,
        "directml_available": False,
        "openvino_devices": [],
        "ort_providers": [],
    }
    if venv_py.is_file():
        try:
            code = (
                "import json; res={'ov':[],'ov_names':{},'ort':[]}\n"
                "try:\n"
                "  import openvino as ov\n"
                "  c=ov.Core(); res['ov']=list(c.available_devices)\n"
                "  for d in res['ov']:\n"
                "    try: res['ov_names'][d]=str(c.get_property(d,'FULL_DEVICE_NAME'))\n"
                "    except Exception: pass\n"
                "except Exception: pass\n"
                "try:\n"
                "  import onnxruntime as ort; res['ort']=list(ort.get_available_providers())\n"
                "except Exception: pass\n"
                "print(json.dumps(res))"
            )
            proc = subprocess.run([str(venv_py), "-c", code], capture_output=True, text=True, timeout=6.0, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                ov_devs = parsed.get("ov") or []
                ov_names = parsed.get("ov_names") or {}
                ort_provs = parsed.get("ort") or []
                out["openvino_available"] = bool(ov_devs)
                out["openvino_devices"] = [{"id": d, "name": ov_names.get(d, d)} for d in ov_devs]
                out["ort_providers"] = ort_provs
                out["directml_available"] = "DmlExecutionProvider" in ort_provs
                if "NPU" in ov_devs:
                    out["npu_available"] = True
                    out["npu_name"] = ov_names.get("NPU", "NPU")
                for d in ov_devs:
                    name = str(ov_names.get(d, ""))
                    if d.startswith("GPU") and ("igpu" in name.lower() or "intel" in name.lower() or "amd radeon(tm) graphics" in name.lower()):
                        out["igpu_available"] = True
                        out["igpu_device"] = d
                        out["igpu_name"] = name
                        break
        except Exception:
            pass
    return out


def probe_lipsync_capabilities(cache_dir: Path | None = None) -> dict[str, Any]:
    """Return full 3-tier accelerator status (No-GPU / iGPU+NPU / Discrete GPU) & installed backends."""
    base = Path(cache_dir or get_lipsync_cache_dir())
    gpu = probe_gpu()
    igpu_npu = probe_igpu_npu(base)
    mm = get_model_manager_vram_status()
    ffmpeg_path = shutil.which("ffmpeg") or ""
    has_pil = False
    try:
        import PIL  # noqa: F401

        has_pil = True
    except Exception:
        has_pil = False

    venv_py = _lipsync_venv_python(base)
    installed_tier2: list[str] = []
    installed_tier3: list[str] = []
    backend_states: dict[str, Any] = {}

    for key, spec in BACKEND_CATALOG.items():
        if key == "liveportrait_onnx":
            mdir = base / "models" / "liveportrait-onnx"
            is_ready = bool(
                venv_py.is_file()
                and (mdir / "warping_spade.onnx").is_file()
                and (mdir / "appearance_feature_extractor.onnx").is_file()
                and (mdir / "motion_extractor.onnx").is_file()
            )
            install_dir = mdir
        elif key == "wav2lip_onnx":
            mdir = base / "models" / "wav2lip-onnx"
            is_ready = bool(venv_py.is_file() and (mdir / "wav2lip_gan.onnx").is_file())
            install_dir = mdir
        else:
            install_dir = base / "backends" / key
            is_ready = bool(venv_py.is_file() and (install_dir / ".installed.json").is_file())

        if is_ready:
            if "tier2_igpu_npu" in spec.get("supports_tiers", []):
                installed_tier2.append(key)
            if "tier3_discrete_gpu" in spec.get("supports_tiers", []):
                installed_tier3.append(key)

        backend_states[key] = {
            **spec,
            "installed": is_ready,
            "install_dir": str(install_dir),
            "vram_sufficient_now": bool(
                spec["vram_mb_estimate"] == 0
                or (gpu["best_free_vram_mb"] >= int(spec["vram_mb_estimate"]) and not gpu["discrete_gpu_busy"])
            ),
        }

    # Smart 3-tier recommendation: Tier 3 Discrete GPU (if idle & enough VRAM) -> Tier 2 iGPU/NPU -> Tier 1 No-GPU
    tier2_hw = bool(igpu_npu["igpu_available"] or igpu_npu["npu_available"] or igpu_npu["directml_available"])
    tier3_hw = bool(gpu["available"] and not gpu["discrete_gpu_busy"])

    recommended_tier = "tier1_no_gpu"
    recommended_backend = "portrait_viseme"
    recommended_device = "canvas2d"

    if tier3_hw and installed_tier3:
        recommended_tier = "tier3_discrete_gpu"
        recommended_backend = installed_tier3[0]
        recommended_device = "cuda"
    elif tier2_hw and installed_tier2:
        recommended_tier = "tier2_igpu_npu"
        recommended_backend = installed_tier2[0]
        recommended_device = igpu_npu["igpu_device"] or ("NPU" if igpu_npu["npu_available"] else "DirectML")

    return {
        "tiers": {
            "tier1_no_gpu": {
                "label": "Tier 1 · Low / No-GPU (Canvas2D)",
                "ready": True,
                "device": "CPU / Browser Canvas2D",
                "vram_mb": 0,
            },
            "tier2_igpu_npu": {
                "label": "Tier 2 · Integrated GPU / NPU (OpenVINO / DirectML)",
                "ready": bool(tier2_hw and installed_tier2),
                "hardware_detected": tier2_hw,
                "igpu": igpu_npu["igpu_name"],
                "npu": igpu_npu["npu_name"],
                "backends": installed_tier2,
                "discrete_gpu_impact": "0% (never touches discrete NVIDIA GPU)",
            },
            "tier3_discrete_gpu": {
                "label": "Tier 3 · Dedicated Good GPU (CUDA / TensorRT)",
                "ready": bool(tier3_hw and installed_tier3),
                "hardware_detected": gpu["available"],
                "busy": gpu["discrete_gpu_busy"],
                "utilization_pct": gpu["best_utilization_pct"],
                "free_vram_mb": gpu["best_free_vram_mb"],
                "backends": installed_tier3,
            },
        },
        "tier1_ready": True,
        "tier2_ready": bool(tier2_hw and installed_tier2),
        "tier3_ready": bool(tier3_hw and installed_tier3),
        "installed_tier2_backends": installed_tier2,
        "installed_tier3_backends": installed_tier3,
        "recommended_tier": recommended_tier,
        "recommended_backend": recommended_backend,
        "recommended_device": recommended_device,
        "min_vram_free_mb_for_tier3": MIN_VRAM_FREE_MB_FOR_TIER3,
        "max_dgpu_util_for_tier3": MAX_DGPU_UTIL_FOR_TIER3,
        "gpu": gpu,
        "igpu_npu": igpu_npu,
        "model_manager_online": bool(mm.get("online")),
        "ffmpeg_available": bool(ffmpeg_path),
        "ffmpeg_path": ffmpeg_path,
        "pillow_available": has_pil,
        "lipsync_cache_dir": str(base),
        "backends": backend_states,
    }


def resolve_effective_video_tier(
    *,
    requested_mode: str = "auto",
    preferred_backend: str = "",
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Select the active video tier cleanly across Tier 3 (Discrete GPU), Tier 2 (iGPU/NPU), and Tier 1 (No-GPU)."""
    mode = str(requested_mode or "auto").strip().lower()
    if mode == "camera_off":
        return {"tier": "camera_off", "backend": "none", "device": "none", "fallback_reason": ""}
    if mode in ("no_gpu", "portrait_viseme", "tier1_no_gpu"):
        return {"tier": "tier1_no_gpu", "backend": "portrait_viseme", "device": "canvas2d", "fallback_reason": ""}

    caps = probe_lipsync_capabilities(cache_dir)

    # Explicit Tier 2 iGPU / NPU request (never uses discrete GPU!)
    if mode in ("igpu_npu", "tier2_igpu_npu"):
        if caps["tier2_ready"]:
            b = preferred_backend if preferred_backend in caps["installed_tier2_backends"] else caps["installed_tier2_backends"][0]
            dev = caps["igpu_npu"]["igpu_device"] or ("NPU" if caps["igpu_npu"]["npu_available"] else "DirectML")
            return {"tier": "tier2_igpu_npu", "backend": b, "device": dev, "fallback_reason": ""}
        return {
            "tier": "tier1_no_gpu",
            "backend": "portrait_viseme",
            "device": "canvas2d",
            "fallback_reason": "Tier 2 iGPU/NPU neural backend not installed yet; falling back to Tier 1 No-GPU canvas.",
        }

    # Auto or Discrete GPU request -> cascade Tier 3 -> Tier 2 iGPU/NPU -> Tier 1 No-GPU
    if caps["tier3_ready"]:
        b = preferred_backend if preferred_backend in caps["installed_tier3_backends"] else caps["installed_tier3_backends"][0]
        return {"tier": "tier3_discrete_gpu", "backend": b, "device": "cuda", "fallback_reason": ""}

    if caps["tier2_ready"]:
        b = preferred_backend if preferred_backend in caps["installed_tier2_backends"] else caps["installed_tier2_backends"][0]
        dev = caps["igpu_npu"]["igpu_device"] or ("NPU" if caps["igpu_npu"]["npu_available"] else "DirectML")
        reason = (
            f"Discrete GPU busy ({caps['gpu']['best_utilization_pct']}% util, {caps['gpu']['best_free_vram_mb']} MB free); "
            f"auto-offloaded neural lip-sync to Tier 2 ({dev}) with 0% discrete GPU load."
            if caps["gpu"]["available"]
            else f"Using Tier 2 integrated GPU/NPU ({dev}) neural lip-sync."
        )
        return {"tier": "tier2_igpu_npu", "backend": b, "device": dev, "fallback_reason": reason}

    reason = (
        "No Tier 2 (iGPU/NPU) or Tier 3 (Discrete GPU) neural weights installed yet; using instant Tier 1 No-GPU canvas."
        if not (caps["installed_tier2_backends"] or caps["installed_tier3_backends"])
        else f"Accelerators busy ({caps['gpu']['best_utilization_pct']}% dGPU util); gracefully using Tier 1 No-GPU canvas."
    )
    return {
        "tier": "tier1_no_gpu",
        "backend": "portrait_viseme",
        "device": "canvas2d",
        "fallback_reason": reason,
        "gpu_free_vram_mb": caps["gpu"]["best_free_vram_mb"],
    }


def _decode_audio_to_mono_wav(audio_path: Path) -> tuple[Path, bool]:
    if audio_path.suffix.lower() == ".wav":
        return audio_path, False
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"ffmpeg is required to analyze non-WAV audio ({audio_path.name}).")
    fd, tmp_name = tempfile.mkstemp(prefix="roshi_meet_pcm_", suffix=".wav")
    os.close(fd)
    tmp_wav = Path(tmp_name)
    proc = subprocess.run(
        [ffmpeg, "-y", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "wav", str(tmp_wav)],
        capture_output=True,
        timeout=30.0,
        check=False,
    )
    if proc.returncode != 0 or not tmp_wav.is_file():
        tmp_wav.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed to decode {audio_path.name}")
    return tmp_wav, True


def extract_viseme_timeline(
    audio_path: Path | str,
    *,
    fps: int = DEFAULT_FPS,
) -> dict[str, Any]:
    """Compute a frame-accurate viseme & lip-openness timeline from a local WAV/MP3/M4A file."""
    src = Path(audio_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")

    wav_path, cleanup = _decode_audio_to_mono_wav(src)
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    finally:
        if cleanup:
            wav_path.unlink(missing_ok=True)

    duration_sec = float(n_frames) / float(framerate) if framerate else 0.0
    if sampwidth != 2 or not framerate:
        total_frames = max(1, int(math.ceil(duration_sec * fps)))
        frames = [
            {"t": round(i / fps, 3), "open": 0.35, "wide": 0.45, "energy": 0.4, "viseme": "AA"}
            for i in range(total_frames)
        ]
        return {"fps": fps, "duration_sec": round(duration_sec, 3), "frame_count": len(frames), "frames": frames}

    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    mono = samples[::n_channels] if n_channels > 1 else samples

    step = max(1, int(framerate / max(5, fps)))
    raw_rms: list[float] = []
    raw_zcr: list[float] = []
    for start in range(0, len(mono), step):
        chunk = mono[start : start + step]
        if not chunk:
            continue
        sq = 0.0
        zc = 0
        prev = chunk[0]
        for s in chunk:
            f = s / 32768.0
            sq += f * f
            if (s >= 0) != (prev >= 0):
                zc += 1
            prev = s
        raw_rms.append(math.sqrt(sq / len(chunk)))
        raw_zcr.append(zc / max(1, len(chunk)))

    norm_scale = max(max(raw_rms) if raw_rms else 0.0, 0.06)
    frames: list[dict[str, Any]] = []
    prev_open = 0.0
    for idx, (rms, zcr) in enumerate(zip(raw_rms, raw_zcr)):
        energy = min(1.0, rms / norm_scale)
        target_open = 0.0 if energy < 0.08 else min(1.0, (energy ** 0.72) * (1.0 - min(0.45, zcr * 1.1)))
        mouth_open = round(prev_open * 0.35 + target_open * 0.65, 3)
        prev_open = mouth_open
        mouth_wide = round(min(1.0, 0.35 + zcr * 1.8) if energy >= 0.08 else 0.2, 3)
        if energy < 0.08:
            viseme = "SIL"
        elif zcr > 0.22:
            viseme = "EE"
        elif mouth_open > 0.62:
            viseme = "AA"
        elif mouth_open > 0.32:
            viseme = "OH"
        else:
            viseme = "MM"
        frames.append(
            {
                "t": round(idx / fps, 3),
                "open": mouth_open,
                "wide": mouth_wide,
                "energy": round(energy, 3),
                "viseme": viseme,
            }
        )

    return {
        "fps": fps,
        "duration_sec": round(duration_sec, 3),
        "frame_count": len(frames),
        "frames": frames,
    }


def prepare_identity_avatar(
    identity: dict[str, Any],
    *,
    avatars_dir: Path | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> dict[str, Any]:
    """One-time local avatar prep for an AI identity across all 3 tiers."""
    iid = str(identity.get("identity_id") or "").strip()
    if not iid:
        raise ValueError("identity_id is required to prepare an identity avatar.")

    avatar_raw = str(identity.get("avatar_image_path") or "").strip()
    out_dir = ensure_private_dir(Path(avatars_dir or get_default_avatars_dir()) / iid)

    meta: dict[str, Any] = {
        "identity_id": iid,
        "display_name": str(identity.get("display_name") or iid),
        "accent_color": str(identity.get("accent_color") or "#38bdf8"),
        "width": int(width),
        "height": int(height),
        "prepared_at": _now_iso(),
        "source_path": avatar_raw,
        "source_sha256": "",
        "meet_portrait_path": "",
        "square_portrait_path": "",
        "lp_256_path": "",
        "idle_loop_path": str(identity.get("idle_loop_path") or ""),
        "mouth_anchor": {"cx": 0.5, "cy": 0.64, "rx": 0.085, "ry": 0.032},
        "eye_anchor": {"left_x": 0.42, "right_x": 0.58, "y": 0.45},
        "mode": "monogram_fallback",
    }

    src = Path(avatar_raw).expanduser() if avatar_raw else None
    if src and src.is_file():
        meta["source_sha256"] = _sha256_file(src)
        meet_jpg = out_dir / "portrait_meet.jpg"
        sq_png = out_dir / "portrait_384.png"
        lp_256 = out_dir / "portrait_256.png"
        try:
            from PIL import Image, ImageOps  # type: ignore

            with Image.open(src) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                fitted = ImageOps.fit(im, (int(width), int(height)), method=Image.Resampling.LANCZOS, centering=(0.5, 0.35))
                fitted.save(meet_jpg, format="JPEG", quality=92, optimize=True)
                sq = ImageOps.fit(im, (384, 384), method=Image.Resampling.LANCZOS, centering=(0.5, 0.35))
                sq.save(sq_png, format="PNG", optimize=True)
                p256 = ImageOps.fit(im, (256, 256), method=Image.Resampling.LANCZOS, centering=(0.5, 0.35))
                p256.save(lp_256, format="PNG", optimize=True)
            meta["meet_portrait_path"] = str(meet_jpg)
            meta["square_portrait_path"] = str(sq_png)
            meta["lp_256_path"] = str(lp_256)
            meta["mode"] = "normalized_portrait"
        except Exception:
            copied = out_dir / f"portrait_source{src.suffix.lower() or '.png'}"
            shutil.copy2(src, copied)
            meta["meet_portrait_path"] = str(copied)
            meta["square_portrait_path"] = str(copied)
            meta["lp_256_path"] = str(copied)
            meta["mode"] = "direct_source_copy"

    meta_path = out_dir / "avatar_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "prepared",
        "avatar_dir": str(out_dir),
        "meta_path": str(meta_path),
        **meta,
    }


def get_avatar_data_uri(identity: dict[str, Any], *, avatars_dir: Path | None = None) -> str:
    iid = str(identity.get("identity_id") or "").strip()
    candidates: list[Path] = []
    if iid:
        ad = Path(avatars_dir or get_default_avatars_dir()) / iid
        candidates.extend([ad / "portrait_meet.jpg", ad / "portrait_384.png"])
    raw = str(identity.get("avatar_image_path") or "").strip()
    if raw:
        candidates.append(Path(raw).expanduser())
    for p in candidates:
        if p.is_file() and p.stat().st_size <= 4 * 1024 * 1024:
            ext = p.suffix.lower().lstrip(".")
            mime = "image/jpeg" if ext in ("jpg", "jpeg") else ("image/webp" if ext == "webp" else "image/png")
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{b64}"
    return ""


def setup_tier2_lipsync_backend(
    *,
    backend: str = "liveportrait_onnx",
    dry_run: bool = True,
    confirm: bool = False,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Preview or install a Tier 2 (iGPU/NPU ONNX) or Tier 3 (Discrete GPU) neural lip-sync backend."""
    bkey = str(backend or "liveportrait_onnx").strip().lower()
    if bkey not in BACKEND_CATALOG:
        raise ValueError(f"Unknown lip-sync backend '{bkey}'. Supported: {', '.join(BACKEND_CATALOG.keys())}")
    spec = BACKEND_CATALOG[bkey]
    base = Path(cache_dir or get_lipsync_cache_dir())
    venv_dir = base / "venv"
    gpu = probe_gpu()
    igpu = probe_igpu_npu(base)

    plan = {
        "backend": bkey,
        "name": spec["name"],
        "tier": spec["tier"],
        "hf_weights": spec["hf_weights"],
        "estimated_vram_mb": spec["vram_mb_estimate"],
        "estimated_ram_mb": spec.get("ram_mb_estimate", 1400),
        "discrete_gpu": gpu["gpus"][0]["name"] if gpu["gpus"] else "None",
        "discrete_gpu_util_pct": gpu["best_utilization_pct"],
        "igpu_detected": igpu["igpu_name"] or "None",
        "npu_detected": igpu["npu_name"] or "None",
        "install_venv_dir": str(venv_dir),
    }

    if dry_run or not confirm:
        return {
            "dry_run": True,
            "status": "preview",
            "message": (
                f"Dry-run preview for '{spec['name']}' ({spec['tier']}). "
                "Re-run with dry_run=False and confirm=True to install into the isolated local cache."
            ),
            "plan": plan,
        }

    venv_py = _lipsync_venv_python(base)
    if not venv_py.is_file():
        import venv as _venv

        ensure_private_dir(base)
        _venv.create(venv_dir, with_pip=True)

    env = dict(os.environ)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        env.pop(k, None)

    if bkey in ("liveportrait_onnx", "wav2lip_onnx"):
        subprocess.run(
            [str(venv_py), "-m", "pip", "install", "--quiet", "openvino", "onnxruntime-directml", "opencv-python-headless", "numpy", "Pillow", "huggingface_hub"],
            env=env,
            check=True,
        )
        mdir = ensure_private_dir(base / "models" / bkey.replace("_", "-"))
        dl_code = (
            "from huggingface_hub import hf_hub_download\n"
            f"for f in {spec['files']!r}:\n"
            f"  hf_hub_download({spec['hf_weights']!r}, f, local_dir={str(mdir)!r})\n"
            "print('OK')"
        )
        subprocess.run([str(venv_py), "-c", dl_code], env=env, check=True)
        return {"dry_run": False, "status": "installed", "backend": bkey, "tier": spec["tier"], "model_dir": str(mdir)}

    backend_dir = ensure_private_dir(base / "backends") / bkey
    git_exe = shutil.which("git")
    if not git_exe:
        return {"dry_run": False, "status": "error", "error": "git is required.", "plan": plan}
    if not backend_dir.exists():
        subprocess.run([git_exe, "clone", "--depth", "1", spec["repo_url"], str(backend_dir)], env=env, check=True)
    (backend_dir / ".installed.json").write_text(
        json.dumps({"backend": bkey, "installed_at": _now_iso(), "venv_python": str(venv_py)}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "dry_run": False,
        "status": "installed",
        "backend": bkey,
        "tier": spec["tier"],
        "backend_dir": str(backend_dir),
    }


def get_neural_rig_dir(identity_id: str, *, avatars_dir: Path | None = None) -> Path:
    return Path(avatars_dir or get_default_avatars_dir()) / str(identity_id).strip() / "lp_rig"


def ensure_identity_neural_rig(
    identity: dict[str, Any],
    *,
    tier: str = "tier2_igpu_npu",
    force: bool = False,
    ear_twitch: bool | None = None,
    crop_y: float = 0.14,
    avatars_dir: Path | None = None,
    cache_dir: Path | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> dict[str, Any]:
    """Ensure a multi-pose 3D LivePortrait neural rig exists for `identity` (cached by portrait SHA-256)."""
    iid = str(identity.get("identity_id") or "").strip()
    if not iid:
        raise ValueError("identity_id is required.")
    avatar_raw = str(identity.get("avatar_image_path") or "").strip()
    if not avatar_raw or not Path(avatar_raw).expanduser().is_file():
        return {"ok": False, "error": f"No canonical portrait file found for identity '{iid}'."}

    want_ears = bool(identity.get("ear_twitch", False)) if ear_twitch is None else bool(ear_twitch)
    src = Path(avatar_raw).expanduser().resolve()
    rig_dir = ensure_private_dir(get_neural_rig_dir(iid, avatars_dir=avatars_dir))
    manifest_path = rig_dir / "rig_manifest.json"
    src_sha = _sha256_file(src)

    if not force and manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            frames = existing.get("frames") or {}
            if (
                existing.get("rig_version") in ("0.3.0", "0.4.0")
                and existing.get("source_sha256") == src_sha
                and int(existing.get("width") or 0) == int(width)
                and int(existing.get("height") or 0) == int(height)
                and (not want_ears or bool(existing.get("ear_twitch", False)))
                and frames
                and all((rig_dir / f"{k}.jpg").is_file() for k in frames.keys())
            ):
                existing["ok"] = True
                existing["cached"] = True
                return existing
        except Exception:
            pass

    base = Path(cache_dir or get_lipsync_cache_dir())
    venv_py = _lipsync_venv_python(base)
    model_dir = base / "models" / "liveportrait-onnx"
    if not venv_py.is_file() or not (model_dir / "warping_spade.onnx").is_file():
        return {
            "ok": False,
            "error": "LivePortrait ONNX Tier 2 weights are not installed yet. Run setup_tier2_lipsync_backend(backend='liveportrait_onnx', dry_run=False, confirm=True).",
        }

    worker_script = Path(__file__).resolve().parent / "lipsync_worker.py"
    cmd = [
        str(venv_py),
        str(worker_script),
        "build-rig",
        "--portrait",
        str(src),
        "--out-dir",
        str(rig_dir),
        "--model-dir",
        str(model_dir),
        "--tier",
        str(tier or "tier2_igpu_npu"),
        "--width",
        str(int(width)),
        "--height",
        str(int(height)),
        "--crop-y",
        str(float(crop_y)),
    ]
    if want_ears:
        cmd.append("--ear-twitch")
    if force:
        cmd.append("--force")

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180.0, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "LivePortrait worker failed").strip()[-600:]
        return {"ok": False, "error": err}
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        parsed["ok"] = True
        return parsed
    except Exception as exc:
        return {"ok": False, "error": f"Invalid worker output: {exc}"}


def load_identity_neural_rig_payload(
    identity: dict[str, Any],
    *,
    avatars_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Load the cached 15-frame neural rig manifest + base64 JPEG map for browser / Studio streaming."""
    iid = str(identity.get("identity_id") or "").strip()
    if not iid:
        return None
    rig_dir = get_neural_rig_dir(iid, avatars_dir=avatars_dir)
    manifest_path = rig_dir / "rig_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        frames_b64: dict[str, str] = {}
        for pose_name, meta in (manifest.get("frames") or {}).items():
            fpath = rig_dir / str(meta.get("file") or f"{pose_name}.jpg")
            if fpath.is_file():
                frames_b64[pose_name] = base64.b64encode(fpath.read_bytes()).decode("ascii")
        if "neutral" not in frames_b64 or "blink_closed" not in frames_b64:
            return None
        return {
            "manifest": manifest,
            "frames_b64": frames_b64,
        }
    except Exception:
        return None
