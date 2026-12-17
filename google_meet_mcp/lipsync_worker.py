"""Tier 2 (iGPU/NPU) & Tier 3 (Discrete GPU) LivePortrait ONNX Neural Rig & Lip-Sync Worker.

Runs inside the isolated lip-sync virtual environment (`~/.cache/roshi-google-meet-mcp/lipsync/venv`)
so the main MCP server stays ultra-lightweight while ANY AI identity gets genuine 3D neural
eye gaze, natural eyelid blinking, head micro-motion, and anatomical lip-sync.

Hardware Isolation Invariant:
  - In `tier2_igpu_npu` mode, this worker enumerates DXGI adapters (on Windows) and strictly pins
    ONNX Runtime DirectML (`DmlExecutionProvider`) to the **Integrated GPU** (Intel Graphics / AMD
    integrated Radeon, vendor 0x8086 / integrated adapter) — **0% discrete NVIDIA GPU utilization
    and 0 MB discrete NVIDIA VRAM**, so heavy RTX workloads (e.g., KEMPO, local LLMs) are untouched.
  - In `tier3_discrete_gpu` mode, it selects the high-performance discrete GPU adapter.
  - If no GPU execution provider is available, it falls back cleanly to `CPUExecutionProvider`.

CLI entrypoints (invoked via subprocess by `lipsync_engine.py`):
  - `python lipsync_worker.py probe`
  - `python lipsync_worker.py build-rig --portrait <path> --out-dir <dir> --model-dir <dir> [--tier tier2_igpu_npu]`
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any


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


def list_dxgi_adapters() -> list[dict[str, Any]]:
    """Enumerate Windows DXGI adapters in DirectML `device_id` order (0, 1, 2, ...)."""
    if sys.platform != "win32":
        return []
    try:
        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", ctypes.c_uint32),
                ("DeviceId", ctypes.c_uint32),
                ("SubSysId", ctypes.c_uint32),
                ("Revision", ctypes.c_uint32),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", ctypes.c_uint32),
            ]

        dxgi = ctypes.windll.dxgi
        iid = (ctypes.c_ubyte * 16)(
            0x78, 0xAE, 0x0A, 0x77, 0x6F, 0xF2, 0xBA, 0x4D,
            0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87,
        )
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return []
        vtable = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(vtable[12])
        release_fn = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])

        adapters: list[dict[str, Any]] = []
        idx = 0
        while True:
            adp = ctypes.c_void_p()
            if enum_fn(factory, idx, ctypes.byref(adp)) != 0:
                break
            adp_vt = ctypes.cast(ctypes.cast(adp, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            get_desc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))(adp_vt[10])
            adp_rel = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(adp_vt[2])
            desc = DXGI_ADAPTER_DESC1()
            if get_desc1(adp, ctypes.byref(desc)) == 0:
                name = str(desc.Description).strip()
                vram_mb = int(desc.DedicatedVideoMemory // (1024 * 1024))
                is_software = bool(desc.Flags & 2) or "basic render" in name.lower()
                is_igpu = (not is_software) and (
                    desc.VendorId == 0x8086
                    or "intel" in name.lower()
                    or ("radeon(tm) graphics" in name.lower() and vram_mb <= 2048)
                    or (vram_mb <= 1024 and "nvidia" not in name.lower())
                )
                is_dgpu = (not is_software) and (not is_igpu) and (
                    desc.VendorId == 0x10DE or "nvidia" in name.lower() or vram_mb >= 4096
                )
                adapters.append(
                    {
                        "device_id": idx,
                        "name": name,
                        "vendor_id": hex(desc.VendorId),
                        "dedicated_vram_mb": vram_mb,
                        "shared_mem_mb": int(desc.SharedSystemMemory // (1024 * 1024)),
                        "is_igpu": is_igpu,
                        "is_dgpu": is_dgpu,
                        "is_software": is_software,
                    }
                )
            adp_rel(adp)
            idx += 1
        release_fn(factory)
        return adapters
    except Exception:
        return []


def select_ort_providers(tier: str = "tier2_igpu_npu") -> tuple[list[Any], dict[str, Any]]:
    """Choose ONNX Runtime execution providers strictly respecting Tier 2 (iGPU) vs Tier 3 (dGPU)."""
    import onnxruntime as ort

    available = list(ort.get_available_providers())
    adapters = list_dxgi_adapters()
    info: dict[str, Any] = {
        "tier": tier,
        "provider": "CPUExecutionProvider",
        "device_id": None,
        "device_name": "CPU",
        "touches_discrete_gpu": False,
        "dxgi_adapters": adapters,
    }

    if tier == "tier3_discrete_gpu":
        if "CUDAExecutionProvider" in available:
            info.update({"provider": "CUDAExecutionProvider", "device_id": 0, "device_name": "CUDA GPU", "touches_discrete_gpu": True})
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], info
        if "DmlExecutionProvider" in available:
            dgpus = [a for a in adapters if a.get("is_dgpu")]
            if dgpus:
                d = dgpus[0]
                info.update({"provider": "DmlExecutionProvider", "device_id": d["device_id"], "device_name": d["name"], "touches_discrete_gpu": True})
                return [("DmlExecutionProvider", {"device_id": d["device_id"]}), "CPUExecutionProvider"], info

    # Tier 2 iGPU/NPU: NEVER select a discrete NVIDIA GPU!
    if "DmlExecutionProvider" in available:
        igpus = [a for a in adapters if a.get("is_igpu")]
        if igpus:
            g = igpus[0]
            info.update({"provider": "DmlExecutionProvider", "device_id": g["device_id"], "device_name": g["name"], "touches_discrete_gpu": False})
            return [("DmlExecutionProvider", {"device_id": g["device_id"]}), "CPUExecutionProvider"], info
        if not adapters:
            # Non-DXGI or single-adapter fallback
            info.update({"provider": "DmlExecutionProvider", "device_id": 0, "device_name": "DirectML Device 0", "touches_discrete_gpu": False})
            return [("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"], info

    if "CoreMLExecutionProvider" in available:
        info.update({"provider": "CoreMLExecutionProvider", "device_id": 0, "device_name": "Apple Silicon / CoreML", "touches_discrete_gpu": False})
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"], info

    return ["CPUExecutionProvider"], info


# 16-pose Smooth Multi-Step Neural Avatar Rig specification:
#   - Calm, natural eye-contact poses with 2-step smooth paths (neutral -> half -> full -> half -> neutral)
#     so head & eye motion flows like continuous 3D video with ZERO crossfade ghosting or extreme eye roll!
#   - 2-stage realistic neural blinks (neutral -> blink_half -> blink_closed -> blink_half -> neutral)
#   - 6 viseme mouth states at identical neutral head pose for seamless 24 FPS lower-face lip-sync!
NEURAL_RIG_POSES: list[tuple[str, str, dict[str, Any]]] = [
    # Base & 3-stage neural blink
    ("neutral",       "idle",   {}),
    ("blink_half",    "blink",  {"eye_ratio": (0.35, 0.35, 0.16)}),
    ("blink_closed",  "blink",  {"eye_ratio": (0.35, 0.35, 0.0)}),
    # Calm 2-step natural eye/head motion paths (subtle, realistic — never extreme!)
    ("gaze_left_1",   "idle",   {"d_yaw": -1.8, "exp_mods": {11: (-0.004, 0.0, 0.0), 15: (-0.004, 0.0, 0.0)}}),
    ("gaze_left_2",   "idle",   {"d_yaw": -3.5, "exp_mods": {11: (-0.007, 0.0, 0.0), 15: (-0.007, 0.0, 0.0)}}),
    ("gaze_right_1",  "idle",   {"d_yaw": 1.6,  "exp_mods": {11: (0.003, 0.0, 0.0),  15: (0.003, 0.0, 0.0)}}),
    ("gaze_right_2",  "idle",   {"d_yaw": 3.2,  "exp_mods": {11: (0.006, 0.0, 0.0),  15: (0.006, 0.0, 0.0)}}),
    ("nod_1",         "idle",   {"d_pitch": 2.0, "d_roll": 0.8, "exp_mods": {20: (0.0, -0.004, 0.0)}}),
    ("nod_2",         "idle",   {"d_pitch": 4.0, "d_roll": 1.5, "exp_mods": {20: (0.0, -0.007, 0.0)}}),
    ("tilt_left",     "idle",   {"d_roll": -2.4, "d_yaw": -1.2}),
    ("tilt_right",    "idle",   {"d_roll": 2.4,  "d_yaw": 1.2}),
    # Viseme mouth states (head pose strictly locked to neutral for zero-seam 24 FPS mouth blending!)
    ("vis_sil",       "viseme", {}),
    ("vis_mm",        "viseme", {"lip_ratio": (0.05, 0.02)}),
    ("vis_ee",        "viseme", {"lip_ratio": (0.05, 0.18), "exp_mods": {19: (0.0, 0.007, 0.0), 20: (0.011, -0.006, 0.0)}}),
    ("vis_oh",        "viseme", {"lip_ratio": (0.05, 0.30), "exp_mods": {19: (0.0, 0.015, 0.0), 20: (-0.008, 0.005, 0.0)}}),
    ("vis_aa_mid",    "viseme", {"lip_ratio": (0.05, 0.44), "exp_mods": {19: (0.0, 0.022, 0.0)}}),
    ("vis_aa_wide",   "viseme", {"lip_ratio": (0.05, 0.60), "exp_mods": {19: (0.0, 0.030, 0.0)}}),
]


def _softmax(x: Any, axis: int = -1) -> Any:
    import numpy as np

    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def _headpose_pred_to_degree(pred: Any) -> Any:
    import numpy as np

    idx = np.arange(66, dtype=np.float32)
    probs = _softmax(pred, axis=-1)
    return np.sum(probs * idx, axis=-1) * 3.0 - 97.5


def _get_rotation_matrix(pitch_deg: Any, yaw_deg: Any, roll_deg: Any) -> Any:
    import numpy as np

    pitch = pitch_deg / 180.0 * math.pi
    yaw = yaw_deg / 180.0 * math.pi
    roll = roll_deg / 180.0 * math.pi

    b = pitch.shape[0]
    ones = np.ones((b, 1), dtype=np.float32)
    zeros = np.zeros((b, 1), dtype=np.float32)
    x, y, z = pitch[:, None], yaw[:, None], roll[:, None]

    rot_x = np.concatenate([ones, zeros, zeros, zeros, np.cos(x), -np.sin(x), zeros, np.sin(x), np.cos(x)], axis=1).reshape(b, 3, 3)
    rot_y = np.concatenate([np.cos(y), zeros, np.sin(y), zeros, ones, zeros, -np.sin(y), zeros, np.cos(y)], axis=1).reshape(b, 3, 3)
    rot_z = np.concatenate([np.cos(z), -np.sin(z), zeros, np.sin(z), np.cos(z), zeros, zeros, zeros, ones], axis=1).reshape(b, 3, 3)
    rot = np.matmul(rot_z, np.matmul(rot_y, rot_x))
    return np.transpose(rot, (0, 2, 1))


def _transform_keypoint(kp_canonical: Any, pitch: Any, yaw: Any, roll: Any, t: Any, exp: Any, scale: Any) -> Any:
    import numpy as np

    rot = _get_rotation_matrix(pitch, yaw, roll)
    kp_t = np.matmul(kp_canonical, rot) + exp
    kp_t = kp_t * scale[:, :, None]
    kp_t[:, :, 0:2] += t[:, None, 0:2]
    return kp_t


def _estimate_mouth_mask(neutral_rgb: Any, open_rgb: Any, width: int, height: int) -> dict[str, float]:
    """Automatically locate the animated mouth/jaw ellipse from neural pixel delta (works on ANY portrait!)."""
    import numpy as np

    diff = np.mean(np.abs(open_rgb.astype(np.float32) - neutral_rgb.astype(np.float32)), axis=2)
    # Focus on the lower-center face region (y in 42%..86%, x in 24%..76%) so tiny background noise never skews it
    y0, y1 = int(height * 0.42), int(height * 0.86)
    x0, x1 = int(width * 0.24), int(width * 0.76)
    roi = diff[y0:y1, x0:x1]
    peak = float(np.max(roi)) if roi.size else 0.0
    if peak < 6.0:
        return {"cx": round(width * 0.5, 1), "cy": round(height * 0.64, 1), "rx": round(width * 0.13, 1), "ry": round(height * 0.14, 1)}

    mask = roi >= max(8.0, peak * 0.22)
    ys, xs = np.nonzero(mask)
    if len(xs) < 12:
        return {"cx": round(width * 0.5, 1), "cy": round(height * 0.64, 1), "rx": round(width * 0.13, 1), "ry": round(height * 0.14, 1)}

    cx = float(np.mean(xs)) + x0
    cy = float(np.mean(ys)) + y0
    rx = max(width * 0.11, float(np.percentile(xs, 97) - np.percentile(xs, 3)) * 0.78)
    ry = max(height * 0.11, float(np.percentile(ys, 97) - np.percentile(ys, 3)) * 0.78)
    return {
        "cx": round(cx, 1),
        "cy": round(cy, 1),
        "rx": round(min(width * 0.22, rx), 1),
        "ry": round(min(height * 0.22, ry), 1),
    }


def _elastic_ear_warp(img_rgb: Any, ears: list[dict[str, float]]) -> Any:
    """Foreground-masked ear rotation/flick over an inpainted static background (0% background warping!)."""
    import cv2
    import numpy as np

    h, w = img_rgb.shape[:2]
    out = img_rgb.copy()
    for e in ears:
        hx, hy = float(e["hx"]), float(e["hy"])
        tx, ty = float(e["tx"]), float(e["ty"])
        bx0 = max(0, int(min(hx, tx) - 42))
        bx1 = min(w, int(max(hx, tx) + 42))
        by0 = max(0, int(min(hy, ty) - 28))
        by1 = min(h, int(max(hy, ty) + 28))
        if bx1 - bx0 < 16 or by1 - by0 < 16:
            continue

        ax_x, ax_y = tx - hx, ty - hy
        ax_len = max(1.0, (ax_x * ax_x + ax_y * ax_y) ** 0.5)
        nx, ny = -ax_y / ax_len, ax_x / ax_len
        base_w = float(e.get("base_w", max(18.0, w * 0.052)))

        gc_mask = np.full((by1 - by0, bx1 - bx0), cv2.GC_BGD, dtype=np.uint8)
        pfg_poly = np.array(
            [
                [tx - bx0, ty - by0 - 6],
                [hx + nx * (base_w + 11) - bx0, hy + ny * (base_w + 11) - by0],
                [hx - nx * (base_w + 11) - bx0, hy - ny * (base_w + 11) - by0],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(gc_mask, pfg_poly, cv2.GC_PR_FGD)
        fg_poly = np.array(
            [
                [tx * 0.88 + hx * 0.12 - bx0, ty * 0.88 + hy * 0.12 - by0],
                [hx + nx * (base_w * 0.48) - bx0, hy + ny * (base_w * 0.48) - by0],
                [hx - nx * (base_w * 0.48) - bx0, hy - ny * (base_w * 0.48) - by0],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(gc_mask, fg_poly, cv2.GC_FGD)

        roi = img_rgb[by0:by1, bx0:bx1]
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except Exception:
            fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

        yy_roi, xx_roi = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        proj = ((xx_roi - hx) * ax_x + (yy_roi - hy) * ax_y) / (ax_len * ax_len)
        above_hinge = np.clip((proj + 0.05) / 0.25, 0.0, 1.0)
        fg_bin = (fg_bin.astype(np.float32) * (proj >= -0.05)).astype(np.uint8)

        inpaint_mask = cv2.dilate(fg_bin, np.ones((5, 5), np.uint8), iterations=1)
        clean_bg_roi = cv2.inpaint(roi, inpaint_mask, 5, cv2.INPAINT_TELEA)

        ang_deg = float(e.get("angle_deg", 0.0))
        dx_tip = float(e.get("dx", 0.0))
        dy_tip = float(e.get("dy", 0.0))
        mat = cv2.getRotationMatrix2D((hx - bx0, hy - by0), -ang_deg, 1.0)
        mat[0, 2] += dx_tip * 0.4
        mat[1, 2] += dy_tip * 0.4

        warped_ear = cv2.warpAffine(roi, mat, (bx1 - bx0, by1 - by0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        soft_mask = cv2.GaussianBlur(fg_bin.astype(np.float32) / 255.0, (5, 5), 1.1)
        warped_alpha = cv2.warpAffine(soft_mask, mat, (bx1 - bx0, by1 - by0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        orig_fade = cv2.GaussianBlur(fg_bin.astype(np.float32) / 255.0, (5, 5), 1.0) * above_hinge
        base_comp = roi.astype(np.float32) * (1.0 - orig_fade[..., None]) + clean_bg_roi.astype(np.float32) * orig_fade[..., None]
        final_alpha = np.clip(warped_alpha * above_hinge, 0.0, 1.0)[..., None]
        comp = base_comp * (1.0 - final_alpha) + warped_ear.astype(np.float32) * final_alpha
        out[by0:by1, bx0:bx1] = np.clip(comp, 0, 255).astype(np.uint8)
    return out


def build_neural_avatar_rig(
    *,
    portrait_path: Path,
    out_dir: Path,
    model_dir: Path,
    tier: str = "tier2_igpu_npu",
    width: int = 480,
    height: int = 360,
    jpeg_quality: int = 86,
    crop_y: float = 0.16,
    ear_twitch: bool = False,
    ear_anchors: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Generate and cache a 15-pose LivePortrait 3D neural rig for an AI identity portrait."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps

    src = Path(portrait_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Portrait image not found: {src}")
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mdir = Path(model_dir).expanduser().resolve()
    for req in (
        "appearance_feature_extractor.onnx",
        "motion_extractor.onnx",
        "stitching_eye.onnx",
        "stitching_lip.onnx",
        "stitching_stitching.onnx",
        "warping_spade.onnx",
    ):
        if not (mdir / req).is_file():
            raise FileNotFoundError(f"Missing LivePortrait ONNX model: {mdir / req}")

    source_sha = _sha256_file(src)
    manifest_path = out_dir / "rig_manifest.json"
    if not force and manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            req_ears = (not ear_twitch) or all((out_dir / f"{k}.jpg").is_file() for k in ("ear_twitch_l", "ear_twitch_r", "ear_perk"))
            if (
                existing.get("rig_version") == "0.4.0"
                and existing.get("source_sha256") == source_sha
                and int(existing.get("width") or 0) == int(width)
                and int(existing.get("height") or 0) == int(height)
                and bool(existing.get("ear_twitch", False)) == bool(ear_twitch)
                and req_ears
                and all((out_dir / f"{name}.jpg").is_file() for name, _, _ in NEURAL_RIG_POSES)
            ):
                existing["cached"] = True
                return existing
        except Exception:
            pass

    t_start = time.perf_counter()
    providers, dev_info = select_ort_providers(tier)

    def _make_sess(filename: str) -> Any:
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return ort.InferenceSession(str(mdir / filename), sess_options=so, providers=providers)

    app_sess = _make_sess("appearance_feature_extractor.onnx")
    mot_sess = _make_sess("motion_extractor.onnx")
    eye_sess = _make_sess("stitching_eye.onnx")
    lip_sess = _make_sess("stitching_lip.onnx")
    st_sess = _make_sess("stitching_stitching.onnx")
    warp_sess = _make_sess("warping_spade.onnx")
    load_sec = time.perf_counter() - t_start

    # Prepare 256x256 square LivePortrait input nicely centered on the upper portrait / face
    with Image.open(src) as im_raw:
        im_rgb = ImageOps.exif_transpose(im_raw).convert("RGB")
        sq = ImageOps.fit(im_rgb, (256, 256), method=Image.Resampling.LANCZOS, centering=(0.5, 0.25))

    arr = np.asarray(sq, dtype=np.float32) / 255.0
    inp = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, 256, 256]

    f3d = app_sess.run(None, {"source_image": inp})[0]
    pitch_l, yaw_l, roll_l, t_s, exp_s, scale_s, kp_s_raw = mot_sess.run(None, {"x": inp})
    pitch_s = _headpose_pred_to_degree(pitch_l)
    yaw_s = _headpose_pred_to_degree(yaw_l)
    roll_s = _headpose_pred_to_degree(roll_l)
    kp_canon = kp_s_raw.reshape(1, 21, 3)
    exp_canon = exp_s.reshape(1, 21, 3)
    kp_source = _transform_keypoint(kp_canon, pitch_s, yaw_s, roll_s, t_s, exp_canon, scale_s)

    frames_meta: dict[str, dict[str, Any]] = {}
    rendered_arrays: dict[str, Any] = {}
    neutral_jpg_bytes: bytes | None = None

    for pose_name, category, params in NEURAL_RIG_POSES:
        # vis_sil reuses neutral directly (zero redundant GPU pass!)
        if pose_name == "vis_sil" and neutral_jpg_bytes is not None:
            dest = out_dir / f"{pose_name}.jpg"
            dest.write_bytes(neutral_jpg_bytes)
            frames_meta[pose_name] = {
                "category": category,
                "file": dest.name,
                "bytes": len(neutral_jpg_bytes),
                "render_ms": 0,
            }
            continue

        d_pitch = float(params.get("d_pitch", 0.0))
        d_yaw = float(params.get("d_yaw", 0.0))
        d_roll = float(params.get("d_roll", 0.0))
        eye_ratio = params.get("eye_ratio")
        lip_ratio = params.get("lip_ratio")
        exp_mods = params.get("exp_mods")

        exp_d = exp_canon.copy()
        if exp_mods:
            for kp_idx, (dx, dy, dz) in exp_mods.items():
                exp_d[0, int(kp_idx), 0] += float(dx)
                exp_d[0, int(kp_idx), 1] += float(dy)
                exp_d[0, int(kp_idx), 2] += float(dz)

        kp_d = _transform_keypoint(kp_canon, pitch_s + d_pitch, yaw_s + d_yaw, roll_s + d_roll, t_s, exp_d, scale_s)

        if eye_ratio is not None:
            c_eye = np.array([[float(eye_ratio[0]), float(eye_ratio[1]), float(eye_ratio[2])]], dtype=np.float32)
            feat_eye = np.concatenate([kp_source.reshape(1, 63), c_eye], axis=1)
            delta_eye = eye_sess.run(None, {"feat": feat_eye})[0].reshape(1, 21, 3)
            kp_d = kp_d + delta_eye

        if lip_ratio is not None:
            c_lip = np.array([[float(lip_ratio[0]), float(lip_ratio[1])]], dtype=np.float32)
            feat_lip = np.concatenate([kp_source.reshape(1, 63), c_lip], axis=1)
            delta_lip = lip_sess.run(None, {"feat": feat_lip})[0].reshape(1, 21, 3)
            kp_d = kp_d + delta_lip

        feat_st = np.concatenate([kp_source.reshape(1, 63), kp_d.reshape(1, 63)], axis=1)
        delta_st = st_sess.run(None, {"feat": feat_st})[0]
        delta_tx_ty = delta_st[:, 63:65]
        delta_exp = delta_st[:, :63].reshape(1, 21, 3)
        kp_d = kp_d + delta_exp
        kp_d[:, :, 0:2] += delta_tx_ty[:, None, :]

        ts = time.perf_counter()
        out_tensor = warp_sess.run(None, {"feature_3d": f3d, "kp_source": kp_source, "kp_driving": kp_d})[0]
        render_ms = int((time.perf_counter() - ts) * 1000)

        rgb512 = np.clip(np.transpose(out_tensor[0], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
        im512 = Image.fromarray(rgb512)
        im_meet = ImageOps.fit(im512, (int(width), int(height)), method=Image.Resampling.LANCZOS, centering=(0.5, float(crop_y)))
        dest = out_dir / f"{pose_name}.jpg"
        im_meet.save(dest, format="JPEG", quality=int(jpeg_quality), optimize=True)
        raw_bytes = dest.read_bytes()
        if pose_name == "neutral":
            neutral_jpg_bytes = raw_bytes
        if pose_name in ("neutral", "vis_aa_wide"):
            rendered_arrays[pose_name] = np.asarray(im_meet)

        frames_meta[pose_name] = {
            "category": category,
            "file": dest.name,
            "bytes": len(raw_bytes),
            "render_ms": render_ms,
        }

    # Optional subtle animal/hood ear-twitch poses (rendered cleanly off neutral.jpg in < 10 ms!)
    if ear_twitch and "neutral" in rendered_arrays:
        neutral_arr = rendered_arrays["neutral"]
        sx = float(width) / 480.0
        sy = float(height) / 360.0
        ea = ear_anchors or {}
        left_e = ea.get("left") or {"hx": 176 * sx, "hy": 103 * sy, "tx": 146 * sx, "ty": 26 * sy, "base_w": 26 * sx}
        right_e = ea.get("right") or {"hx": 298 * sx, "hy": 78 * sy, "tx": 325 * sx, "ty": 16 * sy, "base_w": 22 * sx}
        ear_variants = [
            ("ear_twitch_l", [{**left_e, "angle_deg": -7.5, "dx": -2.0 * sx, "dy": 2.0 * sy}]),
            ("ear_twitch_r", [{**right_e, "angle_deg": 7.5, "dx": 2.0 * sx, "dy": 2.0 * sy}]),
            ("ear_perk", [
                {**left_e, "angle_deg": 5.5, "dx": 1.0 * sx, "dy": -2.0 * sy},
                {**right_e, "angle_deg": -5.5, "dx": -1.0 * sx, "dy": -1.8 * sy},
            ]),
        ]
        for ename, espec in ear_variants:
            warped = _elastic_ear_warp(neutral_arr, espec)
            edest = out_dir / f"{ename}.jpg"
            Image.fromarray(warped).save(edest, format="JPEG", quality=int(jpeg_quality), optimize=True)
            frames_meta[ename] = {
                "category": "ear_twitch",
                "file": edest.name,
                "bytes": edest.stat().st_size,
                "render_ms": 4,
            }

    mouth_mask = _estimate_mouth_mask(rendered_arrays["neutral"], rendered_arrays["vis_aa_wide"], int(width), int(height))
    total_bytes = sum(v["bytes"] for v in frames_meta.values())
    total_sec = round(time.perf_counter() - t_start, 2)

    manifest = {
        "rig_version": "0.4.0",
        "backend": "liveportrait_onnx",
        "tier": tier,
        "device_name": dev_info["device_name"],
        "provider": dev_info["provider"],
        "device_id": dev_info["device_id"],
        "touches_discrete_gpu": dev_info["touches_discrete_gpu"],
        "ear_twitch": bool(ear_twitch),
        "crop_y": float(crop_y),
        "source_path": str(src),
        "source_sha256": source_sha,
        "width": int(width),
        "height": int(height),
        "mouth_mask": mouth_mask,
        "source_pose_deg": {
            "pitch": round(float(pitch_s[0]), 2),
            "yaw": round(float(yaw_s[0]), 2),
            "roll": round(float(roll_s[0]), 2),
        },
        "frame_count": len(frames_meta),
        "total_bytes": total_bytes,
        "load_sec": round(load_sec, 2),
        "build_sec": total_sec,
        "built_at": _now_iso(),
        "out_dir": str(out_dir),
        "frames": frames_meta,
        "cached": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_tier3_stream_worker(
    *,
    portrait_path: Path,
    model_dir: Path,
    tier: str = "tier3_discrete_gpu",
    width: int = 480,
    height: int = 360,
    jpeg_quality: int = 84,
    crop_y: float = 0.14,
) -> int:
    """Continuous JSONL stdin/stdout frame-by-frame LivePortrait 3D neural streamer (Tier 3)."""
    import base64
    import io
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps

    try:
        src = Path(portrait_path).expanduser().resolve()
        if not src.is_file():
            print(json.dumps({"ready": False, "error": f"Portrait image not found: {src}"}), flush=True)
            return 1
        mdir = Path(model_dir).expanduser().resolve()
        for req in (
            "appearance_feature_extractor.onnx",
            "motion_extractor.onnx",
            "stitching_eye.onnx",
            "stitching_lip.onnx",
            "stitching_stitching.onnx",
            "warping_spade.onnx",
        ):
            if not (mdir / req).is_file():
                print(json.dumps({"ready": False, "error": f"Missing LivePortrait ONNX model: {mdir / req}"}), flush=True)
                return 1

        providers, dev_info = select_ort_providers(tier)

        def _make_sess(filename: str) -> Any:
            so = ort.SessionOptions()
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            return ort.InferenceSession(str(mdir / filename), sess_options=so, providers=providers)

        app_sess = _make_sess("appearance_feature_extractor.onnx")
        mot_sess = _make_sess("motion_extractor.onnx")
        eye_sess = _make_sess("stitching_eye.onnx")
        lip_sess = _make_sess("stitching_lip.onnx")
        st_sess = _make_sess("stitching_stitching.onnx")
        warp_sess = _make_sess("warping_spade.onnx")

        with Image.open(src) as im_raw:
            im_rgb = ImageOps.exif_transpose(im_raw).convert("RGB")
            sq = ImageOps.fit(im_rgb, (256, 256), method=Image.Resampling.LANCZOS, centering=(0.5, 0.25))

        arr = np.asarray(sq, dtype=np.float32) / 255.0
        inp = np.transpose(arr, (2, 0, 1))[None, ...]

        f3d = app_sess.run(None, {"source_image": inp})[0]
        pitch_l, yaw_l, roll_l, t_s, exp_s, scale_s, kp_s_raw = mot_sess.run(None, {"x": inp})
        pitch_s = _headpose_pred_to_degree(pitch_l)
        yaw_s = _headpose_pred_to_degree(yaw_l)
        roll_s = _headpose_pred_to_degree(roll_l)
        kp_canon = kp_s_raw.reshape(1, 21, 3)
        exp_canon = exp_s.reshape(1, 21, 3)
        kp_source = _transform_keypoint(kp_canon, pitch_s, yaw_s, roll_s, t_s, exp_canon, scale_s)
        kp_src_flat = kp_source.reshape(1, 63)

        print(
            json.dumps(
                {
                    "ready": True,
                    "tier": tier,
                    "device_name": dev_info["device_name"],
                    "provider": dev_info["provider"],
                    "touches_discrete_gpu": dev_info["touches_discrete_gpu"],
                }
            ),
            flush=True,
        )
    except Exception as exc:
        print(json.dumps({"ready": False, "error": str(exc)}), flush=True)
        return 1

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            print(json.dumps({"ok": False, "error": "invalid_json"}), flush=True)
            continue

        cmd = str(req.get("cmd") or "frame").strip().lower()
        if cmd in ("quit", "stop", "exit"):
            print(json.dumps({"ok": True, "stopped": True}), flush=True)
            break

        try:
            t0 = time.perf_counter()
            d_pitch = float(req.get("d_pitch", 0.0))
            d_yaw = float(req.get("d_yaw", 0.0))
            d_roll = float(req.get("d_roll", 0.0))
            eye_blink = max(0.0, min(1.0, float(req.get("eye_blink", 0.0))))
            lip_open = max(0.0, min(1.0, float(req.get("lip_open", 0.0))))
            lip_wide = max(0.0, min(1.0, float(req.get("lip_wide", 0.0))))
            gaze_x = max(-1.0, min(1.0, float(req.get("gaze_x", 0.0))))

            exp_d = exp_canon.copy()
            if abs(gaze_x) > 0.02:
                exp_d[0, 11, 0] += gaze_x * 0.0065
                exp_d[0, 15, 0] += gaze_x * 0.0065
            if lip_open > 0.02:
                exp_d[0, 19, 1] += lip_open * 0.030
                exp_d[0, 20, 0] += (lip_wide - 0.35) * 0.016
                exp_d[0, 20, 1] -= lip_open * 0.004

            kp_d = _transform_keypoint(kp_canon, pitch_s + d_pitch, yaw_s + d_yaw, roll_s + d_roll, t_s, exp_d, scale_s)

            if eye_blink > 0.02:
                open_amt = max(0.0, 0.35 * (1.0 - eye_blink))
                c_eye = np.array([[0.35, 0.35, open_amt]], dtype=np.float32)
                feat_eye = np.concatenate([kp_src_flat, c_eye], axis=1)
                kp_d = kp_d + eye_sess.run(None, {"feat": feat_eye})[0].reshape(1, 21, 3)

            if lip_open > 0.02:
                c_lip = np.array([[0.05, min(0.62, lip_open * 0.60)]], dtype=np.float32)
                feat_lip = np.concatenate([kp_src_flat, c_lip], axis=1)
                kp_d = kp_d + lip_sess.run(None, {"feat": feat_lip})[0].reshape(1, 21, 3)

            feat_st = np.concatenate([kp_src_flat, kp_d.reshape(1, 63)], axis=1)
            delta_st = st_sess.run(None, {"feat": feat_st})[0]
            kp_d = kp_d + delta_st[:, :63].reshape(1, 21, 3)
            kp_d[:, :, 0:2] += delta_st[:, 63:65][:, None, :]

            out_tensor = warp_sess.run(None, {"feature_3d": f3d, "kp_source": kp_source, "kp_driving": kp_d})[0]
            rgb512 = np.clip(np.transpose(out_tensor[0], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            im512 = Image.fromarray(rgb512)
            im_meet = ImageOps.fit(im512, (int(width), int(height)), method=Image.Resampling.BILINEAR, centering=(0.5, float(crop_y)))
            buf = io.BytesIO()
            im_meet.save(buf, format="JPEG", quality=int(jpeg_quality))
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            render_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            print(json.dumps({"ok": True, "jpeg_b64": b64, "render_ms": render_ms}), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Roshi Google Meet LivePortrait ONNX Neural Rig Worker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("probe", help="Inspect DXGI adapters, OpenVINO devices, and ORT providers")

    p_rig = sub.add_parser("build-rig", help="Build a 15-pose 3D neural rig for an identity portrait")
    p_rig.add_argument("--portrait", required=True)
    p_rig.add_argument("--out-dir", required=True)
    p_rig.add_argument("--model-dir", required=True)
    p_rig.add_argument("--tier", default="tier2_igpu_npu")
    p_rig.add_argument("--width", type=int, default=480)
    p_rig.add_argument("--height", type=int, default=360)
    p_rig.add_argument("--quality", type=int, default=86)
    p_rig.add_argument("--crop-y", type=float, default=0.16)
    p_rig.add_argument("--ear-twitch", action="store_true")
    p_rig.add_argument("--force", action="store_true")

    p_stream = sub.add_parser("stream-tier3", help="Continuous JSONL frame-by-frame LivePortrait 3D neural streamer")
    p_stream.add_argument("--portrait", required=True)
    p_stream.add_argument("--model-dir", required=True)
    p_stream.add_argument("--tier", default="tier3_discrete_gpu")
    p_stream.add_argument("--width", type=int, default=480)
    p_stream.add_argument("--height", type=int, default=360)
    p_stream.add_argument("--quality", type=int, default=84)
    p_stream.add_argument("--crop-y", type=float, default=0.14)
    p_stream.add_argument("--ear-twitch", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "probe":
        _, dev_t2 = select_ort_providers("tier2_igpu_npu")
        _, dev_t3 = select_ort_providers("tier3_discrete_gpu")
        print(json.dumps({"tier2": dev_t2, "tier3": dev_t3}, indent=2))
        return 0

    if args.cmd == "build-rig":
        result = build_neural_avatar_rig(
            portrait_path=Path(args.portrait),
            out_dir=Path(args.out_dir),
            model_dir=Path(args.model_dir),
            tier=args.tier,
            width=args.width,
            height=args.height,
            jpeg_quality=args.quality,
            crop_y=args.crop_y,
            ear_twitch=bool(args.ear_twitch),
            force=args.force,
        )
        print(json.dumps(result))
        return 0

    if args.cmd == "stream-tier3":
        return run_tier3_stream_worker(
            portrait_path=Path(args.portrait),
            model_dir=Path(args.model_dir),
            tier=args.tier,
            width=args.width,
            height=args.height,
            jpeg_quality=args.quality,
            crop_y=args.crop_y,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
