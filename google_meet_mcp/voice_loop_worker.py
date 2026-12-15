"""Persistent OpenVINO GenAI Conversational LLM Worker for Intel iGPU (`GPU.0`) / NPU (`Intel AI Boost`).

Runs inside `~/.cache/roshi-google-meet-mcp/lipsync/venv` as a warm JSONL stdin/stdout subprocess
so live Google Meet calls get sub-second (~410 ms on Intel `GPU.0`, ~2.4s on `NPU`) spoken replies
with **0% load and 0 MB VRAM on the discrete NVIDIA RTX GPU**.

Protocol (JSON Lines on stdin -> JSON Lines on stdout):
  Startup ready line:
    {"ready": true, "device": "GPU.0", "model_dir": "...", "load_sec": 8.9}
  Request:
    {"cmd": "chat", "speaker": "Host", "text": "Can you hear me now?"}
  Response:
    {"ok": true, "reply": "Yes! Loud and clear.", "llm_ms": 414, "device": "GPU.0"}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_OV_MODEL_ID = "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov"
DEFAULT_OV_MODEL_SUBDIR = "qwen25-1.5b-int4-ov"


def _clear_proxy_env() -> None:
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        os.environ.pop(k, None)


def _ensure_model_downloaded(model_dir: Path, repo_id: str) -> Path:
    if (model_dir / "openvino_model.xml").is_file():
        return model_dir
    _clear_proxy_env()
    from huggingface_hub import snapshot_download

    model_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id, local_dir=str(model_dir))
    return model_dir


def _clean_spoken_reply(raw: str, identity_name: str = "") -> str:
    txt = str(raw or "").strip()
    # Strip any leaked chat template tokens, speaker prefixes ("Kit: ..."), or markdown formatting
    txt = re.sub(r"<\|[^|]+\|>", "", txt)
    txt = re.sub(r"[*_`#]+", "", txt)
    txt = re.sub(r"^(?:assistant|ai)\s*:\s*", "", txt, flags=re.IGNORECASE)
    if identity_name:
        short_name = identity_name.split("(")[0].strip()
        for nm in (identity_name.strip(), short_name):
            if nm:
                txt = re.sub(rf"^{re.escape(nm)}\s*:\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s+", " ", txt).strip()
    # Keep spoken turns punchy (at most 2 sentences)
    parts = re.split(r"(?<=[.!?])\s+", txt)
    if len(parts) > 2:
        txt = " ".join(parts[:2]).strip()
    if len(txt) > 220:
        cut = txt[:220].rsplit(" ", 1)[0].rstrip(",;:")
        txt = cut + ("." if not cut.endswith((".", "!", "?")) else "")
    return txt


def _build_qwen_prompt(system_prompt: str, history: list[tuple[str, str]]) -> str:
    chunks = [f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>"]
    for role, content in history[-8:]:
        chunks.append(f"<|im_start|>{role}\n{content.strip()}<|im_end|>")
    chunks.append("<|im_start|>assistant\n")
    return "\n".join(chunks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Roshi Google Meet OpenVINO GenAI Live Voice Worker")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--repo-id", default=DEFAULT_OV_MODEL_ID)
    parser.add_argument("--device", default="GPU.0", help="OpenVINO device: GPU.0 (fastest ~410ms), NPU (Intel AI Boost), or CPU")
    parser.add_argument("--identity-name", default="AI Assistant")
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--max-tokens", type=int, default=48)
    args = parser.parse_args(argv)

    model_dir = _ensure_model_downloaded(Path(args.model_dir).expanduser().resolve(), args.repo_id)

    import openvino_genai as ov_genai

    t0 = time.perf_counter()
    chosen_dev = str(args.device or "GPU.0").strip().upper()
    pipe = None
    last_err = ""
    candidates = [chosen_dev] + [d for d in ("GPU.0", "NPU", "CPU") if d != chosen_dev]
    active_dev = chosen_dev
    for dev in candidates:
        try:
            pipe = ov_genai.LLMPipeline(str(model_dir), dev)
            active_dev = dev
            break
        except Exception as exc:
            last_err = f"{dev}: {exc}"
            continue

    if pipe is None:
        print(json.dumps({"ready": False, "error": last_err}), flush=True)
        return 1

    load_sec = round(time.perf_counter() - t0, 2)
    sys_prompt = str(args.system_prompt or "").strip() or (
        f"You are {args.identity_name}, a warm, witty, helpful AI participant in a live Google Meet voice call. "
        "Respond naturally as spoken conversation in 1 short, crisp sentence (under 25 words). "
        "Never use markdown, bullet points, or emojis."
    )
    cfg = ov_genai.GenerationConfig()
    cfg.max_new_tokens = max(16, min(120, int(args.max_tokens)))
    cfg.do_sample = True
    cfg.temperature = 0.65
    cfg.top_p = 0.9
    cfg.repetition_penalty = 1.18

    # Quick 1-token warmup so the very first live user turn hits warm speed (~410 ms on GPU.0!)
    try:
        warm_cfg = ov_genai.GenerationConfig()
        warm_cfg.max_new_tokens = 4
        pipe.generate(_build_qwen_prompt(sys_prompt, [("user", "Hi")]), warm_cfg)
    except Exception:
        pass

    print(
        json.dumps(
            {
                "ready": True,
                "device": active_dev,
                "requested_device": chosen_dev,
                "model_dir": str(model_dir),
                "load_sec": load_sec,
                "touches_discrete_gpu": False,
            }
        ),
        flush=True,
    )

    history: list[tuple[str, str]] = []
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"bad json: {exc}"}), flush=True)
            continue

        cmd = str(req.get("cmd") or "chat").strip().lower()
        if cmd == "quit":
            print(json.dumps({"ok": True, "bye": True}), flush=True)
            return 0
        if cmd == "reset":
            history.clear()
            print(json.dumps({"ok": True, "reset": True}), flush=True)
            continue
        if cmd == "ping":
            print(json.dumps({"ok": True, "pong": True, "device": active_dev}), flush=True)
            continue

        speaker = str(req.get("speaker") or "").strip()
        text = str(req.get("text") or "").strip()
        if not text:
            print(json.dumps({"ok": False, "error": "empty text"}), flush=True)
            continue

        user_msg = f"{speaker}: {text}" if speaker and speaker not in ("__", "Speaker", "Participant") else text
        history.append(("user", user_msg))
        prompt = _build_qwen_prompt(sys_prompt, history)

        ts = time.perf_counter()
        try:
            raw_out = str(pipe.generate(prompt, cfg))
            reply = _clean_spoken_reply(raw_out, identity_name=str(args.identity_name or ""))
            llm_ms = int((time.perf_counter() - ts) * 1000)
            if reply:
                history.append(("assistant", reply))
            if len(history) > 12:
                history = history[-12:]
            print(json.dumps({"ok": True, "reply": reply, "llm_ms": llm_ms, "device": active_dev}), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc), "device": active_dev}), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
