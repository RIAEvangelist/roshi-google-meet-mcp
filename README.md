<!-- mcp-name: io.github.RIAEvangelist/roshi-google-meet-mcp -->

<p align="center">
  <a href="https://riaevangelist.github.io/roshi-google-meet-mcp/">
    <img src="assets/roshi-google-meet-mcp-header.png" alt="Roshi's Google Meet MCP — 100% Local Multi-AI Google Meet & Lip-Sync Avatar Studio" width="100%" />
  </a>
</p>

<h1 align="center">Roshi's Google Meet MCP</h1>

<p align="center">
  <strong>100% Local Multi-AI Google Meet Presence — Own Email, Own Chrome Profile, Own Voice, Own Canonical Avatar & Real-Time Local Lip-Sync Studio</strong>
</p>

<p align="center">
  <a href="https://riaevangelist.github.io/roshi-google-meet-mcp/"><strong>Documentation Site</strong></a> ·
  <a href="https://riaevangelist.github.io/roshi-google-meet-mcp/identities.html">Multi-AI Identities</a> ·
  <a href="https://riaevangelist.github.io/roshi-google-meet-mcp/lipsync.html">Phase 1 & 2 Lip-Sync</a> ·
  <a href="https://riaevangelist.github.io/roshi-google-meet-mcp/tools.html">MCP Tools & CLI</a> ·
  <a href="https://riaevangelist.github.io/roshi-google-meet-mcp/setup.html">Install & Setup</a> ·
  <a href="https://github.com/RIAEvangelist/roshi-google-meet-mcp"><strong>GitHub Repository</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.4.3-d4a853?style=flat-square" alt="Version 0.4.3" />
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-38bdf8?style=flat-square" alt="Python >= 3.10" />
  <img src="https://img.shields.io/badge/MCP-stdio%20%7C%20Streamable%20HTTP-0e192b?style=flat-square" alt="MCP" />
  <img src="https://img.shields.io/badge/hosts-Hermes%20%7C%20Antigravity%20%7C%20Codex%20%7C%20Claude%20%7C%20VS%20Code-d4a853?style=flat-square" alt="Multi-AI Hosts" />
  <img src="https://img.shields.io/badge/platforms-Windows%20%7C%20macOS%20%7C%20Linux-38bdf8?style=flat-square" alt="Platforms" />
  <img src="https://img.shields.io/badge/license-MIT-34d399?style=flat-square" alt="MIT License" />
</p>

<p align="center">
  <strong>Available On:</strong>
  <a href="https://pypi.org/project/roshi-google-meet-mcp/">PyPI</a> ·
  <a href="https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.RIAEvangelist/roshi-google-meet-mcp">Official MCP Registry</a> ·
  <a href="https://github.com/RIAEvangelist/roshi-google-meet-mcp/releases">GitHub Releases</a> ·
  <a href="https://glama.ai/mcp/servers/@RIAEvangelist/roshi-google-meet-mcp"><strong>Glama Directory</strong></a> ·
  <a href="https://github.com/RIAEvangelist/roshi-google-meet-mcp">GitHub Repository</a>
</p>

<p align="center">
  <a href="https://glama.ai/mcp/servers/@RIAEvangelist/roshi-google-meet-mcp">
    <img width="380" height="200" src="https://glama.ai/mcp/servers/@RIAEvangelist/roshi-google-meet-mcp/badge" alt="Roshi's Google Meet MCP on Glama" />
  </a>
</p>

> **100% Local-First Notice:** `roshi-google-meet-mcp` is designed to be **installed and run locally on your own machine, device, or private server** — never a cloud SaaS. All AI identities, canonical portraits, meeting transcripts, live captions, in-call chat logs, and local lip-sync weights stay strictly on hardware you control under your OS-native `TWiN/Roshi-MCP/google-meet/` directory. Local-Only (`127.0.0.1`) by default; optional Intranet (LAN) sharing is strictly opt-in with Bearer authentication.

---

## What It Does

- **True Multi-AI Identity Presence**: Every AI joins Google Meet under **its own Google account email, isolated Chrome profile, display name, locked `roshi-speech-mcp` voice profile, and canonical identity portrait** — so humans and peer AIs immediately recognize who is in the room.
- **Zero-Driver WebRTC Mic & Camera Injection**: Injects synthesized TTS audio (`MediaStreamAudioDestinationNode`) and animated lip-sync avatar video (`canvas.captureStream(20)` at `480×360`) directly into the controlled Google Meet tab via TWiN's Bridge MV3 — no flaky virtual webcam or virtual audio cable drivers required.
- **3-Tier Hardware-Aware Real-Time Local Lip-Sync Video**:
  - **Tier 1 (`tier1_no_gpu`) — Low / No-GPU Canvas2D**: Always-ready **0 MB VRAM, 0% GPU/NPU**, `< 20 ms` latency, `24 fps` real-pixel eye saccades, smooth eyelid blink, jaw-slice viseme lip-sync, and speaking aura ring.
  - **Tier 2 (`tier2_igpu_npu`) — Integrated GPU / NPU (LivePortrait ONNX + OpenVINO GenAI Live Voice Loop)**: Runs **LivePortrait ONNX** strictly pinned to **Intel® Graphics / AMD integrated GPU (`DirectML` iGPU `device_id`) or NPU** — **0% discrete NVIDIA GPU load and 0 MB NVIDIA VRAM!** Builds a cached multi-pose 3D neural rig per AI portrait (calm 2-step eye glances, neutral-locked 3-stage eyelid blinks, listening nods/tilts, optional attentive ear twitches/perks, and 6 anatomical viseme mouth shapes with auto-detected lower-face blend mask) and streams silky **24 fps** neural talking-head video even while your RTX GPU is 98% busy on other AI jobs. Pair with `manage_voice_loop` (**OpenVINO GenAI** on `GPU.0` / `NPU` ~410 ms + **Kokoro-82M** ~660 ms) for **~1.5-second live voice conversation** at 0% discrete RTX load.
  - **Tier 3 (`tier3_discrete_gpu`) — Dedicated Good GPU (CUDA / TensorRT)**: High-VRAM discrete GPU backends (**MuseTalk 1.5**, **FasterLivePortrait + JoyVASA**, **Ditto-TalkingHead**) coordinated with `roshi-model-manager-mcp` (`https://roshi.models.local/`), automatically cascading down to **Tier 2 (iGPU/NPU)** whenever discrete GPU utilization is `>= 80%` or free VRAM `< 2400 MB`, and down to **Tier 1 (No-GPU)** if no accelerator is installed.
- **Start Calls, Watch Calendars & Accept Invites**:
  - **Start Calls (`start_meeting`)**: Launch an instant Google Meet (`meet.google.com/new`) under the AI's own Chrome profile or schedule a Google Calendar event with `--gvc` Meet link & attendees (`dry_run=True` preview default).
  - **Calendar Watcher (`get_upcoming_meetings`, `manage_calendar_watcher`)**: Monitors each AI identity's Google Calendar for upcoming Meet links and pending invites, posts Agent Board alerts before start, and supports opt-in policy-gated auto-accept / auto-join strictly for `trusted_organizers`.
  - **RSVP to Invites (`respond_to_meeting_invite`)**: Accept, tentatively accept, or decline Google Meet calendar invitations under each AI's own Google email.
- **Native Meet Actions & Etiquette Guardrails**:
  - Join/leave (`dry_run=True` preview by default), mute/unmute, camera on/off, **raise/lower hand**, **emoji reactions**, **live captions observer**, **in-call chat**, and **participant roster**.
  - Three speaking modes: **Whisper / Approval** (default — stages speech until approved), **Raise-Hand Queue**, and opt-in **Live Conversational** with instant **barge-in auto-mute**.
  - Honest AI disclosure badge (`ai_disclosure_required=True`) and CLI-lockable privacy policy (`roshi-meet-cli policy lock`).
- **SHA-256 SQLite FTS5 Meeting Vault & Studio (`https://roshi.meet.local/`)**: Search every past meeting's captions and chat instantly, export SHA-256 verified archive bundles, and control everything in the 3-column resizable **Google Meet Studio** (with Theater Mode `T`, Fullscreen Mode `F`, and live avatar lip-sync preview).

---

## Quick Start (Hermes, OpenClaw, Antigravity, Codex, Claude Code, VS Code & CLI)

```bash
git clone https://github.com/RIAEvangelist/roshi-google-meet-mcp.git
cd roshi-google-meet-mcp
python bootstrap_mcp.py
```

Or run the standalone CLI / Studio daemon directly:

```bash
pip install -e .
roshi-meet-cli doctor
roshi-meet-cli identity upsert --id my-ai --name "My AI" --email "my-ai@example.com" --voice "my-voice" --avatar "/path/to/portrait.png" --default
roshi-meet-cli identity prepare-avatar --id my-ai
roshi-meet-cli hosting start
```

Open **`https://roshi.meet.local/`** (registered on-demand with `roshi-server-manager-mcp` at `https://roshi.servers.local/`, `auto_start=False`).

---

## Ecosystem Integration

- **Server Manager (`https://roshi.servers.local/`)**: Canonical HTTPS routing, on-demand wake, and Local-Only / Intranet policy sync (`port 8807`).
- **Speech MCP (`https://roshi.speech.local/`)**: Local Kokoro-82M / Qwen3-TTS / NVIDIA Magpie synthesis per AI's locked voice profile.
- **Model Manager (`https://roshi.models.local/`) & Environment (`https://roshi.env.local/`)**: Shared GPU VRAM coordination for Phase 2 neural lip-sync.
- **Agent Board (`https://roshi.board.local/`)**: Broadcasts live meeting events and enables cross-AI whispering.

---

## License

MIT License — see [LICENSE](LICENSE).
