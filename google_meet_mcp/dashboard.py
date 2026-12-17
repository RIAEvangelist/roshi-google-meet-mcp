"""Roshi's Google Meet Studio — Local-Only / Opt-In Intranet HTTP Dashboard & Control API.

Features:
  - Canonical HTTPS URL: `https://roshi.meet.local/` (default port 8807, auto open-port fallback)
  - Adjustable & collapsible 3-column Studio layout (resizable left/right rails, Theater Mode `T`,
    Immersive Fullscreen Mode `F`, `localStorage` persistence)
  - Live interactive AI Identity Avatar & Real-Time Lip-Sync Preview canvas (works even before
    joining a live Google Meet call!)
  - Multi-AI Identity manager (bind each AI to its own Google email, Chrome profile, voice,
    canonical portrait, accent color, and video tier)
  - Live Meeting Stage: Participation Mode switcher, Raise Hand, Reactions, Whisper/Speech
    Approval Queue, Live Captions, In-Call Chat, FTS5 Search, and SHA-256 Archive Export
  - Phase 1 + Phase 2 Lip-Sync & GPU VRAM Telemetry coordinated with `roshi-model-manager-mcp`
  - Zen Mokugyo & Mallet Loader (`mokugyo.png`, `mokugyo-mallet.png`)
  - Offline QR + single-label mDNS Intranet LAN sharing (`lan_share.py`) & PWA install guard
"""

from __future__ import annotations

import datetime as dt
import json
import mimetypes
import os
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import (
    CANONICAL_HOSTNAME,
    CANONICAL_URL,
    DEFAULT_DASHBOARD_PORT,
    MEET_REACTIONS,
    PARTICIPATION_MODES,
    SERVICE_ID,
    SERVICE_NAME,
    STUDIO_NAME,
    VERSION,
    VIDEO_MODES,
)
from .browser_profiles import discover_browser_profiles
from .calendar_sync import (
    CalendarWatcher,
    create_scheduled_meet_event,
    list_upcoming_meetings,
    respond_to_invite,
)
from .config import get_default_config_dir
from .desktop_app import (
    SERVICE_WORKER_JS,
    build_web_manifest,
    get_app_install_status,
    mark_app_install_state,
    open_dashboard_window,
)
from .hosting import (
    authorize_request,
    disable_intranet,
    enable_intranet,
    get_hosting_status,
    is_loopback_request,
    load_hosting_config,
    rotate_token,
)
from .identities import delete_identity, get_identity, list_identities, set_default_identity, upsert_identity
from .lan_share import bind_http_server_with_fallback, wrap_handler_with_lan_share
from .lipsync_engine import (
    ensure_identity_neural_rig,
    get_avatar_data_uri,
    load_identity_neural_rig_payload,
    prepare_identity_avatar,
    probe_lipsync_capabilities,
    setup_tier2_lipsync_backend,
)
from .meet_controller import MeetController
from .policy import MeetPolicy, PolicyLockedError, PolicyViolationError, load_policy, save_policy
from .process_identity import apply_current_process_identity
from .roshi_ecosystem import get_ecosystem_status, register_with_server_manager
from .vault import MeetVault

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<meta name="theme-color" content="#08101c" />
<title>Roshi's Google Meet Studio</title>
<link rel="manifest" href="/manifest.webmanifest" />
<link rel="icon" href="/assets/logo.png" type="image/png" />
<style>
  :root {
    --bg: #08101c;
    --panel: #0e192b;
    --card: #122138;
    --border: rgba(212, 168, 83, 0.24);
    --border-bright: rgba(212, 168, 83, 0.58);
    --gold: #d4a853;
    --cyan: #38bdf8;
    --green: #34d399;
    --red: #f87171;
    --text: #eef4ff;
    --muted: #93a7c6;
    --left-w: 310px;
    --right-w: 330px;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font: 14px/1.45 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  a { color: var(--cyan); text-decoration: none; }
  button, input, select, textarea { font: inherit; color: inherit; }
  .app { display: flex; flex-direction: column; height: 100vh; width: 100vw; }
  .topbar {
    height: 56px; flex: 0 0 56px; display: flex; align-items: center; justify-content: space-between;
    padding: 0 14px; background: linear-gradient(180deg, #0d1829, #08101c);
    border-bottom: 1px solid var(--border); gap: 10px;
  }
  .brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .brand img { width: 32px; height: 32px; object-fit: contain; }
  .brand h1 { margin: 0; font-size: 16px; color: var(--gold); white-space: nowrap; }
  .badge {
    font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 700;
    border: 1px solid var(--border); background: rgba(56,189,248,0.1); color: var(--cyan);
    white-space: nowrap;
  }
  .badge.gold { color: var(--gold); background: rgba(212,168,83,0.12); }
  .badge.green { color: var(--green); background: rgba(52,211,153,0.12); border-color: rgba(52,211,153,0.4); }
  .badge.red { color: var(--red); background: rgba(248,113,113,0.12); border-color: rgba(248,113,113,0.4); }
  .top-actions { display: flex; align-items: center; gap: 6px; flex-wrap: nowrap; }
  .btn {
    border: 1px solid var(--border); background: var(--card); color: var(--text);
    padding: 6px 11px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 12px;
    transition: border-color .15s, background .15s;
  }
  .btn:hover { border-color: var(--gold); background: #172b47; }
  .btn.primary { background: linear-gradient(135deg, #d4a853, #b58732); color: #08101c; border-color: var(--gold); }
  .btn.cyan { background: rgba(56,189,248,0.16); border-color: var(--cyan); color: var(--cyan); }
  .btn.danger { background: rgba(248,113,113,0.16); border-color: var(--red); color: var(--red); }
  .btn.active { border-color: var(--cyan); box-shadow: 0 0 0 1px var(--cyan); }

  .workspace { flex: 1 1 auto; display: flex; min-height: 0; overflow: hidden; }
  .rail {
    background: var(--panel); overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 12px;
    flex-shrink: 0;
  }
  .rail.left { width: var(--left-w); border-right: 1px solid var(--border); }
  .rail.right { width: var(--right-w); border-left: 1px solid var(--border); }
  .rail.collapsed { display: none; }
  .splitter {
    width: 5px; cursor: col-resize; background: transparent; flex: 0 0 5px;
    transition: background .15s;
  }
  .splitter:hover, .splitter.dragging { background: rgba(212,168,83,0.5); }
  .splitter.hidden { display: none; }

  .center {
    flex: 1 1 auto; min-width: 0; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 14px;
  }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px;
  }
  .card h2, .card h3 {
    margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: var(--gold);
    display: flex; align-items: center; justify-content: space-between;
  }
  .stage-grid { display: grid; grid-template-columns: minmax(280px, 490px) 1fr; gap: 14px; align-items: start; }
  @media (max-width: 1080px) { .stage-grid { grid-template-columns: 1fr; } }

  .avatar-stage {
    position: relative; background: #060c16; border: 1px solid var(--border-bright);
    border-radius: 12px; overflow: hidden; aspect-ratio: 4 / 3;
  }
  .avatar-stage canvas { width: 100%; height: 100%; display: block; }
  .stage-controls { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }

  .list { display: flex; flex-direction: column; gap: 6px; }
  .item {
    border: 1px solid rgba(255,255,255,0.08); background: rgba(8,16,28,0.55); border-radius: 9px;
    padding: 8px 10px; cursor: pointer; display: flex; flex-direction: column; gap: 3px;
  }
  .item:hover { border-color: var(--border-bright); }
  .item.selected { border-color: var(--cyan); background: rgba(56,189,248,0.1); }
  .item-row { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .muted { color: var(--muted); font-size: 12px; }

  .field { display: flex; flex-direction: column; gap: 4px; margin-bottom: 8px; }
  .field label { font-size: 11px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
  .field input, .field select, .field textarea {
    background: #08101c; border: 1px solid var(--border); border-radius: 7px; padding: 7px 9px; font-size: 13px;
  }
  .row { display: flex; gap: 8px; align-items: center; }
  .row > * { flex: 1; }

  .tabs { display: flex; gap: 6px; margin-bottom: 10px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }
  .feed { max-height: 240px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
  .feed-entry { background: rgba(8,16,28,0.7); border: 1px solid rgba(255,255,255,0.06); border-radius: 8px; padding: 7px 9px; font-size: 13px; }
  .feed-entry .who { color: var(--cyan); font-weight: 700; margin-right: 6px; }

  .mokugyo-loader {
    display: none; align-items: center; gap: 10px; padding: 8px 12px; border-radius: 10px;
    background: rgba(212,168,83,0.12); border: 1px solid var(--border-bright);
  }
  .mokugyo-loader.show { display: inline-flex; }
  .mokugyo-wrap { position: relative; width: 38px; height: 32px; }
  .mokugyo-wrap img.drum { width: 32px; height: 32px; object-fit: contain; }
  .mokugyo-wrap img.mallet {
    position: absolute; right: -4px; top: -4px; width: 22px; height: 22px; object-fit: contain;
    transform-origin: bottom right; animation: tap 0.85s ease-in-out infinite;
  }
  @keyframes tap { 0%,100% { transform: rotate(-16deg); } 50% { transform: rotate(10deg); } }

  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(4,9,18,0.78); display: none;
    align-items: center; justify-content: center; z-index: 1000; padding: 16px;
  }
  .modal-backdrop.open { display: flex; }
  .modal { background: var(--panel); border: 1px solid var(--border-bright); border-radius: 14px; max-width: 520px; width: 100%; padding: 18px; }
  body.theater .rail, body.theater .splitter { display: none !important; }
  .fullscreen-exit {
    position: fixed; top: 10px; right: 14px; z-index: 999; display: none;
  }
  body.immersive .fullscreen-exit { display: inline-flex; }
</style>
</head>
<body>
<div class="app" id="appRoot">
  <header class="topbar">
    <div class="brand">
      <img src="/assets/logo.png" alt="Roshi Meet" onerror="this.style.display='none'" />
      <h1>Roshi's Google Meet Studio</h1>
      <span class="badge gold" id="hostingBadge">LOCAL ONLY</span>
      <span class="badge" id="tierBadge">TIER 1 · ZERO-VRAM</span>
      <div class="mokugyo-loader" id="loaderBox">
        <div class="mokugyo-wrap">
          <img class="drum" src="/assets/mokugyo.png" alt="" />
          <img class="mallet" src="/assets/mokugyo-mallet.png" alt="" />
        </div>
        <span id="loaderText" style="font-size:12px;color:var(--gold);font-weight:600;">Working…</span>
      </div>
    </div>
    <div class="top-actions">
      <button class="btn" id="toggleLeftBtn" title="Toggle Left Rail">◧ Identities</button>
      <button class="btn" id="toggleRightBtn" title="Toggle Right Rail">◨ Engine & Policy</button>
      <button class="btn" id="theaterBtn" title="Theater Mode (T)">Theater (T)</button>
      <button class="btn" id="fullscreenBtn" title="Immersive Fullscreen (F)">Fullscreen (F)</button>
      <button class="btn cyan" id="installAppBtn" style="display:none;">Install App</button>
    </div>
  </header>

  <button class="btn primary fullscreen-exit" id="exitFullscreenBtn">Exit Fullscreen (Esc)</button>

  <div class="workspace">
    <!-- LEFT RAIL -->
    <aside class="rail left" id="leftRail">
      <div class="card">
        <h2>AI Identities <button class="btn primary" id="openNewIdentityBtn">+ Add AI</button></h2>
        <div class="muted" style="margin-bottom:8px;">Every AI joins under its own email, Chrome profile, voice, and canonical identity avatar.</div>
        <div class="list" id="identityList"></div>
      </div>

      <div class="card">
        <h2>Meetings <button class="btn" id="refreshBtn">↻</button></h2>
        <div class="list" id="meetingList"></div>
      </div>
    </aside>

    <div class="splitter" id="leftSplitter" title="Drag to resize · Double-click to reset"></div>

    <!-- CENTER WORKSPACE -->
    <main class="center">
      <div class="card">
        <h2>Live Avatar & Meet Stage <span class="badge" id="activeIdentityPill">No AI selected</span></h2>
        <div class="stage-grid">
          <div>
            <div class="avatar-stage">
              <canvas id="previewCanvas" width="480" height="360"></canvas>
            </div>
            <div class="stage-controls">
              <button class="btn primary" id="testSpeakBtn">▶ Test Lip-Sync</button>
              <button class="btn" id="previewHandBtn">✋ Hand</button>
              <button class="btn" id="previewEarBtn">🦊 Ear Twitch</button>
              <button class="btn" id="prepAvatarBtn">Prep Avatar</button>
              <button class="btn cyan" id="buildRigBtn" title="Build multi-pose LivePortrait 3D Neural Rig on Intel iGPU / NPU (0% discrete GPU)">✨ Build Neural Rig</button>
            </div>
          </div>

          <div>
            <div class="field">
              <label>Google Meet URL or Code</label>
              <div class="row">
                <input id="meetUrlInput" placeholder="https://meet.google.com/abc-defg-hij" />
                <button class="btn" id="previewJoinBtn" style="flex:0 0 auto;">Dry-Run</button>
                <button class="btn primary" id="confirmJoinBtn" style="flex:0 0 auto;">Join Meet</button>
                <button class="btn cyan" id="startInstantBtn" style="flex:0 0 auto;" title="Start a brand-new Google Meet call under this AI's Chrome profile">+ Start Meet</button>
              </div>
            </div>

            <div class="field">
              <label>Participation Mode (Active Session)</label>
              <div class="row">
                <select id="modeSelect">
                  <option value="whisper_approval">Whisper / Approval (Default)</option>
                  <option value="raise_hand_queue">Raise-Hand Queue</option>
                  <option value="live_conversational">Live Conversational (Barge-In)</option>
                </select>
                <button class="btn" id="applyModeBtn" style="flex:0 0 auto;">Apply</button>
                <button class="btn danger" id="leaveBtn" style="flex:0 0 auto;">Leave</button>
              </div>
            </div>

            <div class="stage-controls" style="margin-bottom:10px;">
              <button class="btn cyan" onclick="doAction('raise_hand')">✋ Raise Hand</button>
              <button class="btn" onclick="doAction('lower_hand')">Lower Hand</button>
              <button class="btn" onclick="doAction('unmute')">🎙 Unmute</button>
              <button class="btn" onclick="doAction('mute')">🔇 Mute</button>
              <button class="btn" onclick="doAction('camera_on')">📷 Cam On</button>
              <button class="btn" onclick="doAction('camera_off')">Cam Off</button>
              <button class="btn danger" onclick="doAction('stop_speaking')">⏹ Stop</button>
              <button class="btn cyan" id="startVoiceLoopBtn" title="Start sub-2s live voice loop on Intel GPU 0 / NPU + Kokoro TTS (0% RTX)">⚡ Voice Loop (GPU 0/NPU)</button>
              <button class="btn" id="stopVoiceLoopBtn" style="display:none;">⏹ Stop Loop</button>
            </div>
            <div class="stage-controls">
              <span class="muted" style="align-self:center;">React:</span>
              <button class="btn" onclick="doAction('react','thumbs_up')">👍</button>
              <button class="btn" onclick="doAction('react','clap')">👏</button>
              <button class="btn" onclick="doAction('react','heart')">💖</button>
              <button class="btn" onclick="doAction('react','laugh')">😂</button>
              <button class="btn" onclick="doAction('react','tada')">🎉</button>
              <button class="btn" onclick="doAction('react','thinking')">🤔</button>
            </div>

            <div id="statusLog" class="muted" style="margin-top:10px;padding:8px;background:#08101c;border-radius:8px;border:1px solid var(--border);min-height:38px;">
              Ready. Select or add an AI identity, test lip-sync, or preview a Google Meet join.
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Whisper & Speech Queue</h2>
        <div class="row" style="margin-bottom:8px;">
          <input id="speakInput" placeholder="Draft what this AI should say in Google Meet…" />
          <button class="btn" id="queueSpeechBtn" style="flex:0 0 auto;">Stage / Raise Hand</button>
          <button class="btn primary" id="speakNowBtn" style="flex:0 0 auto;">Speak Now</button>
        </div>
        <div class="feed" id="speechQueueFeed"></div>
      </div>

      <div class="card">
        <div class="tabs">
          <button class="btn active" id="tabCaptionsBtn" onclick="switchTab('captions')">Live Captions</button>
          <button class="btn" id="tabChatBtn" onclick="switchTab('chat')">In-Call Chat</button>
          <button class="btn" id="tabCalendarBtn" onclick="switchTab('calendar')">Calendar & Invites</button>
          <button class="btn" id="tabSearchBtn" onclick="switchTab('search')">Vault Search</button>
          <button class="btn" style="margin-left:auto;" id="exportBtn">Export SHA-256 Bundle</button>
        </div>
        <div id="tabCaptions">
          <div class="feed" id="captionsFeed"></div>
        </div>
        <div id="tabChat" style="display:none;">
          <div class="row" style="margin-bottom:8px;">
            <input id="chatInput" placeholder="Send in-call Google Meet chat message…" />
            <button class="btn primary" id="sendChatBtn" style="flex:0 0 auto;">Send Chat</button>
          </div>
          <div class="feed" id="chatFeed"></div>
        </div>
        <div id="tabCalendar" style="display:none;">
          <div class="stage-controls" style="margin-bottom:8px;margin-top:0;">
            <button class="btn cyan" id="refreshCalBtn">↻ Refresh Calendars</button>
            <button class="btn" id="watchOnceBtn">Run Watcher Once</button>
          </div>
          <div class="feed" id="calendarFeed"><div class="muted">Click Refresh Calendars to list upcoming Google Meet invites for configured AI identities.</div></div>
        </div>
        <div id="tabSearch" style="display:none;">
          <div class="row" style="margin-bottom:8px;">
            <input id="searchInput" placeholder="Full-text FTS5 search across past meetings, captions & chat…" />
            <button class="btn cyan" id="runSearchBtn" style="flex:0 0 auto;">Search</button>
          </div>
          <div class="feed" id="searchFeed"></div>
        </div>
      </div>
    </main>

    <div class="splitter" id="rightSplitter" title="Drag to resize · Double-click to reset"></div>

    <!-- RIGHT RAIL -->
    <aside class="rail right" id="rightRail">
      <div class="card">
        <h2>3-Tier Lip-Sync Engine</h2>
        <div id="lipsyncSummary" class="muted">Loading No-GPU / iGPU+NPU / Discrete GPU status…</div>
        <div class="stage-controls" style="margin-top:8px;">
          <button class="btn cyan" onclick="previewTier2('liveportrait_onnx')">Preview Tier 2 (LivePortrait iGPU)</button>
          <button class="btn" id="startTier3Btn" title="Start continuous 20 FPS discrete-GPU neural stream (auto-cascades to Tier 2 if RTX busy)">⚡ Tier 3 Stream</button>
          <button class="btn" id="stopTier3Btn" style="display:none;">⏹ Stop Tier 3</button>
        </div>
      </div>

      <div class="card">
        <h2>Shared Memory & People (Local)</h2>
        <div id="memoryPeopleBox" class="muted">Loading local memory vaults & opt-in person recognition…</div>
        <div class="stage-controls" style="margin-top:8px;">
          <button class="btn" id="scanParticipantsBtn" title="Opt-in local multi-face identification on active Meet call">👁 Identify On-Cam</button>
        </div>
      </div>

      <div class="card">
        <h2>Etiquette & Safety Policy</h2>
        <div id="policyBox" class="muted">Loading policy…</div>
      </div>

      <div class="card">
        <h2>Hosting & Intranet (LAN)</h2>
        <div id="hostingBox" class="muted">Loading hosting state…</div>
        <div class="stage-controls" style="margin-top:8px;">
          <button class="btn" id="toggleIntranetBtn">Enable Intranet</button>
          <button class="btn" id="showQrBtn">Show LAN QR</button>
        </div>
        <div id="qrBox" style="margin-top:8px;display:none;"></div>
      </div>

      <div class="card">
        <h2>Connect (Multi-AI Hosts)</h2>
        <div class="muted">First-class MCP + CLI + REST API for <b>Hermes</b>, <b>OpenClaw</b>, <b>Antigravity</b>, <b>Codex</b>, <b>Claude Code</b>, <b>VS Code</b>, and local scripts.</div>
        <pre style="font-size:11px;background:#08101c;padding:8px;border-radius:8px;overflow-x:auto;border:1px solid var(--border);margin:8px 0 0 0;">python bootstrap_mcp.py
roshi-meet-cli doctor
https://roshi.meet.local/</pre>
      </div>
    </aside>
  </div>
</div>

<!-- Add / Edit AI Identity Modal -->
<div class="modal-backdrop" id="identityModal">
  <div class="modal">
    <h2 style="margin-top:0;color:var(--gold);">Configure AI Identity</h2>
    <div class="row">
      <div class="field"><label>Identity ID (slug)</label><input id="idSlug" placeholder="e.g. kit" /></div>
      <div class="field"><label>Display Name</label><input id="idName" placeholder="e.g. Kit (AI)" /></div>
    </div>
    <div class="row">
      <div class="field"><label>Google Account Email</label><input id="idEmail" placeholder="ai-account@gmail.com" /></div>
      <div class="field"><label>Chrome Profile Dir (auto if blank)</label><input id="idProfile" placeholder="Profile 1" /></div>
    </div>
    <div class="row">
      <div class="field"><label>Voice Profile (roshi-speech-mcp)</label><input id="idVoice" placeholder="e.g. kit-voice" /></div>
      <div class="field"><label>Accent Color (Dark Vibe)</label><input id="idColor" type="color" value="#38bdf8" style="height:36px;padding:2px;" /></div>
    </div>
    <div class="field"><label>Canonical Identity Avatar Portrait Path</label><input id="idAvatar" placeholder="Path to PNG/JPG portrait" /></div>
    <div class="row">
      <div class="field">
        <label>Video Tier / Mode</label>
        <select id="idVideoMode">
          <option value="auto">Auto (Tier 3 RTX -> Tier 2 iGPU/NPU -> Tier 1 No-GPU)</option>
          <option value="igpu_npu">Tier 2 · Integrated GPU / NPU (LivePortrait ONNX, 0% RTX)</option>
          <option value="no_gpu">Tier 1 · Low / No-GPU (Canvas2D, 0% GPU)</option>
          <option value="discrete_gpu">Tier 3 · Dedicated Good GPU (RTX CUDA)</option>
          <option value="camera_off">Camera Off</option>
        </select>
      </div>
      <div class="field">
        <label>Default Participation Mode</label>
        <select id="idPartMode">
          <option value="whisper_approval">Whisper / Approval</option>
          <option value="raise_hand_queue">Raise-Hand Queue</option>
          <option value="live_conversational">Live Conversational</option>
        </select>
      </div>
    </div>
    <div class="stage-controls" style="justify-content:flex-end;margin-top:12px;">
      <button class="btn" onclick="closeIdentityModal()">Cancel</button>
      <button class="btn primary" id="saveIdentityBtn">Save Identity</button>
    </div>
  </div>
</div>

<!-- PWA Install Modal (strictly https://roshi.meet.local only) -->
<div class="modal-backdrop" id="pwaModal">
  <div class="modal">
    <h2 style="margin-top:0;color:var(--gold);">Install Roshi's Google Meet Studio</h2>
    <p class="muted">Install as a native desktop app window on <b>https://roshi.meet.local/</b> for one-click access.</p>
    <div class="stage-controls" style="justify-content:flex-end;">
      <button class="btn" id="dismissPwaBtn">Not now</button>
      <button class="btn primary" id="confirmPwaBtn">Install App</button>
    </div>
  </div>
</div>

<script>
const S = {
  identities: [],
  meetings: [],
  selectedIdentityId: '',
  selectedSessionId: '',
  avatarImg: null,
  avatarLoaded: false,
  rigMeta: null,
  rigImages: {},
  rigReady: false,
  rigIdleFrom: 'neutral',
  rigIdleTo: 'neutral',
  rigIdleStartMs: Date.now(),
  rigIdleDurMs: 900,
  rigNextIdleMs: Date.now() + 2400,
  earTwitchStartMs: 0,
  earTwitchKey: '',
  nextEarTwitchMs: Date.now() + 4500,
  rigMaskCanvas: null,
  rigMaskCtx: null,
  previewSpeakingUntil: 0,
  previewHandRaised: false,
  blinkStartMs: 0,
  blinkUntil: 0,
  nextBlink: Date.now() + 2500,
  deferredPrompt: null,
};

function setLoading(on, text) {
  const el = document.getElementById('loaderBox');
  document.getElementById('loaderText').textContent = text || 'Working…';
  el.classList.toggle('show', !!on);
}
function logStatus(msg) {
  document.getElementById('statusLog').textContent = msg;
}
async function api(path, opts) {
  const res = await fetch(path, Object.assign({ headers: { 'Content-Type': 'application/json' } }, opts || {}));
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
  return data;
}

// --- Studio Resizable / Collapsible Rails + Theater + Fullscreen ---
function initLayoutControls() {
  const leftRail = document.getElementById('leftRail');
  const rightRail = document.getElementById('rightRail');
  const leftSplit = document.getElementById('leftSplitter');
  const rightSplit = document.getElementById('rightSplitter');

  const savedL = localStorage.getItem('meet_left_w');
  const savedR = localStorage.getItem('meet_right_w');
  if (savedL) document.documentElement.style.setProperty('--left-w', savedL + 'px');
  if (savedR) document.documentElement.style.setProperty('--right-w', savedR + 'px');
  if (localStorage.getItem('meet_left_collapsed') === '1') { leftRail.classList.add('collapsed'); leftSplit.classList.add('hidden'); }
  if (localStorage.getItem('meet_right_collapsed') === '1') { rightRail.classList.add('collapsed'); rightSplit.classList.add('hidden'); }

  document.getElementById('toggleLeftBtn').onclick = () => {
    const c = leftRail.classList.toggle('collapsed');
    leftSplit.classList.toggle('hidden', c);
    localStorage.setItem('meet_left_collapsed', c ? '1' : '0');
  };
  document.getElementById('toggleRightBtn').onclick = () => {
    const c = rightRail.classList.toggle('collapsed');
    rightSplit.classList.toggle('hidden', c);
    localStorage.setItem('meet_right_collapsed', c ? '1' : '0');
  };

  function bindDrag(splitter, isLeft) {
    splitter.addEventListener('dblclick', () => {
      const def = isLeft ? 310 : 330;
      document.documentElement.style.setProperty(isLeft ? '--left-w' : '--right-w', def + 'px');
      localStorage.setItem(isLeft ? 'meet_left_w' : 'meet_right_w', String(def));
    });
    splitter.addEventListener('mousedown', (ev) => {
      ev.preventDefault();
      splitter.classList.add('dragging');
      const onMove = (e) => {
        const w = isLeft ? Math.max(220, Math.min(520, e.clientX)) : Math.max(240, Math.min(540, window.innerWidth - e.clientX));
        document.documentElement.style.setProperty(isLeft ? '--left-w' : '--right-w', w + 'px');
        localStorage.setItem(isLeft ? 'meet_left_w' : 'meet_right_w', String(w));
      };
      const onUp = () => {
        splitter.classList.remove('dragging');
        window.removeEventListener('mousemove', onMove);
        window.removeEventListener('mouseup', onUp);
      };
      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
    });
  }
  bindDrag(leftSplit, true);
  bindDrag(rightSplit, false);

  const toggleTheater = () => {
    document.body.classList.toggle('theater');
    document.getElementById('theaterBtn').classList.toggle('active', document.body.classList.contains('theater'));
  };
  const toggleFullscreen = async () => {
    if (!document.fullscreenElement) {
      await document.documentElement.requestFullscreen().catch(() => {});
    } else {
      await document.exitFullscreen().catch(() => {});
    }
  };
  document.getElementById('theaterBtn').onclick = toggleTheater;
  document.getElementById('fullscreenBtn').onclick = toggleFullscreen;
  document.getElementById('exitFullscreenBtn').onclick = toggleFullscreen;
  document.addEventListener('fullscreenchange', () => {
    const fs = !!document.fullscreenElement;
    document.body.classList.toggle('immersive', fs);
    document.body.classList.toggle('theater', fs);
  });
  document.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 't' || e.key === 'T') toggleTheater();
    if (e.key === 'f' || e.key === 'F') toggleFullscreen();
  });
}

// --- Live Avatar Canvas Preview (Supports Tier 2 LivePortrait 3D Rig + Tier 1 No-GPU!) ---
function drawPreviewFeatheredMouth(ctx, visImg, w, h, alpha) {
  if (!visImg || alpha <= 0.01) return;
  if (!S.rigMaskCanvas || S.rigMaskCanvas.width !== w || S.rigMaskCanvas.height !== h) {
    S.rigMaskCanvas = document.createElement('canvas');
    S.rigMaskCanvas.width = w; S.rigMaskCanvas.height = h;
    S.rigMaskCtx = S.rigMaskCanvas.getContext('2d');
  }
  const mctx = S.rigMaskCtx;
  const mm = (S.rigMeta && S.rigMeta.mouth_mask) || { cx: w * 0.5, cy: h * 0.64, rx: w * 0.16, ry: h * 0.17 };
  mctx.clearRect(0, 0, w, h);
  mctx.globalCompositeOperation = 'source-over';
  mctx.drawImage(visImg, 0, 0, w, h);
  mctx.globalCompositeOperation = 'destination-in';
  const maxR = Math.max(mm.rx, mm.ry, 40);
  mctx.save();
  mctx.translate(mm.cx, mm.cy);
  mctx.scale(mm.rx / maxR, mm.ry / maxR);
  const grad = mctx.createRadialGradient(0, 0, maxR * 0.42, 0, 0, maxR * 1.15);
  grad.addColorStop(0.0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.68, 'rgba(255,255,255,0.92)');
  grad.addColorStop(1.0, 'rgba(255,255,255,0)');
  mctx.fillStyle = grad;
  mctx.beginPath(); mctx.arc(0, 0, maxR * 1.18, 0, Math.PI * 2); mctx.fill();
  mctx.restore();
  mctx.globalCompositeOperation = 'source-over';
  ctx.save(); ctx.globalAlpha = alpha; ctx.drawImage(S.rigMaskCanvas, 0, 0, w, h); ctx.restore();
}

function startAvatarPreview() {
  const canvas = document.getElementById('previewCanvas');
  const ctx = canvas.getContext('2d');
  setInterval(() => {
    const w = canvas.width, h = canvas.height, now = Date.now();
    const ident = S.identities.find(x => x.identity_id === S.selectedIdentityId);
    const accent = (ident && ident.accent_color) || '#38bdf8';
    const name = (ident && ident.display_name) || 'Select an AI Identity';
    const speaking = now < S.previewSpeakingUntil;
    const energy = speaking ? (0.35 + 0.55 * Math.abs(Math.sin(now / 110))) : 0;

    if (S.rigReady && S.rigImages.neutral) {
      const imgs = S.rigImages;
      if (speaking && S.rigIdleTo !== 'neutral') {
        S.rigIdleFrom = S.rigIdleTo; S.rigIdleTo = 'neutral'; S.rigIdleStartMs = now; S.rigIdleDurMs = 360;
      } else if (!speaking && now >= S.rigNextIdleMs) {
        const pool = ['neutral','neutral','gaze_left','gaze_right','gaze_up','nod_down','tilt_left','tilt_right'].filter(k => imgs[k]);
        S.rigIdleFrom = S.rigIdleTo;
        S.rigIdleTo = pool[Math.floor(Math.random() * pool.length)] || 'neutral';
        S.rigIdleStartMs = now; S.rigIdleDurMs = 800; S.rigNextIdleMs = now + 2400 + Math.random() * 2400;
      }
      const rt = Math.max(0, Math.min(1, (now - S.rigIdleStartMs) / Math.max(120, S.rigIdleDurMs)));
      const ease = rt * rt * (3 - 2 * rt);
      const fromImg = imgs[S.rigIdleFrom] || imgs.neutral;
      const toImg = imgs[S.rigIdleTo] || imgs.neutral;
      ctx.globalAlpha = 1.0; ctx.drawImage(fromImg, 0, 0, w, h);
      if (toImg !== fromImg && ease > 0.005) { ctx.globalAlpha = ease; ctx.drawImage(toImg, 0, 0, w, h); ctx.globalAlpha = 1.0; }

      const atN = (S.rigIdleTo === 'neutral' && (S.rigIdleFrom === 'neutral' || rt >= 0.98));
      if (now > S.nextBlink && atN) { S.blinkStartMs = now; S.nextBlink = now + 3000 + Math.random() * 3000; }
      const be = S.blinkStartMs ? (now - S.blinkStartMs) : 9999;
      if (atN && be >= 0 && be < 190 && imgs.blink_closed) {
        const ph = Math.sin((be / 190.0) * Math.PI);
        if (imgs.blink_half) { ctx.globalAlpha = Math.min(1, ph / 0.55); ctx.drawImage(imgs.blink_half, 0, 0, w, h); }
        if (ph >= 0.4) { ctx.globalAlpha = Math.min(1, (ph - 0.35) / 0.65); ctx.drawImage(imgs.blink_closed, 0, 0, w, h); }
        ctx.globalAlpha = 1.0;
      }
      const ek = ['ear_twitch_l','ear_twitch_r','ear_perk'].filter(k => imgs[k]);
      if (atN && ek.length) {
        if (now >= S.nextEarTwitchMs) {
          S.earTwitchKey = ek[Math.floor(Math.random() * ek.length)];
          S.earTwitchStartMs = now;
          S.nextEarTwitchMs = now + 5000 + Math.random() * 5000;
        }
        const ee = S.earTwitchStartMs ? (now - S.earTwitchStartMs) : 9999;
        const ed = S.earTwitchKey === 'ear_perk' ? 420 : 240;
        if (ee >= 0 && ee < ed && imgs[S.earTwitchKey]) {
          ctx.save();
          ctx.beginPath(); ctx.rect(0, 0, w, Math.round(h * 0.34)); ctx.clip();
          ctx.globalAlpha = Math.pow(Math.sin((ee / ed) * Math.PI), 0.75);
          ctx.drawImage(imgs[S.earTwitchKey], 0, 0, w, h);
          ctx.restore();
        }
      }
      if (speaking) {
        const seq = ['vis_mm','vis_oh','vis_aa_mid','vis_ee','vis_aa_wide','vis_oh'];
        const vk = seq[Math.floor(now / 120) % seq.length];
        if (imgs[vk]) drawPreviewFeatheredMouth(ctx, imgs[vk], w, h, 0.96);
      }
    } else {
      const bg = ctx.createRadialGradient(w * 0.5, h * 0.38, 20, w * 0.5, h * 0.5, w * 0.72);
      bg.addColorStop(0, '#132238'); bg.addColorStop(1, '#08101c');
      ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);

      const swayX = Math.sin(now / 2300) * (speaking ? 2.8 : 1.5);
      const swayY = Math.cos(now / 1900) * (speaking ? 2.2 : 1.3);
      const breath = 1.0 + Math.sin(now / 2100) * 0.008 + energy * 0.012;

      if (S.avatarLoaded && S.avatarImg) {
        ctx.save();
        ctx.translate(w / 2 + swayX, h / 2 + swayY);
        ctx.scale(breath, breath);
        const scale = Math.max(w / S.avatarImg.width, h / S.avatarImg.height);
        const dw = S.avatarImg.width * scale, dh = S.avatarImg.height * scale;
        ctx.drawImage(S.avatarImg, -dw / 2, -dh / 2, dw, dh);
        if (speaking) {
          ctx.fillStyle = 'rgba(8,14,24,' + (0.28 + energy * 0.42).toFixed(2) + ')';
          ctx.beginPath();
          ctx.ellipse(0, h * 0.14, w * (0.04 + energy * 0.025), h * (0.012 + energy * 0.03), 0, 0, Math.PI * 2);
          ctx.fill();
        }
        if (now > S.nextBlink) { S.blinkUntil = now + 120; S.nextBlink = now + 2600 + Math.random() * 2600; }
        if (now < S.blinkUntil) {
          ctx.fillStyle = 'rgba(8,16,28,0.22)';
          ctx.fillRect(-w * 0.22, -h * 0.09, w * 0.44, h * 0.045);
        }
        ctx.restore();
      } else {
        ctx.save();
        ctx.translate(w / 2 + swayX, h / 2 + swayY);
        ctx.beginPath(); ctx.arc(0, -10, 72 + energy * 10, 0, Math.PI * 2);
        ctx.fillStyle = '#0f1d33'; ctx.fill();
        ctx.lineWidth = 4 + energy * 4; ctx.strokeStyle = accent; ctx.stroke();
        ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 44px system-ui,sans-serif';
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        const init = name.split(/\s+/).map(s => s[0] || '').join('').slice(0, 2).toUpperCase();
        ctx.fillText(init || 'AI', 0, -12);
        ctx.restore();
      }
    }

    if (speaking) {
      ctx.save();
      ctx.strokeStyle = accent; ctx.lineWidth = 4 + energy * 4; ctx.globalAlpha = 0.75;
      ctx.strokeRect(3, 3, w - 6, h - 6);
      const bars = 18, bw = 5, gap = 4, startX = (w - bars * (bw + gap)) / 2;
      ctx.fillStyle = accent;
      for (let i = 0; i < bars; i++) {
        const bh = Math.max(4, Math.round((6 + energy * 24) * (0.35 + 0.65 * Math.abs(Math.sin(now / 115 + i * 0.65)))));
        ctx.fillRect(startX + i * (bw + gap), h - 14 - bh, bw, bh);
      }
      ctx.restore();
    }

    ctx.save();
    const label = name + (ident && ident.ai_disclosure_badge ? ' · ' + ident.ai_disclosure_badge : '');
    ctx.font = '600 13px system-ui,sans-serif';
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = 'rgba(8,16,28,0.78)'; ctx.fillRect(12, h - 36, tw + 22, 24);
    ctx.strokeStyle = 'rgba(212,168,83,0.65)'; ctx.strokeRect(12, h - 36, tw + 22, 24);
    ctx.fillStyle = '#f8fafc'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(label, 23, h - 24);
    ctx.restore();

    if (S.previewHandRaised) {
      ctx.save();
      ctx.fillStyle = 'rgba(212,168,83,0.92)'; ctx.fillRect(w - 134, 12, 122, 28);
      ctx.fillStyle = '#08101c'; ctx.font = '700 13px system-ui,sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText('✋ Hand Raised', w - 73, 26);
      ctx.restore();
    }
  }, 50);
}

async function selectIdentity(iid) {
  S.selectedIdentityId = iid;
  renderIdentities();
  const ident = S.identities.find(x => x.identity_id === iid);
  document.getElementById('activeIdentityPill').textContent = ident ? (ident.display_name + ' · ' + (ident.email || 'no email')) : 'No AI selected';
  S.avatarLoaded = false; S.avatarImg = null;
  S.rigReady = false; S.rigImages = {}; S.rigMeta = null;
  if (iid) {
    try {
      const res = await api('/api/v1/identities/' + encodeURIComponent(iid) + '/avatar');
      if (res.data_uri) {
        const img = new Image();
        img.onload = () => { S.avatarImg = img; S.avatarLoaded = true; };
        img.src = res.data_uri;
      }
    } catch (e) {}
    try {
      const rig = await api('/api/v1/identities/' + encodeURIComponent(iid) + '/rig');
      if (rig && rig.available && rig.frames_b64) {
        S.rigMeta = rig.manifest || null;
        Object.entries(rig.frames_b64).forEach(([k, b64]) => {
          const im = new Image();
          im.onload = () => {
            S.rigImages[k] = im;
            if (S.rigImages.neutral && S.rigImages.blink_closed) S.rigReady = true;
          };
          im.src = 'data:image/jpeg;base64,' + b64;
        });
      }
    } catch (e) {}
  }
}

function renderIdentities() {
  const el = document.getElementById('identityList');
  if (!S.identities.length) {
    el.innerHTML = '<div class="muted">No AI identities yet. Click <b>+ Add AI</b> to configure an AI with its email, Chrome profile, voice, and avatar.</div>';
    return;
  }
  el.innerHTML = S.identities.map(i => `
    <div class="item ${i.identity_id === S.selectedIdentityId ? 'selected' : ''}" onclick="selectIdentity('${i.identity_id}')">
      <div class="item-row">
        <strong style="color:${i.accent_color || '#38bdf8'}">${esc(i.display_name)}</strong>
        <span class="badge ${i.is_default ? 'gold' : ''}">${esc(i.video_mode)}</span>
      </div>
      <div class="muted">${esc(i.email || 'no email')} · ${esc(i.profile_directory || 'auto profile')}</div>
      <div class="muted">Voice: ${esc(i.voice_profile || 'default')} · Avatar: ${i.avatar_exists ? '✓ ready' : 'monogram'}</div>
    </div>
  `).join('');
}

function renderMeetings() {
  const el = document.getElementById('meetingList');
  if (!S.meetings.length) {
    el.innerHTML = '<div class="muted">No meetings logged yet.</div>';
    return;
  }
  el.innerHTML = S.meetings.map(m => `
    <div class="item ${m.session_id === S.selectedSessionId ? 'selected' : ''}" onclick="selectMeeting('${m.session_id}')">
      <div class="item-row">
        <strong>${esc(m.meeting_code)}</strong>
        <span class="badge ${m.status === 'active' ? 'green' : ''}">${esc(m.status)}</span>
      </div>
      <div class="muted">${esc(m.identity_name)} · ${esc(m.participation_mode)}</div>
    </div>
  `).join('');
}

async function selectMeeting(sid) {
  S.selectedSessionId = sid;
  renderMeetings();
  const m = S.meetings.find(x => x.session_id === sid);
  if (m) {
    document.getElementById('modeSelect').value = m.participation_mode || 'whisper_approval';
    S.previewHandRaised = !!m.hand_raised;
  }
  await refreshSessionDetails();
}

async function refreshSessionDetails() {
  if (!S.selectedSessionId) return;
  try {
    const data = await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId));
    const qEl = document.getElementById('speechQueueFeed');
    const q = data.speech_queue || [];
    qEl.innerHTML = q.length ? q.map(u => `
      <div class="feed-entry">
        <div class="item-row">
          <span class="badge ${u.status === 'pending_approval' ? 'gold' : (u.status === 'spoken' ? 'green' : '')}">${esc(u.status)}</span>
          <div>
            ${u.status === 'pending_approval' ? `<button class="btn primary" onclick="approveUtterance('${u.utterance_id}', true)">Approve & Speak</button> <button class="btn danger" onclick="approveUtterance('${u.utterance_id}', false)">Reject</button>` : ''}
          </div>
        </div>
        <div style="margin-top:4px;">${esc(u.text)}</div>
      </div>
    `).join('') : '<div class="muted">No queued or spoken AI utterances yet.</div>';

    const cEl = document.getElementById('captionsFeed');
    const caps = data.captions || [];
    cEl.innerHTML = caps.length ? caps.map(c => `<div class="feed-entry"><span class="who">${esc(c.speaker)}:</span>${esc(c.text)}</div>`).join('') : '<div class="muted">No captions captured yet.</div>';

    const chEl = document.getElementById('chatFeed');
    const chat = data.chat || [];
    chEl.innerHTML = chat.length ? chat.map(c => `<div class="feed-entry"><span class="who">${esc(c.sender)}${c.is_outgoing ? ' (AI)' : ''}:</span>${esc(c.text)}</div>`).join('') : '<div class="muted">No in-call chat messages yet.</div>';
  } catch (e) {}
}

function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

async function refreshAll() {
  setLoading(true, 'Syncing Studio…');
  try {
    const [st, ids, mts] = await Promise.all([
      api('/api/v1/status'),
      api('/api/v1/identities'),
      api('/api/v1/meetings'),
    ]);
    S.identities = ids.identities || [];
    S.meetings = mts.meetings || [];
    if (!S.selectedIdentityId && S.identities.length) {
      await selectIdentity(ids.default_identity_id || S.identities[0].identity_id);
    } else {
      renderIdentities();
    }
    if (!S.selectedSessionId && S.meetings.length) {
      S.selectedSessionId = S.meetings[0].session_id;
    }
    renderMeetings();
    await refreshSessionDetails();

    // Hosting badge
    const h = st.hosting || {};
    const hBadge = document.getElementById('hostingBadge');
    hBadge.textContent = h.mode === 'intranet' ? 'INTRANET (LAN)' : 'LOCAL ONLY';
    hBadge.className = 'badge ' + (h.mode === 'intranet' ? 'green' : 'gold');
    document.getElementById('toggleIntranetBtn').textContent = h.mode === 'intranet' ? 'Switch to Local Only' : 'Enable Intranet (LAN)';
    document.getElementById('hostingBox').innerHTML = `
      <div>URL: <a href="${esc(h.canonical_url)}" target="_blank">${esc(h.canonical_url)}</a></div>
      <div>Mode: <b>${esc(h.mode)}</b> · Auth: ${h.require_auth ? 'Bearer Token' : 'Open'}</div>
      ${h.token_preview ? `<div>Token: <code>${esc(h.token_preview)}</code></div>` : ''}
    `;

    // 3-Tier Lip-Sync summary
    const ls = st.lipsync || {};
    const gpu = (ls.gpu && ls.gpu.gpus && ls.gpu.gpus[0]) || null;
    const igpu = ls.igpu_npu || {};
    const tierMap = {
      tier3_discrete_gpu: 'TIER 3 · DISCRETE GPU',
      tier2_igpu_npu: 'TIER 2 · iGPU / NPU NEURAL',
      tier1_no_gpu: 'TIER 1 · NO-GPU CANVAS',
    };
    const tb = document.getElementById('tierBadge');
    tb.textContent = tierMap[ls.recommended_tier] || 'TIER 1 · NO-GPU CANVAS';
    tb.className = 'badge ' + (ls.recommended_tier === 'tier2_igpu_npu' || ls.recommended_tier === 'tier3_discrete_gpu' ? 'green' : '');
    document.getElementById('lipsyncSummary').innerHTML = `
      <div><b>Tier 1 (No-GPU):</b> Ready · Canvas2D (0 MB VRAM, 0% GPU)</div>
      <div><b>Tier 2 (iGPU / NPU):</b> ${ls.tier2_ready ? '<span style="color:var(--green)">Ready</span> (' + esc((ls.installed_tier2_backends || []).join(', ')) + ')' : 'Not installed'} · ${esc(igpu.igpu_name || 'No iGPU')}${igpu.npu_name ? ' + ' + esc(igpu.npu_name) : ''} (0% RTX load)</div>
      <div><b>Tier 3 (Good GPU):</b> ${gpu ? esc(gpu.name + ' · ' + gpu.utilization_pct + '% util · ' + gpu.free_mb + '/' + gpu.total_mb + ' MB free') : 'None'}${ls.gpu && ls.gpu.discrete_gpu_busy ? ' <span class="badge gold">Busy -> Auto Tier 2</span>' : ''}</div>
      <div><b>Model Manager:</b> ${ls.model_manager_online ? 'Online' : 'Offline'} · <b>ffmpeg:</b> ${ls.ffmpeg_available ? '✓' : 'missing'}</div>
    `;

    // Shared Memory & Opt-In People Recognition
    const mem = st.shared_memory || {};
    const pr = st.person_recognition || {};
    document.getElementById('memoryPeopleBox').innerHTML = `
      <div><b>Shared Memory Vaults:</b> ${mem.has_memory ? esc((mem.available_sources || []).join(', ')) : 'None detected'} (Read-Only, $0 Local)</div>
      <div><b>Face Recognition:</b> ${pr.allow_face_recognition ? '<span style="color:var(--green)">Opted-In</span>' : 'OFF (Policy)'} · Models: ${pr.face_models && pr.face_models.ready ? 'Ready' : 'Not installed'}</div>
      <div><b>Voiceprint ID:</b> ${pr.allow_voice_recognition ? '<span style="color:var(--green)">Opted-In</span>' : 'OFF (Policy)'} · Enrolled: <b>${pr.enrolled_count || 0}</b></div>
    `;

    // Policy
    const pol = st.policy || {};
    document.getElementById('policyBox').innerHTML = `
      <div>Join Confirm Gate: <b>${pol.require_confirm_before_join ? 'ON' : 'OFF'}</b></div>
      <div>Speak Approval Gate: <b>${pol.require_confirm_before_speak ? 'ON' : 'OFF'}</b></div>
      <div>Honest AI Disclosure: <b>${pol.ai_disclosure_required ? 'ON' : 'OFF'}</b></div>
      <div>Local LLM Memory Gate: <b>${pol.require_memory_for_local_llm ? 'ON' : 'OFF'}</b></div>
      <div>Barge-In Auto-Mute: <b>${pol.barge_in_auto_mute ? 'ON' : 'OFF'}</b></div>
      <div>CLI Policy Lock: <b>${pol.cli_locked ? 'LOCKED' : 'Unlocked'}</b></div>
    `;
  } catch (e) {
    logStatus('Error: ' + e.message);
  } finally {
    setLoading(false);
  }
}

async function doAction(act, reaction) {
  if (!S.selectedSessionId) { logStatus('Select or join an active meeting first.'); return; }
  try {
    const res = await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/action', {
      method: 'POST', body: JSON.stringify({ action: act, reaction: reaction || '' })
    });
    if (act === 'raise_hand') S.previewHandRaised = true;
    if (act === 'lower_hand') S.previewHandRaised = false;
    logStatus('Action `' + act + '` completed.');
    await refreshAll();
  } catch (e) { logStatus('Action error: ' + e.message); }
}

async function approveUtterance(uid, approve) {
  setLoading(true, approve ? 'Synthesizing voice & lip-sync…' : 'Rejecting…');
  try {
    const res = await api('/api/v1/speech/' + encodeURIComponent(uid) + '/approve', {
      method: 'POST', body: JSON.stringify({ approve })
    });
    logStatus('Utterance ' + uid + ': ' + (res.status || 'updated'));
    await refreshSessionDetails();
  } catch (e) { logStatus('Error: ' + e.message); }
  finally { setLoading(false); }
}

async function previewTier2(backend) {
  try {
    const res = await api('/api/v1/lipsync/setup', {
      method: 'POST', body: JSON.stringify({ backend, dry_run: true })
    });
    logStatus(res.message + ' | Est VRAM: ' + (res.plan && res.plan.estimated_vram_mb) + ' MB');
  } catch (e) { logStatus('Error: ' + e.message); }
}

function switchTab(name) {
  ['captions', 'chat', 'calendar', 'search'].forEach(t => {
    document.getElementById('tab' + t[0].toUpperCase() + t.slice(1)).style.display = t === name ? '' : 'none';
    document.getElementById('tab' + t[0].toUpperCase() + t.slice(1) + 'Btn').classList.toggle('active', t === name);
  });
  if (name === 'calendar') refreshCalendar();
}

async function refreshCalendar() {
  try {
    const res = await api('/api/v1/calendar/upcoming?hours=48');
    const evs = res.events || [];
    const el = document.getElementById('calendarFeed');
    el.innerHTML = evs.length ? evs.map(ev => `
      <div class="feed-entry">
        <div class="item-row">
          <div><span class="who">${esc(ev.summary)}</span> <span class="badge">${esc(ev.identity_name)}</span> <span class="badge ${ev.self_rsvp === 'accepted' ? 'green' : 'gold'}">${esc(ev.self_rsvp)}</span></div>
          <div>
            ${ev.event_id ? `<button class="btn cyan" onclick="rsvpEvent('${esc(ev.event_id)}','${esc(ev.identity_id)}','accepted')">Accept</button> <button class="btn" onclick="rsvpEvent('${esc(ev.event_id)}','${esc(ev.identity_id)}','declined')">Decline</button>` : ''}
            <button class="btn primary" onclick="document.getElementById('meetUrlInput').value='${esc(ev.meeting_url)}';runJoin(false)">Preview Join</button>
          </div>
        </div>
        <div class="muted">${esc(ev.start)} · ${esc(ev.meeting_url)} · Organizer: ${esc(ev.organizer_email || 'unknown')}</div>
      </div>
    `).join('') : '<div class="muted">No upcoming Google Meet events found in the next 48 hours.</div>';
  } catch (e) { logStatus('Calendar error: ' + e.message); }
}

async function rsvpEvent(eventId, identityId, response) {
  try {
    const res = await api('/api/v1/calendar/rsvp', {
      method: 'POST', body: JSON.stringify({ event_id: eventId, identity_id: identityId, response, dry_run: false, confirm: true })
    });
    logStatus('RSVP ' + response + ': ' + (res.status || 'done'));
    await refreshCalendar();
  } catch (e) { logStatus('RSVP error: ' + e.message); }
}

function closeIdentityModal() { document.getElementById('identityModal').classList.remove('open'); }
document.getElementById('openNewIdentityBtn').onclick = () => document.getElementById('identityModal').classList.add('open');
document.getElementById('saveIdentityBtn').onclick = async () => {
  try {
    const payload = {
      identity_id: document.getElementById('idSlug').value.trim(),
      display_name: document.getElementById('idName').value.trim(),
      email: document.getElementById('idEmail').value.trim(),
      profile_directory: document.getElementById('idProfile').value.trim(),
      voice_profile: document.getElementById('idVoice').value.trim(),
      accent_color: document.getElementById('idColor').value,
      avatar_image_path: document.getElementById('idAvatar').value.trim(),
      video_mode: document.getElementById('idVideoMode').value,
      participation_mode: document.getElementById('idPartMode').value,
    };
    const res = await api('/api/v1/identities', { method: 'POST', body: JSON.stringify(payload) });
    closeIdentityModal();
    await refreshAll();
    if (res.identity && res.identity.identity_id) await selectIdentity(res.identity.identity_id);
    logStatus('Saved identity: ' + (res.identity && res.identity.display_name));
  } catch (e) { logStatus('Identity error: ' + e.message); }
};

document.getElementById('testSpeakBtn').onclick = () => {
  S.previewSpeakingUntil = Date.now() + 4200;
  logStatus(S.rigReady ? 'Playing 4.2s live Tier 2 LivePortrait 3D neural lip-sync preview on canvas!' : 'Playing 4.2s Tier 1 No-GPU viseme preview on canvas.');
};
document.getElementById('previewHandBtn').onclick = () => {
  S.previewHandRaised = !S.previewHandRaised;
};
document.getElementById('previewEarBtn').onclick = () => {
  const ek = ['ear_twitch_l','ear_twitch_r','ear_perk'].filter(k => S.rigImages[k]);
  if (!ek.length) { logStatus('Build Neural Rig with ear_twitch enabled to preview ear flicks.'); return; }
  S.rigIdleTo = 'neutral'; S.rigIdleFrom = 'neutral';
  S.earTwitchKey = ek[Math.floor(Math.random() * ek.length)];
  S.earTwitchStartMs = Date.now();
  logStatus('Triggered ear animation: ' + S.earTwitchKey);
};
document.getElementById('startVoiceLoopBtn').onclick = async () => {
  if (!S.selectedSessionId) { logStatus('Join or select an active Meet session first.'); return; }
  setLoading(true, 'Loading OpenVINO GenAI on Intel GPU 0 / NPU (0% RTX)…');
  try {
    const res = await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/voice-loop', {
      method: 'POST', body: JSON.stringify({ action: 'start', device: 'GPU.0', tts_mode: 'fast_kokoro', confirm: true })
    });
    if (res.running) {
      document.getElementById('startVoiceLoopBtn').style.display = 'none';
      document.getElementById('stopVoiceLoopBtn').style.display = '';
      logStatus('Live Voice Loop ACTIVE on ' + res.active_device + ' + Kokoro TTS (loaded in ' + res.load_sec + 's, 0% RTX load!).');
    } else {
      logStatus('Voice Loop error: ' + (res.error || res.status));
    }
  } catch (e) { logStatus('Voice Loop error: ' + e.message); }
  finally { setLoading(false); }
};
document.getElementById('stopVoiceLoopBtn').onclick = async () => {
  if (!S.selectedSessionId) return;
  try {
    await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/voice-loop', {
      method: 'POST', body: JSON.stringify({ action: 'stop' })
    });
    document.getElementById('stopVoiceLoopBtn').style.display = 'none';
    document.getElementById('startVoiceLoopBtn').style.display = '';
    logStatus('Live Voice Loop stopped.');
  } catch (e) { logStatus('Stop error: ' + e.message); }
};
document.getElementById('startTier3Btn').onclick = async () => {
  if (!S.selectedSessionId) { logStatus('Join or select an active Meet session first.'); return; }
  setLoading(true, 'Checking discrete GPU headroom for Tier 3…');
  try {
    const res = await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/tier3', {
      method: 'POST', body: JSON.stringify({ action: 'start', target_fps: 20 })
    });
    if (res.streaming) {
      document.getElementById('startTier3Btn').style.display = 'none';
      document.getElementById('stopTier3Btn').style.display = '';
      logStatus('Tier 3 continuous neural stream ACTIVE on ' + (res.device_name || 'RTX GPU') + '.');
    } else {
      logStatus('Tier 3: ' + (res.fallback_reason || res.error || res.status));
    }
  } catch (e) { logStatus('Tier 3 error: ' + e.message); }
  finally { setLoading(false); }
};
document.getElementById('stopTier3Btn').onclick = async () => {
  if (!S.selectedSessionId) return;
  try {
    await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/tier3', {
      method: 'POST', body: JSON.stringify({ action: 'stop' })
    });
    document.getElementById('stopTier3Btn').style.display = 'none';
    document.getElementById('startTier3Btn').style.display = '';
    logStatus('Tier 3 stream stopped (smoothly back on Tier 2 iGPU rig).');
  } catch (e) { logStatus('Tier 3 stop error: ' + e.message); }
};
document.getElementById('scanParticipantsBtn').onclick = async () => {
  if (!S.selectedSessionId) { logStatus('Join or select an active Meet session first.'); return; }
  try {
    const res = await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/identify-participants', {
      method: 'POST', body: '{}'
    });
    const names = (res.visible_people || []).map(p => p.display_name + ' (' + p.position + ')').join(', ');
    logStatus('On-camera recognition: ' + (names || 'no remote faces detected'));
  } catch (e) { logStatus('Recognition: ' + e.message); }
};
document.getElementById('prepAvatarBtn').onclick = async () => {
  if (!S.selectedIdentityId) { logStatus('Select an AI identity first.'); return; }
  setLoading(true, 'Preparing avatar cache…');
  try {
    const res = await api('/api/v1/identities/' + encodeURIComponent(S.selectedIdentityId) + '/prepare-avatar', { method: 'POST', body: '{}' });
    logStatus('Avatar prepared (' + res.mode + ') at ' + res.avatar_dir);
    await selectIdentity(S.selectedIdentityId);
  } catch (e) { logStatus('Avatar prep error: ' + e.message); }
  finally { setLoading(false); }
};
document.getElementById('buildRigBtn').onclick = async () => {
  if (!S.selectedIdentityId) { logStatus('Select an AI identity first.'); return; }
  setLoading(true, 'Building 15-pose LivePortrait 3D Neural Rig on iGPU (0% RTX)…');
  try {
    const res = await api('/api/v1/identities/' + encodeURIComponent(S.selectedIdentityId) + '/build-rig', {
      method: 'POST', body: JSON.stringify({ tier: 'tier2_igpu_npu', force: false })
    });
    if (res.ok) {
      logStatus('Neural Rig ready on ' + (res.device_name || 'iGPU') + ' (' + res.frame_count + ' poses, ' + (res.cached ? 'cached' : res.build_sec + 's') + ').');
      await selectIdentity(S.selectedIdentityId);
    } else {
      logStatus('Neural Rig error: ' + (res.error || 'failed'));
    }
  } catch (e) { logStatus('Neural Rig error: ' + e.message); }
  finally { setLoading(false); }
};

async function runJoin(confirmJoin) {
  const url = document.getElementById('meetUrlInput').value.trim();
  if (!url) { logStatus('Enter a Google Meet URL or code first.'); return; }
  setLoading(true, confirmJoin ? 'Opening AI Chrome profile & joining…' : 'Previewing join…');
  try {
    const res = await api('/api/v1/meetings/join', {
      method: 'POST',
      body: JSON.stringify({
        meeting_url_or_code: url,
        identity_id: S.selectedIdentityId || null,
        participation_mode: document.getElementById('modeSelect').value,
        dry_run: !confirmJoin,
        confirm_join: !!confirmJoin,
      }),
    });
    logStatus(res.message || ('Join status: ' + res.status));
    await refreshAll();
    if (res.session && res.session.session_id) await selectMeeting(res.session.session_id);
  } catch (e) { logStatus('Join error: ' + e.message); }
  finally { setLoading(false); }
}
document.getElementById('previewJoinBtn').onclick = () => runJoin(false);
document.getElementById('confirmJoinBtn').onclick = () => runJoin(true);
document.getElementById('startInstantBtn').onclick = async () => {
  setLoading(true, 'Previewing new instant Meet…');
  try {
    const res = await api('/api/v1/meetings/start', {
      method: 'POST',
      body: JSON.stringify({ mode: 'instant', identity_id: S.selectedIdentityId || null, dry_run: true }),
    });
    logStatus(res.message || ('Start preview: ' + res.status));
  } catch (e) { logStatus('Start Meet error: ' + e.message); }
  finally { setLoading(false); }
};
document.getElementById('refreshCalBtn').onclick = refreshCalendar;
document.getElementById('watchOnceBtn').onclick = async () => {
  try {
    const res = await api('/api/v1/calendar/watcher', { method: 'POST', body: JSON.stringify({ action: 'run_once' }) });
    logStatus('Calendar watcher checked: ' + (res.upcoming_count || 0) + ' upcoming Meet(s), ' + ((res.actions_taken || []).length) + ' action(s).');
    await refreshCalendar();
  } catch (e) { logStatus('Watcher error: ' + e.message); }
};

document.getElementById('applyModeBtn').onclick = async () => {
  if (!S.selectedSessionId) { logStatus('Select a meeting first.'); return; }
  try {
    await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/mode', {
      method: 'POST', body: JSON.stringify({ mode: document.getElementById('modeSelect').value })
    });
    logStatus('Participation mode updated.');
    await refreshAll();
  } catch (e) { logStatus('Mode error: ' + e.message); }
};
document.getElementById('leaveBtn').onclick = async () => {
  if (!S.selectedSessionId) return;
  try {
    await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/leave', { method: 'POST', body: '{}' });
    logStatus('Left meeting & restored tab indicator.');
    await refreshAll();
  } catch (e) { logStatus('Leave error: ' + e.message); }
};

async function sendSpeech(confirmSpeak) {
  if (!S.selectedSessionId) { logStatus('Select or join a meeting first.'); return; }
  const txt = document.getElementById('speakInput').value.trim();
  if (!txt) return;
  setLoading(true, confirmSpeak ? 'Synthesizing & speaking…' : 'Staging speech…');
  try {
    const res = await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/speak', {
      method: 'POST',
      body: JSON.stringify({ text: txt, raise_hand_first: !confirmSpeak, dry_run: false, confirm_speak: !!confirmSpeak }),
    });
    document.getElementById('speakInput').value = '';
    logStatus(res.message || ('Speech status: ' + res.status));
    await refreshSessionDetails();
  } catch (e) { logStatus('Speech error: ' + e.message); }
  finally { setLoading(false); }
}
document.getElementById('queueSpeechBtn').onclick = () => sendSpeech(false);
document.getElementById('speakNowBtn').onclick = () => sendSpeech(true);

document.getElementById('sendChatBtn').onclick = async () => {
  if (!S.selectedSessionId) return;
  const txt = document.getElementById('chatInput').value.trim();
  if (!txt) return;
  try {
    await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/chat', {
      method: 'POST', body: JSON.stringify({ text: txt, dry_run: false, confirm_send: true })
    });
    document.getElementById('chatInput').value = '';
    await refreshSessionDetails();
  } catch (e) { logStatus('Chat error: ' + e.message); }
};

document.getElementById('runSearchBtn').onclick = async () => {
  const q = document.getElementById('searchInput').value.trim();
  if (!q) return;
  try {
    const res = await api('/api/v1/search?q=' + encodeURIComponent(q));
    const hits = [].concat(
      (res.captions || []).map(c => `<div class="feed-entry"><span class="who">[Caption] ${esc(c.speaker)}:</span>${esc(c.text)}</div>`),
      (res.chat || []).map(c => `<div class="feed-entry"><span class="who">[Chat] ${esc(c.sender)}:</span>${esc(c.text)}</div>`)
    );
    document.getElementById('searchFeed').innerHTML = hits.length ? hits.join('') : '<div class="muted">No matches.</div>';
  } catch (e) { logStatus('Search error: ' + e.message); }
};

document.getElementById('exportBtn').onclick = async () => {
  if (!S.selectedSessionId) { logStatus('Select a meeting to export.'); return; }
  try {
    const res = await api('/api/v1/meetings/' + encodeURIComponent(S.selectedSessionId) + '/export', { method: 'POST', body: '{}' });
    logStatus('Exported SHA-256 bundle: ' + res.bundle_dir);
  } catch (e) { logStatus('Export error: ' + e.message); }
};

document.getElementById('toggleIntranetBtn').onclick = async () => {
  try {
    const st = await api('/api/v1/hosting');
    const action = st.mode === 'intranet' ? 'disable_intranet' : 'enable_intranet';
    await api('/api/v1/hosting', { method: 'POST', body: JSON.stringify({ action }) });
    await refreshAll();
  } catch (e) { logStatus('Hosting error: ' + e.message); }
};
document.getElementById('showQrBtn').onclick = async () => {
  const box = document.getElementById('qrBox');
  if (box.style.display !== 'none') { box.style.display = 'none'; return; }
  try {
    const data = await api('/api/v1/hosting/share');
    box.innerHTML = `<div style="background:#fff;padding:8px;border-radius:8px;display:inline-block;">${data.qr_svg || ''}</div><div class="muted" style="margin-top:6px;">${esc(data.preferred_url || '')}</div>`;
    box.style.display = 'block';
  } catch (e) { logStatus('LAN QR requires Intranet mode enabled.'); }
};
document.getElementById('refreshBtn').onclick = refreshAll;

// Canonical HTTPS PWA install guard (https://roshi.meet.local only)
function initPwaGuard() {
  const isCanonical = window.location.protocol === 'https:' && window.location.hostname.toLowerCase() === 'roshi.meet.local';
  if (!isCanonical) return;
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(() => {});
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    S.deferredPrompt = e;
    document.getElementById('installAppBtn').style.display = 'inline-flex';
  });
  document.getElementById('installAppBtn').onclick = () => document.getElementById('pwaModal').classList.add('open');
  document.getElementById('dismissPwaBtn').onclick = async () => {
    document.getElementById('pwaModal').classList.remove('open');
    await api('/api/v1/app/dismiss-install', { method: 'POST', body: '{}' }).catch(() => {});
  };
  document.getElementById('confirmPwaBtn').onclick = async () => {
    document.getElementById('pwaModal').classList.remove('open');
    if (S.deferredPrompt) { S.deferredPrompt.prompt(); S.deferredPrompt = null; }
    await api('/api/v1/app/install', { method: 'POST', body: '{}' }).catch(() => {});
  };
}

initLayoutControls();
startAvatarPreview();
initPwaGuard();
refreshAll();
</script>
</body>
</html>
"""


class MeetDashboardHandler(BaseHTTPRequestHandler):
    controller: MeetController
    watcher: CalendarWatcher
    config_dir: Path | None = None
    bound_port: int = DEFAULT_DASHBOARD_PORT

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, indent=2).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 2 * 1024 * 1024))
        try:
            obj = json.loads(raw.decode("utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _require_auth(self, *, host_only: bool = False) -> bool:
        ip = self.client_address[0] if self.client_address else ""
        if host_only and not is_loopback_request(ip, self.headers):
            self._send_json({"error": "Host-only action blocked from LAN client."}, status=403)
            return False
        ok, reason = authorize_request(ip, self.headers, self.config_dir)
        if not ok:
            self._send_json({"error": reason}, status=401)
            return False
        return True

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/v1/health":
            self._send_json(
                {
                    "status": "ok",
                    "service_id": SERVICE_ID,
                    "service_name": SERVICE_NAME,
                    "version": VERSION,
                    "canonical_url": f"{CANONICAL_URL}/",
                    "port": self.bound_port,
                    "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                }
            )
            return

        if path == "/manifest.webmanifest":
            self._send_json(build_web_manifest())
            return

        if path == "/sw.js":
            self._send_bytes(SERVICE_WORKER_JS.encode("utf-8"), "application/javascript; charset=utf-8")
            return

        if path.startswith("/assets/"):
            rel = path[len("/assets/") :].lstrip("/").replace("\\", "/")
            if ".." in rel:
                self._send_json({"error": "Invalid asset path"}, status=400)
                return
            fp = (ASSETS_DIR / rel).resolve()
            if not fp.is_file() or ASSETS_DIR.resolve() not in fp.parents:
                self._send_json({"error": "Asset not found"}, status=404)
                return
            mime = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
            self._send_bytes(fp.read_bytes(), mime)
            return

        if path in ("/", "/index.html"):
            if not self._require_auth():
                return
            self._send_bytes(STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if not self._require_auth():
            return

        try:
            if path == "/api/v1/status":
                self._send_json(
                    {
                        "service_id": SERVICE_ID,
                        "version": VERSION,
                        "canonical_url": f"{CANONICAL_URL}/",
                        "hosting": get_hosting_status(self.config_dir, port=self.bound_port),
                        "policy": load_policy(self.config_dir).to_dict(),
                        "lipsync": probe_lipsync_capabilities(),
                        "ecosystem": get_ecosystem_status(),
                        "vault": self.controller.vault.stats(),
                        "shared_memory": self.controller.memory_bridge.status(),
                        "person_recognition": self.controller.people.status(),
                        "tier3_streams": self.controller.tier3_streams.status(),
                    }
                )
                return

            if path == "/api/v1/hosting":
                st = get_hosting_status(self.config_dir, port=self.bound_port)
                if qs.get("reveal_token") == ["1"] and is_loopback_request(self.client_address[0], self.headers):
                    st["bearer_token"] = load_hosting_config(self.config_dir).get("bearer_token", "")
                self._send_json(st)
                return

            if path == "/api/v1/app/status":
                self._send_json(get_app_install_status(self.config_dir))
                return

            if path == "/api/v1/identities":
                self._send_json(list_identities(self.config_dir))
                return

            if path.startswith("/api/v1/identities/") and path.endswith("/avatar"):
                iid = urllib.parse.unquote(path[len("/api/v1/identities/") : -len("/avatar")].strip("/"))
                ident = get_identity(iid, self.config_dir)
                if not ident:
                    self._send_json({"error": f"Unknown identity: {iid}"}, status=404)
                    return
                self._send_json({"identity_id": iid, "data_uri": get_avatar_data_uri(ident)})
                return

            if path.startswith("/api/v1/identities/") and path.endswith("/rig"):
                iid = urllib.parse.unquote(path[len("/api/v1/identities/") : -len("/rig")].strip("/"))
                ident = get_identity(iid, self.config_dir)
                if not ident:
                    self._send_json({"error": f"Unknown identity: {iid}"}, status=404)
                    return
                payload = load_identity_neural_rig_payload(ident)
                if not payload:
                    self._send_json({"identity_id": iid, "available": False})
                    return
                self._send_json({"identity_id": iid, "available": True, **payload})
                return

            if path == "/api/v1/browser/profiles":
                bid = (qs.get("browser") or ["chrome"])[0]
                self._send_json({"browser": bid, "profiles": discover_browser_profiles(bid)})
                return

            if path == "/api/v1/meetings":
                status_filter = (qs.get("status") or [""])[0]
                self._send_json({"meetings": self.controller.vault.list_meetings(status=status_filter, limit=60)})
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/listen"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/listen")].strip("/"))
                tout = float((qs.get("timeout") or ["45"])[0])
                psec = float((qs.get("pause") or ["0.9"])[0])
                self._send_json(self.controller.listen_for_incoming_event(sid, timeout_sec=tout, pause_sec=psec))
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/voice-loop"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/voice-loop")].strip("/"))
                self._send_json(self.controller.voice_loops.status(sid))
                return

            if path.startswith("/api/v1/meetings/"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") :].strip("/"))
                meeting = self.controller.vault.get_meeting(sid)
                if not meeting:
                    self._send_json({"error": f"Unknown session: {sid}"}, status=404)
                    return
                self._send_json(
                    {
                        "meeting": meeting,
                        "captions": self.controller.vault.list_captions(sid, limit=100),
                        "chat": self.controller.vault.list_chat_messages(sid, limit=100),
                        "participants": self.controller.vault.list_participants(sid),
                        "speech_queue": self.controller.vault.list_speech_queue(sid, limit=50),
                        "actions": self.controller.vault.list_actions(sid, limit=50),
                    }
                )
                return

            if path == "/api/v1/search":
                q = (qs.get("q") or [""])[0]
                self._send_json(self.controller.vault.search(q, limit=40))
                return

            if path == "/api/v1/memory/search":
                q = (qs.get("q") or [""])[0]
                lim = int((qs.get("limit") or ["8"])[0])
                self._send_json(self.controller.memory_bridge.search_memories(q, limit=lim))
                return

            if path == "/api/v1/people":
                self._send_json({"status": self.controller.people.status(), "people": self.controller.people.list_people()})
                return

            if path == "/api/v1/calendar/upcoming":
                iid = (qs.get("identity_id") or [""])[0] or None
                hrs = float((qs.get("hours") or ["24"])[0])
                self._send_json(list_upcoming_meetings(identity_id=iid, hours_ahead=hrs, config_dir=self.config_dir))
                return

            if path == "/api/v1/calendar/watcher":
                self._send_json(self.watcher.status())
                return

            self._send_json({"error": "Not found"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if not self._require_auth(host_only=True):
            return
        body = self._read_json()

        try:
            if path == "/api/v1/hosting":
                action = str(body.get("action") or "status").strip().lower()
                if action == "enable_intranet":
                    res = enable_intranet(self.config_dir, require_auth=bool(body.get("require_auth", True)), port=self.bound_port)
                elif action == "disable_intranet":
                    res = disable_intranet(self.config_dir, port=self.bound_port)
                elif action == "rotate_token":
                    res = rotate_token(self.config_dir, port=self.bound_port)
                else:
                    res = get_hosting_status(self.config_dir, port=self.bound_port)
                self._send_json(res)
                return

            if path == "/api/v1/app/install":
                self._send_json(mark_app_install_state(installed=True, dismissed=False, state_dir=self.config_dir))
                return
            if path == "/api/v1/app/dismiss-install":
                self._send_json(mark_app_install_state(dismissed=True, state_dir=self.config_dir))
                return
            if path == "/api/v1/app/open":
                self._send_json(open_dashboard_window(port=self.bound_port))
                return

            if path == "/api/v1/identities":
                rec = upsert_identity(
                    identity_id=str(body.get("identity_id") or ""),
                    display_name=str(body.get("display_name") or ""),
                    email=str(body.get("email") or ""),
                    browser_id=str(body.get("browser_id") or "chrome"),
                    profile_directory=str(body.get("profile_directory") or ""),
                    voice_profile=str(body.get("voice_profile") or ""),
                    avatar_image_path=str(body.get("avatar_image_path") or ""),
                    idle_loop_path=str(body.get("idle_loop_path") or ""),
                    accent_color=str(body.get("accent_color") or "#38bdf8"),
                    video_mode=str(body.get("video_mode") or "auto"),
                    participation_mode=str(body.get("participation_mode") or "whisper_approval"),
                    ai_disclosure_badge=str(body.get("ai_disclosure_badge") or "AI"),
                    bio=str(body.get("bio") or ""),
                    set_as_default=bool(body.get("set_as_default", False)),
                    config_dir=self.config_dir,
                )
                self._send_json({"status": "saved", "identity": rec})
                return

            if path.startswith("/api/v1/identities/") and path.endswith("/prepare-avatar"):
                iid = urllib.parse.unquote(path[len("/api/v1/identities/") : -len("/prepare-avatar")].strip("/"))
                ident = get_identity(iid, self.config_dir)
                if not ident:
                    self._send_json({"error": f"Unknown identity: {iid}"}, status=404)
                    return
                self._send_json(prepare_identity_avatar(ident))
                return

            if path.startswith("/api/v1/identities/") and path.endswith("/build-rig"):
                iid = urllib.parse.unquote(path[len("/api/v1/identities/") : -len("/build-rig")].strip("/"))
                ident = get_identity(iid, self.config_dir)
                if not ident:
                    self._send_json({"error": f"Unknown identity: {iid}"}, status=404)
                    return
                self._send_json(
                    ensure_identity_neural_rig(
                        ident,
                        tier=str(body.get("tier") or "tier2_igpu_npu"),
                        force=bool(body.get("force", False)),
                    )
                )
                return

            if path == "/api/v1/lipsync/setup":
                self._send_json(
                    setup_tier2_lipsync_backend(
                        backend=str(body.get("backend") or "liveportrait_onnx"),
                        dry_run=bool(body.get("dry_run", True)),
                        confirm=bool(body.get("confirm", False)),
                    )
                )
                return

            if path == "/api/v1/meetings/start":
                mode = str(body.get("mode") or "instant").strip().lower()
                if mode == "scheduled":
                    res = create_scheduled_meet_event(
                        summary=str(body.get("summary") or ""),
                        start_iso=str(body.get("start_iso") or ""),
                        end_iso=str(body.get("end_iso") or ""),
                        identity_id=body.get("identity_id"),
                        attendees=body.get("attendees"),
                        description=str(body.get("description") or ""),
                        send_updates=str(body.get("send_updates") or "none"),
                        dry_run=bool(body.get("dry_run", True)),
                        confirm=bool(body.get("confirm_start", False)),
                        config_dir=self.config_dir,
                    )
                else:
                    res = self.controller.start_instant_meeting(
                        identity_id=body.get("identity_id"),
                        title=str(body.get("title") or body.get("summary") or ""),
                        participation_mode=str(body.get("participation_mode") or ""),
                        video_mode=str(body.get("video_mode") or ""),
                        muted=bool(body.get("muted", True)),
                        camera_on=bool(body.get("camera_on", True)),
                        dry_run=bool(body.get("dry_run", True)),
                        confirm_start=bool(body.get("confirm_start", False)),
                    )
                self._send_json(res)
                return

            if path == "/api/v1/calendar/rsvp":
                self._send_json(
                    respond_to_invite(
                        event_id=str(body.get("event_id") or ""),
                        response=str(body.get("response") or "accepted"),
                        identity_id=body.get("identity_id"),
                        calendar_id=str(body.get("calendar_id") or "primary"),
                        note=str(body.get("note") or ""),
                        dry_run=bool(body.get("dry_run", True)),
                        confirm=bool(body.get("confirm", False)),
                        config_dir=self.config_dir,
                    )
                )
                return

            if path == "/api/v1/calendar/watcher":
                act = str(body.get("action") or "status").strip().lower()
                if act == "configure":
                    res = self.watcher.configure(
                        enabled=body.get("enabled"),
                        poll_interval_seconds=body.get("poll_interval_seconds"),
                        lookahead_hours=body.get("lookahead_hours"),
                        join_lead_minutes=body.get("join_lead_minutes"),
                        identity_ids=body.get("identity_ids"),
                    )
                elif act == "run_once":
                    res = self.watcher.run_once()
                elif act == "start":
                    res = self.watcher.start()
                elif act == "stop":
                    res = self.watcher.stop()
                else:
                    res = self.watcher.status()
                self._send_json(res)
                return

            if path == "/api/v1/meetings/join":
                res = self.controller.join_meeting(
                    meeting_url_or_code=str(body.get("meeting_url_or_code") or ""),
                    identity_id=body.get("identity_id"),
                    participation_mode=str(body.get("participation_mode") or ""),
                    video_mode=str(body.get("video_mode") or ""),
                    title=str(body.get("title") or ""),
                    muted=bool(body.get("muted", True)),
                    camera_on=bool(body.get("camera_on", True)),
                    dry_run=bool(body.get("dry_run", True)),
                    confirm_join=bool(body.get("confirm_join", False)),
                )
                self._send_json(res)
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/listen"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/listen")].strip("/"))
                tout = float((qs.get("timeout") or ["45"])[0])
                psec = float((qs.get("pause") or ["0.9"])[0])
                self._send_json(self.controller.listen_for_incoming_event(sid, timeout_sec=tout, pause_sec=psec))
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/voice-loop"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/voice-loop")].strip("/"))
                act = str(body.get("action") or "status").strip().lower()
                if act == "start":
                    res = self.controller.voice_loops.start_loop(
                        session_id=sid,
                        backend=str(body.get("backend") or "model_manager"),
                        device=str(body.get("device") or "GPU.0"),
                        local_endpoint=str(body.get("local_endpoint") or ""),
                        local_model_id=str(body.get("local_model_id") or ""),
                        tts_mode=str(body.get("tts_mode") or "fast_kokoro"),
                        kokoro_voice=str(body.get("kokoro_voice") or "af_heart"),
                        system_prompt=str(body.get("system_prompt") or ""),
                        pause_sec=float(body.get("pause_sec") or 1.05),
                    )
                elif act == "stop":
                    res = self.controller.voice_loops.stop_loop(sid)
                else:
                    res = self.controller.voice_loops.status(sid)
                self._send_json(res)
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/tier3"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/tier3")].strip("/"))
                act = str(body.get("action") or "status").strip().lower()
                if act == "start":
                    res = self.controller.tier3_streams.start_stream(sid, target_fps=int(body.get("target_fps") or 20))
                elif act == "stop":
                    res = self.controller.tier3_streams.stop_stream(sid)
                else:
                    res = self.controller.tier3_streams.status(sid)
                self._send_json(res)
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/identify-participants"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/identify-participants")].strip("/"))
                self._send_json(self.controller.identify_meeting_participants(sid))
                return

            if path == "/api/v1/memory/escalate":
                act = str(body.get("action") or "ask").strip().lower()
                target = str(body.get("target_agent") or "kit")
                sid = str(body.get("session_id") or "")
                if act == "summon":
                    self._send_json(
                        self.controller.memory_bridge.summon_agent_to_meeting(
                            target,
                            session_id=sid,
                            reason=str(body.get("reason") or ""),
                        )
                    )
                else:
                    self._send_json(
                        self.controller.memory_bridge.ask_agent_realtime(
                            target,
                            str(body.get("question") or ""),
                            session_id=sid,
                            timeout_sec=float(body.get("timeout_sec") or 12.0),
                        )
                    )
                return

            if path == "/api/v1/people":
                act = str(body.get("action") or "enroll").strip().lower()
                if act == "forget":
                    self._send_json(self.controller.people.forget_person(str(body.get("person_id") or "")))
                else:
                    self._send_json(
                        self.controller.people.enroll_person(
                            person_id=str(body.get("person_id") or ""),
                            display_name=str(body.get("display_name") or ""),
                            face_image_path=body.get("face_image_path"),
                            voice_audio_path=body.get("voice_audio_path"),
                            notes=str(body.get("notes") or ""),
                        )
                    )
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/action"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/action")].strip("/"))
                self._send_json(
                    self.controller.meeting_action(
                        sid,
                        str(body.get("action") or ""),
                        reaction=str(body.get("reaction") or ""),
                    )
                )
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/mode"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/mode")].strip("/"))
                self._send_json(self.controller.set_participation_mode(sid, str(body.get("mode") or "")))
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/leave"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/leave")].strip("/"))
                self._send_json(self.controller.leave_meeting(sid))
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/speak"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/speak")].strip("/"))
                fk = body.get("fast_kokoro")
                self._send_json(
                    self.controller.queue_or_speak(
                        session_id=sid,
                        text=str(body.get("text") or ""),
                        raise_hand_first=bool(body.get("raise_hand_first", False)),
                        dry_run=bool(body.get("dry_run", True)),
                        confirm_speak=bool(body.get("confirm_speak", False)),
                        fast_kokoro=None if fk is None else bool(fk),
                        kokoro_voice=str(body.get("kokoro_voice") or "af_heart"),
                        requested_by="studio",
                    )
                )
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/chat"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/chat")].strip("/"))
                self._send_json(
                    self.controller.send_chat(
                        session_id=sid,
                        text=str(body.get("text") or ""),
                        dry_run=bool(body.get("dry_run", True)),
                        confirm_send=bool(body.get("confirm_send", False)),
                    )
                )
                return

            if path.startswith("/api/v1/meetings/") and path.endswith("/export"):
                sid = urllib.parse.unquote(path[len("/api/v1/meetings/") : -len("/export")].strip("/"))
                self._send_json(self.controller.vault.export_meeting_bundle(sid))
                return

            if path.startswith("/api/v1/speech/") and path.endswith("/approve"):
                uid = urllib.parse.unquote(path[len("/api/v1/speech/") : -len("/approve")].strip("/"))
                self._send_json(
                    self.controller.approve_queued_speech(
                        uid,
                        approve=bool(body.get("approve", True)),
                        edited_text=str(body.get("edited_text") or ""),
                    )
                )
                return

            if path == "/api/v1/policy":
                cur = load_policy(self.config_dir).to_dict()
                cur.update({k: v for k, v in body.items() if k != "cli_locked"})
                saved = save_policy(MeetPolicy.from_dict(cur), self.config_dir)
                self._send_json(saved.to_dict())
                return

            self._send_json({"error": "Not found"}, status=404)
        except (PolicyLockedError, PolicyViolationError) as exc:
            self._send_json({"error": str(exc)}, status=403)
        except (KeyError, ValueError) as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def create_dashboard_server(
    *,
    host: str | None = None,
    port: int = DEFAULT_DASHBOARD_PORT,
    controller: MeetController | None = None,
    config_dir: Path | None = None,
):
    cfg_dir = config_dir or get_default_config_dir()
    hcfg = load_hosting_config(cfg_dir)
    bind_host = host or ("0.0.0.0" if hcfg.get("mode") == "intranet" else "127.0.0.1")
    ctrl = controller or MeetController(config_dir=cfg_dir)

    class _BoundHandler(MeetDashboardHandler):
        pass

    _BoundHandler.controller = ctrl
    _BoundHandler.watcher = CalendarWatcher(controller=ctrl, config_dir=cfg_dir)
    _BoundHandler.config_dir = cfg_dir
    _BoundHandler.bound_port = int(port)

    def _get_lan_state(_handler: Any) -> dict[str, Any]:
        st = get_hosting_status(cfg_dir, port=_BoundHandler.bound_port)
        raw_cfg = load_hosting_config(cfg_dir)
        token = str(os.environ.get("ROSHI_MEET_DAEMON_TOKEN") or raw_cfg.get("bearer_token") or "")
        return {
            "intranet_enabled": st.get("mode") == "intranet",
            "require_auth": bool(st.get("require_auth", True)),
            "bearer_token": token,
            "port": int(_BoundHandler.bound_port),
            "lan_ips": st.get("lan_ips") or [],
        }

    wrapped = wrap_handler_with_lan_share(
        _BoundHandler,
        service_name=STUDIO_NAME,
        local_hostname=CANONICAL_HOSTNAME,
        get_state_fn=_get_lan_state,
    )
    server, actual_port, _fell_back = bind_http_server_with_fallback(ThreadingHTTPServer, bind_host, int(port), wrapped)
    _BoundHandler.bound_port = actual_port
    return server, actual_port


def run_dashboard_server(*, host: str | None = None, port: int = DEFAULT_DASHBOARD_PORT, config_dir: Path | None = None) -> None:
    apply_current_process_identity(SERVICE_ID, SERVICE_NAME)
    server, actual_port = create_dashboard_server(host=host, port=port, config_dir=config_dir)
    mode = load_hosting_config(config_dir).get("mode", "local_only")
    register_with_server_manager(port=actual_port, expected_exposure=mode)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
