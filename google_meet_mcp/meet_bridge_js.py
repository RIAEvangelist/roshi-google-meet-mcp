"""Browser-Side WebRTC Media Injector, Tier 1/2 Avatar Canvas Renderer & Live Meet Controller JS.

Injected into the controlled `https://meet.google.com/...` tab (via TWiN's Bridge MV3 or Live CDP):
  1. Wraps `navigator.mediaDevices.getUserMedia` BEFORE joining so Google Meet natively uses:
       - Virtual Camera (`canvas.captureStream(20)` at 480x360) driven by:
           * Tier 1: Zero-VRAM live portrait renderer with audio-reactive viseme mouth animation,
             natural blinking, gentle breathing sway, speaking aura ring, hand-raised badge, and
             optional honest AI identity pill.
           * Tier 2: Real-time streaming neural lip-sync JPEG/WebP frames pushed from the local
             Roshi Meet daemon (MuseTalk / FasterLivePortrait / Ditto / Wav2Lip-ONNX).
       - Virtual Microphone (`AudioContext.createMediaStreamDestination()`) fed directly from
         synthesized `roshi-speech-mcp` WAV/MP3 audio clips decoded cleanly in-page and routed
         simultaneously to Meet's WebRTC uplink + live `AnalyserNode` for locked lip-sync.
  2. Live Captions MutationObserver + Active Speaker / Barge-In Detector.
  3. Clean Meet UI actions: Join/Leave, Mute/Unmute, Camera On/Off, Raise/Lower Hand,
     Emoji Reactions, In-Call Chat (read & send), and Participant Roster.
  4. Roshi "Under Agent Control" Shadow DOM luminous gold/cyan perimeter frame, floating badge,
     and reversible tab title/theme-color indicator (per `roshi-google-web-signin.md` Rule 6).
"""

from __future__ import annotations

import json
from typing import Any

MEET_BRIDGE_BOOTSTRAP_JS = r"""
(function(cfg) {
  if (window.__roshiMeetBridge && window.__roshiMeetBridge.version === '0.2.2') {
    window.__roshiMeetBridge.updateConfig(cfg);
    return { installed: true, reused: true, sessionId: window.__roshiMeetBridge.cfg.sessionId };
  }

  const state = {
    cfg: Object.assign({
      sessionId: '',
      identityId: 'ai',
      displayName: 'AI Participant',
      aiBadge: 'AI',
      accentColor: '#38bdf8',
      avatarDataUri: '',
      width: 480,
      height: 360,
      fps: 20,
      aiDisclosure: true,
      canvasTextBadges: false,
      bargeInAutoMute: true,
      participationMode: 'whisper_approval',
      faceAnchors: null,
    }, cfg || {}),
    handRaised: false,
    speaking: false,
    thinking: false,
    muted: true,
    cameraOn: true,
    tier: 'tier1_portrait_viseme',
    captions: [],
    seenCaptionKeys: new Set(),
    activeExternalSpeakers: [],
    bargeInCount: 0,
    audioCtx: null,
    audioDest: null,
    analyser: null,
    freqData: null,
    currentSource: null,
    visemeTimeline: null,
    speechStartMs: 0,
    externalFrameImg: null,
    externalFrameUntilMs: 0,
    canvas: null,
    ctx: null,
    avatarImg: null,
    avatarLoaded: false,
    rafId: 0,
    gazeX: 0,
    gazeY: 0,
    targetGazeX: 0,
    targetGazeY: 0,
    nextSaccadeMs: Date.now() + 1800,
    blinkStartMs: 0,
    nextBlinkMs: Date.now() + 3000,
    origTitle: document.title,
    origGetUserMedia: null,
    overlayHost: null,
  };

  function ensureCanvas() {
    if (state.canvas) return state.canvas;
    const c = document.createElement('canvas');
    c.width = state.cfg.width || 480;
    c.height = state.cfg.height || 360;
    state.canvas = c;
    state.ctx = c.getContext('2d');
    loadAvatarImage(state.cfg.avatarDataUri);
    startRenderLoop();
    return c;
  }

  function loadAvatarImage(dataUri) {
    state.avatarLoaded = false;
    state.avatarImg = null;
    if (!dataUri) return;
    const img = new Image();
    img.onload = () => { state.avatarImg = img; state.avatarLoaded = true; };
    img.src = dataUri;
  }

  function ensureAudioGraph() {
    if (state.audioCtx) return state.audioCtx;
    const AC = window.AudioContext || window.webkitAudioContext;
    const ctx = new AC();
    const dest = ctx.createMediaStreamDestination();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.6;
    // Keep silent carrier active so Chrome WebRTC mic stream stays live
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    gain.gain.value = 0.00001;
    osc.connect(gain);
    gain.connect(dest);
    osc.start();
    state.audioCtx = ctx;
    state.audioDest = dest;
    state.analyser = analyser;
    state.freqData = new Uint8Array(analyser.frequencyBinCount);
    return ctx;
  }

  function currentMouthLevel(nowMs) {
    if (!state.speaking) return { open: 0, wide: 0.25, energy: 0 };
    if (state.visemeTimeline && state.visemeTimeline.frames && state.visemeTimeline.frames.length) {
      const elapsedSec = Math.max(0, (nowMs - state.speechStartMs) / 1000.0);
      const fps = state.visemeTimeline.fps || 20;
      const idx = Math.min(state.visemeTimeline.frames.length - 1, Math.floor(elapsedSec * fps));
      const f = state.visemeTimeline.frames[idx];
      if (f) return { open: f.open || 0, wide: f.wide || 0.35, energy: f.energy || 0 };
    }
    if (state.analyser && state.freqData) {
      state.analyser.getByteFrequencyData(state.freqData);
      let sum = 0;
      for (let i = 2; i < 36 && i < state.freqData.length; i++) sum += state.freqData[i];
      const norm = Math.min(1.0, (sum / 34) / 145.0);
      return { open: norm < 0.07 ? 0 : norm, wide: 0.35 + norm * 0.4, energy: norm };
    }
    const wave = 0.25 + 0.35 * Math.abs(Math.sin(nowMs / 95));
    return { open: wave, wide: 0.45, energy: wave };
  }

  function renderFrame() {
    const ctx = state.ctx;
    const w = state.canvas.width;
    const h = state.canvas.height;
    const now = Date.now();

    // If Tier 2 neural lip-sync pushed a live frame recently, draw it directly
    if (state.externalFrameImg && now <= state.externalFrameUntilMs) {
      ctx.drawImage(state.externalFrameImg, 0, 0, w, h);
    } else {
      // Background dark sanctuary gradient
      const bg = ctx.createRadialGradient(w * 0.5, h * 0.38, 20, w * 0.5, h * 0.5, w * 0.72);
      bg.addColorStop(0, '#132238');
      bg.addColorStop(1, '#08101c');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const level = currentMouthLevel(now);
      const swayX = Math.sin(now / 2400) * (state.speaking ? 2.8 : 1.6);
      const swayY = Math.cos(now / 1900) * (state.speaking ? 2.4 : 1.4);
      const breath = 1.0 + Math.sin(now / 2100) * 0.008 + level.energy * 0.012;

      if (state.avatarLoaded && state.avatarImg) {
        // Real-pixel eye saccades + smooth eyelid blink + jaw-slice anatomical lip-sync
        if (now >= state.nextSaccadeMs) {
          if (Math.random() < 0.5) {
            state.targetGazeX = 0; state.targetGazeY = 0;
          } else {
            state.targetGazeX = (Math.random() < 0.5 ? -1 : 1) * (1.8 + Math.random() * 1.8);
            state.targetGazeY = (Math.random() - 0.5) * 1.4;
          }
          state.nextSaccadeMs = now + 2000 + Math.floor(Math.random() * 2600);
        }
        state.gazeX += (state.targetGazeX - state.gazeX) * 0.25;
        state.gazeY += (state.targetGazeY - state.gazeY) * 0.25;

        let blinkAmt = 0;
        if (now >= state.nextBlinkMs) {
          state.blinkStartMs = now;
          state.nextBlinkMs = now + 3400 + Math.floor(Math.random() * 3200);
        }
        if (state.blinkStartMs && now - state.blinkStartMs < 185) {
          blinkAmt = Math.sin(((now - state.blinkStartMs) / 185.0) * Math.PI);
        }

        const anchors = state.cfg.faceAnchors || {};
        const img = state.avatarImg;
        const scale = Math.max(w / img.width, h / img.height);
        const dw = img.width * scale;
        const dh = img.height * scale;
        const ox = (w - dw) / 2;
        const oy = (h - dh) / 2;

        ctx.save();
        ctx.translate(w / 2 + swayX, h / 2 + swayY - (state.speaking ? level.open * 1.6 : 0));
        ctx.scale(breath, breath);
        ctx.translate(-w / 2, -h / 2);
        ctx.drawImage(img, ox, oy, dw, dh);

        // Shift real painted eye pixels + smooth curved eyelid blink when faceAnchors eyes are configured
        const eyes = anchors.eyes || [
          { cx: w * 0.43, cy: h * 0.42, rx: w * 0.032, ry: h * 0.022 },
          { cx: w * 0.57, cy: h * 0.42, rx: w * 0.032, ry: h * 0.022 },
        ];
        const lidColor = anchors.lidColor || '#cfc9ba';
        eyes.forEach((eye, idx) => {
          const factor = idx === 1 ? 0.88 : 1.0;
          const gx = state.gazeX * factor;
          const gy = state.gazeY * factor;
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(eye.cx - eye.rx, eye.cy);
          ctx.quadraticCurveTo(eye.cx, eye.cy - eye.ry * 1.42, eye.cx + eye.rx, eye.cy);
          ctx.quadraticCurveTo(eye.cx, eye.cy + eye.ry * 1.22, eye.cx - eye.rx, eye.cy);
          ctx.closePath();
          ctx.clip();
          if (Math.abs(gx) > 0.05 || Math.abs(gy) > 0.05) {
            ctx.fillStyle = '#18242e';
            ctx.fillRect(eye.cx - eye.rx - 2, eye.cy - eye.ry - 2, eye.rx * 2 + 4, eye.ry * 2 + 4);
            const pad = 4;
            const sx = (eye.cx - eye.rx - pad - ox) / scale;
            const sy = (eye.cy - eye.ry - pad - oy) / scale;
            const sw = ((eye.rx + pad) * 2) / scale;
            const sh = ((eye.ry + pad) * 2) / scale;
            ctx.drawImage(img, sx, sy, sw, sh, eye.cx - eye.rx - pad + gx, eye.cy - eye.ry - pad + gy, (eye.rx + pad) * 2, (eye.ry + pad) * 2);
          }
          if (blinkAmt > 0.02) {
            const topY = eye.cy - eye.ry * 1.45;
            const lidBottom = topY + blinkAmt * (eye.ry * 2.8);
            const lidGrad = ctx.createLinearGradient(0, topY, 0, lidBottom);
            lidGrad.addColorStop(0, lidColor);
            lidGrad.addColorStop(0.84, lidColor);
            lidGrad.addColorStop(1, '#262428');
            ctx.fillStyle = lidGrad;
            ctx.fillRect(eye.cx - eye.rx - 2, topY, eye.rx * 2 + 4, Math.max(0, lidBottom - topY));
          }
          ctx.restore();
        });

        // Jaw-slice + contoured anatomical mouth lip-sync when speaking
        const mouth = anchors.mouth || { cx: w * 0.5, cy: h * 0.62, halfW: w * 0.05 };
        if (state.speaking && level.open > 0.04) {
          const drop = level.open * 13.0;
          const mw = mouth.halfW * (0.72 + level.wide * 0.34);
          ctx.save();
          ctx.beginPath();
          ctx.ellipse(mouth.cx, mouth.cy + 18 + drop * 0.5, 34, 22, 0, 0, Math.PI * 2);
          ctx.clip();
          const jsx = (mouth.cx - 34 - ox) / scale;
          const jsy = (mouth.cy + 1 - oy) / scale;
          ctx.drawImage(img, jsx, jsy, 68 / scale, 38 / scale, mouth.cx - 34, mouth.cy + 1 + drop * 0.65, 68, 38);
          ctx.restore();

          ctx.save();
          ctx.beginPath();
          ctx.moveTo(mouth.cx - mw, mouth.cy);
          ctx.quadraticCurveTo(mouth.cx, mouth.cy - 2.0 - level.open * 1.8, mouth.cx + mw, mouth.cy);
          ctx.quadraticCurveTo(mouth.cx, mouth.cy + 2.8 + drop * 1.05, mouth.cx - mw, mouth.cy);
          ctx.closePath();
          const mGrad = ctx.createLinearGradient(0, mouth.cy - 3, 0, mouth.cy + drop + 4);
          mGrad.addColorStop(0, '#121016');
          mGrad.addColorStop(0.55, '#251c22');
          mGrad.addColorStop(1, '#1a151c');
          ctx.fillStyle = mGrad;
          ctx.fill();
          if (level.open > 0.35) {
            ctx.fillStyle = 'rgba(232, 228, 218, ' + Math.min(0.6, (level.open - 0.3) * 0.85).toFixed(2) + ')';
            ctx.beginPath();
            ctx.ellipse(mouth.cx, mouth.cy + 1.5, mw * 0.52, Math.min(3.2, level.open * 3.8), 0, 0, Math.PI);
            ctx.fill();
          }
          ctx.strokeStyle = 'rgba(138, 126, 114, 0.72)';
          ctx.lineWidth = 1.3;
          ctx.stroke();
          ctx.restore();
        }
        ctx.restore();
      } else {
        // Crisp stylized monogram avatar when no portrait path is set yet
        const accent = state.cfg.accentColor || '#38bdf8';
        ctx.save();
        ctx.translate(w / 2 + swayX, h / 2 + swayY);
        ctx.beginPath();
        ctx.arc(0, -10, 74 + level.energy * 10, 0, Math.PI * 2);
        ctx.fillStyle = '#0f1d33';
        ctx.fill();
        ctx.lineWidth = 4 + level.energy * 4;
        ctx.strokeStyle = accent;
        ctx.stroke();
        ctx.fillStyle = '#f8fafc';
        ctx.font = 'bold 46px system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const initials = (state.cfg.displayName || 'AI').split(/\s+/).map(s => s[0] || '').join('').slice(0, 2).toUpperCase();
        ctx.fillText(initials || 'AI', 0, -12);
        ctx.restore();
      }

      // Luminous speaking aura perimeter + bottom acoustic wave
      const accent = state.cfg.accentColor || '#38bdf8';
      if (state.speaking || level.energy > 0.05) {
        ctx.save();
        ctx.strokeStyle = accent;
        ctx.lineWidth = 4 + level.energy * 5;
        ctx.globalAlpha = 0.55 + level.energy * 0.4;
        ctx.strokeRect(3, 3, w - 6, h - 6);
        const bars = 18;
        const bw = 5;
        const gap = 4;
        const totalW = bars * (bw + gap);
        const startX = (w - totalW) / 2;
        ctx.fillStyle = accent;
        for (let i = 0; i < bars; i++) {
          const factor = 0.3 + 0.7 * Math.abs(Math.sin(now / 120 + i * 0.65));
          const bh = Math.max(4, Math.round((6 + level.energy * 26) * factor));
          ctx.fillRect(startX + i * (bw + gap), h - 14 - bh, bw, bh);
        }
        ctx.restore();
      }
    }

    // Optional canvas text badges (OFF by default — Google Meet renders native un-mirrored name & hand-raise pills!)
    if (state.cfg.canvasTextBadges && state.cfg.aiDisclosure) {
      ctx.save();
      const label = state.cfg.displayName + (state.cfg.aiBadge ? ' · ' + state.cfg.aiBadge : '');
      ctx.font = '600 13px system-ui, sans-serif';
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = 'rgba(8, 16, 28, 0.76)';
      ctx.fillRect(12, h - 36, tw + 22, 24);
      ctx.strokeStyle = 'rgba(212, 168, 83, 0.65)';
      ctx.lineWidth = 1;
      ctx.strokeRect(12, h - 36, tw + 22, 24);
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, 23, h - 24);
      ctx.restore();
    }

    if (state.cfg.canvasTextBadges && state.handRaised) {
      ctx.save();
      ctx.fillStyle = 'rgba(212, 168, 83, 0.92)';
      ctx.fillRect(w - 134, 12, 122, 28);
      ctx.fillStyle = '#08101c';
      ctx.font = '700 13px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('✋ Hand Raised', w - 73, 26);
      ctx.restore();
    }
  }

  function startRenderLoop() {
    if (state.rafId) return;
    const intervalMs = Math.max(33, Math.floor(1000 / (state.cfg.fps || 20)));
    state.rafId = window.setInterval(renderFrame, intervalMs);
    renderFrame();
  }

  function installGetUserMediaHook() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return false;
    if (state.origGetUserMedia) return true;
    state.origGetUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);

    // 1. Virtual camera + virtual microphone stream via Canvas + Web Audio API
    navigator.mediaDevices.getUserMedia = async function(constraints) {
      const wantVideo = !!(constraints && constraints.video);
      const wantAudio = !!(constraints && constraints.audio);
      if (!wantVideo && !wantAudio) {
        return state.origGetUserMedia(constraints);
      }
      const tracks = [];
      if (wantVideo) {
        const c = ensureCanvas();
        const vStream = c.captureStream(state.cfg.fps || 20);
        vStream.getVideoTracks().forEach(t => tracks.push(t));
      }
      if (wantAudio) {
        ensureAudioGraph();
        state.audioDest.stream.getAudioTracks().forEach(t => tracks.push(t));
      }
      return new MediaStream(tracks);
    };

    // 2. Expose virtual avatar camera & mic in enumerateDevices() so Meet never stalls on missing hardware
    const origEnum = navigator.mediaDevices.enumerateDevices
      ? navigator.mediaDevices.enumerateDevices.bind(navigator.mediaDevices)
      : null;
    navigator.mediaDevices.enumerateDevices = async function() {
      const real = origEnum ? await origEnum().catch(() => []) : [];
      const virtual = [
        {
          deviceId: 'roshi-meet-virtual-mic',
          groupId: 'roshi-meet-virtual',
          kind: 'audioinput',
          label: 'Roshi Meet Virtual Mic (' + (state.cfg.displayName || 'AI') + ')',
          toJSON() { return this; },
        },
        {
          deviceId: 'roshi-meet-virtual-cam',
          groupId: 'roshi-meet-virtual',
          kind: 'videoinput',
          label: 'Roshi Meet Avatar Camera (' + (state.cfg.displayName || 'AI') + ')',
          toJSON() { return this; },
        },
        {
          deviceId: 'default',
          groupId: 'roshi-meet-virtual',
          kind: 'audiooutput',
          label: 'Default Audio Output',
          toJSON() { return this; },
        },
      ];
      return virtual.concat(real.filter(d => d && d.deviceId !== 'roshi-meet-virtual-mic' && d.deviceId !== 'roshi-meet-virtual-cam'));
    };

    // 3. Report camera & microphone permissions as granted for our virtual WebRTC streams
    if (navigator.permissions && navigator.permissions.query) {
      const origQuery = navigator.permissions.query.bind(navigator.permissions);
      navigator.permissions.query = async function(desc) {
        if (desc && (desc.name === 'camera' || desc.name === 'microphone')) {
          return {
            name: desc.name,
            state: 'granted',
            onchange: null,
            addEventListener() {},
            removeEventListener() {},
            dispatchEvent() { return false; },
          };
        }
        return origQuery(desc);
      };
    }

    // Dispatch devicechange so Meet refreshes its media readiness immediately
    try { navigator.mediaDevices.dispatchEvent(new Event('devicechange')); } catch (e) {}
    return true;
  }

  function installOverlay() {
    if (document.getElementById('roshi-agent-control-host')) {
      updateOverlayStatus();
      return;
    }
    const host = document.createElement('div');
    host.id = 'roshi-agent-control-host';
    host.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483647;';
    const shadow = host.attachShadow({ mode: 'open' });
    const style = document.createElement('style');
    style.textContent =
      '.frame{position:fixed;inset:0;border:3px solid rgba(212,168,83,0.72);box-shadow:inset 0 0 22px rgba(56,189,248,0.28);pointer-events:none;}' +
      '.pill{position:fixed;top:10px;left:14px;background:rgba(8,16,28,0.9);color:#f8fafc;border:1px solid #d4a853;border-radius:999px;padding:5px 12px;font:600 12px/1.2 system-ui,sans-serif;display:flex;align-items:center;gap:8px;box-shadow:0 6px 20px rgba(0,0,0,0.45);pointer-events:none;}' +
      '.dot{width:8px;height:8px;border-radius:50%;background:#38bdf8;box-shadow:0 0 8px #38bdf8;}';
    const frame = document.createElement('div');
    frame.className = 'frame';
    const pill = document.createElement('div');
    pill.className = 'pill';
    const dot = document.createElement('span');
    dot.className = 'dot';
    const txt = document.createElement('span');
    txt.id = 'roshi-pill-text';
    txt.textContent = 'Roshi Meet · Ready';
    pill.appendChild(dot);
    pill.appendChild(txt);
    shadow.appendChild(style);
    shadow.appendChild(frame);
    shadow.appendChild(pill);
    document.documentElement.appendChild(host);
    state.overlayHost = host;
    if (!document.title.startsWith('[Roshi] ')) {
      state.origTitle = document.title;
      document.title = '[Roshi] ' + document.title;
    }
    updateOverlayStatus();
  }

  function updateOverlayStatus(extra) {
    const host = document.getElementById('roshi-agent-control-host');
    if (!host || !host.shadowRoot) return;
    const el = host.shadowRoot.getElementById('roshi-pill-text');
    if (!el) return;
    const statusText = extra || (state.speaking ? 'Speaking' : (state.handRaised ? 'Hand Raised' : 'Connected'));
    el.textContent = 'Roshi Meet · ' + state.cfg.displayName + ' · ' + statusText;
  }

  function clickButtonByLabel(patterns) {
    const btns = Array.from(document.querySelectorAll('button, [role="button"]'));
    for (const pat of patterns) {
      const rx = new RegExp(pat, 'i');
      for (const b of btns) {
        const label = ((b.getAttribute('aria-label') || '') + ' ' + (b.innerText || '') + ' ' + (b.getAttribute('data-tooltip') || '')).trim();
        if (label && rx.test(label) && b.offsetParent !== null) {
          b.click();
          return { clicked: true, matched: label.slice(0, 80) };
        }
      }
    }
    return { clicked: false, matched: '' };
  }

  function harvestCaptions() {
    const nodes = document.querySelectorAll('[aria-live="polite"], [aria-live="assertive"], [jsname="tgaKEf"], .a4cQT');
    const found = [];
    nodes.forEach((node) => {
      const txt = (node.innerText || '').trim();
      if (!txt || txt.length < 2) return;
      const lines = txt.split('\n').map(s => s.trim()).filter(Boolean);
      if (lines.length >= 2) {
        const speaker = lines[0].slice(0, 80);
        const body = lines.slice(1).join(' ').trim();
        const key = speaker + '::' + body;
        if (body && !state.seenCaptionKeys.has(key)) {
          state.seenCaptionKeys.add(key);
          found.push({ speaker, text: body, observed_at: new Date().toISOString() });
        }
      }
    });
    if (found.length) {
      state.captions.push(...found);
      if (state.captions.length > 500) state.captions = state.captions.slice(-500);
    }
    return found;
  }

  function checkBargeIn() {
    const speakingEls = document.querySelectorAll('[data-is-speaking="true"], .IisKdb');
    const active = [];
    speakingEls.forEach(el => {
      const name = (el.getAttribute('data-self-name') || el.getAttribute('aria-label') || el.innerText || '').trim();
      if (name && name.toLowerCase() !== (state.cfg.displayName || '').toLowerCase()) {
        active.push(name.slice(0, 80));
      }
    });
    state.activeExternalSpeakers = active;
    if (active.length && state.speaking && state.cfg.bargeInAutoMute && state.cfg.participationMode === 'live_conversational') {
      bridge.stopSpeaking();
      state.bargeInCount += 1;
      updateOverlayStatus('Barge-in detected · Muted');
    }
    return active;
  }

  const bridge = {
    version: '0.2.2',
    cfg: state.cfg,
    updateConfig(nextCfg) {
      Object.assign(state.cfg, nextCfg || {});
      if (nextCfg && typeof nextCfg.avatarDataUri === 'string') {
        loadAvatarImage(nextCfg.avatarDataUri);
      }
      updateOverlayStatus();
      return { ok: true };
    },
    async playAudioBase64(b64, mimeType, visemeTimeline) {
      const ctx = ensureAudioGraph();
      if (ctx.state === 'suspended') await ctx.resume();
      bridge.stopSpeaking();
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const audioBuf = await ctx.decodeAudioData(bytes.buffer.slice(0));
      const src = ctx.createBufferSource();
      src.buffer = audioBuf;
      src.connect(state.analyser);
      state.analyser.connect(state.audioDest);
      state.currentSource = src;
      state.visemeTimeline = visemeTimeline || null;
      state.speechStartMs = Date.now();
      state.speaking = true;
      updateOverlayStatus('Speaking');
      src.onended = () => {
        if (state.currentSource === src) {
          state.speaking = false;
          state.currentSource = null;
          updateOverlayStatus('Connected');
        }
      };
      src.start(0);
      return { playing: true, durationSec: Number(audioBuf.duration.toFixed(3)) };
    },
    stopSpeaking() {
      if (state.currentSource) {
        try { state.currentSource.stop(); } catch (e) {}
        state.currentSource = null;
      }
      state.speaking = false;
      updateOverlayStatus('Connected');
      return { stopped: true };
    },
    pushNeuralFrameBase64(jpegB64, ttlMs) {
      const img = new Image();
      img.onload = () => {
        state.externalFrameImg = img;
        state.externalFrameUntilMs = Date.now() + (ttlMs || 350);
        state.tier = 'tier2_neural_lipsync';
      };
      img.src = 'data:image/jpeg;base64,' + jpegB64;
      return { accepted: true };
    },
    action(name, arg) {
      if (name === 'join') {
        return clickButtonByLabel(['^Join now$', '^Ask to join$', '^Switch here$', 'Join now', 'Ask to join']);
      }
      if (name === 'leave') {
        return clickButtonByLabel(['Leave call']);
      }
      if (name === 'raise_hand') {
        const res = clickButtonByLabel(['Raise hand']);
        if (res.clicked) state.handRaised = true;
        updateOverlayStatus();
        return Object.assign(res, { handRaised: state.handRaised });
      }
      if (name === 'lower_hand') {
        const res = clickButtonByLabel(['Lower hand']);
        if (res.clicked) state.handRaised = false;
        updateOverlayStatus();
        return Object.assign(res, { handRaised: state.handRaised });
      }
      if (name === 'mute') {
        const res = clickButtonByLabel(['Turn off microphone']);
        if (res.clicked) state.muted = true;
        return Object.assign(res, { muted: state.muted });
      }
      if (name === 'unmute') {
        const res = clickButtonByLabel(['Turn on microphone']);
        if (res.clicked) state.muted = false;
        return Object.assign(res, { muted: state.muted });
      }
      if (name === 'camera_on') {
        const res = clickButtonByLabel(['Turn on camera']);
        if (res.clicked) state.cameraOn = true;
        return Object.assign(res, { cameraOn: state.cameraOn });
      }
      if (name === 'camera_off') {
        const res = clickButtonByLabel(['Turn off camera']);
        if (res.clicked) state.cameraOn = false;
        return Object.assign(res, { cameraOn: state.cameraOn });
      }
      if (name === 'toggle_captions') {
        const direct = clickButtonByLabel(['^Turn on captions$', '^Turn off captions$']);
        if (direct.clicked) return direct;
        const menu = clickButtonByLabel(['Captions and translation', 'captions']);
        if (menu.clicked) {
          setTimeout(() => clickButtonByLabel(['^Turn on captions$', 'Turn on captions']), 450);
        }
        return menu;
      }
      if (name === 'admit_guests') {
        const direct = clickButtonByLabel(['^Admit$', '^Admit all$', '^Admit ']);
        if (direct.clicked) return direct;
        const drawer = clickButtonByLabel(['guest waiting', 'waiting to join']);
        if (drawer.clicked) {
          setTimeout(() => clickButtonByLabel(['^Admit$', '^Admit all$', '^Admit ']), 500);
        }
        return drawer;
      }
      if (name === 'react') {
        clickButtonByLabel(['Send a reaction', 'Reactions']);
        const emoji = String(arg || '👍');
        return clickButtonByLabel([emoji.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')]);
      }
      if (name === 'stop_speaking') {
        return bridge.stopSpeaking();
      }
      return { clicked: false, error: 'Unknown action: ' + name };
    },
    sendChat(text) {
      clickButtonByLabel(['Chat with everyone', 'Open chat']);
      const box = document.querySelector('textarea[aria-label*="Send a message"], textarea[name="chatTextInput"], [role="textbox"][aria-label*="message"]');
      if (!box) return { sent: false, error: 'In-call chat input box not found.' };
      box.focus();
      box.value = text;
      box.dispatchEvent(new Event('input', { bubbles: true }));
      const sendBtn = clickButtonByLabel(['Send a message', '^Send$']);
      return { sent: !!sendBtn.clicked, matched: sendBtn.matched };
    },
    readChat() {
      const items = Array.from(document.querySelectorAll('[data-message-text], .oIy2qc, .GDhqjd')).slice(-60);
      return items.map(el => ({
        text: (el.getAttribute('data-message-text') || el.innerText || '').trim(),
      })).filter(x => x.text);
    },
    pollState() {
      const newCaptions = harvestCaptions();
      const activeSpeakers = checkBargeIn();
      const participants = Array.from(document.querySelectorAll('[data-participant-id], [role="listitem"]'))
        .map(el => (el.innerText || '').split('\n')[0].trim())
        .filter(Boolean)
        .slice(0, 80);
      return {
        url: location.href,
        title: document.title,
        speaking: state.speaking,
        handRaised: state.handRaised,
        muted: state.muted,
        cameraOn: state.cameraOn,
        tier: state.tier,
        bargeInCount: state.bargeInCount,
        activeExternalSpeakers: activeSpeakers,
        newCaptions,
        participants,
      };
    },
    detach() {
      bridge.stopSpeaking();
      if (state.rafId) { clearInterval(state.rafId); state.rafId = 0; }
      const host = document.getElementById('roshi-agent-control-host');
      if (host) host.remove();
      if (state.origTitle && document.title.startsWith('[Roshi] ')) {
        document.title = state.origTitle;
      }
      return { detached: true };
    },
  };

  ensureCanvas();
  installGetUserMediaHook();
  installOverlay();
  window.__roshiMeetBridge = bridge;
  return { installed: true, reused: false, sessionId: state.cfg.sessionId };
})
"""


def build_bootstrap_call_js(config: dict[str, Any]) -> str:
    """Return an executable JS expression invoking the Meet bridge bootstrap with JSON config."""
    return f"({MEET_BRIDGE_BOOTSTRAP_JS})({json.dumps(config)})"
