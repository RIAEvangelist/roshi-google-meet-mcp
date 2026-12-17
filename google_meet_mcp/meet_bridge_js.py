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
  if (window.__roshiMeetBridge && window.__roshiMeetBridge.version === '0.4.3') {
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
      fps: 24,
      aiDisclosure: true,
      canvasTextBadges: false,
      bargeInAutoMute: true,
      participationMode: 'whisper_approval',
      faceAnchors: null,
      videoTier: 'tier1_no_gpu',
    }, cfg || {}),
    handRaised: false,
    speaking: false,
    thinking: false,
    muted: true,
    cameraOn: true,
    tier: (cfg && cfg.videoTier) || 'tier1_no_gpu',
    captions: [],
    seenCaptionKeys: new Set(),
    activeExternalSpeakers: [],
    bargeInCount: 0,
    audioCtx: null,
    audioDest: null,
    audioDests: [],
    masterAudioBus: null,
    analyser: null,
    freqData: null,
    currentSource: null,
    visemeTimeline: null,
    speechStartMs: 0,
    externalFrameImg: null,
    externalFrameUntilMs: 0,
    // Tier 2 / Tier 3 15-pose LivePortrait 3D Neural Rig state
    rigMeta: null,
    rigImages: {},
    rigLoadedCount: 0,
    rigReady: false,
    rigIdleFrom: 'neutral',
    rigIdleTo: 'neutral',
    rigIdleStartMs: Date.now(),
    rigIdleDurMs: 650,
    rigNextIdleMs: Date.now() + 2600,
    rigPathQueue: [],
    earTwitchStartMs: 0,
    earTwitchDurMs: 240,
    earTwitchKey: '',
    nextEarTwitchMs: Date.now() + 4500,
    rigCurViseme: 'vis_sil',
    rigPrevViseme: 'vis_sil',
    rigVisMix: 1.0,
    rigMaskCanvas: null,
    rigMaskCtx: null,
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

  function installVisibilityKeepalive() {
    // Prevent Chrome occlusion from making Google Meet pause live caption DOM updates!
    try {
      Object.defineProperty(document, 'visibilityState', { get: () => 'visible', configurable: true });
      Object.defineProperty(document, 'hidden', { get: () => false, configurable: true });
      document.dispatchEvent(new Event('visibilitychange'));
    } catch (e) {}
  }

  function ensureCanvas() {
    if (state.canvas) return state.canvas;
    const pre = window.__roshiMeetMedia;
    const c = (pre && pre.canvas) ? pre.canvas : document.createElement('canvas');
    c.width = state.cfg.width || 480;
    c.height = state.cfg.height || 360;
    if (pre) pre.canvas = c;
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
    const pre = window.__roshiMeetMedia;
    if (pre && pre.ensureAudioGraph) {
      const ctx = pre.ensureAudioGraph();
      state.audioCtx = ctx;
      state.masterAudioBus = pre.masterAudioBus;
      state.audioDest = pre.audioDest;
      state.audioDests = pre.audioDests;
      state.analyser = pre.analyser;
      state.freqData = new Uint8Array(pre.analyser.frequencyBinCount);
      return ctx;
    }
    const AC = window.AudioContext || window.webkitAudioContext;
    const ctx = new AC();
    const masterBus = ctx.createGain();
    masterBus.gain.value = 1.0;
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.6;
    analyser.connect(masterBus);
    // Keep silent carrier active so Chrome WebRTC mic stream stays live
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    gain.gain.value = 0.00001;
    osc.connect(gain);
    gain.connect(masterBus);
    osc.start();
    const dest = ctx.createMediaStreamDestination();
    masterBus.connect(dest);
    state.audioCtx = ctx;
    state.masterAudioBus = masterBus;
    state.audioDest = dest;
    state.audioDests = [dest];
    state.analyser = analyser;
    state.freqData = new Uint8Array(analyser.frequencyBinCount);
    return ctx;
  }

  function createLiveAudioTrack() {
    const pre = window.__roshiMeetMedia;
    if (pre && pre.createLiveAudioTrack) {
      const t = pre.createLiveAudioTrack();
      ensureAudioGraph();
      state.audioDest = pre.audioDest;
      state.audioDests = pre.audioDests;
      return t;
    }
    const ctx = ensureAudioGraph();
    if (ctx.state === 'suspended') { ctx.resume().catch(() => {}); }
    // Prune any MediaStreamAudioDestinationNodes whose tracks Meet stopped on mute/device switch
    state.audioDests = (state.audioDests || []).filter(d => {
      const ts = d.stream ? d.stream.getAudioTracks() : [];
      if (!ts.length || ts.every(t => t.readyState === 'ended')) {
        try { state.masterAudioBus.disconnect(d); } catch (e) {}
        return false;
      }
      return true;
    });
    const dest = ctx.createMediaStreamDestination();
    state.masterAudioBus.connect(dest);
    state.audioDests.push(dest);
    state.audioDest = dest;
    return dest.stream.getAudioTracks()[0];
  }

  function getDomMediaButton(kind) {
    const btns = Array.from(document.querySelectorAll('button, [role="button"]')).filter(b => b.offsetParent !== null);
    if (kind === 'mic') {
      return btns.find(b => {
        const a = (b.getAttribute('aria-label') || '').toLowerCase();
        return (a.includes('turn off microphone') || a.includes('turn on microphone') || a.includes('microphone problem')) && !a.includes('remotely');
      }) || null;
    }
    if (kind === 'cam') {
      return btns.find(b => {
        const a = (b.getAttribute('aria-label') || '').toLowerCase();
        return a.includes('turn off camera') || a.includes('turn on camera') || a.includes('camera problem');
      }) || null;
    }
    return null;
  }

  function readDomMediaState() {
    const micBtn = getDomMediaButton('mic');
    const camBtn = getDomMediaButton('cam');
    let micMuted = state.muted;
    let micAria = '';
    if (micBtn) {
      micAria = micBtn.getAttribute('aria-label') || '';
      const dm = micBtn.getAttribute('data-is-muted');
      if (dm === 'true' || /turn on microphone|microphone problem/i.test(micAria)) micMuted = true;
      else if (dm === 'false' || /turn off microphone/i.test(micAria)) micMuted = false;
    }
    let camOn = state.cameraOn;
    let camAria = '';
    if (camBtn) {
      camAria = camBtn.getAttribute('aria-label') || '';
      const dm = camBtn.getAttribute('data-is-muted');
      if (dm === 'true' || /turn on camera|camera problem/i.test(camAria)) camOn = false;
      else if (dm === 'false' || /turn off camera/i.test(camAria)) camOn = true;
    }
    state.muted = micMuted;
    state.cameraOn = camOn;
    return { muted: micMuted, micAria, cameraOn: camOn, camAria };
  }

  function currentMouthLevel(nowMs) {
    if (!state.speaking) return { open: 0, wide: 0.25, energy: 0, viseme: 'SIL' };
    if (state.visemeTimeline && state.visemeTimeline.frames && state.visemeTimeline.frames.length) {
      const elapsedSec = Math.max(0, (nowMs - state.speechStartMs) / 1000.0);
      const fps = state.visemeTimeline.fps || 20;
      const idx = Math.min(state.visemeTimeline.frames.length - 1, Math.floor(elapsedSec * fps));
      const f = state.visemeTimeline.frames[idx];
      if (f) return { open: f.open || 0, wide: f.wide || 0.35, energy: f.energy || 0, viseme: f.viseme || 'AA' };
    }
    if (state.analyser && state.freqData) {
      state.analyser.getByteFrequencyData(state.freqData);
      let sum = 0;
      for (let i = 2; i < 36 && i < state.freqData.length; i++) sum += state.freqData[i];
      const norm = Math.min(1.0, (sum / 34) / 145.0);
      const vis = norm < 0.07 ? 'SIL' : (norm > 0.6 ? 'AA' : (norm > 0.32 ? 'OH' : 'MM'));
      return { open: norm < 0.07 ? 0 : norm, wide: 0.35 + norm * 0.4, energy: norm, viseme: vis };
    }
    const wave = 0.25 + 0.35 * Math.abs(Math.sin(nowMs / 95));
    return { open: wave, wide: 0.45, energy: wave, viseme: wave > 0.45 ? 'AA' : 'OH' };
  }

  function ensureRigMaskCanvas(w, h) {
    if (!state.rigMaskCanvas || state.rigMaskCanvas.width !== w || state.rigMaskCanvas.height !== h) {
      const mc = document.createElement('canvas');
      mc.width = w;
      mc.height = h;
      state.rigMaskCanvas = mc;
      state.rigMaskCtx = mc.getContext('2d');
    }
    return state.rigMaskCtx;
  }

  function selectTargetVisemeKey(level) {
    if (!state.speaking || level.energy < 0.06 || level.open < 0.05) return 'vis_sil';
    const v = String(level.viseme || '').toUpperCase();
    if (v === 'EE' && state.rigImages.vis_ee) return 'vis_ee';
    if (v === 'MM' && state.rigImages.vis_mm) return 'vis_mm';
    if (level.open >= 0.64 && state.rigImages.vis_aa_wide) return 'vis_aa_wide';
    if (level.open >= 0.38 && state.rigImages.vis_aa_mid) return 'vis_aa_mid';
    if ((v === 'OH' || level.open >= 0.18) && state.rigImages.vis_oh) return 'vis_oh';
    return state.rigImages.vis_mm ? 'vis_mm' : 'vis_sil';
  }

  function drawFeatheredMouthRegion(ctx, visImg, w, h, alpha) {
    if (!visImg || alpha <= 0.01) return;
    const mctx = ensureRigMaskCanvas(w, h);
    const mm = (state.rigMeta && state.rigMeta.mouth_mask) || { cx: w * 0.5, cy: h * 0.64, rx: w * 0.16, ry: h * 0.17 };
    mctx.clearRect(0, 0, w, h);
    mctx.globalCompositeOperation = 'source-over';
    mctx.globalAlpha = 1.0;
    mctx.drawImage(visImg, 0, 0, w, h);
    // Soft feathered elliptical mask around the exact animated lower-face/jaw/mouth region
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
    mctx.beginPath();
    mctx.arc(0, 0, maxR * 1.18, 0, Math.PI * 2);
    mctx.fill();
    mctx.restore();
    mctx.globalCompositeOperation = 'source-over';

    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
    ctx.drawImage(state.rigMaskCanvas, 0, 0, w, h);
    ctx.restore();
  }

  function renderNeuralRigFrame(ctx, w, h, now) {
    const imgs = state.rigImages;
    const neutral = imgs.neutral;
    if (!neutral) return false;
    const level = currentMouthLevel(now);

    const curRawT = Math.max(0, Math.min(1, (now - state.rigIdleStartMs) / Math.max(120, state.rigIdleDurMs)));

    // 1. Jitter-free multi-step smooth idle motion paths:
    //    NEVER snap mid-transition! Always finish current step (curRawT >= 1.0) before advancing along path.
    if (curRawT >= 1.0) {
      if (state.speaking) {
        state.rigPathQueue = [];
        if (state.rigIdleTo !== 'neutral') {
          state.rigIdleFrom = state.rigIdleTo;
          state.rigIdleTo = 'neutral';
          state.rigIdleStartMs = now;
          state.rigIdleDurMs = 360;
        }
      } else if (state.rigPathQueue && state.rigPathQueue.length > 0) {
        const nextPose = state.rigPathQueue.shift();
        state.rigIdleFrom = state.rigIdleTo;
        state.rigIdleTo = imgs[nextPose] ? nextPose : 'neutral';
        state.rigIdleStartMs = now;
        state.rigIdleDurMs = 460;
        if (state.rigPathQueue.length === 0) {
          state.rigNextIdleMs = now + 2600 + Math.floor(Math.random() * 2800);
        }
      } else if (now >= state.rigNextIdleMs) {
        // Choose a gentle, smooth 2-step path that returns cleanly to neutral (zero jump!)
        const paths = [];
        if (imgs.gaze_left_1 && imgs.gaze_left_2) paths.push(['gaze_left_1', 'gaze_left_2', 'gaze_left_2', 'gaze_left_1', 'neutral']);
        else if (imgs.gaze_left) paths.push(['gaze_left', 'gaze_left', 'neutral']);
        if (imgs.gaze_right_1 && imgs.gaze_right_2) paths.push(['gaze_right_1', 'gaze_right_2', 'gaze_right_2', 'gaze_right_1', 'neutral']);
        else if (imgs.gaze_right) paths.push(['gaze_right', 'gaze_right', 'neutral']);
        if (imgs.nod_1 && imgs.nod_2) paths.push(['nod_1', 'nod_2', 'nod_1', 'neutral']);
        else if (imgs.nod_down) paths.push(['nod_down', 'neutral']);
        if (imgs.tilt_left) paths.push(['tilt_left', 'tilt_left', 'neutral']);
        if (imgs.tilt_right) paths.push(['tilt_right', 'tilt_right', 'neutral']);

        if (paths.length) {
          state.rigPathQueue = paths[Math.floor(Math.random() * paths.length)].slice();
          const first = state.rigPathQueue.shift();
          state.rigIdleFrom = state.rigIdleTo;
          state.rigIdleTo = first;
          state.rigIdleStartMs = now;
          state.rigIdleDurMs = 460;
        } else {
          state.rigNextIdleMs = now + 3000;
        }
      }
    }

    const rawT = Math.max(0, Math.min(1, (now - state.rigIdleStartMs) / Math.max(120, state.rigIdleDurMs)));
    const easeT = rawT * rawT * (3 - 2 * rawT);

    // Subtle organic breathing micro-scale
    const breath = 1.0 + Math.sin(now / 2400) * 0.004 + (state.speaking ? level.energy * 0.008 : 0);
    const speakNodY = state.speaking ? Math.sin(now / 280) * level.energy * 1.5 : 0;

    ctx.save();
    ctx.translate(w / 2, h / 2 + speakNodY);
    ctx.scale(breath, breath);
    ctx.translate(-w / 2, -h / 2);

    const fromImg = imgs[state.rigIdleFrom] || neutral;
    const toImg = imgs[state.rigIdleTo] || neutral;
    ctx.globalAlpha = 1.0;
    ctx.drawImage(fromImg, 0, 0, w, h);
    if (toImg !== fromImg && easeT > 0.005) {
      ctx.globalAlpha = easeT;
      ctx.drawImage(toImg, 0, 0, w, h);
      ctx.globalAlpha = 1.0;
    }

    // 2. Smooth 3-stage 3D neural eyelid blink — ONLY when resting at neutral pose (100% eliminates head-jump jitter!)
    const atNeutral = (state.rigIdleTo === 'neutral' && (state.rigIdleFrom === 'neutral' || rawT >= 0.98));
    if (now >= state.nextBlinkMs && atNeutral) {
      state.blinkStartMs = now;
      state.nextBlinkMs = now + 3200 + Math.floor(Math.random() * 3400);
    }
    const bElapsed = state.blinkStartMs ? (now - state.blinkStartMs) : 9999;
    if (atNeutral && bElapsed >= 0 && bElapsed < 185 && imgs.blink_closed) {
      const phase = Math.sin((bElapsed / 185.0) * Math.PI);
      if (phase < 0.55 && imgs.blink_half) {
        ctx.globalAlpha = Math.min(1, phase / 0.55);
        ctx.drawImage(imgs.blink_half, 0, 0, w, h);
      } else {
        if (imgs.blink_half) {
          ctx.globalAlpha = 1.0;
          ctx.drawImage(imgs.blink_half, 0, 0, w, h);
        }
        ctx.globalAlpha = Math.max(0, Math.min(1, (phase - 0.35) / 0.65));
        ctx.drawImage(imgs.blink_closed, 0, 0, w, h);
      }
      ctx.globalAlpha = 1.0;
    }

    // 2b. Optional attentive ear-twitch / ear-perk micro-animation (clipped strictly to top ear strip so blinks & mouth stay untouched!)
    const earKeys = ['ear_twitch_l', 'ear_twitch_r', 'ear_perk'].filter(k => imgs[k]);
    if (atNeutral && earKeys.length) {
      if (now >= state.nextEarTwitchMs) {
        state.earTwitchKey = earKeys[Math.floor(Math.random() * earKeys.length)];
        state.earTwitchStartMs = now;
        state.earTwitchDurMs = state.earTwitchKey === 'ear_perk' ? 420 : 240;
        state.nextEarTwitchMs = now + 5200 + Math.floor(Math.random() * 5800);
      }
      const eElapsed = state.earTwitchStartMs ? (now - state.earTwitchStartMs) : 9999;
      const eDur = state.earTwitchDurMs || 240;
      if (eElapsed >= 0 && eElapsed < eDur && imgs[state.earTwitchKey]) {
        // Quick snappy fox-ear flick curve (sin^0.8) clipped cleanly to upper 34% (ears only!)
        const eAlpha = Math.pow(Math.sin((eElapsed / eDur) * Math.PI), 0.75);
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, w, Math.round(h * 0.34));
        ctx.clip();
        ctx.globalAlpha = Math.max(0, Math.min(1, eAlpha));
        ctx.drawImage(imgs[state.earTwitchKey], 0, 0, w, h);
        ctx.restore();
      }
    }

    // 3. Real-time 24 FPS 3D neural viseme lip-sync (feathered lower-face blend, silky smooth!)
    const targetVis = selectTargetVisemeKey(level);
    if (targetVis !== state.rigCurViseme) {
      state.rigPrevViseme = state.rigCurViseme;
      state.rigCurViseme = targetVis;
      state.rigVisMix = 0.0;
    }
    state.rigVisMix = Math.min(1.0, state.rigVisMix + 0.38);

    if (state.speaking || state.rigCurViseme !== 'vis_sil' || state.rigVisMix < 1.0) {
      const prevImg = imgs[state.rigPrevViseme];
      const curImg = imgs[state.rigCurViseme];
      if (prevImg && state.rigPrevViseme !== 'vis_sil' && state.rigVisMix < 0.99) {
        drawFeatheredMouthRegion(ctx, prevImg, w, h, 1.0 - state.rigVisMix);
      }
      if (curImg && state.rigCurViseme !== 'vis_sil') {
        drawFeatheredMouthRegion(ctx, curImg, w, h, state.rigVisMix);
      }
    }
    ctx.restore();

    // Subtle speaking aura border when talking
    const accent = state.cfg.accentColor || '#38bdf8';
    if (state.speaking || level.energy > 0.06) {
      ctx.save();
      ctx.strokeStyle = accent;
      ctx.lineWidth = 3 + level.energy * 4;
      ctx.globalAlpha = 0.42 + level.energy * 0.38;
      ctx.strokeRect(2, 2, w - 4, h - 4);
      ctx.restore();
    }
    return true;
  }

  function renderFrame() {
    const ctx = state.ctx;
    const w = state.canvas.width;
    const h = state.canvas.height;
    const now = Date.now();

    // Tier 3 direct neural frame push OR Tier 2/3 LivePortrait 3D Neural Rig (24 FPS!)
    if (state.externalFrameImg && now <= state.externalFrameUntilMs) {
      ctx.drawImage(state.externalFrameImg, 0, 0, w, h);
    } else if (state.rigReady && renderNeuralRigFrame(ctx, w, h, now)) {
      // Rendered via Tier 2 / Tier 3 LivePortrait 3D Neural Rig!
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
    if (window.__roshiMeetMedia && window.__roshiMeetMedia.hooked) {
      window.__roshiMeetMedia.displayName = state.cfg.displayName || 'AI';
      return true;
    }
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
        const track = createLiveAudioTrack();
        if (track) tracks.push(track);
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
    if (!document.documentElement) {
      document.addEventListener('DOMContentLoaded', () => installOverlay(), { once: true });
      return;
    }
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
    const nodes = document.querySelectorAll('[role="region"][aria-label*="Caption" i], [aria-live="polite"], [aria-live="assertive"], [jsname="tgaKEf"], .a4cQT');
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
    version: '0.5.0',
    cfg: state.cfg,
    updateConfig(nextCfg) {
      Object.assign(state.cfg, nextCfg || {});
      if (nextCfg && typeof nextCfg.avatarDataUri === 'string') {
        loadAvatarImage(nextCfg.avatarDataUri);
      }
      if (nextCfg && typeof nextCfg.videoTier === 'string') {
        state.tier = nextCfg.videoTier;
      }
      updateOverlayStatus();
      return { ok: true };
    },
    loadNeuralRigMeta(meta) {
      state.rigMeta = meta || null;
      state.rigImages = {};
      state.rigLoadedCount = 0;
      state.rigReady = false;
      if (meta && meta.tier) state.tier = meta.tier;
      return { ok: true, tier: state.tier };
    },
    loadNeuralRigFrames(framesMap) {
      const entries = Object.entries(framesMap || {});
      entries.forEach(([name, b64]) => {
        if (!b64) return;
        const img = new Image();
        img.onload = () => {
          state.rigImages[name] = img;
          state.rigLoadedCount = Object.keys(state.rigImages).length;
          if (state.rigImages.neutral && state.rigImages.blink_closed) {
            state.rigReady = true;
            if (!state.tier || state.tier === 'tier1_no_gpu') {
              state.tier = (state.rigMeta && state.rigMeta.tier) || 'tier2_igpu_npu';
            }
          }
        };
        img.src = 'data:image/jpeg;base64,' + b64;
      });
      return { queued: entries.length, loadedNow: Object.keys(state.rigImages).length, rigReady: state.rigReady };
    },
    getAudioStatus() {
      const pre = window.__roshiMeetMedia;
      const destList = (pre && pre.audioDests) ? pre.audioDests : (state.audioDests || []);
      const ctx = (pre && pre.audioCtx) ? pre.audioCtx : state.audioCtx;
      const tracks = [];
      let liveTrackCount = 0;
      destList.forEach(d => {
        const ts = d.stream ? d.stream.getAudioTracks() : [];
        ts.forEach(t => {
          const isLive = t.readyState === 'live' && t.enabled && !t.muted;
          if (isLive) liveTrackCount += 1;
          tracks.push({ enabled: t.enabled, muted: t.muted, readyState: t.readyState });
        });
      });
      const dom = readDomMediaState();
      return {
        ctxState: ctx ? ctx.state : 'none',
        destCount: destList.length,
        liveTrackCount,
        tracks,
        preloaded: !!(pre && pre.hooked),
        domMuted: dom.muted,
        micAria: dom.micAria,
        domCameraOn: dom.cameraOn,
        camAria: dom.camAria,
      };
    },
    getRigStatus() {
      return {
        tier: state.tier,
        rigReady: state.rigReady,
        rigLoadedCount: Object.keys(state.rigImages).length,
        rigFrames: Object.keys(state.rigImages),
        mouthMask: state.rigMeta ? state.rigMeta.mouth_mask : null,
      };
    },
    async playAudioBase64(b64, mimeType, visemeTimeline) {
      const ctx = ensureAudioGraph();
      if (ctx.state === 'suspended') { await ctx.resume().catch(() => {}); }
      bridge.stopSpeaking();
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const audioBuf = await ctx.decodeAudioData(bytes.buffer.slice(0));
      const src = ctx.createBufferSource();
      src.buffer = audioBuf;
      src.connect(state.analyser);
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
    triggerEarPerk(kind) {
      const want = kind || (state.rigImages.ear_perk ? 'ear_perk' : (state.rigImages.ear_twitch_l ? 'ear_twitch_l' : ''));
      if (!want || !state.rigImages[want]) return { triggered: false };
      state.earTwitchKey = want;
      state.earTwitchStartMs = Date.now();
      state.earTwitchDurMs = want === 'ear_perk' ? 480 : 250;
      state.nextEarTwitchMs = Date.now() + 5500 + Math.floor(Math.random() * 5000);
      return { triggered: true, kind: want };
    },
    muteTabSpeakers(muted) {
      let n = 0;
      const m = muted !== false;
      document.querySelectorAll('audio, video').forEach(el => {
        el.muted = m;
        if (m) el.volume = 0;
        n += 1;
      });
      return { muted: m, elements: n };
    },
    pushNeuralFrameBase64(jpegB64, ttlMs) {
      const img = new Image();
      img.onload = () => {
        state.externalFrameImg = img;
        state.externalFrameUntilMs = Date.now() + (ttlMs || 350);
        state.tier = 'tier3_discrete_gpu';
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
        const before = readDomMediaState();
        if (before.muted) return { clicked: false, alreadyMuted: true, muted: true, micAria: before.micAria };
        const res = clickButtonByLabel(['Turn off microphone']);
        if (res.clicked) state.muted = true;
        return Object.assign(res, { muted: state.muted });
      }
      if (name === 'unmute') {
        const before = readDomMediaState();
        if (!before.muted && before.micAria && !/problem/i.test(before.micAria)) {
          return { clicked: false, alreadyUnmuted: true, muted: false, micAria: before.micAria };
        }
        const res = clickButtonByLabel(['Turn on microphone', 'Microphone problem']);
        if (res.clicked) state.muted = false;
        return Object.assign(res, { muted: state.muted });
      }
      if (name === 'camera_on') {
        const before = readDomMediaState();
        if (before.cameraOn && before.camAria && !/problem/i.test(before.camAria)) {
          return { clicked: false, alreadyOn: true, cameraOn: true, camAria: before.camAria };
        }
        const res = clickButtonByLabel(['Turn on camera', 'Camera problem']);
        if (res.clicked) state.cameraOn = true;
        return Object.assign(res, { cameraOn: state.cameraOn });
      }
      if (name === 'camera_off') {
        const before = readDomMediaState();
        if (!before.cameraOn) return { clicked: false, alreadyOff: true, cameraOn: false, camAria: before.camAria };
        const res = clickButtonByLabel(['Turn off camera']);
        if (res.clicked) state.cameraOn = false;
        return Object.assign(res, { cameraOn: state.cameraOn });
      }
      if (name === 'enable_captions') {
        const alreadyOn = Array.from(document.querySelectorAll('button')).some(
          b => b.offsetParent !== null && /turn off (?:live )?captions/i.test(b.getAttribute('aria-label') || '')
        );
        if (alreadyOn) return { clicked: false, alreadyOn: true };
        const direct = clickButtonByLabel(['^Turn on captions$', '^Turn on live captions$', 'Turn on captions']);
        if (direct.clicked) return direct;
        const menu = clickButtonByLabel(['Captions and translation']);
        if (menu.clicked) {
          setTimeout(() => {
            const onBtn = Array.from(document.querySelectorAll('button, [role="menuitem"], [role="menuitemcheckbox"]')).find(
              b => b.offsetParent !== null && /turn on (?:live )?captions/i.test((b.getAttribute('aria-label') || '') + ' ' + (b.innerText || ''))
            );
            if (onBtn) onBtn.click();
          }, 450);
        }
        return menu;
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
      if (name === 'mute_tab_speakers') {
        return bridge.muteTabSpeakers(true);
      }
      if (name === 'unmute_tab_speakers') {
        return bridge.muteTabSpeakers(false);
      }
      return { clicked: false, error: 'Unknown action: ' + name };
    },
    readCaptionBlocks() {
      const reg = document.querySelector('[role="region"][aria-label*="Caption" i]');
      if (!reg) return [];
      const out = [];
      for (const ch of Array.from(reg.children)) {
        const lines = (ch.innerText || '').split('\n').map(x => x.trim()).filter(Boolean);
        if (lines.length >= 2) {
          const speaker = lines[0];
          const text = lines.slice(1).join(' ').trim();
          if (text) out.push({ speaker, text, isSelf: speaker.toLowerCase() === 'you' });
        }
      }
      return out;
    },
    captureRemoteVideoFrames(maxW) {
      const limitW = Math.max(160, Math.min(640, Number(maxW) || 320));
      const videos = Array.from(document.querySelectorAll('video')).filter(v => v && v.videoWidth > 60 && v.videoHeight > 60 && v.readyState >= 2);
      const out = [];
      const c = document.createElement('canvas');
      const g = c.getContext('2d');
      if (!g) return out;
      for (const v of videos) {
        // Skip our own local self-view preview if identifiable
        const tile = v.closest('[data-participant-id], [data-requested-participant-id], [jsname]');
        const label = tile ? ((tile.getAttribute('aria-label') || tile.innerText || '').split('\n')[0] || '').trim().slice(0, 80) : '';
        if (label && state.cfg.displayName && label.toLowerCase().includes(state.cfg.displayName.toLowerCase())) {
          continue;
        }
        const scale = Math.min(1.0, limitW / v.videoWidth);
        const cw = Math.max(80, Math.round(v.videoWidth * scale));
        const ch = Math.max(60, Math.round(v.videoHeight * scale));
        c.width = cw;
        c.height = ch;
        try {
          g.drawImage(v, 0, 0, cw, ch);
          const dataUrl = c.toDataURL('image/jpeg', 0.80);
          out.push({ label: label || 'Remote Camera', width: cw, height: ch, jpeg_b64: dataUrl.split(',')[1] || '' });
        } catch (e) {}
        if (out.length >= 4) break;
      }
      return out;
    },
    openChatPanel() {
      const existing = document.querySelector('textarea[aria-label*="Send a message"], textarea[name="chatTextInput"]');
      if (existing && existing.offsetParent !== null) return { opened: true, already: true };
      const direct = clickButtonByLabel(['Chat with everyone', 'In-call messages', 'Open chat']);
      if (direct.clicked) return { opened: true, matched: direct.matched };
      const more = clickButtonByLabel(['More options']);
      if (more.clicked) {
        const item = Array.from(document.querySelectorAll('[role="menuitem"], li, button'))
          .find(x => x.offsetParent !== null && /in-call messages|chat with everyone/i.test((x.innerText || '') + ' ' + (x.getAttribute('aria-label') || '')));
        if (item) { item.click(); return { opened: true, matched: 'more->in-call-messages' }; }
      }
      return { opened: false };
    },
    sendChat(text) {
      bridge.openChatPanel();
      const box = document.querySelector('textarea[aria-label*="Send a message"], textarea[name="chatTextInput"], [role="textbox"][aria-label*="message"]');
      if (!box) return { sent: false, error: 'In-call chat input box not found.' };
      box.focus();
      const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value');
      if (setter && setter.set) setter.set.call(box, text);
      else box.value = text;
      box.dispatchEvent(new Event('input', { bubbles: true }));
      const sendBtn = clickButtonByLabel(['Send a message', '^Send$', 'Send message']);
      return { sent: !!sendBtn.clicked, matched: sendBtn.matched };
    },
    readChat() {
      const box = document.querySelector('textarea[aria-label*="Send a message"], textarea[name="chatTextInput"]');
      if (box) {
        let p = box;
        for (let i = 0; i < 8 && p.parentElement; i++) {
          p = p.parentElement;
          if ((p.innerText || '').includes('In-call messages')) break;
        }
        const raw = (p.innerText || '').trim();
        if (raw) {
          const lines = raw.split('\n').map(s => s.trim()).filter(Boolean)
            .filter(s => !/^(In-call messages|close|Close|Let participants send messages|chat|Continuous chat|Messages will not be saved|send|Send message|Hover over a message|keep|Pin message)$/i.test(s) && !s.startsWith('Messages will not be saved'));
          return lines.slice(-60).map(t => ({ text: t }));
        }
      }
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
      const domMedia = readDomMediaState();
      return {
        url: location.href,
        title: document.title,
        speaking: state.speaking,
        handRaised: state.handRaised,
        muted: domMedia.muted,
        cameraOn: domMedia.cameraOn,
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

  installVisibilityKeepalive();
  ensureCanvas();
  installGetUserMediaHook();
  installOverlay();
  window.__roshiMeetBridge = bridge;
  return { installed: true, reused: false, sessionId: state.cfg.sessionId };
})
"""


MEET_PRELOAD_MEDIA_HOOK_JS = r"""
(function(cfg) {
  try {
    if (window.top !== window) return;
    if (window.__roshiMeetMedia && window.__roshiMeetMedia.hooked) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;

    const pre = {
      hooked: true,
      displayName: (cfg && cfg.displayName) || 'AI',
      width: (cfg && cfg.width) || 480,
      height: (cfg && cfg.height) || 360,
      fps: (cfg && cfg.fps) || 24,
      canvas: null,
      audioCtx: null,
      masterAudioBus: null,
      analyser: null,
      audioDest: null,
      audioDests: [],
      ensureCanvas() {
        if (!pre.canvas) {
          const c = document.createElement('canvas');
          c.width = pre.width;
          c.height = pre.height;
          const ctx = c.getContext('2d');
          if (ctx) {
            ctx.fillStyle = '#08101c';
            ctx.fillRect(0, 0, c.width, c.height);
          }
          pre.canvas = c;
        }
        return pre.canvas;
      },
      ensureAudioGraph() {
        if (pre.audioCtx) return pre.audioCtx;
        const AC = window.AudioContext || window.webkitAudioContext;
        const ctx = new AC();
        const masterBus = ctx.createGain();
        masterBus.gain.value = 1.0;
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0.6;
        analyser.connect(masterBus);
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        gain.gain.value = 0.00001;
        osc.connect(gain);
        gain.connect(masterBus);
        osc.start();
        pre.audioCtx = ctx;
        pre.masterAudioBus = masterBus;
        pre.analyser = analyser;
        pre.audioDests = [];
        return ctx;
      },
      createLiveAudioTrack() {
        const ctx = pre.ensureAudioGraph();
        if (ctx.state === 'suspended') { ctx.resume().catch(() => {}); }
        pre.audioDests = pre.audioDests.filter(d => {
          const ts = d.stream ? d.stream.getAudioTracks() : [];
          if (!ts.length || ts.every(t => t.readyState === 'ended')) {
            try { pre.masterAudioBus.disconnect(d); } catch (e) {}
            return false;
          }
          return true;
        });
        const dest = ctx.createMediaStreamDestination();
        pre.masterAudioBus.connect(dest);
        pre.audioDests.push(dest);
        pre.audioDest = dest;
        return dest.stream.getAudioTracks()[0];
      },
    };

    const origGUM = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async function(constraints) {
      const wantVideo = !!(constraints && constraints.video);
      const wantAudio = !!(constraints && constraints.audio);
      if (!wantVideo && !wantAudio) return origGUM(constraints);
      const tracks = [];
      if (wantVideo) {
        const vStream = pre.ensureCanvas().captureStream(pre.fps || 24);
        vStream.getVideoTracks().forEach(t => tracks.push(t));
      }
      if (wantAudio) {
        const track = pre.createLiveAudioTrack();
        if (track) tracks.push(track);
      }
      return new MediaStream(tracks);
    };

    const origEnum = navigator.mediaDevices.enumerateDevices
      ? navigator.mediaDevices.enumerateDevices.bind(navigator.mediaDevices)
      : null;
    navigator.mediaDevices.enumerateDevices = async function() {
      const real = origEnum ? await origEnum().catch(() => []) : [];
      const virtual = [
        { deviceId: 'roshi-meet-virtual-mic', groupId: 'roshi-meet-virtual', kind: 'audioinput', label: 'Roshi Meet Virtual Mic (' + pre.displayName + ')', toJSON() { return this; } },
        { deviceId: 'roshi-meet-virtual-cam', groupId: 'roshi-meet-virtual', kind: 'videoinput', label: 'Roshi Meet Avatar Camera (' + pre.displayName + ')', toJSON() { return this; } },
        { deviceId: 'default', groupId: 'roshi-meet-virtual', kind: 'audiooutput', label: 'Default Audio Output', toJSON() { return this; } },
      ];
      return virtual.concat(real.filter(d => d && d.deviceId !== 'roshi-meet-virtual-mic' && d.deviceId !== 'roshi-meet-virtual-cam'));
    };

    if (navigator.permissions && navigator.permissions.query) {
      const origQuery = navigator.permissions.query.bind(navigator.permissions);
      navigator.permissions.query = async function(desc) {
        if (desc && (desc.name === 'camera' || desc.name === 'microphone')) {
          return { name: desc.name, state: 'granted', onchange: null, addEventListener() {}, removeEventListener() {}, dispatchEvent() { return false; } };
        }
        return origQuery(desc);
      };
    }

    window.__roshiMeetMedia = pre;
  } catch (e) {}
})
"""


def build_preload_media_hook_js(display_name: str = "AI", *, width: int = 480, height: int = 360, fps: int = 24) -> str:
    """Return a tiny top-frame-only document_start media hook (~2.5 KB) safe for Page.addScriptToEvaluateOnNewDocument."""
    return f"({MEET_PRELOAD_MEDIA_HOOK_JS})({json.dumps({'displayName': display_name, 'width': width, 'height': height, 'fps': fps})});"


def build_bootstrap_call_js(config: dict[str, Any]) -> str:
    """Return an executable JS expression invoking the Meet bridge bootstrap with JSON config."""
    return f"({MEET_BRIDGE_BOOTSTRAP_JS})({json.dumps(config)})"
