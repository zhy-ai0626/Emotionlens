/* ═══════════════════════════════════════════════════
   EmotionLens — App Logic  (v4 · all English UI)
   One model, many lenses.
   ═══════════════════════════════════════════════════ */
(() => {
  'use strict';

  /* ─── Constants ─── */
  const WS_PROTO    = location.protocol === 'https:' ? 'wss' : 'ws';
  const WS_HOST     = location.host || `${location.hostname || 'localhost'}:8000`;
  const WS_URL      = `${WS_PROTO}://${WS_HOST}/ws`;
  const CAPTURE_W   = 640;
  const CAPTURE_H   = 480;
  const JPEG_Q      = 0.6;
  const MAX_INFLIGHT = 2;      // backpressure: cap frames awaiting a result
  const FALLBACK_INTERVAL = 16;// used when requestVideoFrameCallback unavailable
  const LERP_RATE   = 0.35;

  // Order MUST match backend EMO_CLASSES (config.py).
  // datasets[7] marker index in m3 timeline chart relies on length === 7.
  const EMOTIONS = ['neutral','happiness','surprise','sadness','anger','disgust','fear'];

  const EMOJI_MAP = {
    neutral:'\u{1f610}', happiness:'\u{1f604}', surprise:'\u{1f632}',
    sadness:'\u{1f622}', anger:'\u{1f620}', disgust:'\u{1f922}', fear:'\u{1f628}'
  };

  const TYPE_NAMES = {
    happiness:'ELECTRIC', neutral:'NORMAL', surprise:'PSYCHIC',
    sadness:'WATER', anger:'FIRE', disgust:'POISON', fear:'GHOST'
  };

  const EMO_COLORS = {
    happiness:'#FFD700', neutral:'#A8A878', surprise:'#F85888',
    sadness:'#6890F0', fear:'#705898', disgust:'#A040A0', anger:'#F08030'
  };

  /* Lens definitions — maps to backend config.LENS_DEFS */
  const LENS_DEFS = {
    m0: { title:'Live',               icon:'\u{1f4ca}', timer:false, durations:[] },
    m1: { title:'Dining Single',      icon:'\u{1f37d}\u{fe0f}', timer:true,  durations:[] },
    m2: { title:'CODE RED',           icon:'\u{1f6a8}', timer:false, durations:[] },
    m3: { title:'Audience Reactions', icon:'\u{1f3ac}', timer:false, durations:[] },
    m4: { title:'Speech Coach',       icon:'\u{1f3a4}', timer:true,  durations:[10,30,60,180] },
    m5: { title:'Mimic Game',         icon:'\u{1f3ae}', timer:false, durations:[] },
    m6: { title:'Dining Group',       icon:'\u{1f465}', timer:true,  durations:[] },
    m7: { title:'Model Compare',      icon:'\u{1f52c}', timer:false, durations:[] },
  };

  /* ═══════════════ DOM refs ═══════════════ */
  const $loading      = document.getElementById('loading-overlay');
  const $connBadge    = document.getElementById('conn-badge');
  const $connLabel    = $connBadge.querySelector('.conn-label');
  const $fpsBadge     = document.getElementById('fps-badge');
  const $modelSelect  = document.getElementById('model-select');
  const $video        = document.getElementById('webcam');
  const $overlay      = document.getElementById('overlay');
  const $captureCanvas= document.getElementById('capture-canvas');
  const $placeholder  = document.getElementById('cam-placeholder');
  const $camWrapper   = document.getElementById('camera-wrapper');
  const $faceCount    = document.getElementById('face-count');
  const $lensTitle    = document.getElementById('lens-title');
  const $contextLabel = document.getElementById('context-label');
  const $analysisMeta = document.getElementById('analysis-meta');
  const $clearFocus   = document.getElementById('clear-focus');
  const $dominantLabel= document.getElementById('dominant-label');
  const $dominantDisplay = document.querySelector('.dominant-display');
  const $dominantEmoji= document.getElementById('dominant-emoji');
  const $dominantName = document.getElementById('dominant-name');
  const $dominantBadge= document.getElementById('dominant-badge');
  const $dominantPct  = document.getElementById('dominant-pct');
  const $emoBars      = document.getElementById('emotion-bars');
  const $modePanelTitle = document.getElementById('mode-panel-title');
  const $modeContent  = document.getElementById('mode-content');
  const $camRes       = document.getElementById('cam-res');

  /* ═══════════════ State ═══════════════ */
  let ws = null;
  let currentMode = 'm0';
  let connected = false;
  let cameraReady = false;
  let latestFaces = [];
  let latestModeOutput = {};
  let trackedFaces = {};

  // FPS
  let frameCount = 0;
  let lastFpsTime = performance.now();
  let displayFps = 0;
  let inflight = 0;
  let lastResultTime = performance.now();

  // Sidebar animation targets
  let animatedProbs = {};
  EMOTIONS.forEach(e => animatedProbs[e] = 0);
  let animatedDominantPct = 0;
  let currentDominantEmo = 'neutral';

  // Lens control state
  let lensControlState = {};  // per-mode: { state:'idle', duration:0 }

  // Face selection (Phase 3) — selectedTrackId persists across mode switches.
  // selectedLostSince marks when the selected face vanished; >5s → auto-clear.
  let selectedTrackId = null;
  let selectedLostSince = null;
  let lastSelectedFace = null;     // sticky snapshot for sidebar while Lost
  const LOST_TIMEOUT_MS = 5000;

  // Frame dimensions from the most recent result (drives canvas internal size).
  let frameW = 0, frameH = 0;

  // Chart.js instances
  let pieChartL2 = null;
  let pieChartL3 = null;
  let lineChartL3 = null;
  let pieChartM1 = null;
  let lineChartM1 = null;
  let pieChartM6 = null;
  let barChartM6 = null;

  /* ═══════════════ Share hint ─────────────────── */
  function updateShareHint() {
    const $hint = document.getElementById('share-hint');
    if (!$hint) return;
    const isLocal = location.hostname === 'localhost' || location.hostname === '127.0.0.1';
    const isSecure = location.protocol === 'https:';
    if (isLocal) {
      $hint.textContent = '\u{1f517} Share: check terminal for public URL';
      $hint.style.color = 'var(--text-muted)';
    } else if (isSecure) {
      $hint.textContent = '\u{1f310} ' + location.origin;
      $hint.style.color = 'var(--c-happiness)';
      $hint.style.fontWeight = '900';
    } else {
      $hint.textContent = '⚠️ HTTP — camera may be blocked';
      $hint.style.color = 'var(--c-anger)';
    }
  }

  /* ═══════════════ INIT ═══════════════ */
  document.addEventListener('DOMContentLoaded', () => {
    updateShareHint();
    buildEmotionBars();
    initModeNav();
    setupModelPicker();
    setupCanvasClick();
    setupFocusControls();
    buildModePanel();
    updateSidebar();
    startCamera();
    connectWS();
    requestAnimationFrame(renderLoop);
  });

  /* ═══════════════ MODEL PICKER ═══════════════ */
  async function setupModelPicker() {
    if (!$modelSelect) return;
    try {
      const res = await fetch('/models');
      const data = await res.json();
      const models = data.models || [];
      $modelSelect.innerHTML = models.map(m => {
        const sel = m.key === data.active ? ' selected' : '';
        const dis = m.available ? '' : ' disabled';
        const tag = m.available ? '' : ' (missing)';
        return `<option value="${m.key}"${sel}${dis}>${m.label}${tag}</option>`;
      }).join('');
      $modelSelect.disabled = false;
      $modelSelect.addEventListener('change', () => {
        const key = $modelSelect.value;
        if (!key) return;
        $modelSelect.disabled = true;
        $modelSelect.dataset.pending = '1';
        wsSend({ type: 'set_model', key });
      });
    } catch (err) {
      console.warn('Model list fetch failed:', err);
      $modelSelect.innerHTML = '<option>—</option>';
    }
  }

  /* ─── Emotion bars ─── */
  function buildEmotionBars() {
    $emoBars.innerHTML = EMOTIONS.map(emo => `
      <div class="emo-row" data-emo="${emo}">
        <span class="emo-row__emoji">${EMOJI_MAP[emo]}</span>
        <span class="emo-row__label">${emo}</span>
        <div class="emo-row__track">
          <div class="emo-row__fill" id="bar-${emo}" style="width:0%"></div>
        </div>
        <span class="emo-row__val" id="val-${emo}">0%</span>
      </div>
    `).join('');
  }

  /* ─── Compact lens navigation ─── */
  function initModeNav() {
    document.querySelectorAll('.mode-tab').forEach(tab => {
      tab.addEventListener('click', () => {
        const mode = tab.dataset.mode;
        if (mode && mode !== currentMode) selectMode(mode);
      });
    });
  }

  function selectMode(mode) {
    currentMode = mode;
    document.body.dataset.activeMode = mode;

    // Update navigation
    document.querySelectorAll('.mode-tab').forEach(tab => {
      const active = tab.dataset.mode === mode;
      tab.classList.toggle('active', active);
      tab.setAttribute('aria-current', active ? 'page' : 'false');
    });

    // Update lens title
    const def = LENS_DEFS[mode] || { title: mode };
    $lensTitle.textContent = def.title || mode;
    $modePanelTitle.textContent = def.title || mode;

    // Notify server
    wsSend({ type: 'set_mode', mode });

    // Reset & build panel
    latestModeOutput = {};
    lensControlState[mode] = lensControlState[mode] || { state:'idle', duration:def.durations?.[0]||0 };
    destroyCharts();
    buildModePanel();
    updateModePanel();
  }

  /* ═══════════════ CAMERA ═══════════════ */
  async function startCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width:{ideal:CAPTURE_W}, height:{ideal:CAPTURE_H}, facingMode:'user' },
        audio: false
      });
      $video.srcObject = stream;
      await $video.play();
      cameraReady = true;
      $placeholder.classList.add('hidden');
      const settings = stream.getVideoTracks()[0].getSettings();
      const vw = settings.width || CAPTURE_W;
      const vh = settings.height || CAPTURE_H;
      $camRes.textContent = `${vw}×${vh}`;
      // Match wrapper to the actual camera aspect so the video fills it with
      // no black bars and overlay bbox coords stay perfectly aligned.
      if ($camWrapper) $camWrapper.style.aspectRatio = `${vw} / ${vh}`;
      setTimeout(() => $loading.classList.add('hidden'), 600);
      // Prefer per-video-frame callback so we run at the camera's native rate
      // (30/60 FPS) instead of a fixed poll. Fallback to a 16ms interval on
      // browsers without rVFC.
      if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
        const loop = () => {
          sendFrame();
          $video.requestVideoFrameCallback(loop);
        };
        $video.requestVideoFrameCallback(loop);
      } else {
        setInterval(sendFrame, FALLBACK_INTERVAL);
      }
    } catch (err) {
      console.error('Camera error:', err);
      $placeholder.querySelector('p').textContent = `Camera error: ${err.message}`;
      $loading.classList.add('hidden');
    }
  }

  function sendFrame() {
    if (!cameraReady || !connected || ws.readyState !== WebSocket.OPEN) return;
    // Backpressure with leak-recovery: if backend dropped frames silently
    // (e.g. per-frame exception), inflight can drift up. Reset after 1s of
    // silence so we don't wedge the pipeline.
    if (inflight >= MAX_INFLIGHT) {
      if (performance.now() - lastResultTime > 1000) inflight = 0;
      else return;
    }
    $captureCanvas.width  = CAPTURE_W;
    $captureCanvas.height = CAPTURE_H;
    const ctx = $captureCanvas.getContext('2d');
    ctx.drawImage($video, 0, 0, CAPTURE_W, CAPTURE_H);
    const dataUrl = $captureCanvas.toDataURL('image/jpeg', JPEG_Q);
    inflight++;
    wsSend({ type:'frame', ts: Date.now()/1000, data: dataUrl });
  }

  function captureDiningGroupSnapshot() {
    const status = document.getElementById('m6-capture-status');
    const width = frameW || $video.videoWidth || CAPTURE_W;
    const height = frameH || $video.videoHeight || CAPTURE_H;
    if ($video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !$video.videoWidth) {
      if (status) status.textContent = '📷 Screenshot unavailable';
      return false;
    }

    const shot = document.createElement('canvas');
    shot.width = width;
    shot.height = height;
    const ctx = shot.getContext('2d');

    // Match the mirrored on-screen video, then composite the already-mirrored
    // detection overlay so the saved PNG looks exactly like the live feed.
    ctx.save();
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage($video, 0, 0, width, height);
    ctx.restore();
    if ($overlay.width && $overlay.height) {
      ctx.drawImage($overlay, 0, 0, width, height);
    }

    const timestamp = new Date().toISOString()
      .replace(/[:.]/g, '-')
      .replace('T', '_')
      .replace('Z', '');
    const link = document.createElement('a');
    link.download = `emotionlens-dining-group_${timestamp}.png`;
    link.href = shot.toDataURL('image/png');
    link.click();
    if (status) status.textContent = '✅ Screenshot saved';
    return true;
  }

  /* ═══════════════ OVERLAY DRAWING ═══════════════ */
  function drawOverlay(faces) {
    if (!$overlay || !frameW || !frameH) return;
    if ($overlay.width !== frameW)  $overlay.width = frameW;
    if ($overlay.height !== frameH) $overlay.height = frameH;
    const ctx = $overlay.getContext('2d');
    ctx.clearRect(0, 0, frameW, frameH);

    const isM6 = currentMode === 'm6';
    const isM7 = currentMode === 'm7';

    // Backend bbox is in raw (non-mirrored) frame coords. The visible <video>
    // is CSS-mirrored, so we mirror bbox X here to land on the right face.
    for (const f of faces) {
      const [x, y, w, h] = f.bbox;
      const dx = frameW - x - w;
      const pct = Math.round((f.probs?.[f.dominant] || f.conf || 0) * 100);
      const color = EMO_COLORS[f.dominant] || '#fff';
      const isSel = (f.track_id === selectedTrackId);

      ctx.lineWidth = isSel ? 4 : 2;
      ctx.strokeStyle = color;
      ctx.strokeRect(dx, y, w, h);

      // ── m7 · focused face: stack the 3-model predictions above the bbox,
      //    mirroring test_compare.py (HSE=green, best.pt=red, user*=cyan).
      //    Skip the default single-emotion label for this face.
      if (isM7 && isSel && latestModeOutput.status === 'active') {
        const results = latestModeOutput.results || {};
        const keys = latestModeOutput.compare_keys || [];
        // HSE 已从 web app 移除；只剩 best (红) + personalized user* (青)
        const shortName = { best: 'best.pt' };
        const modelColor = { best: '#ff2828' };  // red
        const persColor = '#28c8f0';             // cyan for personalized_user*
        let yCursor = y - 4;
        // Reverse so keys[0] ends up on top after stacking upward
        for (let i = keys.length - 1; i >= 0; i--) {
          const k = keys[i];
          const r = results[k];
          if (!r) continue;
          const c = modelColor[k] || persColor;
          const short = shortName[k] || k;
          const txt = `${short}: ${r.dominant} ${Math.round((r.conf || 0) * 100)}%`;
          ctx.font = 'bold 15px Inter, sans-serif';
          const tw = ctx.measureText(txt).width + 14;
          const th = 20;
          const tx = Math.max(0, Math.min(dx, frameW - tw));
          const ty = Math.max(0, yCursor - th);
          ctx.fillStyle = 'rgba(0,0,0,0.82)';
          ctx.fillRect(tx, ty, tw, th);
          ctx.fillStyle = c;
          ctx.fillText(txt, tx + 7, ty + 15);
          yCursor = ty - 2;
        }
        continue;   // skip default label — 3 model rows already replaced it
      }

      // Default single-emotion label
      const emoji = EMOJI_MAP[f.dominant] || '';
      const emotionLabel = f.dominant;
      // m6 shrinks non-selected labels so a crowd of 5+ faces doesn't dominate
      const font = isSel
        ? 'bold 22px Inter, sans-serif'
        : (isM6 ? 'bold 12px Inter, sans-serif' : 'bold 16px Inter, sans-serif');
      const labelText = `${emoji} ${emotionLabel}  ${pct}%`;
      ctx.font = font;
      const tw = ctx.measureText(labelText).width + 16;
      const th = isSel ? 30 : (isM6 ? 18 : 24);
      const labelX = Math.max(0, Math.min(dx, frameW - tw));
      const labelY = Math.max(0, y - th);
      ctx.fillStyle = color;
      ctx.fillRect(labelX, labelY, tw, th);
      ctx.fillStyle = '#000';
      const textBaseline = isSel ? 21 : (isM6 ? 13 : 17);
      ctx.fillText(labelText, labelX + 8, labelY + textBaseline);
    }

    // "Lost · 2.3s" indicator if selected face has temporarily vanished
    if (selectedTrackId !== null && selectedLostSince !== null) {
      const lostSec = (performance.now() - selectedLostSince) / 1000;
      ctx.font = 'bold 18px Inter, sans-serif';
      const txt = `Lost · ${lostSec.toFixed(1)}s`;
      ctx.fillStyle = 'rgba(0,0,0,0.7)';
      const w = ctx.measureText(txt).width + 16;
      ctx.fillRect(12, 12, w, 28);
      ctx.fillStyle = '#FFD700';
      ctx.fillText(txt, 20, 32);
    }
  }

  /* ═══════════════ CLICK-TO-SELECT ═══════════════ */
  function setupCanvasClick() {
    if (!$overlay) return;
    $overlay.addEventListener('click', (e) => {
      if (!frameW || !frameH || !latestFaces.length) return;
      const rect = $overlay.getBoundingClientRect();
      // CSS-mirrored video → canvas itself is NOT transformed, but bbox draw
      // mirrors X. So click in viewport → map back to canvas raw coords by
      // mirroring X again.
      const clickXVisual = (e.clientX - rect.left) * (frameW / rect.width);
      const clickY       = (e.clientY - rect.top)  * (frameH / rect.height);
      const clickX       = frameW - clickXVisual;  // undo CSS mirror

      // Hit-test against raw bboxes
      for (const f of latestFaces) {
        const [x, y, w, h] = f.bbox;
        if (clickX >= x && clickX <= x + w && clickY >= y && clickY <= y + h) {
          selectedTrackId = f.track_id;
          selectedLostSince = null;
          lastSelectedFace = f;
          wsSend({ type: 'set_focus', track_id: f.track_id });
          updateSidebar();
          drawOverlay(latestFaces);
          return;
        }
      }
      clearFocus();
    });
  }

  function setupFocusControls() {
    if ($clearFocus) $clearFocus.addEventListener('click', clearFocus);
  }

  function clearFocus() {
    selectedTrackId = null;
    selectedLostSince = null;
    lastSelectedFace = null;
    wsSend({ type: 'set_focus', track_id: null });
    updateSidebar();
    drawOverlay(latestFaces);
  }

  /* ═══════════════ WEBSOCKET ═══════════════ */
  function connectWS() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
    ws = new WebSocket(WS_URL);
    ws.onopen = () => {
      connected = true;
      inflight = 0;
      lastResultTime = performance.now();
      $connBadge.classList.add('connected');
      $connLabel.textContent = 'Connected';
      wsSend({ type:'set_mode', mode: currentMode });
    };
    ws.onclose = () => {
      connected = false;
      inflight = 0;
      $connBadge.classList.remove('connected');
      $connLabel.textContent = 'Disconnected';
      setTimeout(connectWS, 2000);
    };
    ws.onerror = () => { ws.close(); };
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === 'result') handleResult(msg);
        else if (msg.type === 'model_changed') handleModelChanged(msg);
        else if (msg.type === 'model_error') handleModelError(msg);
      } catch(e) {}
    };
  }

  function handleModelChanged(msg) {
    if ($modelSelect) {
      if (msg.key) $modelSelect.value = msg.key;
      $modelSelect.disabled = false;
      delete $modelSelect.dataset.pending;
    }
  }

  function handleModelError(msg) {
    console.error('Model switch failed:', msg.error);
    if ($modelSelect) {
      $modelSelect.disabled = false;
      delete $modelSelect.dataset.pending;
    }
    // brief flash to indicate failure
    if ($modelSelect) {
      $modelSelect.classList.add('error');
      setTimeout(() => $modelSelect.classList.remove('error'), 1200);
    }
  }

  function wsSend(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
  }

  /* ─── Handle result ─── */
  function handleResult(msg) {
    frameCount++;   // real backend inference rate
    inflight = Math.max(0, inflight - 1);
    lastResultTime = performance.now();
    latestFaces = msg.faces || [];
    // Drop mode-specific payload from an older mode that arrived after a switch.
    if (msg.mode === currentMode) {
      latestModeOutput = msg.mode_output || {};
    }
    if (msg.frame_width)  frameW = msg.frame_width;
    if (msg.frame_height) frameH = msg.frame_height;
    drawOverlay(latestFaces);

    const now = performance.now();
    const seenIds = new Set();
    for (const face of latestFaces) {
      seenIds.add(face.track_id);
      if (trackedFaces[face.track_id]) {
        trackedFaces[face.track_id].targetBbox = [...face.bbox];
        trackedFaces[face.track_id].dominant = face.dominant;
        trackedFaces[face.track_id].probs = face.probs || {};
        trackedFaces[face.track_id].conf = face.conf;
        trackedFaces[face.track_id].lastSeen = now;
        if (trackedFaces[face.track_id].emoji !== EMOJI_MAP[face.dominant]) {
          trackedFaces[face.track_id].emoji = EMOJI_MAP[face.dominant] || '\u{1f610}';
          trackedFaces[face.track_id].emojiBounce = now;
        }
      } else {
        trackedFaces[face.track_id] = {
          bbox:[...face.bbox], targetBbox:[...face.bbox],
          dominant:face.dominant, probs:face.probs||{}, conf:face.conf,
          emoji:EMOJI_MAP[face.dominant]||'\u{1f610}', emojiBounce:now, lastSeen:now
        };
      }
    }
    for (const id of Object.keys(trackedFaces)) {
      if (!seenIds.has(parseInt(id)) && !seenIds.has(id)) {
        if (now - trackedFaces[id].lastSeen > 1500) delete trackedFaces[id];
      }
    }

    updateSidebar();
    updateModePanel();
    updateModelPickerLock();
  }

  /* Lock model picker while a timed session is running — switching model
     calls engine.switch_model which resets FaceTracker (engine_fer.py:352)
     and would kill the focused track mid-session. */
  function updateModelPickerLock() {
    if (!$modelSelect) return;
    const state = (latestModeOutput && latestModeOutput.state) || 'idle';
    const running = (currentMode === 'm1' || currentMode === 'm6') && state === 'running';
    const pending = $modelSelect.dataset.pending === '1';
    if (running) {
      $modelSelect.disabled = true;
      $modelSelect.title = 'Model locked during a running session';
    } else if (!pending) {
      $modelSelect.disabled = false;
      $modelSelect.title = '';
    }
  }

  /* ═══════════════ SIDEBAR ═══════════════ */
  function buildGroupSummary() {
    if (!latestFaces.length) return null;
    const probs = Object.fromEntries(EMOTIONS.map(emo => [emo, 0]));
    latestFaces.forEach(face => {
      EMOTIONS.forEach(emo => { probs[emo] += face.probs?.[emo] || 0; });
    });
    EMOTIONS.forEach(emo => { probs[emo] /= latestFaces.length; });
    const dominant = EMOTIONS.reduce((best, emo) => probs[emo] > probs[best] ? emo : best, EMOTIONS[0]);
    return {
      dominant,
      probs,
      conf: probs[dominant],
      isGroup: true,
      count: latestFaces.length
    };
  }

  function pickSidebarFace() {
    // 1. If a track is explicitly selected, prefer it
    if (selectedTrackId !== null) {
      const live = latestFaces.find(f => f.track_id === selectedTrackId);
      if (live) {
        selectedLostSince = null;
        lastSelectedFace = live;
        return live;
      }
      // Selected face missing — sticky on last snapshot, start/continue Lost timer
      if (selectedLostSince === null) selectedLostSince = performance.now();
      if (performance.now() - selectedLostSince > LOST_TIMEOUT_MS) {
        // Auto-clear after timeout
        selectedTrackId = null;
        selectedLostSince = null;
        lastSelectedFace = null;
        wsSend({ type: 'set_focus', track_id: null });
      } else if (lastSelectedFace) {
        return lastSelectedFace;
      }
    }
    // 2. With no explicit focus, show the aggregate group result.
    return buildGroupSummary();
  }

  function updateSidebar() {
    const face = pickSidebarFace();
    const isGroup = !face || !!face.isGroup;
    const probs = face?.probs || {};
    const dominant = face?.dominant || 'neutral';
    const pct = face ? Math.round((probs[dominant] || face.conf || 0) * 100) : 0;

    if ($contextLabel) {
      $contextLabel.textContent = isGroup ? 'Group overview' : `Person ${face.track_id}`;
    }
    if ($dominantLabel) {
      $dominantLabel.textContent = isGroup ? 'GROUP MOOD' : 'SELECTED PERSON';
    }
    if ($analysisMeta) {
      if (!face) $analysisMeta.textContent = 'Waiting for faces';
      else if (isGroup) $analysisMeta.textContent = `${latestFaces.length} ${latestFaces.length === 1 ? 'person' : 'people'} · average prediction`;
      else if (selectedLostSince !== null) $analysisMeta.textContent = 'Temporarily lost · keeping last result';
      else $analysisMeta.textContent = 'Click empty camera space to return to group';
    }
    if ($clearFocus) $clearFocus.hidden = isGroup;
    const dominantCard = document.querySelector('.dominant-card');
    if (dominantCard) {
      dominantCard.classList.remove('confidence-low', 'confidence-medium');
    }

    EMOTIONS.forEach(emo => {
      const target = (probs[emo] || 0) * 100;
      animatedProbs[emo] = target;
    });
    animatedDominantPct = pct;

    const nextEmoji = !face ? '👥' : (EMOJI_MAP[dominant] || '\u{1f610}');
    if (dominant !== currentDominantEmo || $dominantEmoji.textContent !== nextEmoji) {
      currentDominantEmo = dominant;
      $dominantEmoji.textContent = nextEmoji;
      $dominantEmoji.classList.add('bounce');
      setTimeout(() => $dominantEmoji.classList.remove('bounce'), 350);
    }
    // Bind sidebar border color to current emotion (color-coded selection cue)
    if ($dominantDisplay) {
      $dominantDisplay.style.borderColor = EMO_COLORS[dominant] || '#000';
    }
    $dominantName.textContent = !face ? 'No faces' : dominant;
    $dominantBadge.textContent = !face ? 'WAITING' : (TYPE_NAMES[dominant] || dominant.toUpperCase());
    $dominantBadge.dataset.type = dominant;
    $dominantPct.textContent = pct + '%';

    EMOTIONS.forEach(emo => {
      const val = Math.round((probs[emo] || 0) * 100);
      const fillEl = document.getElementById(`bar-${emo}`);
      const valEl  = document.getElementById(`val-${emo}`);
      if (fillEl) fillEl.style.width = val + '%';
      if (valEl)  valEl.textContent = val + '%';
    });
    const topEmotions = new Set([...EMOTIONS]
      .sort((a, b) => (probs[b] || 0) - (probs[a] || 0))
      .slice(0, 3));
    document.querySelectorAll('.emo-row').forEach(row => {
      row.classList.toggle('is-top', !!face && topEmotions.has(row.dataset.emo));
    });

    $faceCount.textContent = latestFaces.length === 0 ? 'No faces detected'
      : latestFaces.length === 1 ? '1 face detected'
      : `${latestFaces.length} faces detected`;
  }

  /* ═══════════════ CONTROL PROTOCOL ═══════════════ */
  function sendControl(mode, action, duration) {
    wsSend({ type:'control', mode, action, duration: duration || undefined });
    if (!lensControlState[mode]) lensControlState[mode] = {};
    if (action === 'start') lensControlState[mode].state = 'running';
    else if (action === 'reset' || action === 'stop') lensControlState[mode].state = 'idle';
    if (duration) lensControlState[mode].duration = duration;
  }

  /* Auto-focus the largest bbox face when nothing is selected (m1 Start).  */
  function autoFocusLargestFace() {
    if (!latestFaces.length) return false;
    const largest = latestFaces.reduce((best, f) => {
      const bArea = best.bbox[2] * best.bbox[3];
      const fArea = f.bbox[2]    * f.bbox[3];
      return fArea > bArea ? f : best;
    }, latestFaces[0]);
    selectedTrackId = largest.track_id;
    selectedLostSince = null;
    lastSelectedFace = largest;
    wsSend({ type: 'set_focus', track_id: largest.track_id });
    updateSidebar();
    drawOverlay(latestFaces);
    return true;
  }

  /* ═══════════════ BUILD MODE PANELS ═══════════════ */
  function buildModePanel() {
    const def = LENS_DEFS[currentMode] || {};
    const hasTimer = def.timer;
    const durations = def.durations || [];
    const cs = lensControlState[currentMode] || { state:'idle', duration:durations[0]||0 };

    // ── Timer controls (shared by L1, L4, L6) ──
    let timerHTML = '';
    if (hasTimer) {
      const pillsHTML = durations.length
        ? `<div class="dur-pills">${durations.map(d => {
            const label = d >= 60 ? (d/60)+'m' : d+'s';
            const sel = cs.duration === d ? ' selected' : '';
            return `<button class="dur-pill${sel}" data-dur="${d}">${label}</button>`;
          }).join('')}</div>`
        : '';
      timerHTML = `
        <div class="timer-ctrl">
          ${pillsHTML}
          <div class="timer-main">
            <span class="timer-big" id="timer-display">--:--</span>
            <button class="ctrl-btn ctrl-start" id="ctrl-start">Start</button>
          </div>
        </div>`;
    }

    let bodyHTML = '';
    switch (currentMode) {
      case 'm0':
        bodyHTML = `<div class="m0-desc"><p>Real-time emotion probabilities for all detected faces.</p></div>`;
        break;

      case 'm1':
        bodyHTML = timerHTML + `
          <div class="m1-controls-extra">
            <button class="ctrl-btn ctrl-stop" id="m1-stop" style="display:none">Stop</button>
            <span class="m1-focus-info" id="m1-focus-info">Auto-focus: largest face</span>
          </div>
          <div class="m1-pause-banner" id="m1-pause" style="display:none">
            <span class="m1-pause-title">⏸ Session paused</span>
            <span class="m1-pause-sub" id="m1-pause-sub">Waiting for Person to reappear…</span>
          </div>
          <div class="m1-live-block" id="m1-live-block">
            <div class="m1-top-row">
              <div class="m1-current-card">
                <div class="m1-section-label">Current emotion</div>
                <div class="m1-current">
                  <span class="m1-cur-emoji" id="m1-cur-emoji">\u{1f610}</span>
                  <div class="m1-cur-txt">
                    <div class="m1-cur-name" id="m1-cur-name">Neutral</div>
                    <div class="m1-cur-pct" id="m1-cur-pct">0%</div>
                  </div>
                </div>
                <div class="m1-section-label m1-sat-label-row">Satisfaction (live)</div>
                <div class="m1-sat-wrap">
                  <svg viewBox="0 0 80 80" class="m1-sat-svg">
                    <circle class="sat-ring-bg" cx="40" cy="40" r="33"/>
                    <circle class="sat-ring-fg" id="m1-live-ring" cx="40" cy="40" r="33"
                            stroke-dasharray="207.345" stroke-dashoffset="207.345"/>
                  </svg>
                  <div class="sat-ring-val" id="m1-live-val">0%</div>
                </div>
              </div>
              <div class="m1-pie-card">
                <div class="m1-section-label">Cumulative distribution</div>
                <div class="m1-pie-wrap"><canvas id="pie-m1"></canvas></div>
              </div>
            </div>
            <div class="m1-chart-wrap"><canvas id="timeline-m1"></canvas></div>
            <div class="timeline-legend" id="m1-legend"></div>
          </div>

          <div class="settle-card m1-settle" id="settle-m1" style="display:none">
            <div class="m1-verdict-big" id="m1-verdict-big">—</div>
            <div class="settle-main" id="m1-main"></div>
            <div class="settle-bars">
              <div class="sat-bar-row"><span class="sat-bar-label">POS</span><div class="sat-bar-track"><div class="sat-bar-fill pos" id="m1-pos" style="width:0%"></div></div><span id="m1-pos-v">0%</span></div>
              <div class="sat-bar-row"><span class="sat-bar-label">NEU</span><div class="sat-bar-track"><div class="sat-bar-fill neu" id="m1-neu" style="width:0%"></div></div><span id="m1-neu-v">0%</span></div>
              <div class="sat-bar-row"><span class="sat-bar-label">NEG</span><div class="sat-bar-track"><div class="sat-bar-fill neg" id="m1-neg" style="width:0%"></div></div><span id="m1-neg-v">0%</span></div>
            </div>
            <div class="settle-samples" id="m1-samples"></div>
            <button class="ctrl-btn ctrl-restart" id="m1-new-session">New Session</button>
          </div>`;
        break;

      case 'm2':
        bodyHTML = `
          <div class="codered-grid">
            <div class="pie-chart-wrap"><canvas id="pie-l2"></canvas></div>
            <div class="codered-right">
              <div class="risk-label"><span>LOW</span><span id="m2-risk-t">Risk: 0%</span><span>HIGH</span></div>
              <div class="risk-meter"><div class="risk-meter__fill" id="m2-risk-f" style="width:0%"></div></div>
              <div class="alarm-indicator" id="m2-alarm">✅ No Alarm</div>
              <p class="codered-threat">Threat Level: <strong id="m2-threat">Normal</strong></p>
            </div>
          </div>
          <div class="banner-overlay" id="banner-overlay"><span id="banner-text"></span></div>`;
        break;

      case 'm3':
        bodyHTML = `
          <div class="audience-top-row">
            <div class="audience-dominant"><span class="audience-dom-label">DOMINANT</span><span class="audience-dom-val" id="m3-dom">Neutral</span><span class="audience-dom-valence">V: <strong id="m3-val">0.000</strong></span></div>
            <div class="pie-chart-wrap pie-l3-wrap"><canvas id="pie-l3"></canvas></div>
            <button class="ctrl-btn ctrl-clear" id="m3-clear" title="Reset timeline & pie">Clear</button>
          </div>
          <div class="timeline-chart-wrap">
            <canvas id="timeline-l3"></canvas>
          </div>
          <div class="timeline-legend" id="m3-legend"></div>`;
        break;

      case 'm4':
        bodyHTML = timerHTML + `
          <div class="settle-card" id="settle-m4" style="display:none">
            <div class="coach-stats">
              <div class="coach-stat"><div class="coach-stat__label">Positivity</div><div class="coach-stat__val" id="m4-pos">0%</div></div>
              <div class="coach-stat"><div class="coach-stat__label">Anxiety</div><div class="coach-stat__val" id="m4-anx">0%</div></div>
              <div class="coach-stat"><div class="coach-stat__label">Expressiveness</div><div class="coach-stat__val" id="m4-exp">0%</div></div>
              <div class="coach-stat"><div class="coach-stat__label">Neutral %</div><div class="coach-stat__val" id="m4-neu">0%</div></div>
            </div>
            <div class="coach-advice" id="m4-adv">\u{1f4a1} Start a session to get feedback.</div>
            <div class="coach-source" id="m4-source"></div>
            <div class="coach-timeline" id="m4-timeline"></div>
          </div>`;
        break;

      case 'm5':
        bodyHTML = `
          <div class="mimic-panel">
            <p class="mimic-label">MIMIC THIS</p>
            <div class="mimic-target" id="m5-tgt">\u{1f604}</div>
            <div class="mimic-ring-wrap">
              <svg viewBox="0 0 72 72"><circle class="mimic-ring-bg" cx="36" cy="36" r="28"/>
                <circle class="mimic-ring-fg" id="m5-ring" cx="36" cy="36" r="28" stroke-dasharray="175.929" stroke-dashoffset="175.929" style="stroke:#FFD700"/></svg>
              <div class="mimic-ring-val" id="m5-val">0%</div>
            </div>
            <div class="mimic-stats">
              <span>Score <strong id="m5-score">0</strong></span>
              <span>Combo <strong id="m5-combo">x0</strong></span>
              <span>Round <strong id="m5-round">0</strong></span>
            </div>
            <div class="mimic-timer" id="m5-time">0:00</div>
            <button class="ctrl-btn ctrl-start" id="m5-start-btn">Start Game</button>
            <div class="game-over-card" id="m5-gameover" style="display:none">
              <h3>Game Over</h3>
              <p>Final Score: <strong id="m5-final">0</strong></p>
              <p>Best Score: <strong id="m5-best">0</strong></p>
              <button class="ctrl-btn ctrl-start" id="m5-replay">Play Again</button>
            </div>
          </div>`;
        break;

      case 'm7':
        bodyHTML = `
          <div class="m7-controls">
            <div class="m7-focus-info" id="m7-focus-info">Click a face to compare</div>
            <label class="m7-personalized" for="m7-personalized-select">
              <span class="m7-pers-label">Personalized</span>
              <select id="m7-personalized-select" class="m7-model-select" disabled>
                <option value="user1">Loading…</option>
              </select>
            </label>
          </div>
          <div class="m7-status" id="m7-status">Click a face on the video to start comparing.</div>
          <div class="m7-matrix-wrap">
            <table class="m7-matrix" id="m7-matrix">
              <thead>
                <tr>
                  <th>Model</th>
                  ${EMOTIONS.map(e => `<th title="${e}">${e.slice(0,4)}</th>`).join('')}
                </tr>
              </thead>
              <tbody id="m7-matrix-body"></tbody>
            </table>
          </div>
          <p class="m7-hint">Each row's top-1 emotion is highlighted with its color. No consensus metric — read the matrix directly.</p>`;
        break;

      case 'm6':
        bodyHTML = timerHTML + `
          <div class="m1-controls-extra">
            <button class="ctrl-btn ctrl-stop" id="m6-stop" style="display:none">Stop</button>
            <span class="m1-focus-info">Group view · every track_id votes once per bucket</span>
            <button class="ctrl-btn m6-snapshot-btn" id="m6-snapshot" type="button">📷 Screenshot</button>
            <span class="m6-capture-status" id="m6-capture-status" aria-live="polite"></span>
          </div>
          <div class="m6-live-block" id="m6-live-block">
            <div class="m6-header">
              <div class="m6-header-cell"><div class="m6-hc-label">People (confirmed)</div><div class="m6-hc-val" id="m6-people">0</div></div>
              <div class="m6-header-cell"><div class="m6-hc-label">Bucket</div><div class="m6-hc-val" id="m6-bucket">2s</div></div>
              <div class="m6-header-cell"><div class="m6-hc-label">Total votes</div><div class="m6-hc-val" id="m6-total">0</div></div>
              <div class="m6-header-cell"><div class="m6-hc-label">Unique people</div><div class="m6-hc-val" id="m6-unique">0</div></div>
            </div>
            <div class="m6-chart-wrap"><canvas id="line-m6"></canvas></div>
            <div class="timeline-legend" id="m6-legend"></div>
            <div class="m6-bottom">
              <div class="m6-pie-card">
                <div class="m1-section-label">Cumulative distribution</div>
                <div class="m1-pie-wrap"><canvas id="pie-m6"></canvas></div>
              </div>
              <div class="m6-counts-card">
                <div class="m1-section-label">Cumulative counts</div>
                <div class="m6-counts-list" id="m6-counts"></div>
              </div>
            </div>
          </div>

          <div class="settle-card m1-settle" id="settle-m6" style="display:none">
            <div class="m1-verdict-big" id="m6-verdict-big">—</div>
            <div class="settle-main" id="m6-main"></div>
            <div class="settle-bars">
              <div class="sat-bar-row"><span class="sat-bar-label">POS</span><div class="sat-bar-track"><div class="sat-bar-fill pos" id="m6-pos" style="width:0%"></div></div><span id="m6-pos-v">0%</span></div>
              <div class="sat-bar-row"><span class="sat-bar-label">NEU</span><div class="sat-bar-track"><div class="sat-bar-fill neu" id="m6-neu" style="width:0%"></div></div><span id="m6-neu-v">0%</span></div>
              <div class="sat-bar-row"><span class="sat-bar-label">NEG</span><div class="sat-bar-track"><div class="sat-bar-fill neg" id="m6-neg" style="width:0%"></div></div><span id="m6-neg-v">0%</span></div>
            </div>
            <div class="settle-samples" id="m6-samples"></div>
            <button class="ctrl-btn ctrl-restart" id="m6-new-session">New Session</button>
          </div>`;
        break;
    }

    $modeContent.innerHTML = (timerHTML ? timerHTML + bodyHTML.replace(timerHTML, '') : bodyHTML);

    // Bind control events
    bindControlEvents();
  }

  /* ═══════════════ BIND CONTROL EVENTS ═══════════════ */
  function bindControlEvents() {
    // Duration pills
    document.querySelectorAll('.dur-pill').forEach(btn => {
      btn.addEventListener('click', () => {
        const dur = parseInt(btn.dataset.dur);
        const cs = lensControlState[currentMode] || {};
        cs.duration = dur;
        lensControlState[currentMode] = cs;
        document.querySelectorAll('.dur-pill').forEach(b => b.classList.remove('selected'));
        btn.classList.add('selected');
      });
    });

    // Start button
    const startBtn = document.getElementById('ctrl-start');
    if (startBtn) {
      startBtn.addEventListener('click', () => {
        // m1: auto-focus the largest face if the user didn't click one yet.
        // Server locks focus_track_id at the moment 'start' fires; anyone
        // entering the frame after this won't hijack the session.
        if (currentMode === 'm1' && selectedTrackId === null) {
          const ok = autoFocusLargestFace();
          if (!ok) {
            startBtn.classList.add('error');
            startBtn.textContent = 'Wait for a face…';
            setTimeout(() => {
              startBtn.classList.remove('error');
              startBtn.textContent = 'Start';
            }, 1600);
            return;
          }
        }
        const cs = lensControlState[currentMode] || {};
        const durations = LENS_DEFS[currentMode]?.durations || [];
        // durations empty → manual Start/Stop mode (M1/M6). Pass 0 so no timer auto-end fires.
        const dur = durations.length ? (cs.duration || durations[0]) : 0;
        sendControl(currentMode, 'start', dur);
        startBtn.textContent = 'Running...';
        startBtn.disabled = true;
        if (currentMode === 'm1' || currentMode === 'm6') {
          const stopBtn = document.getElementById(`${currentMode}-stop`);
          if (stopBtn) stopBtn.style.display = '';
        }
      });
    }

    // m6 Stop → backend finalizes (state → done). Charts and settle card
    // update via the normal result-message path; don't wipe here.
    const m6stop = document.getElementById('m6-stop');
    if (m6stop) {
      m6stop.addEventListener('click', () => {
        sendControl('m6', 'stop');
      });
    }

    const m6snapshot = document.getElementById('m6-snapshot');
    if (m6snapshot) {
      m6snapshot.addEventListener('click', captureDiningGroupSnapshot);
    }

    // m6 New Session (done → idle)
    const m6new = document.getElementById('m6-new-session');
    if (m6new) {
      m6new.addEventListener('click', () => {
        sendControl('m6', 'reset');
        if (pieChartM6) { pieChartM6.destroy(); pieChartM6 = null; }
        if (barChartM6) { barChartM6.destroy(); barChartM6 = null; }
        latestModeOutput = {};
        lensControlState.m6 = lensControlState.m6 || {};
        lensControlState.m6.state = 'idle';
        buildModePanel();
        updateModePanel();
      });
    }

    // m1 Stop → backend finalizes (state → done). Charts and settle card
    // update via the normal result-message path; don't wipe here.
    const m1stop = document.getElementById('m1-stop');
    if (m1stop) {
      m1stop.addEventListener('click', () => {
        sendControl('m1', 'stop');
      });
    }

    // m1 New Session (done → idle) — resets lens + rebuilds panel
    const m1new = document.getElementById('m1-new-session');
    if (m1new) {
      m1new.addEventListener('click', () => {
        sendControl('m1', 'reset');
        if (pieChartM1)  { pieChartM1.destroy();  pieChartM1  = null; }
        if (lineChartM1) { lineChartM1.destroy(); lineChartM1 = null; }
        latestModeOutput = {};
        lensControlState.m1 = lensControlState.m1 || {};
        lensControlState.m1.state = 'idle';
        buildModePanel();
        updateModePanel();
      });
    }

    // M3 Clear button → reset audience-reactions timeline/markers/pie
    const m3clear = document.getElementById('m3-clear');
    if (m3clear) {
      m3clear.addEventListener('click', () => {
        sendControl('m3', 'reset');
        // Clear chart locally so the user sees immediate reset
        if (lineChartL3) {
          lineChartL3.data.labels = [];
          lineChartL3.data.datasets.forEach(d => { d.data = []; });
          lineChartL3.update('none');
        }
        if (pieChartL3) {
          pieChartL3.data.datasets[0].data = EMOTIONS.map(() => 0);
          pieChartL3.update('none');
        }
      });
    }

    // M5 start/replay
    const m5start = document.getElementById('m5-start-btn');
    if (m5start) {
      m5start.addEventListener('click', () => {
        sendControl('m5', 'start', 60);
        m5start.style.display = 'none';
        const go = document.getElementById('m5-gameover');
        if (go) go.style.display = 'none';
      });
    }
    const m5replay = document.getElementById('m5-replay');
    if (m5replay) {
      m5replay.addEventListener('click', () => {
        sendControl('m5', 'start', 60);
        const go = document.getElementById('m5-gameover');
        if (go) go.style.display = 'none';
        m5replay.style.display = 'none';
      });
    }
  }

  /* ═══════════════ DESTROY CHARTS ═══════════════ */
  function destroyCharts() {
    if (pieChartL2) { pieChartL2.destroy(); pieChartL2 = null; }
    if (pieChartL3) { pieChartL3.destroy(); pieChartL3 = null; }
    if (lineChartL3) { lineChartL3.destroy(); lineChartL3 = null; }
    if (pieChartM1) { pieChartM1.destroy(); pieChartM1 = null; }
    if (lineChartM1) { lineChartM1.destroy(); lineChartM1 = null; }
    if (pieChartM6) { pieChartM6.destroy(); pieChartM6 = null; }
    if (barChartM6) { barChartM6.destroy(); barChartM6 = null; }
  }

  /* ═══════════════ CREATE / UPDATE PIE CHART ═══════════════ */
  function ensurePieChart(canvasId, existingChart) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    if (existingChart) return existingChart;
    const ctx = canvas.getContext('2d');
    return new Chart(ctx, {
      type: 'doughnut',
      data: {
        labels: EMOTIONS.map(e => e.slice(0,4)),
        datasets: [{
          data: EMOTIONS.map(() => 1),
          backgroundColor: EMOTIONS.map(e => EMO_COLORS[e]),
          borderColor: '#000',
          borderWidth: 2
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: true,
        plugins: {
          legend: { display: true, position:'bottom', labels:{ color:'#000', font:{ weight:'bold' }, padding:8 } }
        },
        animation: { duration: 150 }
      }
    });
  }

  function updatePieChart(chart, distribution) {
    if (!chart || !distribution) return;
    const data = EMOTIONS.map(e => distribution[e] || 0);
    chart.data.datasets[0].data = data;
    chart.update('none');
  }

  /* ─── M6 Line chart (bucket counts over time) ─── */
  function ensureCountLineChart(canvasId, existingChart) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    if (existingChart) return existingChart;
    const ctx = canvas.getContext('2d');
    const datasets = EMOTIONS.map(emo => ({
      label: emo.slice(0, 4),
      data: [],
      borderColor: EMO_COLORS[emo],
      backgroundColor: EMO_COLORS[emo] + '33',
      borderWidth: 2,
      pointRadius: 2,
      tension: 0.3,
      fill: false,
    }));
    return new Chart(ctx, {
      type: 'line',
      data: { labels: [], datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 180 },
        scales: {
          x: {
            title: { display: true, text: 'Bucket close (s)', color: '#000', font: { weight: 'bold' } },
            ticks: { color: '#000', maxTicksLimit: 10 },
            grid: { display: false },
          },
          y: {
            title: { display: true, text: 'Votes', color: '#000', font: { weight: 'bold' } },
            ticks: { color: '#000', stepSize: 1, precision: 0 },
            grid: { color: '#ddd' },
            beginAtZero: true,
          },
        },
        plugins: { legend: { display: false }, tooltip: { mode: 'index' } },
      },
    });
  }

  /* ─── L3 Timeline line chart ─── */
  function ensureTimelineChart(canvasId, existingChart) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    if (existingChart) return existingChart;
    const ctx = canvas.getContext('2d');

    const datasets = EMOTIONS.map((emo, idx) => ({
      label: emo.slice(0, 4),
      data: [],
      borderColor: EMO_COLORS[emo],
      backgroundColor: EMO_COLORS[emo] + '33',
      borderWidth: 2,
      pointRadius: 0,
      tension: 0.3,
      fill: false,
    }));

    // Extra dataset for dominant-switch markers (triangles)
    datasets.push({
      label: 'Switch',
      data: [],
      pointStyle: 'triangle',
      pointRadius: 10,
      pointBackgroundColor: '#000',
      pointBorderColor: '#FFD700',
      pointBorderWidth: 2,
      showLine: false,
      borderWidth: 0,
    });

    return new Chart(ctx, {
      type: 'line',
      data: { labels: [], datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 200 },
        scales: {
          x: {
            title: { display: true, text: 'Time (seconds)', color: '#000', font: { weight: 'bold' } },
            ticks: { color: '#000', maxTicksLimit: 10 },
            grid: { color: '#ddd' },
            min: 0,
          },
          y: {
            title: { display: true, text: 'Probability (%)', color: '#000', font: { weight: 'bold' } },
            min: 0, max: 100,
            ticks: { color: '#000', stepSize: 20 },
            grid: { color: '#ddd' },
          }
        },
        plugins: {
          legend: { display: false },  // We use custom legend chips
          tooltip: {
            mode: 'index',
            intersect: false,
          }
        },
        interaction: {
          mode: 'nearest',
          axis: 'x',
          intersect: false,
        }
      }
    });
  }

  /* ═══════════════ UPDATE MODE PANELS ═══════════════ */
  function updateModePanel() {
    const o = latestModeOutput || {};

    switch (currentMode) {
      /* ── M1: Dining Single ── */
      case 'm1': {
        const state = o.state || 'idle';
        const elapsed = o.elapsed || 0;
        const timerEl   = document.getElementById('timer-display');
        const startBtn  = document.getElementById('ctrl-start');
        const stopBtn   = document.getElementById('m1-stop');
        const settleCard = document.getElementById('settle-m1');
        const pauseBanner = document.getElementById('m1-pause');
        const focusInfo = document.getElementById('m1-focus-info');

        // Timer text — stopwatch (user controls Start/Stop, no countdown)
        if (timerEl) {
          if (state === 'running') timerEl.textContent = formatTimer(elapsed);
          else if (state === 'done') timerEl.textContent = 'Done!';
          else timerEl.textContent = '--:--';
        }

        // Start / Stop visibility
        if (startBtn) {
          if (state === 'running') {
            startBtn.style.display = 'none';
          } else {
            startBtn.style.display = '';
            startBtn.textContent = 'Start';
            startBtn.disabled = false;
          }
        }
        if (stopBtn) stopBtn.style.display = state === 'running' ? '' : 'none';

        // Focus target hint (idle/done: helpful; running: locked)
        if (focusInfo) {
          if (state === 'running') {
            focusInfo.textContent = `Tracking Person ${selectedTrackId ?? '?'} · locked`;
          } else if (selectedTrackId !== null) {
            focusInfo.textContent = `Focus: Person ${selectedTrackId} · click another face to change`;
          } else {
            focusInfo.textContent = 'Auto-focus: largest face · click any face to override';
          }
        }

        // Pause banner (running only)
        if (pauseBanner) {
          if (state === 'running' && o.paused) {
            pauseBanner.style.display = '';
            const sub = document.getElementById('m1-pause-sub');
            if (sub) {
              const tid = selectedTrackId ?? '?';
              const secs = (o.pause_seconds || 0).toFixed(1);
              const timeout = o.focus_timeout || 10;
              const remainSec = Math.max(0, timeout - (o.pause_seconds || 0)).toFixed(1);
              sub.textContent = `Person ${tid} lost ${secs}s ago · session auto-ends in ${remainSec}s`;
            }
          } else {
            pauseBanner.style.display = 'none';
          }
        }

        // Current emotion (running/done); placeholder in idle
        const emojiEl = document.getElementById('m1-cur-emoji');
        const nameEl  = document.getElementById('m1-cur-name');
        const pctEl   = document.getElementById('m1-cur-pct');
        if (state !== 'idle') {
          const curDom = o.current_dominant || 'neutral';
          const curConf = Math.round((o.current_conf || 0) * 100);
          if (emojiEl) emojiEl.textContent = EMOJI_MAP[curDom] || '\u{1f610}';
          if (nameEl)  nameEl.textContent  = curDom.charAt(0).toUpperCase() + curDom.slice(1);
          if (pctEl)   pctEl.textContent   = curConf + '%';
        } else {
          if (emojiEl) emojiEl.textContent = '\u{1f610}';
          if (nameEl)  nameEl.textContent  = 'Idle';
          if (pctEl)   pctEl.textContent   = '—';
        }

        // Live satisfaction ring
        const liveSat = state !== 'idle' ? (o.live_satisfaction || 0) : 0;
        const circ = 207.345;
        const liveRing = document.getElementById('m1-live-ring');
        const liveVal  = document.getElementById('m1-live-val');
        if (liveRing) liveRing.style.strokeDashoffset = circ * (1 - liveSat / 100);
        if (liveVal)  liveVal.textContent = liveSat + '%';

        // Live pie (cumulative distribution)
        pieChartM1 = ensurePieChart('pie-m1', pieChartM1);
        updatePieChart(pieChartM1, o.live_distribution || {});

        // Timeline line chart (7 emotions)
        lineChartM1 = ensureTimelineChart('timeline-m1', lineChartM1);
        if (lineChartM1) {
          const timeline = o.timeline || [];
          lineChartM1.data.labels = timeline.map(p => (p.t || 0).toFixed(1) + 's');
          EMOTIONS.forEach((emo, idx) => {
            lineChartM1.data.datasets[idx].data = timeline.map(p => (p.probs?.[emo] || 0) * 100);
          });
          if (lineChartM1.data.datasets[7]) lineChartM1.data.datasets[7].data = [];  // no markers
          lineChartM1.update('none');
        }

        // Static legend chips
        const legendEl = document.getElementById('m1-legend');
        if (legendEl && !legendEl.dataset.built) {
          legendEl.innerHTML = EMOTIONS.map(e =>
            `<span class="legend-chip" style="background:${EMO_COLORS[e]}">${e.slice(0,4)}</span>`
          ).join('');
          legendEl.dataset.built = '1';
        }

        // Done → settle card
        if (state === 'done' && o.result && settleCard) {
          settleCard.style.display = '';
          const r = o.result;
          const vEl = document.getElementById('m1-verdict-big');
          if (vEl) vEl.textContent = r.verdict || '—';
          document.getElementById('m1-pos').style.width = Math.round((r.positive_ratio||0)*100) + '%';
          document.getElementById('m1-pos-v').textContent = Math.round((r.positive_ratio||0)*100) + '%';
          document.getElementById('m1-neu').style.width = Math.round((r.neutral_ratio||0)*100) + '%';
          document.getElementById('m1-neu-v').textContent = Math.round((r.neutral_ratio||0)*100) + '%';
          document.getElementById('m1-neg').style.width = Math.round((r.negative_ratio||0)*100) + '%';
          document.getElementById('m1-neg-v').textContent = Math.round((r.negative_ratio||0)*100) + '%';
          const mainEl = document.getElementById('m1-main');
          if (mainEl) mainEl.innerHTML =
            `Main emotion <span class="type-badge" data-type="${r.main_emotion||'neutral'}">${(r.main_emotion||'neutral').toUpperCase()}</span> · Satisfaction ${r.satisfaction||0}%`;
          const samplesEl = document.getElementById('m1-samples');
          if (samplesEl) samplesEl.textContent = `${r.n_samples || 0} samples over ${((o.elapsed || 0)).toFixed(1)}s`;
        } else if (settleCard && state !== 'done') {
          settleCard.style.display = 'none';
        }
        break;
      }

      /* ── M2: CODE RED ── */
      case 'm2': {
        const risk = o.risk_level || 0;
        const riskPct = Math.round(risk * 100);
        const alarm = !!o.alarm;
        const trigger = o.trigger;
        const banner = o.banner_text || '';

        document.getElementById('m2-risk-t').textContent = 'Risk: ' + riskPct + '%';
        document.getElementById('m2-risk-f').style.width = Math.min(100, riskPct) + '%';
        const alarmEl = document.getElementById('m2-alarm');
        alarmEl.className = 'alarm-indicator' + (alarm ? ' alarm-on' : '');
        alarmEl.textContent = alarm ? '\u{1f6a8} ALARM: ' + (trigger||'active') : '✅ No Alarm';
        document.getElementById('m2-threat').textContent = alarm ? 'HIGH THREAT' : 'Normal';

        // Explosive effects
        const bannerOverlay = document.getElementById('banner-overlay');
        const bannerText = document.getElementById('banner-text');
        if (alarm && banner) {
          document.body.classList.add('code-red-active');
          if (bannerOverlay) { bannerOverlay.classList.add('show'); bannerText.textContent = banner; }
        } else {
          document.body.classList.remove('code-red-active');
          if (bannerOverlay) bannerOverlay.classList.remove('show');
        }

        // Pie chart
        pieChartL2 = ensurePieChart('pie-l2', pieChartL2);
        updatePieChart(pieChartL2, o.distribution);
        break;
      }

      /* ── M3: Audience Reactions ── */
      case 'm3': {
        const dominant = o.dominant || 'neutral';
        const valence = o.valence || 0;
        const timeline = o.timeline || [];
        const markers = o.markers || [];

        // Dominant display
        document.getElementById('m3-dom').textContent = dominant;
        document.getElementById('m3-dom').style.color = EMO_COLORS[dominant] || '#000';
        document.getElementById('m3-val').textContent = valence.toFixed(3);

        // Pie chart (cumulative distribution)
        pieChartL3 = ensurePieChart('pie-l3', pieChartL3);
        updatePieChart(pieChartL3, o.distribution);

        // ── Timeline line chart ──
        lineChartL3 = ensureTimelineChart('timeline-l3', lineChartL3);
        if (lineChartL3 && timeline.length > 0) {
          // Update labels (x = time)
          lineChartL3.data.labels = timeline.map(p => p.t.toFixed(1) + 's');
          // Update each emotion's dataset
          EMOTIONS.forEach((emo, idx) => {
            lineChartL3.data.datasets[idx].data = timeline.map(p => (p.probs[emo] || 0) * 100);
          });

          // Add marker annotations as vertical lines at dominant-switch times
          // (Simple approach: use scatter dataset for markers)
          if (markers.length > 0) {
            const markerDataset = lineChartL3.data.datasets[7]; // marker dataset
            if (markerDataset) {
              markerDataset.data = markers.map(m => ({ x: m.t.toFixed(1)+'s', y: 100 }));
            }
          }

          lineChartL3.update('none');
        }

        // Build legend
        const legend = document.getElementById('m3-legend');
        if (legend) {
          legend.innerHTML = EMOTIONS.map(e =>
            `<span class="legend-chip" style="background:${EMO_COLORS[e]}">${e.slice(0,4)}</span>`
          ).join('');
        }
        break;
      }

      /* ── M4: Speech Coach ── */
      case 'm4': {
        const state = o.state || 'idle';
        const remaining = o.remaining || 0;
        const timerEl = document.getElementById('timer-display');
        const startBtn = document.getElementById('ctrl-start');
        const settleCard = document.getElementById('settle-m4');

        if (timerEl) {
          if (state === 'running') timerEl.textContent = formatTimer(remaining);
          else if (state === 'idle') timerEl.textContent = '--:--';
          else if (state === 'generating') timerEl.textContent = 'Analyzing...';
          else if (state === 'done') timerEl.textContent = 'Done!';
        }
        if (startBtn && state !== 'running' && state !== 'generating') {
          startBtn.textContent = state === 'done' ? 'Retry' : 'Start';
          startBtn.disabled = false;
        }

        if ((state === 'done' || state === 'generating') && o.result && settleCard) {
          settleCard.style.display = '';
          const r = o.result;
          document.getElementById('m4-pos').textContent = Math.round((r.positivity||0)*100) + '%';
          document.getElementById('m4-anx').textContent = Math.round((r.anxiety||0)*100) + '%';
          document.getElementById('m4-exp').textContent = Math.round((r.expressiveness||0)*100) + '%';
          document.getElementById('m4-neu').textContent = Math.round((r.neutral_pct||0)*100) + '%';
          document.getElementById('m4-adv').textContent = '\u{1f4a1} ' + (r.advice || 'Keep practicing!');
          document.getElementById('m4-source').textContent = r.advice_source === 'llm' ? 'AI Coach' : 'Rule-based tips';

          // Simple timeline sparkline
          if (r.timeline && r.timeline.length > 0) {
            const tl = r.timeline;
            const maxT = tl[tl.length-1].t || 1;
            const points = tl.map(p => {
              const x = (p.t / maxT * 100).toFixed(1);
              const y = ((1 - (p.valence + 1) / 2) * 100).toFixed(1);
              return `${x},${y}`;
            }).join(' ');
            document.getElementById('m4-timeline').innerHTML = `
              <svg viewBox="0 0 100 100" class="coach-sparkline">
                <polyline points="${points}" fill="none" stroke="var(--c-happiness)" stroke-width="2"/>
              </svg>`;
          }
        } else if (settleCard && state !== 'done' && state !== 'generating') {
          settleCard.style.display = 'none';
        }
        break;
      }

      /* ── M7: Model Compare ── */
      case 'm7': {
        const status = o.status || 'no_focus';
        const statusEl = document.getElementById('m7-status');
        const bodyEl = document.getElementById('m7-matrix-body');
        const focusInfoEl = document.getElementById('m7-focus-info');
        const dropdown = document.getElementById('m7-personalized-select');

        // Populate personalized dropdown once (user1..user6 from /models)
        if (dropdown && !dropdown.dataset.built) {
          dropdown.dataset.built = 'loading';
          fetch('/models').then(r => r.json()).then(data => {
            const users = (data.models || []).filter(m => /^user\d+$/.test(m.key));
            if (!users.length) {
              dropdown.innerHTML = '<option value="">No personalized models</option>';
              return;
            }
            dropdown.innerHTML = users.map(m => {
              const dis = m.available ? '' : ' disabled';
              const tag = m.available ? '' : ' (missing)';
              return `<option value="${m.key}"${dis}>${m.label}${tag}</option>`;
            }).join('');
            // Sync to server state — server may already hold user3 from a prior
            // m7 visit; hard-coding user1 here would silently misrepresent it.
            dropdown.value = o.personalized_key || 'user1';
            dropdown.disabled = false;
            dropdown.dataset.built = '1';
            dropdown.addEventListener('change', () => {
              if (dropdown.value) wsSend({ type: 'set_compare_personalized', key: dropdown.value });
            });
          }).catch(err => {
            console.warn('m7 personalized fetch failed:', err);
            dropdown.innerHTML = '<option value="user1">user1</option>';
            dropdown.dataset.built = '1';
          });
        } else if (dropdown && dropdown.dataset.built === '1' && o.personalized_key
                   && dropdown.value !== o.personalized_key) {
          // Server state moved (e.g. reconnection) — passively resync.
          dropdown.value = o.personalized_key;
        }

        // Auto-focus single-face scenario (Q4a)
        if (selectedTrackId === null && latestFaces.length === 1) {
          autoFocusLargestFace();
        }

        if (status === 'no_focus') {
          // Server cleared focus (5s timeout). Drop our stale selectedTrackId
          // so autoFocusLargestFace can re-arm when a face reappears.
          if (selectedTrackId !== null) {
            selectedTrackId = null;
            selectedLostSince = null;
            lastSelectedFace = null;
          }
          if (statusEl) {
            statusEl.style.display = '';
            statusEl.textContent = latestFaces.length > 1
              ? 'Multiple faces — click one to start comparing.'
              : 'Click a face on the video to start comparing.';
          }
          if (bodyEl) bodyEl.innerHTML = '';
          if (focusInfoEl) focusInfoEl.textContent = 'No focus';
          break;
        }
        if (status === 'focus_lost') {
          if (statusEl) {
            statusEl.style.display = '';
            const lost = o.lost_seconds || 0;
            const remain = Math.max(0, 5 - lost).toFixed(1);
            statusEl.textContent = `Person ${o.focus_track_id} lost — waiting… clears in ${remain}s`;
          }
          if (focusInfoEl) focusInfoEl.textContent = `Person ${o.focus_track_id} (lost)`;
          break;
        }

        // status === 'active'
        if (statusEl) statusEl.style.display = 'none';
        if (focusInfoEl) focusInfoEl.textContent = `Comparing Person ${o.focus_track_id}`;

        const results = o.results || {};
        const keys = o.compare_keys || [];
        if (bodyEl) {
          bodyEl.innerHTML = keys.map(k => {
            const r = results[k];
            if (!r) {
              const empty = EMOTIONS.map(() => `<td class="m7-cell m7-empty">—</td>`).join('');
              return `<tr><td class="m7-modelname m7-missing">${k} (unavailable)</td>${empty}</tr>`;
            }
            const modelLabel = (r.label || k).replace(/^(General · |Original \(|Personalized · )/, m => m);
            const topEmotion = r.dominant;
            const cells = EMOTIONS.map(e => {
              const pct = Math.round((r.probs[e] || 0) * 100);
              const isTop = e === topEmotion;
              const color = EMO_COLORS[e] || '#ccc';
              const style = isTop ? `background:${color}AA; font-weight:900;` : '';
              const cls = 'm7-cell' + (isTop ? ' m7-cell-top' : '');
              return `<td class="${cls}" style="${style}">${pct}%</td>`;
            }).join('');
            return `<tr><td class="m7-modelname">${modelLabel}</td>${cells}</tr>`;
          }).join('');
        }
        break;
      }

      /* ── M6: Dining Group ── */
      case 'm6': {
        const state = o.state || 'idle';
        const elapsed = o.elapsed || 0;
        const timerEl  = document.getElementById('timer-display');
        const startBtn = document.getElementById('ctrl-start');
        const stopBtn  = document.getElementById('m6-stop');
        const settleCard = document.getElementById('settle-m6');

        // Timer — stopwatch (user controls Start/Stop, no countdown)
        if (timerEl) {
          if (state === 'running') timerEl.textContent = formatTimer(elapsed);
          else if (state === 'done') timerEl.textContent = 'Done!';
          else timerEl.textContent = '--:--';
        }
        if (startBtn) {
          if (state === 'running') { startBtn.style.display = 'none'; }
          else { startBtn.style.display = ''; startBtn.textContent = 'Start'; startBtn.disabled = false; }
        }
        if (stopBtn) stopBtn.style.display = state === 'running' ? '' : 'none';

        // Header cells
        const peopleEl = document.getElementById('m6-people');
        const bucketEl = document.getElementById('m6-bucket');
        const totalEl  = document.getElementById('m6-total');
        const uniqueEl = document.getElementById('m6-unique');
        if (peopleEl) peopleEl.textContent = o.current_confirmed_people || 0;
        if (bucketEl) bucketEl.textContent = (o.bucket_size || 2) + 's';
        if (totalEl)  totalEl.textContent  = o.total_person_windows || 0;
        if (uniqueEl) uniqueEl.textContent = o.unique_people || 0;

        // Line chart — 7 emotion counts across bucket close times
        barChartM6 = ensureCountLineChart('line-m6', barChartM6);
        if (barChartM6) {
          const timeline = o.timeline || [];
          barChartM6.data.labels = timeline.map(p => (p.t || 0).toFixed(1) + 's');
          EMOTIONS.forEach((emo, idx) => {
            barChartM6.data.datasets[idx].data = timeline.map(p => p.counts?.[emo] || 0);
          });
          barChartM6.update('none');
        }

        // Legend (built once)
        const legendM6 = document.getElementById('m6-legend');
        if (legendM6 && !legendM6.dataset.built) {
          legendM6.innerHTML = EMOTIONS.map(e =>
            `<span class="legend-chip" style="background:${EMO_COLORS[e]}">${e.slice(0,4)}</span>`
          ).join('');
          legendM6.dataset.built = '1';
        }

        // Pie chart (cumulative)
        pieChartM6 = ensurePieChart('pie-m6', pieChartM6);
        updatePieChart(pieChartM6, o.live_distribution || {});

        // Cumulative counts list
        const countsEl = document.getElementById('m6-counts');
        if (countsEl) {
          const cc = o.cumulative_counts || {};
          countsEl.innerHTML = EMOTIONS.map(e =>
            `<div class="m6-count-row"><span class="m6-count-swatch" style="background:${EMO_COLORS[e]}"></span><span class="m6-count-label">${e}</span><span class="m6-count-val">${cc[e] || 0}</span></div>`
          ).join('');
        }

        // Done → settle card
        if (state === 'done' && o.result && settleCard) {
          settleCard.style.display = '';
          const r = o.result;
          const vEl = document.getElementById('m6-verdict-big');
          if (vEl) vEl.textContent = r.verdict || '—';
          document.getElementById('m6-pos').style.width = Math.round((r.positive_ratio||0)*100) + '%';
          document.getElementById('m6-pos-v').textContent = Math.round((r.positive_ratio||0)*100) + '%';
          document.getElementById('m6-neu').style.width = Math.round((r.neutral_ratio||0)*100) + '%';
          document.getElementById('m6-neu-v').textContent = Math.round((r.neutral_ratio||0)*100) + '%';
          document.getElementById('m6-neg').style.width = Math.round((r.negative_ratio||0)*100) + '%';
          document.getElementById('m6-neg-v').textContent = Math.round((r.negative_ratio||0)*100) + '%';
          const mainEl = document.getElementById('m6-main');
          if (mainEl) mainEl.innerHTML =
            `Dominant <span class="type-badge" data-type="${r.dominant||'neutral'}">${(r.dominant||'neutral').toUpperCase()}</span> · Room satisfaction ${r.satisfaction||0}%`;
          const samplesEl = document.getElementById('m6-samples');
          if (samplesEl) samplesEl.textContent = `${r.total_person_windows || 0} person-windows · ${r.unique_people || 0} unique people`;
        } else if (settleCard && state !== 'done') {
          settleCard.style.display = 'none';
        }
        break;
      }

      /* ── M5: Mimic Game ── */
      case 'm5': {
        const tgt = o.target || 'happiness';
        const pTgt = o.p_target || 0;
        const score = o.score || 0;
        const combo = o.combo || 0;
        const timeLeft = o.time_left || 0;
        const round = o.round || 0;
        const gameOver = o.game_over;
        const best = o.best || 0;

        document.getElementById('m5-tgt').textContent = EMOJI_MAP[tgt] || '\u{1f604}';
        const circ = 175.929;
        const ring = document.getElementById('m5-ring');
        if (ring) {
          ring.style.strokeDashoffset = circ * (1 - Math.min(1, pTgt));
          ring.style.stroke = EMO_COLORS[tgt] || '#FFD700';
        }
        document.getElementById('m5-val').textContent = Math.round(pTgt * 100) + '%';
        document.getElementById('m5-score').textContent = score;
        document.getElementById('m5-combo').textContent = 'x' + combo;
        document.getElementById('m5-round').textContent = round;
        document.getElementById('m5-time').textContent = formatTimer(timeLeft);

        // Game over
        const goCard = document.getElementById('m5-gameover');
        if (gameOver && goCard) {
          goCard.style.display = '';
          document.getElementById('m5-final').textContent = score;
          document.getElementById('m5-best').textContent = best;
          // Show replay button
          const replay = document.getElementById('m5-replay');
          if (replay) replay.style.display = '';
          const startBtn = document.getElementById('m5-start-btn');
          if (startBtn) startBtn.style.display = 'none';
        }
        break;
      }
    }
  }

  function formatTimer(seconds) {
    const m = Math.floor(Math.max(0, seconds) / 60);
    const s = Math.floor(Math.max(0, seconds) % 60);
    return `${m}:${s.toString().padStart(2,'0')}`;
  }

  /* ═══════════════ 60fps RENDER LOOP ═══════════════ */
  function renderLoop(time) {
    requestAnimationFrame(renderLoop);
    // frameCount is incremented in handleResult() for real backend FPS.
    if (time - lastFpsTime >= 1000) {
      displayFps = frameCount; frameCount = 0; lastFpsTime = time;
      $fpsBadge.textContent = displayFps + ' FPS';
    }
  }

})();
