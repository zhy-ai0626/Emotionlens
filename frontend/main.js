/* ═══════════════════════════════════════════════════
   EmotionLens — entry point (ES module). One model, many lenses.

   This file only wires the pieces together (dependency graph: DESIGN.md):
     js/config.js       constants; EMOTIONS / LENS_DEFS from GET /config
     js/dom.js          DOM + formatting helpers
     js/icons.js        SVG sprite icons and emotion glyphs
     js/transport.js    WebSocket + binary frame upload with backpressure
     js/delta.js        rebuilds the incremental timelines from the server
     js/camera.js       getUserMedia, capture, error messages
     js/overlay.js      face reticles on the video, click hit-testing
     js/focus.js        which face is followed (+ "out of view" timeout)
     js/sidebar.js      dominant reading + emotion channels
     js/models.js       model list + model picker (settings drawer)
     js/calibration.js  neutral-baseline controls (settings drawer)
     js/charts.js       local canvas charts, throttled and responsive
     js/lenses/*.js     one panel component per backend lens
     js/lenses/index.js views: what the navigation offers (core / More)

   Data flow: result message → state → render() once per animation frame.
   ═══════════════════════════════════════════════════ */
import { drawMesh } from './js/mesh.js';
import { JPEG_Q, MAX_INFLIGHT, WS_URL, LENS_DEFS, loadConfig, loadThemeColors } from './js/config.js';
import { Transport } from './js/transport.js';
import { DeltaDecoder } from './js/delta.js';
import { Camera, describeCameraError } from './js/camera.js';
import { Overlay } from './js/overlay.js';
import { Focus } from './js/focus.js';
import { Sidebar } from './js/sidebar.js';
import { ModelPicker } from './js/models.js';
import { CalibrationControl } from './js/calibration.js';
import { setText, setHidden, warnLimited } from './js/dom.js';
import { LENSES, VIEWS, DEFAULT_VIEW, viewOfMode } from './js/lenses/index.js';

const $ = (id) => document.getElementById(id);
const LOST_NOTICE_MS = 8000;   // a discarded recording deserves more than a glance
const STALE_RESULT_MS = 2500;  // connected but no results (backend stuck) → drop old faces

/* ═══════════════ State ═══════════════ */
const state = {
  view: null,          // id in VIEWS
  mode: null,          // backend lens of that view (m1 … m7)
  faces: [],
  frameW: 0,
  frameH: 0,
  output: {},          // latest mode_output of the current mode (deltas expanded)
  recording: [],       // lenses with a running recording, also behind other views
  connected: false,
  results: 0,          // result messages received (for the fps readout)
  lastResultAt: 0,
};
const lensStore = {};  // per-lens UI state that outlives its panel (e.g. chosen duration)
const viewMode = {};   // last variant chosen per view (Session: m1 / m6)

const transport = new Transport({
  url: WS_URL, maxInflight: MAX_INFLIGHT, onOpen, onClose, onMessage,
});
const send = (msg) => transport.sendJSON(msg);
const deltas = new DeltaDecoder(() => send({ type: 'resync' }));
const focus = new Focus(send);
const camera = new Camera($('webcam'));
let overlay = null;
let sidebar = null;
let picker = null;
let calibration = null;
let errorTimer;
let showsModelError = false;
let lensView = null;   // the mounted lens panel

/* What lens panels may use (see the contract in js/lenses/shared.js). */
const ctx = {
  send,
  /** Start / stop / reset the current lens. False when offline. */
  control: (action, duration) => send({
    type: 'control', mode: state.mode, action, ...(duration ? { duration } : {}),
  }),
  focus,
  get ready() { return camera.ready && state.connected; },
  get faces() { return state.faces; },
  store: (mode) => (lensStore[mode] ||= {}),
  requestRender: () => scheduleRender(),
};

/* ═══════════════ Render (at most once per animation frame) ═══════════════ */
let renderQueued = false;
function scheduleRender() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    render();
  });
}

function render() {
  const now = performance.now();
  const out = state.output;
  overlay.draw({
    faces: state.faces,
    frameW: state.frameW,
    frameH: state.frameH,
    selectedId: focus.selectedId,
    lostSeconds: focus.lostSeconds(now),
    labelFor: lensView?.overlayLabel ? (f) => lensView.overlayLabel(f, out) : null,
    compact: !!lensView?.compactLabels,
  });
  sidebar.render(state.faces, focus);
  const n = state.faces.length;
  setText($('face-count'), n === 1 ? '1 face' : `${n} faces`);
  try {
    lensView?.update(out);
  } catch (err) {
    warnLimited(`render:${state.mode}`, `Lens ${state.mode} failed to render:`, err);
  }
  const busy = !!lensView?.isBusy?.(out);
  const locked = state.mode === 'm1' && busy;
  $('clear-focus').disabled = locked;
  if (busy) setText($('model-error'), '');
  picker.setLocked(busy);
  calibration.setLocked(busy);
  renderVariantSwitch(busy);
}

/* ═══════════════ Views (navigation) ═══════════════ */
const lensAvailable = (mode) => !!LENSES[mode] && mode in LENS_DEFS;
const viewModes = (view) => VIEWS[view].modes.filter(lensAvailable);

/** Show a view; `mode` picks a variant (Session: m1 / m6). */
function selectView(view, mode) {
  if (!VIEWS[view] || !viewModes(view).length) view = DEFAULT_VIEW;
  const modes = viewModes(view);
  const next = modes.includes(mode) ? mode : (modes.includes(viewMode[view]) ? viewMode[view] : modes[0]);
  viewMode[view] = next;
  state.view = view;
  const def = VIEWS[view];

  for (const tab of document.querySelectorAll('.mode-tab')) {
    const active = tab.dataset.view === view;
    tab.classList.toggle('active', active);
    if (active) tab.setAttribute('aria-current', 'page');
    else tab.removeAttribute('aria-current');
  }
  // "More" shows which secondary view is open.
  const inMore = def.tier === 'more';
  $('more-btn').classList.toggle('active', inMore);
  setText($('more-label'), inMore ? def.title : 'More tools');
  $('more-icon').querySelector('use').setAttribute('href', `#${inMore ? def.icon : 'i-grid'}`);
  setText($('lens-title'), def.title);
  $('mode-icon').setAttribute('href', '#' + def.icon);
  document.title = `${def.title} — EmotionLens`;

  selectMode(next);
  const hash = view === DEFAULT_VIEW ? '' : `#${view}`;
  if (location.hash !== hash) history.replaceState(null, '', `${location.pathname}${location.search}${hash}`);
}

/** Mount the panel of one backend lens and tell the server. */
function selectMode(mode) {
  if (mode === state.mode) return;
  state.mode = mode;
  state.output = {};
  const lens = LENSES[mode];

  document.body.dataset.activeMode = mode;
  setText($('mode-panel-title'), lens.panel || LENS_DEFS[mode]?.title || mode);
  const dash = $('dashboard');
  dash.dataset.layout = lens.layout;
  dash.dataset.showBars = String(lens.bars);
  dash.dataset.showDominant = String(lens.dominant);

  // Server restarts timeline deltas with a full send after set_mode.
  deltas.reset();
  send({ type: 'set_mode', mode });

  try { lensView?.destroy?.(); } catch (err) { console.warn('Lens cleanup failed:', err); }
  const content = $('mode-content');
  content.replaceChildren();
  content.classList.remove('is-entering');
  void content.offsetWidth;            // restart the switch transition
  content.classList.add('is-entering');
  lensView = lens.create(ctx, content);
  scheduleRender();
}

/* Session's "One person / Everyone" switch (any view with variants). */
let variantKey = '';
function renderVariantSwitch(busy) {
  const box = $('variant-switch');
  const variants = VIEWS[state.view]?.variants;
  const modes = variants ? viewModes(state.view) : [];
  setHidden(box, modes.length < 2);
  if (modes.length < 2) return;
  const key = `${state.view}:${modes.join()}`;
  if (key !== variantKey) {
    variantKey = key;
    box.replaceChildren(...modes.map((m) => {
      const b = Object.assign(document.createElement('button'),
        { type: 'button', className: 'segmented__opt', textContent: variants[m] });
      b.dataset.mode = m;
      b.addEventListener('click', () => selectView(state.view, m));
      return b;
    }));
  }
  for (const b of box.children) {
    b.setAttribute('aria-pressed', String(b.dataset.mode === state.mode));
    b.disabled = busy && b.dataset.mode !== state.mode;
    b.title = b.disabled ? 'Stop the recording to switch' : '';
  }
}

function initNav() {
  for (const tab of document.querySelectorAll('.mode-tab')) {
    const view = tab.dataset.view;
    tab.hidden = !VIEWS[view] || !viewModes(view).length;
    tab.addEventListener('click', () => {
      selectView(view);
      if (tab.closest('.more-menu')) closeMoreMenu();
    });
  }
  window.addEventListener('hashchange', () => selectView(...routeFromHash()));
  initMoreMenu();
}

/** '#session' → ['session']; old links like '#m6' → ['session', 'm6']. */
function routeFromHash() {
  const h = location.hash.slice(1);
  if (VIEWS[h]) return [h];
  const v = viewOfMode(h);
  return v ? [v, h] : [DEFAULT_VIEW];
}

/* "More" menu: native Popover API (light dismiss, Esc) with a class
   fallback for older browsers; arrow keys move between items. */
const hasPopover = typeof HTMLElement.prototype.showPopover === 'function';
function initMoreMenu() {
  const btn = $('more-btn');
  const menu = $('more-menu');
  const items = () => [...menu.querySelectorAll('.mode-tab:not([hidden])')];
  const place = () => {
    const r = btn.getBoundingClientRect();
    menu.style.top = `${Math.round(r.bottom + 6)}px`;
    // right-aligned under the button (it sits at the end of the bar)
    const w = menu.offsetWidth;
    menu.style.left = `${Math.round(Math.max(8, Math.min(r.right - w, innerWidth - w - 8)))}px`;
  };
  window.addEventListener('resize', closeMoreMenu);
  btn.setAttribute('aria-expanded', 'false');
  if (hasPopover) {
    menu.addEventListener('toggle', (e) => {
      const open = e.newState === 'open';
      btn.setAttribute('aria-expanded', String(open));
      if (open) { place(); items()[0]?.focus(); }
    });
  } else {
    btn.removeAttribute('popovertarget');
    menu.removeAttribute('popover');
    menu.classList.add('more-menu--fallback');
    btn.addEventListener('click', () => {
      const open = !menu.classList.contains('is-open');
      menu.classList.toggle('is-open', open);
      btn.setAttribute('aria-expanded', String(open));
      if (open) { place(); items()[0]?.focus(); }
    });
    document.addEventListener('click', (e) => {
      if (!menu.contains(e.target) && !btn.contains(e.target)) closeMoreMenu();
    });
  }
  menu.addEventListener('keydown', (e) => {
    const list = items();
    const i = list.indexOf(document.activeElement);
    if (e.key === 'ArrowDown') { e.preventDefault(); list[(i + 1) % list.length]?.focus(); }
    if (e.key === 'ArrowUp') { e.preventDefault(); list[(i - 1 + list.length) % list.length]?.focus(); }
    if (e.key === 'Escape' && !hasPopover) { closeMoreMenu(); btn.focus(); }
  });
}
function closeMoreMenu() {
  const menu = $('more-menu');
  if (hasPopover) { if (menu.matches(':popover-open')) menu.hidePopover(); }
  else menu.classList.remove('is-open');
  $('more-btn').setAttribute('aria-expanded', 'false');
}

/* Settings drawer: native <dialog> (focus trap, Esc, backdrop). */
function initSettings() {
  const dialog = $('settings');
  $('settings-open').addEventListener('click', () => {
    updatePerf();
    dialog.showModal();
  });
  $('baseline').addEventListener('click', () => {
    updatePerf();
    dialog.showModal();
    $('calib-start').focus();
  });
  $('settings-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (e) => { if (e.target === dialog) dialog.close(); });   // backdrop
}

/* ═══════════════ Server messages ═══════════════ */
function onOpen() {
  state.connected = true;
  deltas.reset();
  setConnection(true, 'Connected');
  send({ type: 'set_mode', mode: state.mode });
  // Model choice and track IDs are per connection on the server: re-send the
  // model, and drop a focus whose ID belonged to the old connection.
  picker.resend();
  focus.forget();
  scheduleRender();
}

function onClose() {
  state.connected = false;
  // Running sessions live in that connection, also those behind another view.
  const lost = state.recording.length > 0 || !!lensView?.isBusy?.(state.output);
  state.recording = [];
  state.output = {};
  focus.forget();
  state.faces = [];              // don't leave frozen reticles over the live video
  setConnection(false, 'Reconnecting…');
  if (lost) showNotice('Connection lost. The current session was discarded.', LOST_NOTICE_MS);
  calibration.update();          // the baseline lived in that connection
  scheduleRender();
}

function onMessage(msg) {
  switch (msg.type) {
    case 'result': if (camera.stream) onResult(msg); break;
    case 'snapshot':
      if (msg.mode === state.mode) {
        state.output = deltas.expand(msg.mode, msg.mode_output);
        state.recording = msg.recording || [];
        scheduleRender();
      }
      break;
    case 'neutral_calib': calibration.update(msg); break;
    case 'model_changed':
      if (showsModelError) setText($('model-error'), '');   // not the lost-connection notice
      if (picker.handleChanged(msg)) {
        state.faces = [];
        focus.forget();          // new model = new tracker = new track IDs
        scheduleRender();
      }
      break;
    case 'model_error':
      picker.handleError(msg);
      showNotice(msg.error || 'Could not switch models.');
      showsModelError = true;
      break;
    default: break;              // 'dropped' acks are handled inside Transport
  }
}

function onResult(msg) {
  state.results++;
  state.lastResultAt = performance.now();
  state.faces = Array.isArray(msg.faces) ? msg.faces : [];
  state.recording = msg.recording || [];
  if (msg.frame_width > 0) state.frameW = msg.frame_width;
  if (msg.frame_height > 0) state.frameH = msg.frame_height;
  // Ignore mode payloads of an older mode that arrive after a switch.
  if (msg.mode === state.mode) state.output = deltas.expand(msg.mode, msg.mode_output || {}) || {};
  focus.sync(state.faces);
  try {
    lensView?.sync?.(state.output);
  } catch (err) {
    warnLimited(`sync:${state.mode}`, `Lens ${state.mode} sync failed:`, err);
  }
  scheduleRender();
}

/** Short message below the toolbar; goes away by itself. */
function showNotice(text, ms = 4200) {
  showsModelError = false;
  setText($('model-error'), text);
  clearTimeout(errorTimer);
  errorTimer = setTimeout(() => setText($('model-error'), ''), ms);
}

/* ═══════════════ Status + performance ═══════════════ */
function setConnection(connected, label) {
  const chip = $('conn-badge');
  chip.classList.toggle('connected', connected);
  setText(chip.querySelector('.conn-label'), label);
  chip.title = label;
}

let lastResults = 0;
let fps = 0;
function tick() {
  fps = state.connected ? state.results - lastResults : 0;
  lastResults = state.results;
  // Socket open but the backend stopped answering: don't keep showing the
  // last frame's reticles and numbers as if they were live.
  if (state.faces.length && performance.now() - state.lastResultAt > STALE_RESULT_MS) {
    state.faces = [];
    focus.clear();
    scheduleRender();
  }
  updatePerf();
}
function updatePerf() {
  const frames = camera.ready && state.connected ? fps : 0;
  const ms = frames && transport.latencyMs != null ? Math.round(transport.latencyMs) : '—';
  setText($('live-fps'), frames + ' FPS');
  setText($('live-latency'), ms + ' ms');
  setText($('fps-badge'), String(frames));
  setText($('latency-badge'), frames ? ms + ' ms' : '—');
}

function updateShareHint() {
  const { hostname, protocol, origin } = location;
  const isLocal = hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '[::1]';
  setText($('share-hint'),
    isLocal ? 'To let others open this page, start the server with python main.py --share and send them the https link it prints. Anyone with the link can use it.'
      : protocol === 'https:' ? `Others can open ${origin} to use this server.`
        : 'This page is served over plain HTTP, so the browser may block the camera. Use localhost or the https share link.');
}

/* ═══════════════ Camera ═══════════════ */
function showCameraMessage(message = '', busy = false) {
  $('cam-placeholder').hidden = false;
  $('cam-placeholder').classList.toggle('has-message', !!message);
  $('sensor').classList.remove('is-live');
  setText($('cam-status'), busy ? 'Connecting' : 'Camera off');
  setText($('cam-message'), message);
  setText($('cam-retry').querySelector('span'), message ? 'Retry' : 'Start camera');
  setHidden($('cam-stop'), true);
  setHidden($('cam-retry'), busy);
}

function applyVideoSize() {
  if (!camera.stream) return;
  const { width, height } = camera.size();
  setText($('cam-res-detail'), `${width}×${height}`);
  $('camera-wrapper').style.setProperty('--cam-ar', String(width / height));
}

async function startCamera() {
  showCameraMessage('Allow camera access in your browser to begin.', true);
  try {
    await camera.start();
    applyVideoSize();
    $('cam-placeholder').hidden = true;
    $('sensor').classList.add('is-live');
    setText($('cam-status'), 'Live');
    $('cam-stop').hidden = false;
    camera.startLoop(sendFrame);
    scheduleRender();
  } catch (err) {
    camera.stop();
    showCameraMessage(describeCameraError(err));
  }
}

function stopCamera(message = '') {
  camera.stop();
  transport.cancelEncode();
  send({ type: 'camera_off' });
  focus.forget();
  state.faces = [];
  state.output = {};
  setText($('cam-res-detail'), '—');
  showCameraMessage(message);
  updatePerf();
  scheduleRender();
}

function setupStage() {
  const sensor = $('sensor');
  const button = $('expand');
  function expand(on) {
    sensor.classList.toggle('expanded', on);
    button.setAttribute('aria-pressed', String(on));
    button.title = on ? 'Exit expanded view' : 'Expand camera';
    button.setAttribute('aria-label', button.title);
    button.querySelector('use').setAttribute('href', on ? '#i-close' : '#i-expand');
    for (const other of document.querySelectorAll('header, .dashboard > :not(.sensor)')) other.inert = on;
    button.focus({ preventScroll: true });
  }
  button.addEventListener('click', () => expand(!sensor.classList.contains('expanded')));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && sensor.classList.contains('expanded')) expand(false);
  });
  const mesh = $('mesh');
  let drawId;
  new ResizeObserver(() => {
    cancelAnimationFrame(drawId);
    drawId = requestAnimationFrame(() => drawMesh(mesh));
  }).observe(mesh);
  $('cam-retry').addEventListener('click', startCamera);
  $('cam-stop').addEventListener('click', () => {
    stopCamera();
    $('cam-retry').focus({ preventScroll: true });
  });
  $('webcam').addEventListener('resize', applyVideoSize);
  camera.onEnded = () => stopCamera(describeCameraError({ name: 'CameraEndedError' }));
  window.addEventListener('pagehide', () => { if (camera.stream) stopCamera(); });
}

function sendFrame() {
  if (!camera.ready || !transport.canSend()) return;
  const canvas = camera.grab();
  if (canvas) transport.sendFrame(canvas, JPEG_Q);
}

/* ═══════════════ Overlay clicks ═══════════════ */
function onOverlayClick(e) {
  // One person: the recorded person is fixed, but a paused recording can be
  // continued by clicking a face.
  if (state.mode === 'm1' && lensView.isBusy(state.output) && !state.output.paused) return;
  const face = overlay.hitTest(e.clientX, e.clientY, state.faces, state.frameW, state.frameH);
  if (face) focus.select(face);
  else if (focus.active) focus.clear();     // empty space → back to the group
  scheduleRender();
}

/* ═══════════════ Init ═══════════════ */
async function init() {
  await loadConfig();            // EMOTIONS + LENS_DEFS from the backend
  loadThemeColors();             // channel colours from styles.css

  overlay = new Overlay($('overlay'), scheduleRender);
  sidebar = new Sidebar();
  picker = new ModelPicker($('model-select'), send);
  picker.init();
  calibration = new CalibrationControl(send, () => camera.ready);

  initNav();
  initSettings();
  $('overlay').addEventListener('click', onOverlayClick);
  $('clear-focus').addEventListener('click', () => { focus.clear(); scheduleRender(); });
  setupStage();
  updateShareHint();

  selectView(...routeFromHash());
  // Camera access starts only on a user gesture.
  $('loading-overlay').classList.add('hidden');

  transport.connect();
  setInterval(tick, 1000);
}

init().catch((err) => {
  console.error('EmotionLens failed to start:', err);
  setText(document.querySelector('.loader__text'), 'EmotionLens could not start. Open the browser console for details.');
});
