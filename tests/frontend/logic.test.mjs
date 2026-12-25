// Unit tests for the pure frontend logic. Run: node --test tests/frontend/*.test.mjs
// (tests/test_frontend_js.py runs this from pytest when Node is installed.)
import test from 'node:test';
import assert from 'node:assert/strict';

import { formatTimer, withAlpha, esc, pct } from '../../frontend/js/dom.js';
import { DeltaDecoder } from '../../frontend/js/delta.js';
import { Focus, LOST_TIMEOUT_MS } from '../../frontend/js/focus.js';
import { faceAt, toFrameCoords } from '../../frontend/js/overlay.js';
import { groupSummary } from '../../frontend/js/sidebar.js';
import { captureSize, describeCameraError } from '../../frontend/js/camera.js';
import { VIEWS, LENSES, viewOfMode, DEFAULT_VIEW } from '../../frontend/js/lenses/index.js';
import { mimicRunning } from '../../frontend/js/lenses/mimic.js';
import { calibrationView, CalibrationControl } from '../../frontend/js/calibration.js';
import { EMOTIONS, LENS_DEFS, LIMITS, loadConfig } from '../../frontend/js/config.js';

const face = (id, bbox, dominant = 'neutral', p = 0.9) => ({
  track_id: id, bbox, dominant, conf: p, probs: { [dominant]: p },
});

test('formatTimer: stopwatch rounds down, countdown rounds up', () => {
  assert.equal(formatTimer(9.6), '0:09');
  assert.equal(formatTimer(9.6, { countdown: true }), '0:10');
  assert.equal(formatTimer(65), '1:05');
  assert.equal(formatTimer(-3), '0:00');
  assert.equal(formatTimer(undefined), '0:00');
});

test('dom helpers', () => {
  assert.equal(withAlpha('#ff0000', 0.5), 'rgba(255, 0, 0, 0.5)');
  assert.equal(withAlpha('#0f0', 1), 'rgba(0, 255, 0, 1)');
  assert.equal(withAlpha('red', 0.5), 'red');
  assert.equal(esc('<b a="1">&'), '&lt;b a=&quot;1&quot;&gt;&amp;');
  assert.equal(pct(0.456), 46);
  assert.equal(pct(null), 0);
});

test('DeltaDecoder keeps the array identity when nothing new arrived', () => {
  const resyncs = [];
  const d = new DeltaDecoder(() => resyncs.push(1));
  const a = d.expand('m3', { timeline: { $delta: 1, reset: true, items: [{ t: 1 }], len: 1 } }).timeline;
  const b = d.expand('m3', { timeline: { $delta: 1, reset: false, items: [], len: 1 } }).timeline;
  assert.equal(a, b);
  const c = d.expand('m3', { timeline: { $delta: 1, reset: false, items: [{ t: 2 }], len: 2 } }).timeline;
  assert.notEqual(c, a);
  assert.deepEqual(c.map((p) => p.t), [1, 2]);
  assert.equal(resyncs.length, 0);
});

test('DeltaDecoder trims to len and asks for a resync once on a gap', () => {
  const resyncs = [];
  const d = new DeltaDecoder(() => resyncs.push(1));
  d.expand('m3', { timeline: { $delta: 1, reset: true, items: [1, 2, 3], len: 3 } });
  const t = d.expand('m3', { timeline: { $delta: 1, reset: false, items: [4], len: 3 } }).timeline;
  assert.deepEqual(t, [2, 3, 4]);
  d.expand('m3', { timeline: { $delta: 1, reset: false, items: [5], len: 9 } });   // missed points
  d.expand('m3', { timeline: { $delta: 1, reset: false, items: [6], len: 9 } });
  assert.equal(resyncs.length, 1);
  // nested result.timeline (m4)
  const out = d.expand('m4', { result: { timeline: { $delta: 1, reset: true, items: [7], len: 1 } } });
  assert.deepEqual(out.result.timeline, [7]);
});

test('Focus: select, lost timeout, auto-focus largest', () => {
  const sent = [];
  const f = new Focus((m) => { sent.push(m); return true; });
  const a = face(1, [0, 0, 100, 100]);
  const b = face(2, [200, 0, 150, 150]);
  assert.equal(f.autoFocusLargest([a, b]), true);
  assert.equal(f.selectedId, 2);
  assert.deepEqual(sent.at(-1), { type: 'set_focus', track_id: 2 });

  f.sync([a], 1000);                       // b missing → lost
  assert.equal(f.isLost, true);
  assert.equal(f.face, b);                 // last snapshot kept
  f.sync([a], 1000 + LOST_TIMEOUT_MS + 1); // past the timeout → cleared
  assert.equal(f.active, false);
  assert.deepEqual(sent.at(-1), { type: 'set_focus', track_id: null });
  assert.equal(f.autoFocusLargest([]), false);
});

test('Focus.forget drops the selection without a message', () => {
  const sent = [];
  const f = new Focus((m) => { sent.push(m); return true; });
  f.select(face(3, [0, 0, 10, 10]));
  f.forget();
  assert.equal(f.active, false);
  assert.equal(sent.length, 1);
});

test('overlay hit test: mirrored x, smallest box wins', () => {
  const big = face(1, [100, 100, 300, 300]);
  const small = face(2, [150, 150, 100, 100]);
  assert.equal(faceAt([big, small], 200, 200), small);
  assert.equal(faceAt([big, small], 120, 120), big);
  assert.equal(faceAt([big, small], 10, 10), null);
  // a click at the left edge of a 640 px display is the right edge of the frame
  const p = toFrameCoords(0, 0, { left: 0, top: 0, width: 320, height: 240 }, 640, 480);
  assert.deepEqual(p, { x: 640, y: 0 });
});

test('groupSummary averages all faces', () => {
  assert.equal(groupSummary([]), null);
  const s = groupSummary([
    { probs: { happiness: 1, neutral: 0 } },
    { probs: { happiness: 0, neutral: 0.5 } },
  ], ['neutral', 'happiness']);
  assert.equal(s.dominant, 'happiness');
  assert.equal(s.probs.neutral, 0.25);
  assert.equal(s.isGroup, true);
});

test('captureSize keeps the aspect ratio and never upscales', () => {
  assert.deepEqual(captureSize(640, 480), { w: 640, h: 480 });
  assert.deepEqual(captureSize(1280, 720), { w: 853, h: 480 });   // was squashed to 640×480
  assert.deepEqual(captureSize(480, 640), { w: 480, h: 640 });    // portrait phone
  assert.deepEqual(captureSize(320, 240), { w: 320, h: 240 });
  assert.deepEqual(captureSize(0, 0), { w: 640, h: 480 });
});

test('camera errors map to actionable messages', () => {
  assert.match(describeCameraError({ name: 'NotAllowedError' }), /permission/i);
  assert.match(describeCameraError({ name: 'NotReadableError' }), /busy/i);
  assert.match(describeCameraError({ name: 'InsecureContextError' }), /HTTPS|localhost/);
  assert.match(describeCameraError(new Error('boom')), /boom/);
});

test('views cover every backend lens exactly once; core = Live + Session', () => {
  const backendLenses = Object.keys(LENS_DEFS).filter((m) => m !== 'm0');
  const viewModes = Object.values(VIEWS).flatMap((v) => v.modes);
  assert.deepEqual([...viewModes].sort(), [...backendLenses].sort());
  assert.equal(new Set(viewModes).size, viewModes.length);
  for (const m of viewModes) assert.ok(LENSES[m], `no panel for ${m}`);
  const core = Object.keys(VIEWS).filter((v) => VIEWS[v].tier === 'core');
  assert.deepEqual(core, ['live', 'session']);
  assert.equal(viewOfMode('m6'), 'session');
  assert.equal(viewOfMode('m0'), DEFAULT_VIEW);
  assert.equal(viewOfMode('nope'), null);
});

test('mimic running state is inferred when the backend sends no "state"', () => {
  assert.equal(mimicRunning({}), false);
  assert.equal(mimicRunning({ round: 2, game_over: false }), true);
  assert.equal(mimicRunning({ round: 10, game_over: true }), false);
  assert.equal(mimicRunning({ state: 'idle', round: 1 }), false);
});

test('fallback class list is the backend order', () => {
  assert.deepEqual(EMOTIONS, ['neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust', 'fear']);
});

test('loadConfig takes the "Uncertain" limit from the backend', async () => {
  const [before, realFetch] = [LIMITS.uncertainBelow, globalThis.fetch];
  const reply = (cfg) => { globalThis.fetch = async () => ({ ok: true, json: async () => cfg }); };
  try {
    reply({ uncertain_below: 0.5 });
    await loadConfig();
    assert.equal(LIMITS.uncertainBelow, 0.5);
    reply({});                                   // an older backend: keep the last value
    await loadConfig();
    assert.equal(LIMITS.uncertainBelow, 0.5);
  } finally {
    LIMITS.uncertainBelow = before;
    globalThis.fetch = realFetch;
  }
});

test('calibration: always a way out while collecting, locked while recording', () => {
  const idle = calibrationView({ status: 'idle' });
  assert.deepEqual([idle.action, idle.disabled, idle.canReset], ['start', false, false]);

  const waiting = calibrationView({ status: 'collecting', progress: 0 });
  assert.deepEqual([waiting.button, waiting.action, waiting.disabled], ['Cancel', 'cancel', false]);
  assert.match(waiting.text, /Looking for a face/);
  assert.equal(calibrationView({ status: 'collecting' }, { locked: true }).disabled, false);

  const active = calibrationView({ status: 'active', progress: 1 });
  assert.equal(active.canReset, true);
  assert.match(active.text, /calibrated person only/);
  assert.equal(calibrationView({ status: 'active' }, { locked: true }).disabled, true);

  assert.match(calibrationView({ status: 'idle', error: 'no_face' }).text, /No steady face/);
  assert.match(calibrationView({ status: 'idle', error: 'left' }).text, /left the picture/);
  assert.match(calibrationView({ status: 'idle' }, { note: 'offline' }).text, /Not connected/);
});

test('calibration control: needs a camera, and cancels when the camera ends', () => {
  const els = {};
  globalThis.document = { getElementById: (id) => (els[id] ||= {
    addEventListener(_, fn) { this.click = fn; }, focus() {}, hidden: false, textContent: '',
  }) };
  try {
    const sent = [];
    let ready = false;
    const c = new CalibrationControl((m) => { sent.push(m.action); return true; }, () => ready);
    els['calib-start'].click();
    assert.deepEqual(sent, []);
    assert.match(els['calib-status'].textContent, /camera is not running/);
    ready = true;
    els['calib-start'].click();
    c.update({ status: 'collecting', progress: 0.2 });
    c.cameraEnded();
    assert.deepEqual(sent, ['start', 'cancel']);
    clearTimeout(c.noteTimer);
  } finally {
    delete globalThis.document;
  }
});
