import test from 'node:test';
import assert from 'node:assert/strict';
import { Camera } from '../../frontend/js/camera.js';
import { Transport } from '../../frontend/js/transport.js';
import { createTimeline, createDoughnut } from '../../frontend/js/charts.js';
import { drawMesh } from '../../frontend/js/mesh.js';

test('a late JPEG callback cannot send a frame after stopping or disturb a new stream', () => {
  const tx = new Transport({ maxInflight: 2 });
  const callbacks = [];
  const canvas = { toBlob: f => callbacks.push(f) };
  const sent = [];
  Object.defineProperty(tx, 'isOpen', { value: true });
  tx.ws = { send: blob => sent.push(blob) };
  tx.sendFrame(canvas, .8);
  tx.cancelEncode();
  assert.equal(tx.inflight, 0);
  tx.sendFrame(canvas, .8);
  callbacks[0](new Blob(['old']));
  assert.equal(sent.length, 0);
  assert.equal(tx.inflight, 1);
  assert.equal(tx.encoding, true);
  callbacks[1](new Blob(['new']));
  assert.equal(sent.length, 1);
  assert.equal(tx.encoding, false);
});

test('capture stops and restarts with a single video callback', () => {
  const callbacks = [], cancelled = [];
  let frames = 0, stopped = 0;
  const camera = Object.create(Camera.prototype);
  camera.video = {
    requestVideoFrameCallback: f => callbacks.push(f),
    cancelVideoFrameCallback: id => cancelled.push(id),
  };
  const stream = () => ({ getTracks: () => [{ stop: () => stopped++ }] });
  camera.stream = stream();
  camera.startLoop(() => frames++);
  camera.startLoop(() => frames++);
  assert.equal(callbacks.length, 1);
  callbacks[0]();
  camera.stop();
  assert.equal(stopped, 1);
  assert.deepEqual(cancelled, [2]);
  camera.stream = stream();
  camera.startLoop(() => frames++);
  callbacks[1]();  // stale callback
  callbacks[2]();
  assert.equal(frames, 2);
  camera.stop();
});

// Exercise Canvas drawing deterministically without a physical camera or GPU.
function canvasAt(width, height) {
  const labels = [], events = {};
  const noop = () => {};
  const ctx = new Proxy({
    createLinearGradient: () => ({ addColorStop: noop }),
    fillText(text, x, y) {
      assert.ok(x >= 0 && x <= width && y >= 0 && y <= height);
      labels.push(text);
    },
    arc(x, y, r) {
      assert.ok(Number.isFinite(x + y + r) && r >= 0);
    },
  }, { get: (obj, name) => obj[name] ?? noop });
  return {
    getBoundingClientRect: () => ({ width, height }),
    getContext: () => ctx,
    events, labels,
    addEventListener: (name, f) => events[name] = f,
    removeEventListener: name => delete events[name],
    after(tip) { this.tip = tip; },
  };
}

test('chart windows, touch inspection and clearing across viewport sizes', () => {
  globalThis.window = { devicePixelRatio: 2 };
  globalThis.devicePixelRatio = 2;
  globalThis.document = { createElement: () => ({ offsetWidth: 120, style: {}, remove() {} }) };
  globalThis.ResizeObserver = class {
    constructor(f) { this.draw = f; }
    observe() { this.draw(); }
    disconnect() {}
  };
  try {
    for (const [width, height] of [[260, 316], [358, 328], [706, 399], [830, 460], [1280, 670]]) {
      const mesh = canvasAt(width, height);
      drawMesh(mesh);
      assert.equal(mesh.width, width * 2);
      const canvas = canvasAt(width, 166);
      const series = [{ label: 'Neutral', color: '#aaccee' }];
      const line = createTimeline(canvas, { series, yStep: 25, yMax: 100, markerColor: () => '#abc' });
      line.setSeries([{ t: 10, p: 30 }, { t: 89, p: 65 }], point => point.p);
      line.setMarkers([{ t: 10, emotion: 'neutral' }]);
      line.setWindow(30);
      canvas.events.pointerdown({ offsetX: 40 });
      assert.match(canvas.tip.textContent, /65%/);
      line.setWindow(300);
      assert.match(canvas.tip.textContent, /30%/);
      line.clear();
      assert.equal(canvas.tip.hidden, true);
      line.destroy();
      assert.deepEqual(canvas.events, {});
      const chart = createDoughnut(canvas, { labels: ['Neutral'], colors: ['#abc'] });
      chart.setValues([1]);
      canvas.events.pointerdown({ offsetX: width / 2 + 65, offsetY: 83 });
      assert.equal(canvas.tip.textContent, 'Neutral 100%');
      chart.destroy();
    }
  } finally {
    for (const key of ['window', 'devicePixelRatio', 'document', 'ResizeObserver']) delete globalThis[key];
  }
});
