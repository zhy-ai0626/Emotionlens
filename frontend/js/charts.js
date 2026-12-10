/* Thin wrappers around Chart.js (loaded as a global from the CDN).

   * Redraws are throttled to MIN_REDRAW_MS. Results arrive at up to 30 FPS;
     redrawing four charts per result was the biggest per-frame cost.
   * Unchanged data is skipped: series are compared by identity (DeltaDecoder
     keeps the array when nothing new arrived), distributions by value.
   * Time series use a linear x axis with numeric {x, y} points. The old
     category axis needed label strings to match exactly, so the m3 switch
     markers (whose times rarely equal a sample time) were appended at the
     right-hand end of the axis instead of where the switch happened.
   * If Chart.js failed to load (offline, CDN blocked) the charts degrade to a
     note and the rest of the lens keeps working, instead of every update
     throwing ReferenceError: Chart is not defined.                        */

const MIN_REDRAW_MS = 250;
export const EMPTY = Object.freeze([]);

const hasChartJs = () => typeof globalThis.Chart === 'function';

function markUnavailable(canvas) {
  const box = canvas.parentElement;
  if (!box) return;
  box.classList.add('chart-box--unavailable');
  box.dataset.msg = 'Chart unavailable — Chart.js did not load (offline?)';
}

/** Call fn at most once per MIN_REDRAW_MS, always running the last request. */
function throttle(fn) {
  let last = 0;
  let timer = null;
  const run = () => { timer = null; last = performance.now(); fn(); };
  const call = () => {
    if (timer) return;
    const wait = MIN_REDRAW_MS - (performance.now() - last);
    if (wait <= 0) run();
    else timer = setTimeout(run, wait);
  };
  call.now = () => { clearTimeout(timer); run(); };
  call.cancel = () => { clearTimeout(timer); timer = null; };
  return call;
}

/* Dark theme, read from styles.css (--chart-*) on first use. */
let THEME = null;
function theme() {
  if (THEME) return THEME;
  const css = getComputedStyle(document.documentElement);
  const v = (name, fallback) => css.getPropertyValue(name).trim() || fallback;
  THEME = {
    text: v('--chart-text', '#8798b0'),
    grid: v('--chart-grid', 'rgba(135, 152, 176, 0.12)'),
    surface: v('--panel', '#0c1320'),
    empty: v('--chart-empty', 'rgba(135, 152, 176, 0.14)'),
    font: v('--font-mono', 'ui-monospace, monospace'),
  };
  const C = globalThis.Chart;
  C.defaults.color = THEME.text;
  C.defaults.font.family = THEME.font;
  C.defaults.font.size = 10;
  Object.assign(C.defaults.plugins.tooltip, {
    backgroundColor: 'rgba(7, 11, 18, 0.94)', borderColor: 'rgba(103, 232, 249, 0.35)',
    borderWidth: 1, titleColor: '#dce6f2', bodyColor: '#dce6f2', padding: 8, cornerRadius: 4,
  });
  return THEME;
}

/* Grey ring instead of a blank area while every value is zero. */
const emptyRing = {
  id: 'emptyRing',
  afterDraw(chart) {
    const data = chart.data.datasets[0]?.data || [];
    if (data.some((v) => v > 0)) return;
    const { left, right, top, bottom } = chart.chartArea;
    const r = Math.min(right - left, bottom - top) / 2 - 2;
    if (r <= 0) return;
    const { ctx } = chart;
    ctx.save();
    ctx.beginPath();
    ctx.arc((left + right) / 2, (top + bottom) / 2, r * 0.75, 0, Math.PI * 2);
    ctx.lineWidth = r * 0.5;
    ctx.strokeStyle = theme().empty;
    ctx.stroke();
    ctx.restore();
  },
};

/**
 * Doughnut of a distribution (values are fractions 0..1).
 * @returns {{ setValues(values: number[]): void, destroy(): void }}
 */
export function createDoughnut(canvas, { labels, colors }) {
  if (!hasChartJs()) { markUnavailable(canvas); return { setValues() {}, destroy() {} }; }
  const t = theme();
  const chart = new globalThis.Chart(canvas, {
    type: 'doughnut',
    data: {
      labels,
      datasets: [{ data: labels.map(() => 0), backgroundColor: colors, borderColor: t.surface, borderWidth: 2 }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      cutout: '62%',
      plugins: {
        legend: { display: false },   // panels show one shared legend (lenses/shared.js)
        tooltip: { callbacks: { label: (c) => ` ${c.label}: ${Math.round(c.parsed * 100)}%` } },
      },
    },
    plugins: [emptyRing],
  });
  let pending = null;
  let lastKey = '';
  const redraw = throttle(() => {
    if (!pending) return;
    chart.data.datasets[0].data = pending;
    pending = null;
    chart.update('none');
  });
  return {
    setValues(values) {
      const nums = values.map((v) => Number(v) || 0);
      const key = nums.map((v) => v.toFixed(3)).join();
      if (key === lastKey) return;
      lastKey = key;
      pending = nums;
      redraw();
    },
    destroy() { redraw.cancel(); chart.destroy(); },
  };
}

/**
 * Multi-series line chart over time (seconds).
 * @param {object} o
 * @param {{label: string, color: string}[]} o.series
 * @param {string} o.xTitle
 * @param {string} o.yTitle
 * @param {number} [o.yMax]
 * @param {number} [o.yStep]
 * @param {(emotion: string) => string} [o.markerColor]   enables a marker dataset
 */
export function createTimeline(canvas, { series, xTitle, yTitle, yMax, yStep, markerColor }) {
  const noop = { setSeries() {}, setMarkers() {}, clear() {}, destroy() {} };
  if (!hasChartJs()) { markUnavailable(canvas); return noop; }
  const t = theme();

  const datasets = series.map((s) => ({
    label: s.label, data: [], borderColor: s.color, backgroundColor: s.color,
    borderWidth: 1.75, pointRadius: 0, pointHoverRadius: 3, tension: 0.3, fill: false,
  }));
  const markerIndex = markerColor ? datasets.length : -1;
  if (markerColor) {
    datasets.push({
      label: 'Switch', data: [], showLine: false, pointStyle: 'triangle',
      pointRadius: 7, pointHoverRadius: 8, pointBackgroundColor: [],
      pointBorderColor: t.surface, pointBorderWidth: 1.5,
    });
  }

  const chart = new globalThis.Chart(canvas, {
    type: 'line',
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      parsing: false,
      interaction: { mode: 'nearest', axis: 'x', intersect: false },
      scales: {
        x: {
          type: 'linear', bounds: 'data',   // m3 counts from connect, not from 0
          title: { display: true, text: xTitle },
          ticks: { maxTicksLimit: 8, callback: (v) => `${Math.round(v * 10) / 10}s` },
          grid: { color: t.grid },
          border: { color: t.grid },
        },
        y: {
          min: 0, max: yMax, beginAtZero: true,
          title: { display: true, text: yTitle },
          ticks: { stepSize: yStep, precision: 0 },
          grid: { color: t.grid },
          border: { color: t.grid },
        },
      },
      plugins: { legend: { display: false }, tooltip: { mode: 'index', intersect: false } },
    },
  });

  const redraw = throttle(() => chart.update('none'));
  let lastPoints = null;
  let lastMarkers = null;

  return {
    /** @param {object[]} points  each with .t (seconds)
        @param {(point, seriesIndex) => number} valueOf */
    setSeries(points, valueOf) {
      if (points === lastPoints) return;
      lastPoints = points;
      series.forEach((_, i) => {
        datasets[i].data = points.map((p) => ({ x: Number(p.t) || 0, y: valueOf(p, i) }));
      });
      redraw();
    },
    /** @param {{t: number, emotion: string}[]} markers */
    setMarkers(markers) {
      if (markerIndex < 0 || markers === lastMarkers) return;
      lastMarkers = markers;
      const ds = datasets[markerIndex];
      ds.data = markers.map((m) => ({ x: Number(m.t) || 0, y: yMax ?? 0 }));
      ds.pointBackgroundColor = markers.map((m) => markerColor(m.emotion));
      redraw();
    },
    clear() {
      lastPoints = lastMarkers = null;
      datasets.forEach((d) => { d.data = []; });
      redraw.now();
    },
    destroy() { redraw.cancel(); chart.destroy(); },
  };
}
