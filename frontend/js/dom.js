/* Small DOM and formatting helpers shared by every view.
   No framework: views build their static markup once with fromHTML(), keep
   references to the nodes they update (data-ref), and write values with
   setText(), which skips the DOM write when nothing changed. */

/** Parse one root element; collect every [data-ref] node into `refs`. */
export function fromHTML(markup) {
  const tpl = document.createElement('template');
  tpl.innerHTML = markup.trim();
  const root = tpl.content.firstElementChild;
  const refs = {};
  for (const el of [root, ...root.querySelectorAll('[data-ref]')]) {
    if (el.dataset.ref) refs[el.dataset.ref] = el;
  }
  return { root, refs };
}

/** Escape text for interpolation into fromHTML() markup. */
export const esc = (s) => String(s).replace(/[&<>"']/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

/** Assigning textContent always replaces the text node (and invalidates
    layout), even for an identical string: write only on change. */
export function setText(el, value) {
  if (!el) return;
  const s = String(value);
  if (el.textContent !== s) el.textContent = s;
}

export function setHidden(el, hidden) {
  if (el && el.hidden !== !!hidden) el.hidden = !!hidden;
}

export const pct = (x) => Math.round((Number(x) || 0) * 100);
export const pctText = (x) => `${pct(x)}%`;
export const capitalize = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '');

/** m:ss. Stopwatches round down; countdowns round up, so a 10 s session
    shows 0:10 at the start and 0:00 only when it is really over. */
export function formatTimer(seconds, { countdown = false } = {}) {
  const v = Math.max(0, Number(seconds) || 0);
  const s = countdown ? Math.ceil(v) : Math.floor(v);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

function parseHex(color) {
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(String(color).trim());
  if (!m) return null;
  let hex = m[1];
  if (hex.length === 3) hex = [...hex].map((c) => c + c).join('');
  const n = parseInt(hex, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function withAlpha(color, alpha) {
  const rgb = parseHex(color);
  return rgb ? `rgba(${rgb.join(', ')}, ${alpha})` : color;
}

/** console.warn at most `limit` times per key, so an error that repeats on
    every frame doesn't flood the console. */
const warned = new Map();
export function warnLimited(key, ...args) {
  const n = (warned.get(key) || 0) + 1;
  warned.set(key, n);
  if (n <= 3) console.warn(...args);
  else if (n === 4) console.warn(`(further "${key}" warnings suppressed)`);
}
