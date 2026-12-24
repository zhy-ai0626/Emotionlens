/* m4 · Speech Coach — timed session, then metrics + (LLM) advice.
   Output shape: backend/lenses/l4_speech.py                               */

import { LENS_DEFS } from '../config.js';
import { fromHTML, setText, setHidden, pctText, formatTimer } from '../dom.js';
import { createSessionControls } from './shared.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const START_TIMEOUT_MS = 3000;

function sparkline(timeline) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 100 100');
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.setAttribute('class', 'coach-sparkline');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Valence over the session');
  const maxT = Number(timeline[timeline.length - 1]?.t) || 1;
  const points = timeline.map((p) => {
    const x = Math.min(100, Math.max(0, (Number(p.t) || 0) / maxT * 100));
    const v = Math.min(1, Math.max(-1, Number(p.valence) || 0));
    return `${x.toFixed(1)},${((1 - (v + 1) / 2) * 100).toFixed(1)}`;
  }).join(' ');
  const line = document.createElementNS(SVG_NS, 'polyline');
  line.setAttribute('points', points);
  line.setAttribute('fill', 'none');
  line.setAttribute('stroke', 'var(--accent)');
  line.setAttribute('stroke-width', '2');
  line.setAttribute('vector-effect', 'non-scaling-stroke');
  svg.append(line);
  return svg;
}

export default {
  mode: 'm4',
  panel: 'Practice session',
  bars: false,

  create(ctx, container) {
    const durations = LENS_DEFS.m4?.durations || [];
    const store = ctx.store('m4');                 // remembers the chosen length
    if (!durations.includes(store.duration)) store.duration = durations[0] || 30;
    let startingAt = 0;
    let drawnTimeline = null;

    const controls = createSessionControls({
      durations,
      selected: store.duration,
      onSelect: (d) => { store.duration = d; },
      onStart() {
        if (!ctx.control('start', store.duration)) { controls.flash('Not connected'); return; }
        startingAt = performance.now();
      },
    });

    const stat = (ref, label) => `
      <div class="coach-stat"><div class="coach-stat__label">${label}</div><div class="coach-stat__val" data-ref="${ref}">0%</div></div>`;
    const { root, refs } = fromHTML(`
      <div class="lens">
        <div data-ref="controls"></div>
        <p class="lens-note" data-ref="hint">Pick a length and press Start, then speak to the camera.</p>
        <div class="verdict-card" data-ref="card" hidden>
          <div class="coach-stats">
            ${stat('pos', 'Positivity')}${stat('anx', 'Anxiety')}${stat('exp', 'Expressiveness')}${stat('neu', 'Neutral %')}
          </div>
          <div class="coach-advice" data-ref="advice"></div>
          <div class="coach-source" data-ref="source"></div>
          <div class="coach-timeline" data-ref="spark"></div>
        </div>
      </div>`);
    refs.controls.replaceWith(controls.root);
    container.append(root);

    return {
      isBusy: (o) => o.state === 'running' || o.state === 'generating',

      update(o) {
        const state = o.state || 'idle';
        const busy = state === 'running' || state === 'generating';
        if (startingAt && (busy || performance.now() - startingAt > START_TIMEOUT_MS)) startingAt = 0;

        controls.update({
          timer: state === 'running' ? formatTimer(o.remaining, { countdown: true })
            : state === 'generating' ? 'Analyzing…' : state === 'done' ? 'Done!' : '--:--',
          startLabel: startingAt ? 'Starting…' : state === 'running' ? 'Running…'
            : state === 'generating' ? 'Analyzing…' : state === 'done' ? 'Retry' : 'Start',
          startDisabled: !ctx.ready || !!startingAt || busy,
          lockDurations: busy || !!startingAt,
        });
        setHidden(refs.hint, state !== 'idle');

        const r = state === 'done' ? o.result : null;
        setHidden(refs.card, !r);
        if (!r) return;
        setText(refs.pos, pctText(r.positivity));
        setText(refs.anx, pctText(r.anxiety));
        setText(refs.exp, pctText(r.expressiveness));
        setText(refs.neu, pctText(r.neutral_pct));
        setText(refs.advice, r.advice || 'Keep practicing!');
        setText(refs.source, r.advice_source === 'llm' ? 'Advice written by the AI coach' : 'Advice from built-in rules (no AI coach configured)');
        const tl = Array.isArray(r.timeline) ? r.timeline : [];
        if (tl !== drawnTimeline) {                // rebuild only when it changed
          drawnTimeline = tl;
          refs.spark.replaceChildren(...(tl.length ? [sparkline(tl)] : []));
        }
      },

      destroy() { controls.destroy(); },
    };
  },
};
