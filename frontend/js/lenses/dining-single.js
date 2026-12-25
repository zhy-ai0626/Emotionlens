/* m1 · Dining Single — follow one person through a manual Start/Stop
   session; live emotion, satisfaction ring, pie, timeline, final verdict.
   Output shape: backend/lenses/l1_cafeteria.py                            */

import { EMOTIONS, emotionColor } from '../config.js';
import { setGlyph } from '../icons.js';
import { fromHTML, setText, setHidden, pctText, formatTimer, capitalize } from '../dom.js';
import { createDoughnut, createTimeline, EMPTY } from '../charts.js';
import { createSessionControls, createVerdictCard, createLegend, createRing } from './shared.js';

const START_TIMEOUT_MS = 3000;

export default {
  mode: 'm1',
  panel: 'Recording',
  layout: 'video',
  bars: false,

  create(ctx, container) {
    let startingAt = 0;      // Start clicked, waiting for state "running"
    let resetting = false;   // New session clicked, waiting to leave "done"

    const controls = createSessionControls({
      onStart() {
        // The server locks the focus at Start, so pick someone now: the
        // clicked face, else the largest one.
        if (!ctx.focus.active && !ctx.focus.autoFocusLargest(ctx.faces)) {
          controls.flash('Wait for a face…');
          return;
        }
        if (!ctx.control('start')) { controls.flash('Not connected'); return; }
        startingAt = performance.now();
      },
      onStop: () => ctx.control('stop'),
    });
    const verdict = createVerdictCard({
      onNewSession() {
        if (!ctx.control('reset')) return;
        resetting = true;
        timeline.clear();
        pie.setValues(EMOTIONS.map(() => 0));
      },
    });
    const ring = createRing({ label: 'Live satisfaction' });

    const { root, refs } = fromHTML(`
      <div class="lens">
        <div data-ref="controls"></div>
        <p class="lens-hint" data-ref="focusInfo"></p>
        <div class="pause-banner" data-ref="pause" hidden>
          <strong>Session paused</strong>
          <span data-ref="pauseSub"></span>
        </div>
        <div class="lens-stack">
          <div class="split-2">
            <div class="mini-card">
              <div class="section-label">Current emotion</div>
              <div class="current-emo">
                <svg class="glyph glyph--lg" data-ref="curGlyph" aria-hidden="true"><use href="#emo-unknown"/></svg>
                <div>
                  <div class="current-emo__name" data-ref="curName">Idle</div>
                  <div class="current-emo__pct" data-ref="curPct">—</div>
                </div>
              </div>
              <div class="section-label">Satisfaction (live)</div>
              <div data-ref="ring"></div>
            </div>
            <div class="mini-card">
              <div class="section-label">Cumulative distribution</div>
              <div class="chart-box chart-box--pie"><canvas data-ref="pie" role="img" aria-label="Cumulative emotion distribution"></canvas></div>
            </div>
          </div>
          <div class="chart-box chart-box--line"><canvas data-ref="timeline" role="img" aria-label="Emotion timeline"></canvas></div>
          <div data-ref="legend"></div>
        </div>
        <div data-ref="verdict"></div>
      </div>`);
    refs.controls.replaceWith(controls.root);
    refs.verdict.replaceWith(verdict.root);
    refs.ring.replaceWith(ring.root);
    refs.legend.replaceWith(createLegend());
    container.append(root);

    const pie = createDoughnut(refs.pie, {
      labels: EMOTIONS.map(capitalize), colors: EMOTIONS.map(emotionColor),
    });
    const timeline = createTimeline(refs.timeline, {
      series: EMOTIONS.map((e) => ({ label: capitalize(e), color: emotionColor(e) })),
      xTitle: 'Time (seconds)', yTitle: 'Probability (%)', yMax: 100, yStep: 20,
    });

    return {
      isBusy: (o) => o.state === 'running',

      /* The server fixes the person at Start. Select the same one here, also
         after the selection was changed in another view or timed out. */
      sync(o) {
        if (o.state !== 'running' || o.track_id === ctx.focus.selectedId) return;
        const face = ctx.faces.find((f) => f.track_id === o.track_id);
        if (face) ctx.focus.select(face);
      },

      update(o) {
        let state = o.state || 'idle';
        if (resetting) {
          if (state === 'done') state = 'idle';
          else resetting = false;
        }
        const running = state === 'running';
        if (startingAt && (running || performance.now() - startingAt > START_TIMEOUT_MS)) startingAt = 0;

        controls.update({
          timer: running ? formatTimer(o.elapsed) : state === 'done' ? 'Done!' : '--:--',
          showStart: !running,
          startLabel: startingAt ? 'Starting…' : 'Start',
          startDisabled: !ctx.ready || !!startingAt,
          showStop: running,
        });

        const who = (running ? o.track_id : ctx.focus.selectedId) ?? '?';
        setText(refs.focusInfo,
          running ? `Tracking Person ${who} · locked`
            : ctx.focus.active ? `Focus: Person ${who} · click another face to change`
              : 'Auto-focus: largest face · click any face to override');

        const paused = running && !!o.paused;
        setHidden(refs.pause, !paused);
        if (paused) {
          const lost = Number(o.pause_seconds) || 0;
          const left = Math.max(0, (Number(o.focus_timeout) || 10) - lost);
          setText(refs.pauseSub,
            `Person ${who} out of view for ${lost.toFixed(1)}s · click a face to continue with it · ends in ${left.toFixed(1)}s`);
        }

        const idle = state === 'idle';
        const dom = o.current_dominant || 'neutral';
        setGlyph(refs.curGlyph, idle ? null : dom);
        setText(refs.curName, idle ? 'Idle' : capitalize(dom));
        setText(refs.curPct, idle ? '—' : pctText(o.current_conf));
        ring.set(idle ? 0 : (Number(o.live_satisfaction) || 0) / 100);

        pie.setValues(EMOTIONS.map((e) => o.live_distribution?.[e] || 0));
        timeline.setSeries(o.timeline || EMPTY,
          (p, i) => (Number(p.probs?.[EMOTIONS[i]]) || 0) * 100);

        const r = state === 'done' ? o.result : null;
        verdict.update(r && {
          verdict: r.verdict, mainLabel: 'Main emotion', emotion: r.main_emotion,
          satisfactionLabel: 'Satisfaction', satisfaction: r.satisfaction,
          pos: r.positive_ratio, neu: r.neutral_ratio, neg: r.negative_ratio,
          samples: `${r.n_samples || 0} samples over ${(Number(o.elapsed) || 0).toFixed(1)}s`,
        });
      },

      destroy() {
        controls.destroy();
        pie.destroy();
        timeline.destroy();
      },
    };
  },
};
