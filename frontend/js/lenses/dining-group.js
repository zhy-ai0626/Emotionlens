/* m6 · Dining Group — every person votes once per time bucket; counts over
   time, cumulative pie and counts, final room verdict.
   Output shape: backend/lenses/l6_dining_group.py                         */

import { EMOTIONS, emotionColor } from '../config.js';
import { fromHTML, setText, formatTimer, capitalize } from '../dom.js';
import { createDoughnut, createTimeline, EMPTY } from '../charts.js';
import { createSessionControls, createVerdictCard, createLegend } from './shared.js';

const START_TIMEOUT_MS = 3000;

export default {
  mode: 'm6',
  panel: 'Recording',
  layout: 'video',
  bars: false,

  create(ctx, container) {
    let startingAt = 0;
    let resetting = false;

    const controls = createSessionControls({
      onStart() {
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

    const cell = (ref, label, value) => `
      <div class="group-stat"><div class="group-stat__label">${label}</div><div class="group-stat__val" data-ref="${ref}">${value}</div></div>`;
    const { root, refs } = fromHTML(`
      <div class="lens">
        <div data-ref="controls"></div>
        <p class="lens-hint">Every person in view casts one vote per second for their main emotion.</p>
        <div class="lens-stack">
          <div class="group-stats">
            ${cell('people', 'People now', '0')}${cell('bucket', 'Bucket', '1s')}
            ${cell('total', 'Total votes', '0')}${cell('unique', 'Unique people', '0')}
          </div>
          <div class="chart-box chart-box--line"><canvas data-ref="line" role="img" aria-label="Votes per emotion over time"></canvas></div>
          <div data-ref="legend"></div>
          <div class="split-2">
            <div class="mini-card">
              <div class="section-label">Cumulative distribution</div>
              <div class="chart-box chart-box--pie"><canvas data-ref="pie" role="img" aria-label="Cumulative vote distribution"></canvas></div>
            </div>
            <div class="mini-card">
              <div class="section-label">Cumulative counts</div>
              <div class="count-list" data-ref="counts"></div>
            </div>
          </div>
        </div>
        <div data-ref="verdict"></div>
      </div>`);
    refs.controls.replaceWith(controls.root);
    refs.verdict.replaceWith(verdict.root);
    refs.legend.replaceWith(createLegend());

    // Count rows are built once; update() only changes the numbers.
    const countEls = {};
    for (const e of EMOTIONS) {
      const { root: row, refs: r } = fromHTML(`
        <div class="count-row">
          <span class="count-row__swatch"></span>
          <span class="count-row__label"></span>
          <span class="count-row__val" data-ref="val">0</span>
        </div>`);
      row.querySelector('.count-row__swatch').style.background = emotionColor(e);
      row.querySelector('.count-row__label').textContent = e;
      refs.counts.append(row);
      countEls[e] = r.val;
    }
    container.append(root);

    const pie = createDoughnut(refs.pie, {
      labels: EMOTIONS.map(capitalize), colors: EMOTIONS.map(emotionColor),
    });
    const timeline = createTimeline(refs.line, {
      series: EMOTIONS.map((e) => ({ label: capitalize(e), color: emotionColor(e) })),
      xTitle: 'Bucket close (s)', yTitle: 'Votes', yStep: 1,
    });

    return {
      isBusy: (o) => o.state === 'running',
      compactLabels: true,          // crowds: keep unselected labels small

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

        setText(refs.people, o.current_confirmed_people || 0);
        setText(refs.bucket, `${o.bucket_size || 1}s`);
        setText(refs.total, o.total_person_windows || 0);
        setText(refs.unique, o.unique_people || 0);

        timeline.setSeries(o.timeline || EMPTY, (p, i) => Number(p.counts?.[EMOTIONS[i]]) || 0);
        pie.setValues(EMOTIONS.map((e) => o.live_distribution?.[e] || 0));
        for (const e of EMOTIONS) setText(countEls[e], o.cumulative_counts?.[e] || 0);

        const r = state === 'done' ? o.result : null;
        verdict.update(r && {
          verdict: r.verdict, mainLabel: 'Dominant', emotion: r.dominant,
          satisfactionLabel: 'Room satisfaction', satisfaction: r.satisfaction,
          pos: r.positive_ratio, neu: r.neutral_ratio, neg: r.negative_ratio,
          samples: `${r.total_person_windows || 0} person-windows · ${r.unique_people || 0} unique people`,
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
