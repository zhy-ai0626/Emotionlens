/* m3 · Audience Reactions — multi-person average over time, with markers
   where the dominant emotion switched.
   Output shape: backend/lenses/l3_audience.py                             */

import { EMOTIONS, emotionColor } from '../config.js';
import { fromHTML, setText, capitalize } from '../dom.js';
import { createDoughnut, createTimeline, EMPTY } from '../charts.js';
import { createLegend } from './shared.js';

export default {
  mode: 'm3',
  panel: 'Room timeline',

  create(ctx, container) {
    const { root, refs } = fromHTML(`
      <div class="lens lens--fill">
        <div class="audience-top">
          <div class="audience-dominant">
            <span class="audience-dominant__label">Room mood</span>
            <span class="audience-dominant__val" data-ref="dom">Neutral</span>
            <span class="audience-dominant__label">Valence <strong class="num" data-ref="val">0.000</strong></span>
          </div>
          <div class="chart-box chart-box--pie"><canvas data-ref="pie" role="img" aria-label="Cumulative emotion distribution"></canvas></div>
          <button class="btn btn--ghost" type="button" data-ref="clear" title="Clear the timeline and the distribution">Clear</button>
        </div>
        <div class="chart-box chart-box--line chart-box--grow"><canvas data-ref="timeline" role="img" aria-label="Audience emotion timeline"></canvas></div>
        <div data-ref="legend"></div>
      </div>`);
    refs.legend.replaceWith(createLegend());
    container.append(root);

    const pie = createDoughnut(refs.pie, {
      labels: EMOTIONS.map(capitalize), colors: EMOTIONS.map(emotionColor),
    });
    const timeline = createTimeline(refs.timeline, {
      series: EMOTIONS.map((e) => ({ label: capitalize(e), color: emotionColor(e) })),
      xTitle: 'Time (seconds)', yTitle: 'Probability (%)', yMax: 100, yStep: 20,
      markerColor: emotionColor,
    });

    refs.clear.addEventListener('click', () => {
      if (!ctx.control('reset')) return;
      timeline.clear();                       // immediate feedback
      pie.setValues(EMOTIONS.map(() => 0));
    });

    return {
      update(o) {
        const dominant = o.dominant || 'neutral';
        setText(refs.dom, capitalize(dominant));
        refs.dom.style.color = emotionColor(dominant);
        setText(refs.val, (Number(o.valence) || 0).toFixed(3));

        pie.setValues(EMOTIONS.map((e) => o.distribution?.[e] || 0));
        timeline.setSeries(o.timeline || EMPTY,
          (p, i) => (Number(p.probs?.[EMOTIONS[i]]) || 0) * 100);
        timeline.setMarkers(o.markers || EMPTY);
      },
      destroy() {
        pie.destroy();
        timeline.destroy();
      },
    };
  },
};
