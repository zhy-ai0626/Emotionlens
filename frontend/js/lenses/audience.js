/* m3 · The timeline is windowed, the distribution covers the whole group session. */
import { EMOTIONS, emotionColor } from '../config.js';
import { fromHTML, setText, capitalize } from '../dom.js';
import { createDoughnut, createTimeline, EMPTY } from '../charts.js';
import { createLegend } from './shared.js';

export default {
  mode: 'm3',
  panel: 'Emotion timeline',

  create(ctx, container) {
    const $ = (id) => document.getElementById(id);
    const { root, refs } = fromHTML(`
      <div class="lens live-chart">
        <div class="chart-box chart-box--line"><canvas data-ref="timeline" role="img" aria-label="Group emotion probabilities over time"></canvas></div>
      </div>`);
    root.append(createLegend());
    container.append(root);
    $('timeline-tools').hidden = $('distribution').hidden = false;
    const pie = createDoughnut($('distribution-pie'), {
      labels: EMOTIONS.map(capitalize), colors: EMOTIONS.map(emotionColor),
    });
    const timeline = createTimeline(refs.timeline, {
      series: EMOTIONS.map((e) => ({ label: capitalize(e), color: emotionColor(e) })),
      yMax: 100, yStep: 25, markerColor: emotionColor,
    });
    const range = $('time-range');
    const clear = $('clear-timeline');
    range.onchange = () => timeline.setWindow(Number(range.value));
    range.onchange();
    clear.onclick = () => {
      if (ctx.control('reset')) update({});
    };
    function update(o) {
      const active = Object.values(o.probs || {}).some(Boolean);
      const dom = $('room-mood');
      setText(dom, active ? capitalize(o.dominant) : '—');
      dom.style.color = active ? emotionColor(o.dominant) : '';
      setText($('room-valence'), active ? Number(o.valence).toFixed(3) : '—');
      clear.disabled = !o.timeline?.length;
      pie.setValues(EMOTIONS.map((e) => o.distribution?.[e] || 0));
      timeline.setSeries(o.timeline || EMPTY, (p, i) => (Number(p.probs?.[EMOTIONS[i]]) || 0) * 100);
      timeline.setMarkers(o.markers || EMPTY);
    }
    return {
      update,
      destroy() {
        range.onchange = clear.onclick = null;
        $('timeline-tools').hidden = $('distribution').hidden = true;
        pie.destroy();
        timeline.destroy();
      },
    };
  },
};
