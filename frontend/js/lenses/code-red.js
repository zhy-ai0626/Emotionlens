/* m2 · CODE RED — risk meter, alarm banner, distribution pie.
   Output shape: backend/lenses/l2_code_red.py

   The server sets alarm=true on exactly ONE result (then a 2.5 s cooldown),
   so the old panel flashed the banner for a single frame (~50–100 ms).
   The view now holds the alarm for ALARM_HOLD_MS, and removes the
   full-screen red border when the lens is left mid-alarm.                 */

import { EMOTIONS, emotionColor } from '../config.js';
import { fromHTML, setText, setHidden, pct, capitalize } from '../dom.js';
import { createLegend } from './shared.js';
import { createDoughnut } from '../charts.js';

const ALARM_HOLD_MS = 2500;   // = L2_COOLDOWN in backend/config.py

export default {
  mode: 'm2',
  panel: 'Risk monitor',
  bars: false,

  create(ctx, container) {
    let alarmUntil = 0;
    let trigger = '';
    let bannerText = '';
    let expireTimer = null;

    const { root, refs } = fromHTML(`
      <div class="lens">
        <div class="codered-grid">
          <div class="chart-box chart-box--pie"><canvas data-ref="pie" role="img" aria-label="Emotion distribution"></canvas></div>
          <div class="codered-right">
            <div class="risk-label"><span>Low</span><span class="num" data-ref="riskText">Risk 0%</span><span>High</span></div>
            <div class="risk-meter" role="meter" aria-label="Risk" aria-valuemin="0" aria-valuemax="100" data-ref="meter">
              <div class="risk-meter__fill" data-ref="riskFill"></div>
            </div>
            <div class="alarm-indicator" data-ref="alarm" role="status">All clear</div>
            <p class="codered-threat">Alerts fire when anger, disgust or fear rises suddenly or stays high. Uncertain readings are ignored.</p>
          </div>
        </div>
        <div data-ref="legend"></div>
        <div class="banner-overlay" data-ref="banner" role="alert" hidden></div>
      </div>`);
    refs.legend.replaceWith(createLegend());
    container.append(root);
    const pie = createDoughnut(refs.pie, {
      labels: EMOTIONS.map(capitalize), colors: EMOTIONS.map(emotionColor),
    });

    return {
      update(o) {
        const now = performance.now();
        if (o.alarm) {
          alarmUntil = now + ALARM_HOLD_MS;
          trigger = o.trigger || 'active';
          bannerText = o.banner_text || '';
          clearTimeout(expireTimer);   // re-render when the hold ends, even if results stop
          expireTimer = setTimeout(ctx.requestRender, ALARM_HOLD_MS + 20);
        }
        const alarm = now < alarmUntil;

        const risk = Math.min(100, pct(o.risk_level));
        setText(refs.riskText, `Risk ${risk}%`);
        refs.riskFill.style.width = `${risk}%`;
        refs.meter.setAttribute('aria-valuenow', String(risk));
        refs.alarm.classList.toggle('is-on', alarm);
        setText(refs.alarm, alarm ? `Alert: ${trigger === 'spike' ? 'sudden spike' : 'sustained high risk'}` : 'All clear');

        setHidden(refs.banner, !(alarm && bannerText));
        setText(refs.banner, bannerText);
        document.body.classList.toggle('code-red-active', alarm);

        pie.setValues(EMOTIONS.map((e) => o.distribution?.[e] || 0));
      },

      destroy() {
        clearTimeout(expireTimer);
        document.body.classList.remove('code-red-active');
        pie.destroy();
      },
    };
  },
};
