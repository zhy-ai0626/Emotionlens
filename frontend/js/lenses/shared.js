/* Building blocks shared by several lens panels.

   Lens contract (see lenses/index.js):
     export default {
       mode, panel (title), layout: 'panel' | 'video', bars, dominant,
       create(ctx, container) → view
     }
     view.update(output)            render the latest mode_output (rAF, idempotent)
     view.sync?(output)             per-result logic with side effects (e.g. auto-focus)
     view.isBusy?(output)           a session is running → model picker locked
     view.overlayLabel?(face, out)  custom label lines for a face box
     view.compactLabels?            small labels for unselected faces
     view.destroy?()                stop timers, destroy charts, undo global changes
*/

import { EMOTIONS, VALENCE, emotionColor } from '../config.js';
import { fromHTML, setText, setHidden, pct, pctText, capitalize } from '../dom.js';

export const durationLabel = (d) => (d >= 60 ? `${d / 60}m` : `${d}s`);

/** Duration pills + timer + Start/Stop, used by m1, m4 and m6. */
export function createSessionControls({ durations = [], selected, onSelect, onStart, onStop }) {
  const { root, refs } = fromHTML(`
    <div class="session-ctrl">
      <div class="dur-pills" data-ref="pills" role="group" aria-label="Session length"></div>
      <div class="session-ctrl__main">
        <span class="timer-big" data-ref="timer">--:--</span>
        <button class="btn" type="button" data-ref="start">Start</button>
        <button class="btn btn--danger" type="button" data-ref="stop" hidden>Stop</button>
      </div>
    </div>`);
  setHidden(refs.pills, !durations.length);
  const pills = durations.map((d) => {
    const b = Object.assign(document.createElement('button'),
      { type: 'button', className: 'dur-pill', textContent: durationLabel(d) });
    b.setAttribute('aria-pressed', String(d === selected));
    b.addEventListener('click', () => {
      pills.forEach((p) => p.setAttribute('aria-pressed', String(p === b)));
      onSelect?.(d);
    });
    refs.pills.append(b);
    return b;
  });
  refs.start.addEventListener('click', () => onStart?.());
  refs.stop.addEventListener('click', () => onStop?.());

  let flashTimer = null;
  return {
    root,
    /** @param {{timer: string, startLabel?: string, startDisabled?: boolean,
                 showStart?: boolean, showStop?: boolean, lockDurations?: boolean}} s */
    update(s) {
      setText(refs.timer, s.timer);
      if (!flashTimer) {
        setText(refs.start, s.startLabel ?? 'Start');
        refs.start.disabled = !!s.startDisabled;
      }
      setHidden(refs.start, s.showStart === false);
      setHidden(refs.stop, !s.showStop);
      for (const p of pills) p.disabled = !!s.lockDurations;
    },
    /** Briefly show an error on the Start button (e.g. "Wait for a face…"). */
    flash(text) {
      clearTimeout(flashTimer);
      refs.start.classList.add('is-error');
      refs.start.textContent = text;
      flashTimer = setTimeout(() => {
        flashTimer = null;
        refs.start.classList.remove('is-error');
        refs.start.textContent = 'Start';
      }, 1600);
    },
    destroy() { clearTimeout(flashTimer); },
  };
}

/** End-of-session result card (m1, m6). */
export function createVerdictCard({ onNewSession }) {
  const row = (key, label) => `
    <div class="ratio-row">
      <span class="ratio-row__label">${label}</span>
      <div class="ratio-row__track"><div class="ratio-row__fill ratio-row__fill--${key}" data-ref="${key}Fill"></div></div>
      <span class="ratio-row__val" data-ref="${key}Val">0%</span>
    </div>`;
  const { root, refs } = fromHTML(`
    <div class="verdict-card" hidden>
      <div class="verdict-card__title" data-ref="verdict">—</div>
      <div class="verdict-card__main">
        <span data-ref="mainLabel"></span>
        <span class="valence-tag" data-ref="badge"></span>
        <span data-ref="sat"></span>
      </div>
      <div class="ratio-bars">${row('pos', 'Positive')}${row('neu', 'Neutral')}${row('neg', 'Negative')}</div>
      <div class="verdict-card__samples" data-ref="samples"></div>
      <button class="btn" type="button" data-ref="again">New session</button>
    </div>`);
  refs.again.addEventListener('click', () => onNewSession?.());
  return {
    root,
    /** Pass null to hide. */
    update(v) {
      setHidden(root, !v);
      if (!v) return;
      setText(refs.verdict, v.verdict || '—');
      setText(refs.mainLabel, v.mainLabel);
      setText(refs.badge, capitalize(v.emotion || 'neutral'));
      refs.badge.dataset.valence = VALENCE[v.emotion] || 'neutral';
      setText(refs.sat, `· ${v.satisfactionLabel} ${v.satisfaction || 0}%`);
      for (const k of ['pos', 'neu', 'neg']) {
        refs[`${k}Fill`].style.width = pctText(v[k]);
        setText(refs[`${k}Val`], pctText(v[k]));
      }
      setText(refs.samples, v.samples);
    },
  };
}

/** One legend for every chart of a panel (charts draw none of their own). */
export function createLegend() {
  const el = document.createElement('ul');
  el.className = 'chart-legend';
  el.setAttribute('aria-label', 'Chart colours');
  for (const emo of EMOTIONS) {
    const item = Object.assign(document.createElement('li'), { className: 'legend-item' });
    const swatch = Object.assign(document.createElement('span'), { className: 'legend-item__swatch' });
    swatch.style.background = emotionColor(emo);
    item.append(swatch, capitalize(emo));
    el.append(item);
  }
  return el;
}

/** Circular progress ring with a centred value. */
export function createRing({ className = '', label = '' } = {}) {
  const r = 33;
  const circ = 2 * Math.PI * r;
  const { root, refs } = fromHTML(`
    <div class="ring ${className}" role="img" aria-label="${label}">
      <svg viewBox="0 0 80 80" class="ring__svg" aria-hidden="true">
        <circle class="ring__bg" cx="40" cy="40" r="${r}"/>
        <circle class="ring__fg" data-ref="fg" cx="40" cy="40" r="${r}"
                stroke-dasharray="${circ}" stroke-dashoffset="${circ}"/>
      </svg>
      <div class="ring__val" data-ref="val">0%</div>
    </div>`);
  return {
    root,
    /** @param {number} fraction 0..1  @param {string} [color] */
    set(fraction, color) {
      const f = Math.min(1, Math.max(0, Number(fraction) || 0));
      refs.fg.style.strokeDashoffset = String(circ * (1 - f));
      if (color) refs.fg.style.stroke = color;
      setText(refs.val, `${pct(f)}%`);
    },
  };
}
