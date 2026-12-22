/* Sidebar: dominant-emotion card + probability bars for the focused face,
   or the average over all faces ("group view").                           */

import { EMOTIONS, LIMITS, VALENCE, emotionColor } from './config.js';
import { pct, setText, capitalize } from './dom.js';
import { emotionGlyph, setGlyph } from './icons.js';

/** Average the probabilities of all faces. Null when there are none. */
export function groupSummary(faces, emotions = EMOTIONS) {
  if (!faces.length) return null;
  const probs = Object.fromEntries(emotions.map((e) => [e, 0]));
  for (const f of faces) {
    for (const e of emotions) probs[e] += Number(f.probs?.[e]) || 0;
  }
  for (const e of emotions) probs[e] /= faces.length;
  const dominant = emotions.reduce((best, e) => (probs[e] > probs[best] ? e : best), emotions[0]);
  return { dominant, probs, conf: probs[dominant], isGroup: true };
}

export class Sidebar {
  constructor() {
    const $ = (id) => document.getElementById(id);
    this.el = {
      context: $('context-label'), meta: $('analysis-meta'), clearFocus: $('clear-focus'),
      label: $('dominant-label'), display: document.querySelector('.dominant-display'),
      glyph: $('dominant-glyph'), name: $('dominant-name'), badge: $('dominant-badge'),
      pct: $('dominant-pct'),
    };
    this.lastDominant = undefined;
    this.rows = this._buildBars($('emotion-bars'));
  }

  _buildBars(container) {
    const rows = {};
    container.replaceChildren(...EMOTIONS.map((emo) => {
      const row = document.createElement('div');
      row.className = 'emo-row';
      row.dataset.emo = emo;
      row.style.setProperty('--emo-color', emotionColor(emo));
      const glyph = emotionGlyph(emo, 'glyph emo-row__glyph');
      const label = Object.assign(document.createElement('span'),
        { className: 'emo-row__label', textContent: capitalize(emo) });
      const track = Object.assign(document.createElement('div'), { className: 'emo-row__track' });
      const fill = Object.assign(document.createElement('div'), { className: 'emo-row__fill' });
      track.append(fill);
      const val = Object.assign(document.createElement('span'),
        { className: 'emo-row__val', textContent: '0%' });
      row.append(glyph, label, track, val);
      rows[emo] = { row, fill, val };
      return row;
    }));
    return rows;
  }

  /** @param {object[]} faces  @param {import('./focus.js').Focus} focus */
  render(faces, focus) {
    const { el } = this;
    const face = focus.active && focus.face ? focus.face : groupSummary(faces);
    const isGroup = !face || !!face.isGroup;
    const probs = face?.probs || {};
    const dominant = face?.dominant || 'neutral';

    setText(el.context, isGroup ? 'Group overview' : `Following person ${face.track_id}`);
    setText(el.label, isGroup ? 'Group mood' : `Person ${face.track_id}`);
    setText(el.meta,
      !face ? 'Waiting for faces'
        : isGroup ? `Average of ${faces.length} ${faces.length === 1 ? 'person' : 'people'}`
          : focus.isLost ? 'Out of view, showing the last reading'
            : 'Click empty space on the video to go back to the group');
    if (el.clearFocus.hidden !== isGroup) el.clearFocus.hidden = isGroup;

    const shown = face ? dominant : null;
    setGlyph(el.glyph, shown);
    if (shown !== this.lastDominant) {
      // One short pulse when the reading changes — the only motion here.
      this.lastDominant = shown;
      el.display.classList.remove('is-changed');
      void el.display.offsetWidth;
      el.display.classList.add('is-changed');
    }
    el.display.style.setProperty('--emo-color', face ? emotionColor(dominant) : 'var(--rule-strong)');
    setText(el.name, face ? capitalize(dominant) : 'No faces');
    const conf = face ? Number(probs[dominant] ?? face.conf ?? 0) : 0;
    // The server decides for a person (the limit depends on the model); the group average has no flag.
    const uncertain = !!face && (face.uncertain ?? conf < LIMITS.uncertainBelow);
    const valence = face ? (uncertain ? 'neutral' : (VALENCE[dominant] || 'neutral')) : 'none';
    setText(el.badge, face ? (uncertain ? 'Uncertain' : capitalize(valence)) : 'Waiting');
    if (el.badge.dataset.valence !== valence) el.badge.dataset.valence = valence;
    setText(el.pct, `${face ? pct(conf) : 0}%`);

    const top3 = new Set([...EMOTIONS].sort((a, b) => (probs[b] || 0) - (probs[a] || 0)).slice(0, 3));
    for (const emo of EMOTIONS) {
      const r = this.rows[emo];
      if (!r) continue;
      const v = pct(probs[emo]);
      r.fill.style.width = `${v}%`;
      setText(r.val, `${v}%`);
      r.row.classList.toggle('is-top', !!face && top3.has(emo));
    }
  }
}
