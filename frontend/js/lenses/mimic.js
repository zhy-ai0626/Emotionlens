/* m5 · Mimic Game — imitate the target expression before time runs out.
   Output shape: backend/lenses/l5_mimic.py

   Button visibility is derived from the server output on every update.
   The old panel hid "Start Game" on click, so a click while offline left
   the panel with no button at all.                                        */

import { emotionColor } from '../config.js';
import { fromHTML, setText, setHidden, formatTimer, capitalize } from '../dom.js';
import { setGlyph } from '../icons.js';
import { createRing } from './shared.js';

const GAME_SECONDS = 60;          // = L5_TOTAL_TIME in backend/config.py
const START_TIMEOUT_MS = 3000;

/** The m5 output has no "state" field; infer it (prefer it if added later). */
export function mimicRunning(o) {
  if (o.state) return o.state === 'running';
  return (Number(o.round) || 0) > 0 && !o.game_over;
}

export default {
  mode: 'm5',
  panel: 'Game',
  bars: false,
  dominant: false,

  create(ctx, container) {
    let startingAt = 0;
    let offlineUntil = 0;        // show "Not connected" on the button until then
    const ring = createRing({ className: 'ring--lg', label: 'Match with the target' });
    const { root, refs } = fromHTML(`
      <div class="lens lens--fill mimic-panel">
        <p class="mimic-label">Make this face</p>
        <div class="mimic-target">
          <svg class="glyph glyph--xl" data-ref="target" aria-hidden="true"><use href="#emo-happiness"/></svg>
          <span class="mimic-target__name" data-ref="targetName" aria-live="polite">Happiness</span>
        </div>
        <div data-ref="ring"></div>
        <div class="mimic-stats">
          <span>Score <strong data-ref="score">0</strong></span>
          <span>Combo <strong data-ref="combo">x0</strong></span>
          <span>Round <strong data-ref="round">0</strong></span>
        </div>
        <div class="mimic-timer" data-ref="time">0:00</div>
        <button class="btn" type="button" data-ref="start">Start game</button>
        <div class="game-over-card" data-ref="over" hidden>
          <h3>Game over</h3>
          <p>Final score: <strong data-ref="final">0</strong></p>
          <p>Best score: <strong data-ref="best">0</strong></p>
          <button class="btn" type="button" data-ref="replay">Play again</button>
        </div>
      </div>`);
    refs.ring.replaceWith(ring.root);
    container.append(root);

    const start = () => {
      if (!ctx.control('start', GAME_SECONDS)) {
        offlineUntil = performance.now() + 1600;
        setText(refs.start, 'Not connected');
        setTimeout(ctx.requestRender, 1650);
        return;
      }
      startingAt = performance.now();
    };
    refs.start.addEventListener('click', start);
    refs.replay.addEventListener('click', start);

    return {
      isBusy: mimicRunning,

      update(o) {
        const running = mimicRunning(o);
        if (startingAt && (running || performance.now() - startingAt > START_TIMEOUT_MS)) startingAt = 0;
        const over = !!o.game_over && !startingAt;

        const target = o.target || 'happiness';
        setGlyph(refs.target, target);
        setText(refs.targetName, capitalize(target));
        ring.set(o.p_target, emotionColor(target));
        setText(refs.score, o.score || 0);
        setText(refs.combo, `x${o.combo || 0}`);
        setText(refs.round, o.round || 0);
        setText(refs.time, formatTimer(o.time_left, { countdown: true }));

        setHidden(refs.start, running || over);
        refs.start.disabled = refs.replay.disabled = !ctx.ready || !!startingAt;
        setText(refs.start, startingAt ? 'Starting…'
          : performance.now() < offlineUntil ? 'Not connected' : 'Start game');
        setHidden(refs.over, !over);
        if (over) {
          setText(refs.final, o.score || 0);
          setText(refs.best, o.best || 0);
        }
      },
    };
  },
};
