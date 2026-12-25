/* m7 · Model Compare — the generic model vs one personalized model on the
   focused face. Output shape: backend/lenses/l7_compare.py                */

import { EMOTIONS, emotionColor } from '../config.js';
import { fromHTML, setText, setHidden, esc, pct, pctText, withAlpha } from '../dom.js';
import { fetchModels } from '../models.js';

const GENERIC_KEY = 'best';
const MODEL_COLORS = { [GENERIC_KEY]: '#f472b6' };   // generic = magenta
const PERSONALIZED_COLOR = '#67e8f9';                // personalized = accent
const SHORT_NAMES = { [GENERIC_KEY]: 'Generic (best)' };
const FOCUS_GRACE_S = 5;                             // = FOCUS_GRACE_S in l7_compare.py
const LOCAL_FOCUS_GRACE_MS = 1500;

function td(className, text = '') {
  return Object.assign(document.createElement('td'), { className, textContent: text });
}

export default {
  mode: 'm7',
  panel: 'Model readings',

  create(ctx, container) {
    const { root, refs } = fromHTML(`
      <div class="lens">
        <div class="compare-controls">
          <div class="compare-focus" data-ref="focusInfo">Click a face to compare</div>
          <label class="compare-select">
            <span>Personalized model</span>
            <select data-ref="select" disabled><option>Loading…</option></select>
          </label>
        </div>
        <div class="compare-status" data-ref="status" role="status">Click a face on the video to start comparing.</div>
        <div class="matrix-wrap">
          <table class="matrix">
            <thead><tr><th scope="col">Model</th>${EMOTIONS.map((e) =>
              `<th scope="col" title="${esc(e)}">${esc(e.slice(0, 4))}</th>`).join('')}</tr></thead>
            <tbody data-ref="body"></tbody>
          </table>
        </div>
        <p class="lens-hint">Both models read the same face crop once a second; each row's top emotion is highlighted.</p>
      </div>`);
    container.append(root);

    const { select } = refs;
    let selectReady = false;
    let lastSig = '';
    let lastOutput = {};

    fetchModels().then((data) => {
      const users = (data.models || []).filter((m) => /^user\d+$/.test(m.key));
      if (!users.length) {
        select.replaceChildren(new Option('No personalized models', ''));
        return;
      }
      select.replaceChildren(...users.map((m) => {
        const opt = new Option(m.available ? m.label : `${m.label} (missing)`, m.key);
        opt.disabled = !m.available;
        return opt;
      }));
      // The server may already hold e.g. user3 from an earlier visit.
      select.value = lastOutput.personalized_key || 'user1';
      select.disabled = false;
      selectReady = true;
    }).catch((err) => {
      console.warn('m7 personalized list fetch failed:', err);
      select.replaceChildren(new Option('Unavailable', ''));
    });
    select.addEventListener('change', () => {
      if (select.value) ctx.send({ type: 'set_compare_personalized', key: select.value });
    });

    function renderRows(keys, results) {
      refs.body.replaceChildren(...keys.map((k) => {
        const tr = document.createElement('tr');
        const r = results[k];
        if (!r) {
          tr.append(td('matrix__model is-missing', `${k} (unavailable)`),
            ...EMOTIONS.map(() => td('matrix__cell is-empty', '—')));
          return tr;
        }
        tr.append(td('matrix__model', r.label || k));
        for (const e of EMOTIONS) {
          const c = td('matrix__cell', pctText(r.probs?.[e]));
          if (e === r.dominant) {
            c.classList.add('is-top');
            c.style.background = withAlpha(emotionColor(e), 0.65);
          }
          tr.append(c);
        }
        return tr;
      }));
    }

    return {
      /* Per-result focus logic (not in update(): it sends messages). */
      sync(o) {
        // The server dropped the focus (face gone > 5 s). Results computed
        // before our own set_focus reached the server also say "no_focus",
        // so ignore it right after a local change — otherwise a click on a
        // face could be undone by a reply already in flight.
        if (o.status === 'no_focus' && ctx.focus.active
            && !ctx.focus.changedWithin(LOCAL_FOCUS_GRACE_MS)) {
          ctx.focus.clear({ notify: false });
        }
        // A single person in view: compare them without a click.
        if (!ctx.focus.active && ctx.faces.length === 1) ctx.focus.autoFocusLargest(ctx.faces);
      },

      update(o) {
        lastOutput = o;
        const status = o.status || 'no_focus';
        if (selectReady && o.personalized_key && select.value !== o.personalized_key
            && document.activeElement !== select) {
          select.value = o.personalized_key;      // server state moved (reconnect)
        }

        if (status !== 'active') {
          setHidden(refs.status, false);
          if (status === 'focus_lost') {
            const remain = Math.max(0, FOCUS_GRACE_S - (Number(o.lost_seconds) || 0)).toFixed(1);
            setText(refs.status, `Person ${o.focus_track_id} lost — waiting… clears in ${remain}s`);
            setText(refs.focusInfo, `Person ${o.focus_track_id} (lost)`);
            return;                                // keep the last matrix
          }
          setText(refs.status, ctx.faces.length > 1
            ? 'Multiple faces — click one to start comparing.'
            : 'Click a face on the video to start comparing.');
          setText(refs.focusInfo, 'No focus');
          if (lastSig) { refs.body.replaceChildren(); lastSig = ''; }
          return;
        }

        setHidden(refs.status, true);
        setText(refs.focusInfo, `Comparing Person ${o.focus_track_id}`);
        const keys = o.compare_keys || [];
        const results = o.results || {};
        const sig = JSON.stringify([keys, results]);  // refreshed ≈ 1 Hz server-side
        if (sig !== lastSig) {
          lastSig = sig;
          renderRows(keys, results);
        }
      },

      /* The focused face shows one line per model instead of the usual label. */
      overlayLabel(face, o) {
        if (o.status !== 'active' || face.track_id !== ctx.focus.selectedId) return null;
        return (o.compare_keys || []).map((k) => {
          const r = o.results?.[k];
          if (!r) return null;
          return {
            text: `${SHORT_NAMES[k] || k}: ${r.dominant} ${pct(r.conf)}%`,
            color: MODEL_COLORS[k] || PERSONALIZED_COLOR,
          };
        }).filter(Boolean);
      },
    };
  },
};
