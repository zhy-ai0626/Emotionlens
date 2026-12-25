/* EmotionLens — frontend constants.
   EMOTIONS, LENS_DEFS and LIMITS are fetched from the backend (GET /config,
   source: backend/config.py) by loadConfig(); the literals below are only a
   fallback so the page still renders if that request fails.
   tests/test_schema.py reads these literals: keep one lens per line. */

export const CAPTURE_W = 640;
export const CAPTURE_H = 480;          // capture keeps the camera's aspect ratio, short side ≤ 480
export const JPEG_Q = 0.8;
export const MAX_INFLIGHT = 2;         // backpressure: frames awaiting a reply
export const FALLBACK_INTERVAL = 16;   // ms, when requestVideoFrameCallback is missing

const loc = globalThis.location;       // undefined under Node (unit tests)
const WS_PROTO = loc?.protocol === 'https:' ? 'wss' : 'ws';
const WS_HOST = loc?.host || `${loc?.hostname || 'localhost'}:8000`;
export const WS_URL = `${WS_PROTO}://${WS_HOST}/ws`;

// Class order of the model's output (keep in sync with backend/config.py).
export const EMOTIONS = ['neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust', 'fear'];

export const LENS_DEFS = {
  m0: { title: 'Live',               icon: '\u{1f4ca}',         timer: false, durations: [] },
  m1: { title: 'Dining Single',      icon: '\u{1f37d}\u{fe0f}', timer: true,  durations: [] },
  m2: { title: 'CODE RED',           icon: '\u{1f6a8}',         timer: false, durations: [] },
  m3: { title: 'Audience Reactions', icon: '\u{1f3ac}',         timer: false, durations: [] },
  m4: { title: 'Speech Coach',       icon: '\u{1f3a4}',         timer: true,  durations: [10, 30, 60, 180] },
  m5: { title: 'Mimic Game',         icon: '\u{1f3ae}',         timer: false, durations: [] },
  m6: { title: 'Dining Group',       icon: '\u{1f465}',         timer: true,  durations: [] },
  m7: { title: 'Model Compare',      icon: '\u{1f52c}',         timer: false, durations: [] },
};

/* A reading below this confidence is shown as "Uncertain". */
export const LIMITS = { uncertainBelow: 0.35 };

/* Valence groups, as the backend lenses count them (pos / neu / neg). */
export const VALENCE = {
  happiness: 'positive', surprise: 'positive', neutral: 'neutral',
  sadness: 'negative', anger: 'negative', disgust: 'negative', fear: 'negative',
};

/* Emotion channel colours. The CSS custom properties --c-<emotion> in
   styles.css are the single source; loadThemeColors() copies them in here so
   the canvas overlay and the charts match the sidebar exactly. These literals
   are only the fallback when CSS is unavailable. */
export const EMO_COLORS = {
  neutral: '#94a3b8', happiness: '#facc15', surprise: '#f472b6',
  sadness: '#60a5fa', anger: '#fb923c', disgust: '#a3e635', fear: '#a78bfa',
};
const UNKNOWN_COLOR = '#64748b';

export const emotionColor = (emo) => EMO_COLORS[emo] || UNKNOWN_COLOR;

export function loadThemeColors(root = document.documentElement) {
  const css = getComputedStyle(root);
  for (const emo of EMOTIONS) {
    const v = css.getPropertyValue(`--c-${emo}`).trim();
    if (v) EMO_COLORS[emo] = v;
  }
}

/* Replace EMOTIONS / LENS_DEFS / LIMITS in place with the backend's values
   (in place, because other modules hold references to these objects). */
export async function loadConfig() {
  try {
    const res = await fetch('/config');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const cfg = await res.json();
    if (Array.isArray(cfg.emotions) && cfg.emotions.length) {
      if (cfg.emotions.join() !== EMOTIONS.join()) {
        console.warn('Class list from /config differs from the built-in one:', cfg.emotions);
      }
      EMOTIONS.splice(0, EMOTIONS.length, ...cfg.emotions);
    }
    if (cfg.lenses && typeof cfg.lenses === 'object') {
      for (const k of Object.keys(LENS_DEFS)) if (!(k in cfg.lenses)) delete LENS_DEFS[k];
      Object.assign(LENS_DEFS, cfg.lenses);
    }
    if (Number.isFinite(cfg.uncertain_below)) LIMITS.uncertainBelow = cfg.uncertain_below;
  } catch (err) {
    console.warn('GET /config failed, using built-in defaults:', err);
  }
}
