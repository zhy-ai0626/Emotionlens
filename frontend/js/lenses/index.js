/* Views and lenses.

   A LENS is one backend mode (m1 … m7) with its panel component.
   A VIEW is what the user picks in the navigation. One view can offer
   several lenses as variants, e.g. "Session record" = m1 (one person) or
   m6 (everyone): the two dining lenses had the same Start/Stop → charts →
   verdict flow, so the UI shows them as one feature with a switch.

   tier 'core' → main navigation; tier 'more' → the "More" menu.
   The backend's m0 (no lens) is not offered: Live analysis uses m3, which
   shows the same live readout plus a timeline.

   Adding a lens: write lenses/<name>.js (contract in lenses/shared.js),
   add it to LENSES, then to a view here and an entry in index.html.        */

import diningSingle from './dining-single.js';
import codeRed from './code-red.js';
import audience from './audience.js';
import speechCoach from './speech-coach.js';
import mimic from './mimic.js';
import diningGroup from './dining-group.js';
import modelCompare from './model-compare.js';

const LENS_DEFAULTS = { layout: 'panel', bars: true, dominant: true };

export const LENSES = Object.fromEntries(
  [diningSingle, codeRed, audience, speechCoach, mimic, diningGroup, modelCompare]
    .map((lens) => [lens.mode, { ...LENS_DEFAULTS, ...lens }]),
);

export const VIEWS = {
  live:    { tier: 'core', title: 'Live analysis',  icon: 'i-live',    modes: ['m3'] },
  session: {
    tier: 'core', title: 'Session record', icon: 'i-session', modes: ['m1', 'm6'],
    variants: { m1: 'One person', m6: 'Everyone' },
  },
  coach:   { tier: 'more', title: 'Speech coach',   icon: 'i-mic',     modes: ['m4'] },
  alert:   { tier: 'more', title: 'Code Red',       icon: 'i-alert',   modes: ['m2'] },
  mimic:   { tier: 'more', title: 'Mimic game',     icon: 'i-mimic',   modes: ['m5'] },
  compare: { tier: 'more', title: 'Model compare',  icon: 'i-compare', modes: ['m7'] },
};
export const DEFAULT_VIEW = 'live';

/** The view a lens belongs to (old #m1-style links keep working). */
export function viewOfMode(mode) {
  if (mode === 'm0') return DEFAULT_VIEW;
  return Object.keys(VIEWS).find((v) => VIEWS[v].modes.includes(mode)) || null;
}
