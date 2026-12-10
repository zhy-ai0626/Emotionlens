/* Icons from the SVG sprite in index.html (<symbol id="i-…"> / "emo-…").
   One line-icon family for the whole UI: 24×24, stroke = currentColor.   */

import { emotionColor } from './config.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const known = new Map();

/** <svg><use href="#id"/></svg>, decorative (aria-hidden). */
export function icon(id, className = 'icon') {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', className);
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS(SVG_NS, 'use');
  use.setAttribute('href', `#${id}`);
  svg.append(use);
  return svg;
}

/** Sprite id of an emotion's face glyph (a dashed "?" face if unknown). */
export function glyphId(emo) {
  if (!emo) return 'emo-unknown';
  if (!known.has(emo)) known.set(emo, !!document.getElementById(`emo-${emo}`));
  return known.get(emo) ? `emo-${emo}` : 'emo-unknown';
}

/** A face glyph tinted with the emotion's channel colour. */
export function emotionGlyph(emo, className = 'glyph') {
  const svg = icon(glyphId(emo), className);
  svg.style.color = emotionColor(emo);
  return svg;
}

/** Point an existing glyph <svg> at another emotion (no-op if unchanged). */
export function setGlyph(svg, emo) {
  const use = svg.querySelector('use');
  const href = `#${glyphId(emo)}`;
  if (use.getAttribute('href') !== href) use.setAttribute('href', href);
  const color = emo ? emotionColor(emo) : '';
  if (svg.style.color !== color) svg.style.color = color;
}
