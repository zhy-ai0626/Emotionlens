/* Face reticles drawn over the (CSS-mirrored) video.

   The canvas is sized to its on-screen box × devicePixelRatio, so lines and
   labels are sharp and labels keep the same on-screen size on a phone or a
   large monitor (the old canvas used the 640×480 frame size, stretched by
   CSS: blurry on HiDPI, tiny labels on phones, huge ones on big screens).

   Backend boxes are in raw (non-mirrored) frame coordinates; the visible
   <video> is mirrored, so x is mirrored here and in hit testing.          */

import { emotionColor } from './config.js';
import { pct, capitalize, withAlpha } from './dom.js';

const FONT = '"IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
const ACCENT = '#b0a1ff';                  // = --accent
const CHIP_BG = 'rgba(7, 11, 18, 0.86)';   // = --bg at 86 %
const WARN = '#fbbf24';                    // = --warn

/** Viewport point → raw frame coordinates (undoing the mirror). */
export function toFrameCoords(clientX, clientY, rect, frameW, frameH) {
  const fx = (clientX - rect.left) * (frameW / rect.width);
  const fy = (clientY - rect.top) * (frameH / rect.height);
  return { x: frameW - fx, y: fy };
}

/** The smallest face box containing (x, y), or null. Smallest wins so a
    face nested in or overlapping a larger box can still be picked. */
export function faceAt(faces, x, y) {
  let best = null;
  let bestArea = Infinity;
  for (const f of faces) {
    const [bx, by, bw, bh] = f.bbox;
    if (x >= bx && x <= bx + bw && y >= by && y <= by + bh && bw * bh < bestArea) {
      best = f;
      bestArea = bw * bh;
    }
  }
  return best;
}

export function defaultLabel(face) {
  const p = face.probs?.[face.dominant] ?? face.conf;
  return { text: `${capitalize(face.dominant)} ${pct(p)}%`, color: emotionColor(face.dominant) };
}

export class Overlay {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {() => void} onResize   called after the on-screen size changes
   */
  constructor(canvas, onResize) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.cssW = 0;
    this.cssH = 0;
    this.dpr = 1;
    this.resize();
    this.observer = new ResizeObserver(() => {
      this.resize();
      onResize?.();
    });
    this.observer.observe(canvas);
  }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    this.dpr = window.devicePixelRatio || 1;
    this.cssW = r.width;
    this.cssH = r.height;
    const w = Math.max(1, Math.round(r.width * this.dpr));
    const h = Math.max(1, Math.round(r.height * this.dpr));
    if (this.canvas.width !== w) this.canvas.width = w;
    if (this.canvas.height !== h) this.canvas.height = h;
  }

  /**
   * @param {object} o
   * @param {object[]} o.faces
   * @param {number} o.frameW
   * @param {number} o.frameH
   * @param {number|null} o.selectedId
   * @param {number|null} [o.lostSeconds]   show "out of view" when set
   * @param {(face) => Array<{text, color}>|null} [o.labelFor]   lens-specific label lines
   * @param {boolean} [o.compact]           smaller labels for unselected faces (crowds)
   */
  draw({ faces, frameW, frameH, selectedId, lostSeconds = null, labelFor = null, compact = false }) {
    const { ctx } = this;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.cssW, this.cssH);
    if (!frameW || !frameH || !this.cssW || !this.cssH) return;
    const sx = this.cssW / frameW;
    const sy = this.cssH / frameH;

    for (const f of faces) {
      const [x, y, w, h] = f.bbox;
      const left = (frameW - x - w) * sx;
      const top = y * sy;
      const selected = f.track_id === selectedId;
      this._reticle(left, top, w * sx, h * sy, emotionColor(f.dominant), selected);

      const custom = labelFor?.(f);
      let lines = custom && custom.length ? custom : null;
      if (!lines) {
        const label = defaultLabel(f);
        if (selected) label.text = `P${f.track_id}  ${label.text}`;
        lines = [label];
      }
      const size = selected ? 13 : (compact ? 10 : 11.5);
      this._labels(lines, left, top - (selected ? 8 : 3), size);
    }

    if (lostSeconds != null) {
      this._labels([{ text: `Person out of view ${lostSeconds.toFixed(1)}s`, color: WARN }],
        14, 14 + 24, 12);
    }
  }

  /** Faint full box + bright corner brackets; a dashed accent ring if selected. */
  _reticle(x, y, w, h, color, selected) {
    const { ctx } = this;
    ctx.lineWidth = 1;
    ctx.strokeStyle = withAlpha(color, 0.35);
    ctx.strokeRect(x + 0.5, y + 0.5, w, h);

    const len = Math.max(10, Math.min(w, h) * 0.2);
    ctx.lineWidth = selected ? 3 : 2;
    ctx.strokeStyle = color;
    ctx.beginPath();
    for (const [cx, cy, dx, dy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) {
      ctx.moveTo(cx, cy + dy * len);
      ctx.lineTo(cx, cy);
      ctx.lineTo(cx + dx * len, cy);
    }
    ctx.stroke();

    if (selected) {
      ctx.lineWidth = 1;
      ctx.strokeStyle = ACCENT;
      ctx.setLineDash([4, 4]);
      ctx.strokeRect(x - 5.5, y - 5.5, w + 11, h + 11);
      ctx.setLineDash([]);
    }
  }

  /** Stack label chips upwards from `top`, first line on top: dark chip,
      channel-colour bar on the left, text in the channel colour. */
  _labels(lines, left, top, size) {
    const { ctx } = this;
    ctx.font = `500 ${size}px ${FONT}`;
    ctx.textBaseline = 'middle';
    const padX = Math.round(size * 0.7);
    const th = Math.round(size * 1.9);
    let bottom = Math.max(top, lines.length * (th + 2));
    for (let i = lines.length - 1; i >= 0; i--) {
      const { text, color } = lines[i];
      const tw = Math.min(this.cssW, ctx.measureText(text).width + padX * 2 + 3);
      const lx = Math.max(0, Math.min(left, this.cssW - tw));
      const ly = Math.max(0, bottom - th);
      ctx.fillStyle = CHIP_BG;
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = color;
      ctx.fillRect(lx, ly, 3, th);
      ctx.fillText(text, lx + 3 + padX, ly + th / 2 + 1, Math.max(1, tw - padX * 2 - 3));
      bottom = ly - 2;
    }
  }

  hitTest(clientX, clientY, faces, frameW, frameH) {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height || !frameW || !frameH) return null;
    const { x, y } = toFrameCoords(clientX, clientY, rect, frameW, frameH);
    return faceAt(faces, x, y);
  }
}
