/* Small local Canvas charts. Render from the latest snapshot, never from
   every incoming video frame. Both charts share sizing and touch inspection. */
export const EMPTY = Object.freeze([]);

function surface(canvas, paint) {
  const ctx = canvas.getContext('2d');
  const tip = document.createElement('div');
  tip.className = 'chart-tip';
  tip.hidden = true;
  canvas.after(tip);
  let pointer, timer, last = -Infinity;
  function draw() {
    clearTimeout(timer);
    timer = null;
    last = performance.now();
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const scale = Math.min(3, window.devicePixelRatio || 1);
    const w = Math.round(width * scale), h = Math.round(height * scale);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = '12px -apple-system, "Segoe UI", sans-serif';
    ctx.textBaseline = 'middle';
    const text = paint(ctx, width, height, pointer);
    tip.hidden = !text;
    if (text) {
      tip.textContent = text;
      tip.style.left = Math.max(0, Math.min(width - tip.offsetWidth, pointer.x + 10)) + 'px';
      tip.style.top = '2px';
    }
  }
  function inspect(e) {
    pointer = e.type === 'pointerleave' ? null : { x: e.offsetX, y: e.offsetY };
    draw();
  }
  canvas.addEventListener('pointermove', inspect);
  canvas.addEventListener('pointerdown', inspect);
  canvas.addEventListener('pointerleave', inspect);
  const observer = new ResizeObserver(draw);
  observer.observe(canvas);
  return {
    refresh() {
      if (!timer) timer = setTimeout(draw, Math.max(0, last + 250 - performance.now()));
    },
    draw,
    destroy() {
      observer.disconnect();
      clearTimeout(timer);
      tip.remove();
      canvas.removeEventListener('pointermove', inspect);
      canvas.removeEventListener('pointerdown', inspect);
      canvas.removeEventListener('pointerleave', inspect);
    },
  };
}

export function createDoughnut(canvas, { labels, colors }) {
  const turn = Math.PI * 2;
  let data = [];
  const chart = surface(canvas, (c, w, h, pointer) => {
    const radius = Math.min(w, h) * .39;
    const total = data.reduce((a, b) => a + b, 0);
    const dx = pointer?.x - w / 2, dy = pointer?.y - h / 2;
    const angle = (Math.atan2(dy, dx) + turn * 1.25) % turn;
    let from = 0, tip;
    c.lineWidth = radius * .39;
    for (const [i, value] of (total ? data : [1]).entries()) {
      if (!value) continue;
      const end = from + turn * value / (total || 1);
      c.beginPath();
      c.strokeStyle = total ? colors[i] : '#30313f';
      c.arc(w / 2, h / 2, radius, from - Math.PI / 2, end - Math.PI / 2);
      c.stroke();
      if (total && angle >= from && angle < end && Math.abs(Math.hypot(dx, dy) - radius) <= c.lineWidth / 2) {
        tip = labels[i] + ' ' + Math.round(100 * value / total) + '%';
      }
      from = end;
    }
    if (!total) {
      c.fillStyle = '#a7a9bc';
      c.textAlign = 'center';
      c.fillText('No data', w / 2, h / 2);
    }
    return tip;
  });
  return {
    setValues(values) {
      if (values.length === data.length && values.every((v, i) => v === data[i])) return;
      data = values;
      chart.refresh();
    },
    destroy: chart.destroy,
  };
}

export function createTimeline(canvas, { series, yMax, yStep, markerColor }) {
  let points = EMPTY, markers = EMPTY, valueOf, seconds = 0;
  const unit = yMax === 100 ? '%' : '';
  const chart = surface(canvas, (c, w, h, pointer) => {
    const left = 40, top = 10, bottom = h - 25, right = w - 17;
    const end = Math.max(seconds || 1, points.at(-1)?.t || 0);
    const start = seconds ? end - seconds : 0;
    const visible = seconds ? points.filter(p => p.t >= start) : points;
    let peak = 4;
    if (!yMax) for (const p of visible) series.forEach((_, i) => { peak = Math.max(peak, valueOf(p, i)); });
    const step = yMax ? yStep : Math.ceil(peak / 4);
    const max = yMax || 4 * step;
    const x = t => left + (right - left) * (t - start) / (end - start);
    const y = v => bottom - (bottom - top) * v / max;
    c.fillStyle = '#a2a5ba';
    c.strokeStyle = '#323441';
    c.lineWidth = 1;
    c.textAlign = 'right';
    c.setLineDash([4, 5]);
    for (let v = 0; v <= max; v += step) {
      c.fillText(v + unit, left - 8, y(v));
      c.beginPath();
      c.moveTo(left, y(v)); c.lineTo(right, y(v)); c.stroke();
    }
    c.setLineDash([]);
    c.textAlign = 'center';
    const ticks = w < 440 ? 3 : 6;
    for (let i = 0; i <= ticks; i++) {
      const t = start + (end - start) * i / ticks;
      c.fillText(Math.round(t * 10) / 10 + 's', x(t), h - 8);
    }
    if (!visible.length) {
      c.fillStyle = '#181921';
      c.fillRect(w / 2 - 60, y(max / 2) - 12, 120, 24);
      c.fillStyle = '#a7a9bc';
      c.fillText('Waiting for data', w / 2, y(max / 2));
      return;
    }
    c.lineWidth = 2;
    c.lineJoin = 'round';
    series.forEach((s, i) => {
      c.strokeStyle = c.fillStyle = s.color;
      c.beginPath();
      for (const p of visible) c.lineTo(x(p.t), y(valueOf(p, i)));
      c.stroke();
      const p = visible.at(-1);
      c.beginPath();
      c.arc(x(p.t), y(valueOf(p, i)), 2.5, 0, 2 * Math.PI);
      c.fill();
    });
    for (const m of markers) {
      if (m.t < start || m.t > end) continue;
      c.fillStyle = markerColor(m.emotion);
      c.beginPath();
      c.moveTo(x(m.t) - 4, top - 5); c.lineTo(x(m.t) + 4, top - 5); c.lineTo(x(m.t), top + 2); c.fill();
    }
    if (!pointer) return;
    const distance = p => Math.abs(x(p.t) - pointer.x);
    const p = visible.reduce((a, b) => distance(a) <= distance(b) ? a : b);
    c.strokeStyle = '#ffffff60';
    c.lineWidth = 1;
    c.beginPath(); c.moveTo(x(p.t), top); c.lineTo(x(p.t), bottom); c.stroke();
    return [p.t + 's', ...series.map((s, i) => s.label + '  ' + Math.round(valueOf(p, i)) + unit)].join('\n');
  });
  return {
    setWindow(s) { seconds = s; chart.draw(); },
    setSeries(next, read) {
      if (next === points) return;
      points = next;
      valueOf = read;
      chart.refresh();
    },
    setMarkers(next) {
      if (next === markers) return;
      markers = next;
      chart.refresh();
    },
    clear() { points = markers = EMPTY; chart.draw(); },
    destroy: chart.destroy,
  };
}
