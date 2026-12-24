/* A synthetic, static depth surface for the inactive camera. No frame data.
   Sample horizontal contours on a rounded mask with local relief for features.
   Only redraw when the camera stage changes size. */
const { abs, sin, cos, exp, sqrt, PI } = Math;
function project(a, v) {
  const jaw = 1 - .17 * Math.max(0, v);
  const r = sqrt(1 - v * v);
  const x = .76 * r * sin(a) * jaw;
  const u = abs(x);
  const bump = (cx, cy, rx, ry) => exp(-(((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2));
  const eye = -.105 - .028 * cos((u - .31) * 15);
  const mouth = .485 + .019 * cos(u * 15) - .022 * cos(u * 30);
  const z = .75 * Math.pow(Math.max(0, r * cos(a)), .65)
    + .07 * bump(.31, -.24, .25, .08) - .105 * bump(.30, -.09, .21, .133)
    + .064 * bump(.30, -.09, .115, .078) - .045 * bump(.31, eye, .17, .019)
    + .09 * bump(.365, .14, .23, .16)
    + .16 * bump(0, .06, .105, .26) + .21 * bump(0, .226, .12, .096)
    + .082 * bump(.115, .265, .063, .058) - .063 * bump(.08, .30, .041, .019)
    + .088 * bump(0, .46, .31, .18) + .064 * bump(.07, mouth - .032, .145, .038)
    + .088 * bump(0, .551, .167, .048) - .075 * bump(0, mouth, .22, .017)
    + .17 * bump(0, .82, .295, .18);
  const yaw = .39;
  return [x * cos(yaw) + (z - .25) * sin(yaw), v + z * .069, z];
}

export function drawMesh(canvas) {
  const { width: w, height: h } = canvas.getBoundingClientRect();
  if (!w || !h) return;
  const dpr = Math.min(2, devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const c = canvas.getContext('2d');
  if (h < 190) return;
  const s = Math.min((h - 140) * .425, w * .295, 175);
  const cy = (h - 94) * .52;
  c.setTransform(dpr, 0, 0, dpr, w / 2 * dpr, cy * dpr);
  const gradient = c.createLinearGradient(-s, 0, s, 0);
  gradient.addColorStop(0, '#6f8bff');
  gradient.addColorStop(.44, '#b6b6ff');
  gradient.addColorStop(.75, '#cb98ff');
  gradient.addColorStop(1, '#a770ff');
  c.fillStyle = c.strokeStyle = gradient;
  // Two fields of receding particles, fading before the silhouette.
  for (const side of [-1, 1]) {
    for (let j = 0; j < 31; j++) {
      const f = j / 30;
      for (let d = 0; d < w / 2; d += 4) {
        const t = d / (w / 2);
        const y = s * (.25 + .43 * sin(7 * t + f * 2 + side) + .43 * f * cos(10 * t + side));
        c.globalAlpha = .46 * Math.min(1, Math.max(0, (d / s - .8) * 1.8)) * (1 - .85 * f);
        c.fillRect(side * d, y, 1.45, 1.45);
      }
    }
  }
  c.globalCompositeOperation = 'lighter';
  const rows = 104, cols = 79;
  let prev;
  for (let j = 0; j <= rows; j++) {
    const row = [];
    const v = (j / rows - .5) * 2;
    for (let i = 0; i <= cols; i++) {
      const a = (i / cols - .5) * 2.93;
      const [u, b, z] = project(a, v);
      const x = u * s, y = b * s;
      // Use the slope of the depth field to light the brows, nose and lips.
      const dz = v < 1 ? project(a, v + .001)[2] - z : 0;
      const dx = project(a + .001, v)[2] - z;
      const light = Math.min(1, Math.max(.06, .43 + dz * 570 - dx * 450));
      const noise = sin(i * 13.7 + j * 3.9);
      const opacity = (.28 + light * .92 + noise * .15) * (1 - .78 * v ** 6);
      row.push([x,y]);
      c.globalAlpha = Math.max(.04, opacity * .32);
      c.lineWidth = .56;
      c.beginPath();
      if (i) { c.moveTo(...row[i - 1]); c.lineTo(x, y); }
      if (prev) { c.moveTo(...prev[i]); c.lineTo(x, y); }
      c.stroke();
      c.globalAlpha = Math.min(1, opacity * .96);
      const r = (.32 + .33 * z + light * .52) * Math.min(1.2, s / 104);
      c.beginPath(); c.arc(x, y, r, 0, 2 * PI); c.fill();
    }
    prev = row;
  }
  // Five registration landmarks and a gently rounded viewfinder.
  c.shadowBlur = 9;
  c.shadowColor = '#9785ff';
  c.fillStyle = '#e4dcff';
  c.globalAlpha = .95;
  for (const [a,v] of [[-.4,-.09],[.4,-.09],[0,.23],[-.38,.47],[.38,.47]]) {
    const [x,y] = project(a,v);
    c.beginPath(); c.arc(x*s, y*s, 2, 0, 2*PI); c.fill();
  }
  c.globalCompositeOperation = 'source-over';
  c.globalAlpha = .82;
  c.lineWidth = 1.7;
  c.lineCap = 'round';
  for (const x of [-1, 1]) for (const y of [-1, 1]) {
    c.save();
    c.scale(x,y);
    c.translate(s * .99, s * 1.04);
    c.beginPath(); c.moveTo(-18,0); c.arcTo(0,0,0,-18,6); c.lineTo(0,-18); c.stroke();
    c.restore();
  }
}
