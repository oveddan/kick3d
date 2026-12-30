// Camera maths. A camera is 14 numbers: position (3), rotation by rows (9), focal, k1. Same formula as v2/motion.js.
export const depthOf = (c, p) => c[9] * (p[0] - c[0]) + c[10] * (p[1] - c[1]) + c[11] * (p[2] - c[2]);
export function project(c, p) {
  const x = p[0] - c[0], y = p[1] - c[1], z = p[2] - c[2], d = depthOf(c, p);
  if (d < 0.05) return null;
  const u = (c[3] * x + c[4] * y + c[5] * z) / d, v = (c[6] * x + c[7] * y + c[8] * z) / d;
  const s = c[12] * (1 + c[13] * (u * u + v * v));
  return [u * s + 960, v * s + 540];
}
// Position at time t in a track {t: [...], xyz: [...]}: the stored one, or between two stored ones at most `gap` apart; else null.
export function at(track, t, gap = 2.01) {
  const T = track.t;
  if (t < T[0] - 1e-6 || t > T[T.length - 1] + 1e-6) return null;
  let lo = 0, hi = T.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= t) lo = m; else hi = m; }
  const A = track.xyz[lo], B = track.xyz[hi];
  if (Math.abs(t - T[lo]) < 1e-6) return A;
  if (Math.abs(t - T[hi]) < 1e-6) return B;
  if (T[hi] - T[lo] > gap || !A || !B) return null;
  const w = (t - T[lo]) / (T[hi] - T[lo]), mix = (a, b) => Array.isArray(a) ? a.map((v, i) => mix(v, b[i])) : a + (b - a) * w;
  return mix(A, B);
}

// ---- added for live.js (app.js does not use what follows)
// A camera as the project stores it ({position, rotation or R, focal, k1, size}) as the 14 numbers above.
export const pack = (cam) => Array.isArray(cam) ? cam : [...cam.position, ...(cam.rotation ?? cam.R).flat(), cam.focal, cam.k1 ?? 0];
// project() for a picture of any size. Null where a negative k1 would fold far-off points back into the picture.
export function projectIn(c, p, [w, h]) {
  const d = depthOf(c, p), q = project(c, p);
  if (!q) return null;
  const x = p[0] - c[0], y = p[1] - c[1], z = p[2] - c[2];
  const u = (c[3] * x + c[4] * y + c[5] * z) / d, v = (c[6] * x + c[7] * y + c[8] * z) / d;
  return 1 + 3 * c[13] * (u * u + v * v) <= 0 ? null : [q[0] - 960 + w / 2, q[1] - 540 + h / 2];
}
export function line(g, pts, colour, width) {
  g.beginPath(); let pen = false;
  for (const p of pts) { if (p) { pen ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]); } pen = !!p; }
  g.strokeStyle = colour; g.lineWidth = width; g.stroke();
}
export function skeleton(g, q, bones, colour, width) {
  for (const [c, w] of [['#0c0e12b0', width + 3], [colour, width]]) for (const [a, b] of bones) if (q[a] && q[b]) line(g, [q[a], q[b]], c, w);
  for (const p of q) if (p) { g.beginPath(); g.arc(p[0], p[1], width * 0.9, 0, 7); g.fillStyle = colour; g.fill(); }
}
// The 3D view of app.js: goal, box and one body, on a canvas, seen from (turn, tilt).
export function scene(canvas, { pitch, bones, body, ball, turn, tilt, colour }) {
  const w = canvas.clientWidth, h = canvas.clientHeight, r = devicePixelRatio || 1, g = canvas.getContext('2d'); if (!w || !h) return;
  if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) { canvas.width = Math.round(w * r); canvas.height = Math.round(h * r); }
  g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h); g.lineCap = 'round';
  const aim = body ? [(body[8][0] + body[9][0]) / 2, (body[8][1] + body[9][1]) / 2, 1.1] : [7, 0, 1.1];
  const ct = Math.cos(turn), st = Math.sin(turn), cp = Math.cos(tilt), sp = Math.sin(tilt), far = 7.5, f = h * 1.55;
  const to = (p) => { const x = p[0] - aim[0], y = p[1] - aim[1], z = p[2] - aim[2], a = x * ct + y * st, d = -x * st + y * ct, depth = far + d * cp - z * sp; return depth < 0.3 ? null : [w / 2 + f * a / depth, h / 2 - f * (z * cp + d * sp) / depth, depth]; };
  for (const l of pitch) { const up = l.some((p) => p[2] > 0.1); line(g, l.map(to), up ? '#dfe5ee' : '#5d6b80', up ? 4 : 2); }
  const disc = (p, size, c) => { const q = p && to(p); if (q) { g.beginPath(); g.arc(q[0], q[1], size * f / q[2], 0, 7); g.fillStyle = c; g.fill(); } };
  if (body) { for (const [i, j] of bones) line(g, [to(body[i]), to(body[j])], colour, 6); disc(body[0], 0.12, colour); }
  disc(ball, 0.11, '#fff27a');
}
