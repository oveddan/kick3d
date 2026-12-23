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
