// Pure functions, no page and no 3D: also run by test.mjs.
// A track is {t: [times], xyz: [per time, a list of [x, y, z]]}.

export const BONES = [
  ['head', 'neck'], ['neck', 'left_shoulder'], ['neck', 'right_shoulder'],
  ['left_shoulder', 'right_shoulder'], ['left_hip', 'right_hip'],
  ['left_shoulder', 'left_hip'], ['right_shoulder', 'right_hip'],
  ...['left', 'right'].flatMap((s) => [
    [`${s}_shoulder`, `${s}_elbow`], [`${s}_elbow`, `${s}_wrist`],
    [`${s}_hip`, `${s}_knee`], [`${s}_knee`, `${s}_ankle`], [`${s}_ankle`, `${s}_toe`]]),
];

// The automatic body's kicking foot is wrong at -4 and -2 and right at -6 and 0, so every blended moment in between is affected.
export const FOOT_WRONG = { known: [-4, -2], after: -6, before: 0 };
export const footWrong = (t) => t > FOOT_WRONG.after + 1e-6 && t < FOOT_WRONG.before - 1e-6;

// where time t falls: {i, a} = between entry i and i + 1, share a. null outside the track: nothing is extended.
export function locate(times, t) {
  const n = times.length;
  if (!n || t < times[0] - 1e-9 || t > times[n - 1] + 1e-9) return null;
  if (n === 1) return { i: 0, a: 0 };
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (times[m] <= t) lo = m; else hi = m; }
  return { i: lo, a: Math.min(1, Math.max(0, (t - times[lo]) / (times[hi] - times[lo]))) };
}

const mix = (p, q, a) => [p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a, p[2] + (q[2] - p[2]) * a];

// straight-line blend between the two nearest moments
export function bodyAt(track, t) {
  const k = locate(track.t, t);
  if (!k) return null;
  const A = track.xyz[k.i], B = track.xyz[k.i + 1] || A;
  return A.map((p, j) => mix(p, B[j], k.a));
}
export function flagsAt(track, t) {
  const k = locate(track.t, t);
  if (!k || !track.estimated) return null;
  const A = track.estimated[k.i], B = track.estimated[k.i + 1] || A;
  if (k.a < 1e-6) return A;
  if (k.a > 1 - 1e-6) return B;
  return A.map((v, j) => (v || B[j] ? 1 : 0));   // a blend with a guess in it is a guess
}
export function pointAt(track, t) {
  const k = locate(track.t, t);
  return k && mix(track.xyz[k.i], track.xyz[k.i + 1] || track.xyz[k.i], k.a);
}

// mean over joints of the straight-line distance, in cm
export function meanDistanceCm(a, b) {
  if (!a || !b) return null;
  let s = 0;
  for (let j = 0; j < a.length; j++) s += Math.hypot(a[j][0] - b[j][0], a[j][1] - b[j][1], a[j][2] - b[j][2]);
  return 100 * s / a.length;
}

// "left_toe" -> "Left toe"
export const jointName = (n) => n[0].toUpperCase() + n.slice(1).replace('_', ' ');
// Which joints of each body get an L or R: toes and wrists. A later body is labelled only where it is more than 20 cm from the
// first one, so two bodies in the same place do not get the same letter twice. poses: a pose or null per body.
export const endJoints = (joints) => joints.flatMap((n, j) => (/_(toe|wrist)$/.test(n) ? [j] : []));
export function sideLabels(joints, poses) {
  const ends = endJoints(joints), first = poses.find(Boolean);
  return poses.map((p) => !p ? [] : ends.filter((j) => p === first || Math.hypot(...p[j].map((v, k) => v - first[j][k])) > 0.2));
}

// ---- the video panel: which picture belongs to a time, and where a 3D point falls in it
// index of the picture nearest in time (times increase); -1 if there is none
export function nearest(times, t) {
  if (!times.length) return -1;
  const k = locate(times, Math.min(times.at(-1), Math.max(times[0], t)));
  return k.a > 0.5 ? k.i + 1 : k.i;
}
// How far a picture may be from the current time, in ms: half the usual gap between this angle's pictures, so it differs per angle.
// The gap is the middle one, so a hole in the footage is not bridged. perSecond: time units in one real second.
export function toleranceMs(times, perSecond) {
  const gaps = times.slice(1).map((t, i) => t - times[i]).sort((a, b) => a - b), usual = gaps.length ? 1000 * gaps[gaps.length >> 1] / perSecond : 0;
  return Math.max(5, usual / 2) + 0.1;   // 0.1: the times are rounded
}
// The picture for time t: {i, ms}, or null when none is near enough. ms: when the picture was taken minus t, so negative = earlier.
// clock: the pictures' true times, where times holds them rounded to the moment the bodies were fitted at.
export function pictureAt({ t: times, clock }, t, perSecond, tolerance = toleranceMs(times, perSecond)) {
  const i = nearest(times, t);
  if (i < 0 || 1000 * Math.abs(times[i] - t) / perSecond > tolerance) return null;
  return { i, ms: 1000 * ((clock || times)[i] - t) / perSecond };
}
export const offsetText = (ms) => (Math.abs(ms) < 0.05 ? 'exactly this moment' : `${ms < 0 ? '−' : '+'}${Math.abs(ms).toFixed(1)} ms from this moment`);

// The part of the picture to show, in full-size pixels: all of it, or height h around centre, kept inside the picture.
export function cropAround([W, H], centre = null, h = H) {
  if (!centre) return { x: 0, y: 0, w: W, h: H };
  h = Math.min(H, h); const w = h * W / H;
  return { x: Math.min(W - w, Math.max(0, centre[0] - w / 2)), y: Math.min(H - h, Math.max(0, centre[1] - h / 2)), w, h };
}
export const toCanvas = (crop, canvasWidth, p) => [(p[0] - crop.x) * canvasWidth / crop.w, (p[1] - crop.y) * canvasWidth / crop.w];
// the same part in the pixels of the JPEG, which is smaller than the full picture: [x, y, width, height]
export const inJpeg = (crop, jpegWidth, W) => [crop.x, crop.y, crop.w, crop.h].map((v) => v * jpegWidth / W);

// Which kept pictures to let go. entries: [{key, state}], oldest first. pinned: never let go. near: worth finishing.
// Neither is dropped. cancel: still loading and no longer wanted. drop: the oldest finished ones above `keep`.
export function cachePlan(entries, { pinned, near, keep }) {
  const cancel = entries.filter((e) => e.state === 'loading' && !pinned.has(e.key) && !near.has(e.key)).map((e) => e.key);
  const spare = entries.filter((e) => e.state !== 'loading' && !pinned.has(e.key) && !near.has(e.key)).map((e) => e.key);
  return { cancel, drop: spare.slice(0, Math.max(0, entries.length - cancel.length - keep)) };
}

// Where to write each L or R on the picture. ends: [{body, joint, letter, x, y}], in order of importance; answer: the same with lx, ly, the
// letter's middle. The same joint of two bodies at nearly the same place shares one letter; every other end keeps its own, moved
// round its joint until it is clear of the letters already placed.
export function placeLetters(ends, { shared = 12, clear = 15 } = {}) {
  const out = [], around = [[1, -1], [-1, -1], [1, 1], [-1, 1], [0, -1.4], [1.4, 0], [0, 1.4], [-1.4, 0]];
  for (const e of ends) {
    if (out.some((o) => o.joint === e.joint && o.body !== e.body && Math.hypot(o.x - e.x, o.y - e.y) < shared)) continue;
    let best = null, room = -1;
    for (const r of [11, 22]) for (const [dx, dy] of around) {
      const lx = e.x + dx * r, ly = e.y + dy * r, d = Math.min(clear, ...out.map((o) => Math.hypot(o.lx - lx, o.ly - ly)));
      if (d > room) { room = d; best = { ...e, lx, ly }; }
    }
    out.push(best);
  }
  return out;
}

// The fit's own figures for one joint, from the fitted moment nearest to t; null outside the fitted moments.
// shots, miss: undefined = not in the file; miss null = no shot kept this joint then.
export function fitFigures(track, j, t) {
  if (!locate(track.t, t)) return null;
  const i = nearest(track.t, t);
  return { at: track.t[i], shots: track.shots?.[i][j], miss: track.miss_pct?.[i][j] };
}

export const depthOf = (cam, p) => cam[9] * (p[0] - cam[0]) + cam[10] * (p[1] - cam[1]) + cam[11] * (p[2] - cam[2]);   // metres in front of the camera
// Same as project() in baseline/sam3d/common.py: the lens axis is the middle of the picture (make_overlay_data.py checks this).
// cam: 14 numbers from overlay.json: position (3), rotation by rows (9), focal, k1.
// Answer in pixels of the full 1920 x 1080 picture; null behind the camera.
export function project(cam, p, size = [1920, 1080]) {
  const x = p[0] - cam[0], y = p[1] - cam[1], z = p[2] - cam[2];
  const depth = depthOf(cam, p);
  if (depth < 0.05) return null;
  const u = (cam[3] * x + cam[4] * y + cam[5] * z) / depth, v = (cam[6] * x + cam[7] * y + cam[8] * z) / depth;
  const s = cam[12] * (1 + cam[13] * (u * u + v * v));
  return [u * s + size[0] / 2, v * s + size[1] / 2];
}
