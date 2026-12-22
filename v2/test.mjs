// node v2/test.mjs
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { BONES, bodyAt, flagsAt, pointAt, locate, meanDistanceCm, footWrong, nearest, project, sideLabels, endJoints, toleranceMs, pictureAt, offsetText, cropAround, toCanvas, inJpeg, cachePlan, placeLetters, fitFigures } from './motion.js';
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url)));
for (const f of ['pulisic.json', 'ronaldo.json', 'overlay.json', 'projection_fixture.json']) assert.ok(existsSync(new URL(f, import.meta.url)), `v2/${f} is missing. It belongs in the repo; nothing was tested.`);
const near = (a, b, e = 1e-6) => assert.ok(Math.abs(a - b) < e, `${a} is not ${b}`);
const D = read('pulisic.json');

// exact at the moments, halfway between them, nothing outside
const src = read('../baseline/sam3d/fit_kick/body.json').moments;
for (const o of Object.keys(src)) assert.deepEqual(bodyAt(D.auto, +o), D.joints.map((n) => src[o].joints[n]));
const m = bodyAt(D.auto, -5), p = bodyAt(D.auto, -6), q = bodyAt(D.auto, -4);
m.forEach((v, j) => v.forEach((x, k) => near(x, (p[j][k] + q[j][k]) / 2)));
for (const t of [-30.5, 30.5, -117]) assert.equal(bodyAt(D.auto, t), null);
assert.ok(bodyAt(D.hand, -117) && bodyAt(D.hand, 93) && !bodyAt(D.hand, 94) && pointAt(D.ball, 94));
assert.equal(flagsAt(D.hand, 0).length, 16); assert.equal(locate([], 0), null);
const F = { t: [0, 1], xyz: [[], []], estimated: [[1, 0, 0], [0, 1, 0]] };
assert.deepEqual([0, 0.2, 0.8, 1].map((t) => flagsAt(F, t)), [[1, 0, 0], [1, 1, 0], [1, 1, 0], [0, 1, 0]]);

// names: the hand-marked right leg is the kicking leg, the left arm the reaching one
const kick = read('../scene/kick.json').frames.find((f) => f.offset === 0).joints, at0 = bodyAt(D.hand, 0);
for (const [a, b] of [['right_toe', 'kick_toe'], ['left_hip', 'trail_hip'], ['left_wrist', 'reach_wri'], ['right_elbow', 'other_elb']]) assert.deepEqual(at0[D.joints.indexOf(a)], kick[b].xyz);

// distances: same numbers as the Python side check, and the ends used by the chart axis
const d = D.auto.t.map((t) => meanDistanceCm(bodyAt(D.hand, t), bodyAt(D.auto, t)));
near(d.reduce((a, b) => a + b) / d.length, D.side_check.as_named.mean_cm, 0.051);
assert.ok(Math.max(...d) < 20, 'the chart axis stops at 20 cm');
assert.equal(meanDistanceCm(null, at0), null);
assert.deepEqual([-6, -5, -4, -2, -1, 0].map(footWrong), [false, true, true, true, true, false]);

// torso: shoulder to hip on each side, shoulders joined, hips joined, never neck to hip
const has = (a, b) => BONES.some(([x, y]) => (x === a && y === b) || (x === b && y === a));
assert.ok(has('left_shoulder', 'left_hip') && has('right_shoulder', 'right_hip') && has('left_shoulder', 'right_shoulder') && has('left_hip', 'right_hip'));
assert.ok(!has('neck', 'left_hip') && !has('neck', 'right_hip')); assert.ok(BONES.flat().every((n) => D.joints.includes(n)));

{
  const R = read('ronaldo.json'); assert.deepEqual(R.joints, D.joints); const pitch = read('../ronaldo/pitch.json'); assert.deepEqual(R.pitch, { length: pitch.length_m, width: pitch.width_m });
  assert.equal(R.auto.xyz.length, R.auto.t.length); assert.equal(bodyAt(R.auto, 0.01).length, 16);
  const fit = read('../ronaldo/auto/fit/body.json'), i = 16, j = R.joints.indexOf('right_toe'), k = fit.joints.indexOf('right_toe');
  for (const [mine, theirs] of [[R.auto.shots, fit.n_shots], [R.auto.miss_pct, fit.median_error_pct_height]]) { assert.equal(mine.length, R.auto.t.length); assert.equal(mine[i][j], theirs[i][k]); }
  if (R.ball) { const b = pointAt(R.ball, 0), toe = bodyAt(R.auto, 0)[R.joints.indexOf('right_toe')]; console.log('Ronaldo: toe to ball centre at contact', (100 * Math.hypot(...b.map((x, k) => x - toe[k]))).toFixed(0), 'cm'); }
}
// letters: four per body, and a second body only where it is well away from the first
const names = (list) => list.map((j) => D.joints[j]), both = sideLabels(D.joints, [bodyAt(D.hand, 0), bodyAt(D.auto, 0)]);
assert.deepEqual(names(both[0]), ['left_wrist', 'right_wrist', 'left_toe', 'right_toe']); assert.deepEqual(sideLabels(D.joints, [null, at0]).map((x) => x.length), [0, 4]);
assert.ok(names(sideLabels(D.joints, [bodyAt(D.hand, -4), bodyAt(D.auto, -4)])[1]).includes('right_toe'));

// the video panel: nearest picture, and the same pixels as the Python projection for every angle (made by make_overlay_data.py)
assert.deepEqual([-9, 0, 0.4, 0.6, 2.9, 9].map((t) => nearest([0, 1, 3], t)), [0, 0, 0, 1, 2, 2]); assert.equal(nearest([], 0), -1);
const O = read('overlay.json');
{
  const clips = { pulisic: D, ronaldo: read('ronaldo.json') }; let worst = 0, n = 0; const angles = new Set();
  for (const c of read('projection_fixture.json')) {
    const V = O[c.clip][c.view], i = V.frame.indexOf(c.frame), body = bodyAt(clips[c.clip][c.body], V.t[i]);
    for (const [j, uv] of Object.entries(c.uv)) {
      const p = project(V.camera[i], body[j], V.size);
      if (!uv) { assert.equal(p, null); continue; }
      worst = Math.max(worst, Math.hypot(p[0] - uv[0], p[1] - uv[1])); n++; angles.add(`${c.clip} ${c.view}`);
    }
  }
  assert.equal(angles.size, 10); assert.ok(worst < 0.01, `projection is ${worst} px from Python`);
  for (const V of Object.values(O).flatMap(Object.values)) assert.ok(V.t.every((t, i) => !i || t > V.t[i - 1]) && V.t.length === V.camera.length);
  console.log(`projection: ${n} points in ${angles.size} angles, at most ${worst.toFixed(4)} px from Python`);
}

// time -> picture: the tolerance is half of each angle's own spacing
const spacing = { pulisic: 1000 / 60, ronaldo: 40 }, slow = 40 / 3, perSecond = { pulisic: D.fps, ronaldo: 1 };
for (const [clip, views] of Object.entries(O)) for (const [name, V] of Object.entries(views)) {
  const ps = perSecond[clip], gap = /side_slow|pitch_level/.test(name) ? slow : spacing[clip], tol = toleranceMs(V.t, ps);
  near(tol, gap / 2 + 0.1, 0.02);
  V.t.forEach((t, i) => assert.equal(pictureAt(V, t, ps).i, i));
  for (let i = 1; i < V.t.length; i++) for (const a of [0.1, 0.49, 0.51, 0.9]) {   // no hole between two pictures, and always the nearer one
    const hit = pictureAt(V, V.t[i - 1] + a * (V.t[i] - V.t[i - 1]), ps); assert.equal(hit?.i, a < 0.5 ? i - 1 : i, `${clip} ${name} ${i}`);
  }
  const past = (ms) => V.t.at(-1) + ms * ps / 1000;
  assert.equal(pictureAt(V, past(tol - 0.05), ps).i, V.t.length - 1); assert.equal(pictureAt(V, past(tol + 0.05), ps), null); assert.equal(pictureAt(V, V.t[0] - (past(tol + 0.05) - V.t.at(-1)), ps), null);
  if (V.clock) V.clock.forEach((c, i) => assert.ok(Math.abs(c - V.t[i]) <= 0.151));
}
assert.equal(pictureAt({ t: [0, 1, 2, 10, 11] }, 6, 60), null, 'a hole in the footage is not bridged'); assert.equal(pictureAt({ t: [] }, 0, 60), null);
near(pictureAt({ t: [0, 1] }, 0.25, 60).ms, -250 / 60); near(pictureAt({ t: [0, 1] }, 0.75, 60).ms, 250 / 60);   // minus: the picture is earlier
near(pictureAt({ t: [0, 1], clock: [-0.13, 0.87] }, 1, 60).ms, -130 / 60);   // the true time, not the rounded one
assert.deepEqual([0, 0.04, -2.17, 0.33].map(offsetText), ['exactly this moment', 'exactly this moment', '−2.2 ms from this moment', '+0.3 ms from this moment']);
near(1000 * (O.pulisic.side.clock[0] - O.pulisic.side.t[0]) / 60, -2.17, 0.01);

// zoom and picture size: a canvas pixel shows the same JPEG pixel that the joint has, zoomed in or not
const size = [1920, 1080], canvasW = 1100;
for (const crop of [cropAround(size), cropAround(size, [900, 500], 400), cropAround(size, [30, 1070], 300), cropAround(size, [1900, 5], 5000)]) {
  assert.ok(crop.x >= 0 && crop.y >= 0 && crop.x + crop.w <= 1920 + 1e-9 && crop.y + crop.h <= 1080 + 1e-9); near(crop.w / crop.h, 16 / 9);
  for (const jpegW of [1280, 1920]) for (const p of [[900, 500], [12.5, 1033], [1890, 40]]) {
    const [sx, sy, sw, sh] = inJpeg(crop, jpegW, 1920), c = toCanvas(crop, canvasW, p);   // the way drawImage maps this part to the canvas, undone
    near(sx + c[0] * sw / canvasW, p[0] * jpegW / 1920); near(sy + c[1] * sh / (canvasW * 9 / 16), p[1] * jpegW / 1920);
  }
}
assert.deepEqual(inJpeg(cropAround(size), 1280, 1920).map((v) => +v.toFixed(6)), [0, 0, 1280, 720]);

// pictures kept: the painted and wanted ones never go, unwanted loads stop
const list = ['a:ready', 'b:loading', 'c:ready', 'd:missing', 'e:loading', 'f:ready'].map((x) => ({ key: x[0], state: x.slice(2) }));
assert.deepEqual(cachePlan(list, { pinned: new Set(['a']), near: new Set(['e']), keep: 3 }), { cancel: ['b'], drop: ['c', 'd'] });
assert.deepEqual(cachePlan(list, { pinned: new Set(['a', 'b']), near: new Set(), keep: 0 }), { cancel: ['e'], drop: ['c', 'd', 'f'] });
assert.deepEqual(cachePlan(list, { pinned: new Set(), near: new Set('abcdef'), keep: 9 }), { cancel: [], drop: [] });

// letters on the picture: one for a joint shared by both bodies, all others kept and clear of each other
const end = (body, joint, letter, x, y) => ({ body, joint, letter, x, y });
assert.equal(placeLetters([end('hand', 1, 'R', 50, 50), end('auto', 1, 'R', 55, 50)]).length, 1);
assert.equal(placeLetters([end('hand', 1, 'R', 50, 50), end('auto', 1, 'R', 80, 50)]).length, 2);
const heap = placeLetters([end('hand', 1, 'R', 50, 50), end('hand', 2, 'L', 50, 50), end('auto', 3, 'R', 52, 51), end('auto', 4, 'L', 49, 50)]);
assert.equal(heap.length, 4); heap.forEach((a, i) => heap.slice(i + 1).forEach((b) => assert.ok(Math.hypot(a.lx - b.lx, a.ly - b.ly) >= 15)));
assert.deepEqual(endJoints(D.joints).map((j) => D.joints[j]), ['left_wrist', 'right_wrist', 'left_toe', 'right_toe']);

// the fit's figures: which moment they are from, nothing outside, and "not in the file" apart from "no shot kept it"
const fitT = { t: [0, 1], xyz: [[], []], shots: [[3], [0]], miss_pct: [[2.5], [null]] };
assert.deepEqual([0.4, 0.6].map((t) => fitFigures(fitT, 0, t)), [{ at: 0, shots: 3, miss: 2.5 }, { at: 1, shots: 0, miss: null }]);
assert.equal(fitFigures(fitT, 0, 1.2), null); assert.equal(fitFigures({ t: [0, 1], shots: [[3], [0]] }, 0, 0).miss, undefined);
// the automatic camera walkthrough: one accepted and one refused shot, and every verdict follows from the numbers and limits shown
{
  const C = read('autocam.json'), L = C.limits, published = read('../autocam/results.json'); assert.deepEqual(C.shots.map((s) => s.check.accepted), [true, false]);
  assert.deepEqual([C.headline.accepted, C.headline.shots], [published.split.contact.non_dev_shots.combined.accepted, published.split.contact.non_dev_shots.combined.frames]);
  for (const s of C.shots) {
    const c = s.check, src = published.contact.find((r) => r.clip === s.clip && r.shot === s.shot); assert.equal(src.dev_shot, false); near(src[s.way].vs_hand.mean_px, s.vs_hand.mean_px, 0.1);
    assert.equal(c.n >= L.n && c.P >= L.P && (c.goal === null || c.goal >= L.goal) && c.loo <= L.loo && c.sd <= L.sd, c.accepted); assert.equal(Object.keys(s.found).length, c.n); near(Math.hypot(...s.worst.auto.map((v, k) => v - s.worst.hand[k])), s.vs_hand.max_px, 0.03);
  }
}
// the walkthrough's behaviour, with just enough of a page to run autocam.js
{
  const C = read('autocam.json'), node = () => ({ kids: [], attr: {}, on: {}, classes: new Set(), hidden: false, innerHTML: '', textContent: '',
    classList: { toggle() {} }, style: { setProperty() {} }, clientWidth: 0,
    append(...k) { this.kids.push(...k); }, before() {}, remove() {}, focus() { this.focused = true; },
    setAttribute(k, v) { this.attr[k] = v; }, removeAttribute(k) { delete this.attr[k]; }, addEventListener(k, f) { this.on[k] = f; } });
  const parts = {}, root = Object.assign(node(), { querySelector: (s) => (parts[s] ??= node()) }), made = [];
  globalThis.document = { getElementById: () => root, createElement: (tag) => { const n = Object.assign(node(), { tag }); made.push(n); return n; } };
  globalThis.ResizeObserver = class { observe() {} };
  globalThis.fetch = async () => ({ ok: true, json: async () => C });
  await import('./autocam.js'); await new Promise((r) => setTimeout(r));
  const tabs = made.filter((n) => n.tag === 'button' && /^\d /.test(n.textContent)), at = () => tabs.findIndex((t) => t.attr['aria-current']), warned = () => !parts['.walk-missing'].hidden;
  const press = (key, target = root, mods = {}) => { let stopped = false; root.on.keydown({ key, target, preventDefault: () => { stopped = true; }, ...mods }); return stopped; };
  for (const g of parts['.walk-nav'].kids) assert.ok(g.attr.role === 'group' && g.attr['aria-labelledby'] === g.kids[0].id && g.kids[0].id);
  for (const k of ['altKey', 'ctrlKey', 'metaKey', 'shiftKey']) assert.equal(press('ArrowLeft', root, { [k]: true }), false);
  assert.equal(at(), 0); assert.equal(press('ArrowRight', tabs[3]), true); assert.equal(at(), 4); assert.ok(tabs[4].focused);
  // the zoom and the white box are one region, inside the picture, round both points
  for (const [k, s] of [[4, C.shots[0]], [10, C.shots[1]]]) {
    tabs[k].onclick(); const [x, y, w, h] = parts['.walk-side'].innerHTML.match(/class="zoom" viewBox="([^"]+)"/)[1].split(' ').map(Number);
    assert.ok(parts['.screen svg'].innerHTML.includes(`x="${x}" y="${y}" width="${w}" height="${h}"`)); assert.ok(x >= 0 && y >= 0 && x + w <= 1920 && y + h <= 1080);
    for (const [px, py] of [s.worst.auto, s.worst.hand]) assert.ok(px >= x && px <= x + w && py >= y && py <= y + h);
  }
  // one missing picture warns only where it is used
  tabs[0].onclick(); assert.equal(warned(), false);
  made.find((n) => n.tag === 'img' && n.src === C.shots[0].picture).onerror(); assert.equal(warned(), true);
  tabs[1].onclick(); assert.equal(warned(), false); tabs[6].onclick(); assert.equal(warned(), false);
  tabs[4].onclick(); assert.equal(warned(), true); assert.ok(!parts['.walk-side'].innerHTML.includes('<image'));
}
console.log('ok; distance per moment, cm:', d.map((x) => x.toFixed(1)).join(' '));
