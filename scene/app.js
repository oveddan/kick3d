// Bicycle kick scene. World axes follow the data: x into the pitch, y along
// the goal line, z up, metres, origin at the middle of the goal line.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

// ---------------------------------------------------------------- data
async function loadData() {
  if (window.KICK_DATA) return window.KICK_DATA;
  for (const url of ['kick.json', 'sample.json']) {
    try { const r = await fetch(url, { cache: 'no-store' }); if (r.ok) return await r.json(); } catch (e) { /* try next */ }
  }
  throw new Error('No kick.json or sample.json next to this page.');
}

let data;
try { data = await loadData(); } catch (e) {
  document.body.insertAdjacentHTML('beforeend', `<div id="err" class="card">${e.message}</div>`);
  throw e;
}

const FPS = data.fps || 60;
const BALL_R = 0.11;
const JOINTS = ['head', 'neck', 'reach_sho', 'reach_elb', 'reach_wri', 'other_sho', 'other_elb', 'other_wri',
  'kick_hip', 'kick_knee', 'kick_ank', 'kick_toe', 'trail_hip', 'trail_knee', 'trail_ank', 'trail_toe'];
// plain names for hover, labels and the table
const NAMES = {
  head: 'Head', neck: 'Neck', reach_sho: 'Reaching shoulder', reach_elb: 'Reaching elbow', reach_wri: 'Reaching wrist',
  other_sho: 'Other shoulder', other_elb: 'Other elbow', other_wri: 'Other wrist',
  kick_hip: 'Kicking hip', kick_knee: 'Kicking knee', kick_ank: 'Kicking ankle', kick_toe: 'Kicking toe',
  trail_hip: 'Trailing hip', trail_knee: 'Trailing knee', trail_ank: 'Trailing ankle', trail_toe: 'Trailing toe', ball: 'Ball',
};
const clamp = THREE.MathUtils.clamp;
const TEST_DATA = /[?&]testdata\b/.test(location.search);

const frames = [...data.frames].sort((a, b) => a.offset - b.offset);
const N = frames.length;
const parsed = frames.map(fr => {
  const out = {};
  for (const name of JOINTS) {
    const j = fr.joints ? fr.joints[name] : null;
    if (j && Array.isArray(j.xyz) && j.xyz.length === 3 && j.xyz.every(Number.isFinite)) {
      out[name] = { p: new THREE.Vector3(...j.xyz), est: j.status === 'estimated' };
    } else out[name] = null;
  }
  return out;
});
const balls = frames.map(fr => (Array.isArray(fr.ball) && fr.ball.length === 3) ? new THREE.Vector3(...fr.ball) : null);
let contactIdx = frames.findIndex(fr => fr.offset === 0);
if (contactIdx < 0) contactIdx = frames.reduce((best, fr, i) => Math.abs(fr.offset) < Math.abs(frames[best].offset) ? i : best, 0);

const fin = (x) => Number.isFinite(x) ? x : null;
const EMBED = /[?&]embed(=(1|true))?(&|$)/.test(location.search);
if (EMBED) document.documentElement.classList.add('embed');
// frame number (fractional) of a time offset, or null outside the data
function fOfOffset(o) {
  if (!Number.isFinite(o)) return null;
  for (let i = 0; i < N - 1; i++) {
    const a = frames[i].offset, b = frames[i + 1].offset;
    if (o >= a && o <= b) return b === a ? i : i + (o - a) / (b - a);
  }
  return N === 1 && o === frames[0].offset ? 0 : null;
}
function offsetAt(f) {
  const i0 = clamp(Math.floor(f), 0, N - 1), i1 = Math.min(i0 + 1, N - 1), a = clamp(f - i0, 0, 1);
  return frames[i0].offset + (frames[i1].offset - frames[i0].offset) * a;
}
// body point (hips): optional
const bodyFr = frames.map(fr => (fr.body && Array.isArray(fr.body.xyz) && fr.body.xyz.length === 3 && fr.body.xyz.every(Number.isFinite)) ? fr.body : null);
const bodyPts = bodyFr.map(b => b ? new THREE.Vector3(...b.xyz) : null);
const hasBody = bodyPts.some(Boolean);
const BODY = {};
for (const [k, key] of [['spd', 'speed'], ['spdSd', 'speed_sd'], ['up', 'up_speed'], ['upSd', 'up_speed_sd'], ['h', 'height'], ['hSd', 'height_sd']]) {
  BODY[k] = bodyFr.map(b => b ? fin(b[key]) : null);
}
const TO = (() => {
  const t = data.takeoff;
  if (!t || typeof t !== 'object') return null;
  const f = fOfOffset(t.offset);
  return f == null ? null : { ...t, f };
})();

// the first visible sign of the jump (data.commit), shown only when the data carries it
const CS = (() => {
  const c = data.commit;
  if (!c || typeof c !== 'object') return null;
  const f = fOfOffset(c.offset);
  return f == null ? null : { ...c, f };
})();

// the launch: first sign of the jump (else 6 frames before take-off, else 20 before contact) to contact.
// Ghosts, the short foot trail and the kicking-leg tag belong to it and stay away elsewhere.
function launchSpan() {
  const c = frames.findIndex(fr => fr.offset === 0);
  const end = c >= 0 ? c : frames.reduce((b, fr, i) => Math.abs(fr.offset) < Math.abs(frames[b].offset) ? i : b, 0);
  const start = CS ? CS.f : TO ? Math.max(0, TO.f - 6) : Math.max(0, end - 20);
  return [start, end];
}
const nearLaunch = (f, margin = 8) => { const [a, b] = launchSpan(); return f >= a - margin && f <= b + margin; };

// ---------------------------------------------------------------- motion
// Speed and acceleration per joint and frame. If a frame carries "motion", that is used;
// otherwise they come from the positions: light smoothing, then central differences.
const TIMES = frames.map(fr => fr.offset / FPS);
const SERIES = [...JOINTS, 'ball'];
const posOf = (name, i) => name === 'ball' ? balls[i] : (parsed[i][name] ? parsed[i][name].p : null);
function ddt(s, i) {
  if (!s[i]) return null;
  const lo = s[i - 1] ? i - 1 : i, hi = s[i + 1] ? i + 1 : i;
  if (lo === hi) return null;
  return s[hi].clone().sub(s[lo]).divideScalar(TIMES[hi] - TIMES[lo]);
}
const MOT = {};
for (const name of SERIES) {
  const pos = frames.map((_, i) => posOf(name, i));
  const sm = pos.map((p, i) => {
    if (!p) return null;
    const a = pos[i - 1], b = pos[i + 1];
    return a && b ? p.clone().multiplyScalar(2).add(a).add(b).multiplyScalar(0.25) : p.clone();
  });
  const vel = sm.map((_, i) => ddt(sm, i));
  const acc = vel.map((_, i) => ddt(vel, i));
  const out = {
    spd: vel.map(v => v ? v.length() : null), acc: acc.map(v => v ? v.length() : null),
    spdSd: pos.map(() => null), accSd: pos.map(() => null),
  };
  const num = (x) => Number.isFinite(x) ? x : null;
  frames.forEach((fr, i) => {
    const m = fr.motion && fr.motion[name];
    if (!m || !pos[i]) return;
    if (num(m.speed) !== null) { out.spd[i] = m.speed; out.spdSd[i] = num(m.speed_sd); }
    if (num(m.accel) !== null) { out.acc[i] = m.accel; out.accSd[i] = num(m.accel_sd); }
  });
  MOT[name] = out;
}
function bodyAt(f) {
  const i0 = clamp(Math.floor(f), 0, N - 1), i1 = Math.min(i0 + 1, N - 1), a = f - i0;
  const b0 = bodyPts[i0], b1 = bodyPts[i1];
  if (b0 && b1) return b0.clone().lerp(b1, a);
  return (a < 0.5 ? b0 : b1)?.clone() || null;
}
function seriesAt(arr, f) {
  const i0 = clamp(Math.floor(f), 0, N - 1), i1 = Math.min(i0 + 1, N - 1), a = f - i0;
  const v0 = arr[i0], v1 = arr[i1];
  if (v0 != null && v1 != null) return v0 + (v1 - v0) * a;
  return (a < 0.5 ? v0 : v1) ?? null;
}
// One fixed scale for the whole sequence. The top is the 95th percentile of all joint speeds,
// so one outlier cannot flatten the rest. A metric is {values per joint, scale top}; an
// acceleration mode would be one more entry here.
const METRICS = {};
{
  const all = [];
  for (const n of JOINTS) for (const v of MOT[n].spd) if (v != null) all.push(v);
  all.sort((x, y) => x - y);
  const top = all.length ? all[Math.floor(0.95 * (all.length - 1))] : 1;
  METRICS.speed = { arr: (n) => MOT[n].spd, max: Math.max(top, 1e-3) };
}
const normAt = (metric, name, f) => {
  const v = seriesAt(METRICS[metric].arr(name), f);
  return v == null ? null : clamp(v / METRICS[metric].max, 0, 1);
};
// which hip sits on the same side as which shoulder: nearest pairing in the frame closest to contact
const PAIR = (() => {
  let best = -1;
  parsed.forEach((p, i) => {
    if (p.reach_sho && p.other_sho && p.kick_hip && p.trail_hip && (best < 0 || Math.abs(frames[i].offset) < Math.abs(frames[best].offset))) best = i;
  });
  if (best < 0) return null;
  const p = parsed[best], d = (a, b) => p[a].p.distanceTo(p[b].p);
  return d('reach_sho', 'kick_hip') + d('other_sho', 'trail_hip') <= d('reach_sho', 'trail_hip') + d('other_sho', 'kick_hip')
    ? { kick_hip: 'reach_sho', trail_hip: 'other_sho' } : { kick_hip: 'other_sho', trail_hip: 'reach_sho' };
})();

// centre of the action, for framing
const focus = new THREE.Vector3();
{
  let n = 0;
  for (const j of Object.values(parsed[contactIdx])) if (j) { focus.add(j.p); n++; }
  if (n) focus.divideScalar(n); else focus.set(7.2, -7.1, 1.2);
}

// ---------------------------------------------------------------- renderer
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const small = Math.min(window.innerWidth, window.innerHeight) < 600;
const stage = document.getElementById('stage');
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.toneMappingExposure = 1.0;
stage.appendChild(renderer.domElement);
renderer.domElement.setAttribute('tabindex', '0');
renderer.domElement.setAttribute('role', 'img');
renderer.domElement.setAttribute('aria-label', 'Interactive 3D view of the bicycle kick');

const SKY = new THREE.Color('#e4e0d5');
const scene = new THREE.Scene();
scene.background = SKY;
scene.fog = new THREE.FogExp2(SKY, 0.0042);

const camera = new THREE.PerspectiveCamera(32, 1, 0.05, 1500);

// ---------------------------------------------------------------- light
scene.add(new THREE.HemisphereLight('#fbf8f0', '#5f7350', 1.55));
const sun = new THREE.DirectionalLight('#fff3df', 2.5);
sun.position.copy(focus).add(new THREE.Vector3(-9, -12, 20));
sun.target.position.copy(focus).setZ(0);
sun.castShadow = true;
sun.shadow.mapSize.set(small ? 1024 : 2048, small ? 1024 : 2048);
const sc = sun.shadow.camera;
sc.left = -13; sc.right = 13; sc.top = 13; sc.bottom = -13; sc.near = 1; sc.far = 70;
sun.shadow.radius = 5;
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.02;
scene.add(sun, sun.target);

// ---------------------------------------------------------------- pitch
const PITCH_L = 105, PITCH_W = 68;

function grassTexture() {
  const W = 2048, H = 1536, x0 = -20, x1 = 125, y0 = -55, y1 = 55;
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d');
  const sx = W / (x1 - x0), sy = H / (y1 - y0);
  g.fillStyle = '#7c9467'; g.fillRect(0, 0, W, H);
  const stripes = 20, sw = PITCH_L / stripes;
  for (let i = 0; i < stripes + 4; i++) {
    const xa = -2 * sw + i * sw;
    g.fillStyle = i % 2 ? '#839e6c' : '#7c9767';
    g.fillRect((xa - x0) * sx, (y1 - (PITCH_W / 2 + 4)) * sy, sw * sx + 1, (PITCH_W + 8) * sy);
  }
  // fine mottling
  const img = g.getImageData(0, 0, W, H), d = img.data;
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < d.length; i += 4) {
    const n = (rnd() - 0.5) * 10;
    d[i] += n; d[i + 1] += n * 1.1; d[i + 2] += n * 0.8;
  }
  g.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return { tex, x0, x1, y0, y1 };
}
{
  const gt = grassTexture();
  const geo = new THREE.PlaneGeometry(gt.x1 - gt.x0, gt.y1 - gt.y0);
  const mat = new THREE.MeshStandardMaterial({ map: gt.tex, roughness: 0.95 });
  const ground = new THREE.Mesh(geo, mat);
  ground.position.set((gt.x0 + gt.x1) / 2, (gt.y0 + gt.y1) / 2, 0);
  ground.receiveShadow = true;
  scene.add(ground);
  const outer = new THREE.Mesh(new THREE.PlaneGeometry(1400, 1400), new THREE.MeshStandardMaterial({ color: '#7c9467', roughness: 1 }));
  outer.position.set(52, 0, -0.02);
  scene.add(outer);
}

// line markings as flat quads
function buildLines() {
  const W = 0.12, Z = 0.006, pos = [];
  const seg = (ax, ay, bx, by) => {
    const dx = bx - ax, dy = by - ay, L = Math.hypot(dx, dy); if (L < 1e-6) return;
    const nx = -dy / L * W / 2, ny = dx / L * W / 2;
    const p = [[ax + nx, ay + ny], [bx + nx, by + ny], [bx - nx, by - ny], [ax - nx, ay - ny]];
    pos.push(...p[0], Z, ...p[3], Z, ...p[1], Z, ...p[1], Z, ...p[3], Z, ...p[2], Z);
  };
  const arc = (cx, cy, r, a0, a1, n = 48) => {
    for (let i = 0; i < n; i++) {
      const t0 = a0 + (a1 - a0) * i / n, t1 = a0 + (a1 - a0) * (i + 1) / n;
      seg(cx + r * Math.cos(t0), cy + r * Math.sin(t0), cx + r * Math.cos(t1), cy + r * Math.sin(t1));
    }
  };
  const rect = (xa, ya, xb, yb) => { seg(xa, ya, xb, ya); seg(xb, ya, xb, yb); seg(xb, yb, xa, yb); seg(xa, yb, xa, ya); };
  const hw = PITCH_W / 2;
  rect(0, -hw, PITCH_L, hw);
  seg(PITCH_L / 2, -hw, PITCH_L / 2, hw);
  arc(PITCH_L / 2, 0, 9.15, 0, Math.PI * 2, 96);
  arc(PITCH_L / 2, 0, 0.11, 0, Math.PI * 2, 12);
  for (const end of [0, 1]) {
    const gx = end ? PITCH_L : 0, s = end ? -1 : 1;
    rect(gx, -20.16, gx + s * 16.5, 20.16);
    rect(gx, -9.16, gx + s * 5.5, 9.16);
    const px = gx + s * 11;
    arc(px, 0, 0.11, 0, Math.PI * 2, 12);
    const a = Math.acos(5.5 / 9.15);
    if (end) arc(px, 0, 9.15, Math.PI - a, Math.PI + a, 40); else arc(px, 0, 9.15, -a, a, 40);
    for (const sy of [-1, 1]) {
      const a0 = end ? (sy > 0 ? Math.PI : Math.PI / 2) : (sy > 0 ? -Math.PI / 2 : 0);
      arc(gx, sy * hw, 1, a0, a0 + Math.PI / 2, 12);
    }
  }
  // spot quads above produce degenerate tiny arcs: replace by discs
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.computeVertexNormals();
  const mat = new THREE.MeshStandardMaterial({ color: '#f3f1ea', roughness: 0.9, polygonOffset: true, polygonOffsetFactor: -2 });
  const m = new THREE.Mesh(geo, mat); m.receiveShadow = true;
  scene.add(m);
  for (const [x, y] of [[11, 0], [PITCH_L - 11, 0], [PITCH_L / 2, 0]]) {
    const d = new THREE.Mesh(new THREE.CircleGeometry(0.12, 20), mat);
    d.position.set(x, y, Z); d.receiveShadow = true; scene.add(d);
  }
}
buildLines();

// goals
function buildGoal(gx, dir) {
  const g = new THREE.Group();
  const white = new THREE.MeshStandardMaterial({ color: '#fbfbf8', roughness: 0.35 });
  const R = 0.06, H = 2.44, HW = 3.66;
  const post = new THREE.CylinderGeometry(R, R, H, 20);
  post.rotateX(Math.PI / 2);
  for (const sy of [-1, 1]) {
    const p = new THREE.Mesh(post, white);
    p.position.set(gx - dir * R, sy * (HW + R), H / 2); p.castShadow = true; g.add(p);
  }
  const bar = new THREE.Mesh(new THREE.CylinderGeometry(R, R, 2 * HW + 4 * R, 20), white);
  bar.position.set(gx - dir * R, 0, H + R); bar.castShadow = true; g.add(bar);

  // net: top runs back 1 m, then slopes to the ground 2 m behind the line
  const pts = [];
  const bx = gx - dir * 2 * R;
  const top = gx - dir * 1.0, back = gx - dir * 2.0, step = 0.14;
  const surf = (P00, P10, P01, P11, nu, nv) => {
    const L = (a, b, t) => a.clone().lerp(b, t);
    for (let i = 0; i <= nu; i++) { const u = i / nu; const a = L(P00, P10, u), b = L(P01, P11, u); pts.push(a, b); }
    for (let j = 0; j <= nv; j++) { const v = j / nv; const a = L(P00, P01, v), b = L(P10, P11, v); pts.push(a, b); }
  };
  const V3 = (x, y, z) => new THREE.Vector3(x, y, z);
  const n = (len) => Math.max(1, Math.round(len / step));
  surf(V3(bx, -HW, H), V3(bx, HW, H), V3(top, -HW, H), V3(top, HW, H), n(2 * HW), n(1));
  surf(V3(top, -HW, H), V3(top, HW, H), V3(back, -HW, 0), V3(back, HW, 0), n(2 * HW), n(2.6));
  for (const sy of [-1, 1]) surf(V3(bx, sy * HW, 0), V3(back, sy * HW, 0), V3(bx, sy * HW, H), V3(top, sy * HW, H), n(2), n(H));
  const ng = new THREE.BufferGeometry().setFromPoints(pts);
  const net = new THREE.LineSegments(ng, new THREE.LineBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.55 }));
  g.add(net);
  // thin dark support frame at the back
  const frame = new THREE.MeshStandardMaterial({ color: '#d9d9d4', roughness: 0.6 });
  for (const sy of [-1, 1]) {
    const a = V3(top, sy * HW, H), b = V3(back, sy * HW, 0);
    const len = a.distanceTo(b);
    const s = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, len, 8), frame);
    s.position.copy(a).add(b).multiplyScalar(0.5);
    s.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
    g.add(s);
  }
  scene.add(g);
}
buildGoal(0, 1);
buildGoal(PITCH_L, -1);

// ---------------------------------------------------------------- skeleton
const COL = { kick: '#d9482b', trail: '#7b4bc4', navy: '#1d2b4f' };
const LEGS = Object.fromEntries(Object.entries(COL).map(([k, c]) => [k, new THREE.Color(c)]));
const HALO = '#17203a', FOCUS = '#1f6feb';
const PAPER = new THREE.Color('#f4f1ea'), NEUTRAL = new THREE.Color('#8a90a0');
const groupOf = (name) => name.startsWith('kick_') ? 'kick' : name.startsWith('trail_') ? 'trail' : 'navy';

// speed scale: a trimmed plasma ramp, indigo (calm) to amber (fast). Even in lightness,
// readable for common colour blindness, and clear of both grass and sky.
const RAMP_STOPS = ['#2c0594', '#7d03a8', '#b83289', '#e16462', '#f9943a', '#fdc328'].map(c => new THREE.Color(c));
const RAMP_N = 64;
const RAMP = Array.from({ length: RAMP_N + 1 }, (_, i) => {
  const x = i / RAMP_N * (RAMP_STOPS.length - 1), k = Math.min(Math.floor(x), RAMP_STOPS.length - 2);
  return RAMP_STOPS[k].clone().lerp(RAMP_STOPS[k + 1], x - k);
});
const rampColor = (s) => RAMP[Math.round(clamp(s, 0, 1) * RAMP_N)];
const rampHex = (s) => '#' + rampColor(s).getHexString();

const figure = new THREE.Group();
scene.add(figure);
const sphereGeo = new THREE.SphereGeometry(1, 20, 14);
const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 10, 1, true);   // radius 1, y from 0 to 1
cylGeo.translate(0, 0.5, 0);
const boneMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, side: THREE.DoubleSide });
const boneHaloMat = new THREE.MeshBasicMaterial({ color: HALO, side: THREE.BackSide });
const place = (mesh, cast) => { mesh.matrixAutoUpdate = false; mesh.castShadow = cast; figure.add(mesh); return mesh; };

const jointObjs = {};
for (const name of JOINTS) {
  const mat = new THREE.MeshStandardMaterial({ roughness: 0.5 });
  const haloMat = new THREE.MeshBasicMaterial({ color: HALO, side: THREE.BackSide });
  jointObjs[name] = { mat, haloMat, hlOn: false, mesh: place(new THREE.Mesh(sphereGeo, mat), true), halo: place(new THREE.Mesh(sphereGeo, haloMat), false) };
}
const bonePool = Array.from({ length: 20 }, () => {
  const geo = cylGeo.clone();
  const n = geo.attributes.position.count;
  geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  const top = new Uint8Array(n);
  for (let i = 0; i < n; i++) top[i] = geo.attributes.position.getY(i) > 0.5 ? 1 : 0;
  return { geo, top, mesh: place(new THREE.Mesh(geo, boneMat), true), halo: place(new THREE.Mesh(cylGeo, boneHaloMat), false) };
});

const _q = new THREE.Quaternion(), _s = new THREE.Vector3(), _up = new THREE.Vector3(0, 1, 0), _d = new THREE.Vector3();
function placeBone(mesh, pa, pb, r) {
  _d.subVectors(pb, pa); const L = _d.length();
  if (L < 1e-4) { mesh.visible = false; return false; }
  _q.setFromUnitVectors(_up, _d.divideScalar(L));
  mesh.matrix.compose(pa, _q, _s.set(r, L, r));
  mesh.matrixWorldNeedsUpdate = true; mesh.visible = true; return true;
}
function placeSphere(mesh, p, r) {
  mesh.matrix.makeScale(r, r, r).setPosition(p); mesh.matrixWorldNeedsUpdate = true; mesh.visible = true;
}

function jointAt(name, f) {
  const i0 = clamp(Math.floor(f), 0, N - 1), i1 = Math.min(i0 + 1, N - 1), a = f - i0;
  const j0 = parsed[i0][name], j1 = parsed[i1][name];
  if (j0 && j1) return { p: j0.p.clone().lerp(j1.p, a), est: (a < 0.5 ? j0 : j1).est };
  const j = a < 0.5 ? j0 : j1;
  return j ? { p: j.p.clone(), est: j.est } : null;
}
function ballAt(f) {
  const i0 = clamp(Math.floor(f), 0, N - 1), i1 = Math.min(i0 + 1, N - 1), a = f - i0;
  const b0 = balls[i0], b1 = balls[i1];
  if (b0 && b1) return b0.clone().lerp(b1, a);
  return (a < 0.5 ? b0 : b1)?.clone() || null;
}

// the bones that can be drawn from the joints present; none is invented
function boneList(J) {
  const out = [];
  const add = (a, b, g) => { if (J[a] && J[b]) out.push([a, b, g]); };
  if (J.neck) { add('head', 'neck', 'navy'); add('neck', 'reach_sho', 'navy'); add('neck', 'other_sho', 'navy'); }
  else { add('head', 'reach_sho', 'navy'); add('head', 'other_sho', 'navy'); }
  for (const s of ['reach', 'other']) { add(s + '_sho', s + '_elb', 'navy'); add(s + '_elb', s + '_wri', 'navy'); }
  const both = J.reach_sho && J.other_sho;
  const anchor = J.neck ? 'neck' : J.reach_sho ? 'reach_sho' : J.other_sho ? 'other_sho' : null;
  for (const h of ['kick_hip', 'trail_hip']) {
    if (!J[h]) continue;
    const src = both && PAIR ? PAIR[h] : anchor;
    if (src) add(src, h, 'navy');
  }
  add('kick_hip', 'trail_hip', 'navy');
  for (const g of ['kick', 'trail']) { add(g + '_hip', g + '_knee', g); add(g + '_knee', g + '_ank', g); add(g + '_ank', g + '_toe', g); }
  return out;
}

const _ca = new THREE.Color(), _cb = new THREE.Color();
const scr = {};          // screen position of each drawn keypoint, CSS pixels
const _p = new THREE.Vector3();
function project(p, out) {
  _p.copy(p).project(camera);
  out.x = (_p.x + 1) / 2 * window.innerWidth; out.y = (1 - _p.y) / 2 * window.innerHeight;
  out.vis = _p.z < 1;
}

function updateFigure(f) {
  const speedMode = state.colour === 'speed';
  const J = {};
  for (const n of JOINTS) J[n] = jointAt(n, f);
  const phone = window.innerWidth < 720;
  const kPx = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / window.innerHeight;   // metres per pixel at distance 1
  const pxJ = phone ? 4.4 : 3.5, pxH = phone ? 6 : 5, pxB = phone ? 2 : 1.5;
  // joints
  const base = {};
  let grey = false;
  for (const n of JOINTS) {
    const jo = jointObjs[n], j = J[n];
    if (!j) { jo.mesh.visible = jo.halo.visible = false; continue; }
    const s = speedMode ? normAt('speed', n, f) : null;
    if (speedMode && s == null) grey = true;
    base[n] = speedMode ? (s == null ? NEUTRAL : rampColor(s)) : LEGS[groupOf(n)];
    jo.mat.color.copy(base[n]);
    if (j.est) jo.mat.color.lerp(PAPER, 0.55);
    const dist = camera.position.distanceTo(j.p);
    let r = Math.max(n === 'head' ? 0.05 : 0.035, (n === 'head' ? pxH : pxJ) * kPx * dist);
    if (speedMode && n.startsWith('kick_')) r *= 1.25;
    if (hl === n) r *= 1.7;
    if ((hl === n) !== jo.hlOn) { jo.hlOn = hl === n; jo.haloMat.color.set(jo.hlOn ? FOCUS : HALO); }
    placeSphere(jo.mesh, j.p, r); placeSphere(jo.halo, j.p, r * (jo.hlOn ? 1.35 : 1.3));
  }
  if (grey !== state.grey) { state.grey = grey; const k = document.getElementById('nospeed-key'); if (k) k.classList.toggle('on', grey); }
  // bones
  const list = boneList(J);
  bonePool.forEach((b, i) => {
    const e = list[i];
    if (!e) { b.mesh.visible = b.halo.visible = false; return; }
    const [a, c, g] = e, A = J[a], B = J[c];
    const mid = _s.copy(A.p).add(B.p).multiplyScalar(0.5);
    let r = Math.max(0.012, pxB * kPx * camera.position.distanceTo(mid));
    if (speedMode && g === 'kick') r *= 1.7;
    if (!placeBone(b.mesh, A.p, B.p, r)) { b.halo.visible = false; return; }
    placeBone(b.halo, A.p, B.p, r * 1.3);
    const lighten = (A.est || B.est) ? 0.5 : 0;
    _ca.copy(speedMode ? base[a] : LEGS[g]).lerp(PAPER, lighten);
    _cb.copy(speedMode ? base[c] : LEGS[g]).lerp(PAPER, lighten);
    const arr = b.geo.attributes.color.array;
    for (let k = 0; k < b.top.length; k++) { const col = b.top[k] ? _cb : _ca; arr[3 * k] = col.r; arr[3 * k + 1] = col.g; arr[3 * k + 2] = col.b; }
    b.geo.attributes.color.needsUpdate = true;
  });
  return J;
}

// ---------------------------------------------------------------- ball
function ballTexture() {
  const W = 512, H = 256, c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d'), img = g.createImageData(W, H);
  const t = (1 + Math.sqrt(5)) / 2;
  const verts = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    .map(v => { const l = Math.hypot(...v); return v.map(x => x / l); });
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const lon = x / W * Math.PI * 2, lat = (0.5 - y / H) * Math.PI;
    const d = [Math.cos(lat) * Math.cos(lon), Math.sin(lat), Math.cos(lat) * Math.sin(lon)];
    let best = -1; for (const v of verts) best = Math.max(best, d[0] * v[0] + d[1] * v[1] + d[2] * v[2]);
    const k = (y * W + x) * 4;
    const dark = best > 0.955, rim = best > 0.94;
    const col = dark ? [38, 44, 60] : rim ? [205, 205, 200] : [250, 250, 246];
    img.data[k] = col[0]; img.data[k + 1] = col[1]; img.data[k + 2] = col[2]; img.data[k + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; return tex;
}
const ball = new THREE.Mesh(new THREE.SphereGeometry(BALL_R, 40, 28), new THREE.MeshStandardMaterial({ map: ballTexture(), roughness: 0.45 }));
ball.castShadow = true;
scene.add(ball);

// ---------------------------------------------------------------- trails
class Polyline extends THREE.Curve {
  constructor(pts) { super(); this.pts = pts; }
  getPoint(t, target = new THREE.Vector3()) {
    const n = this.pts.length - 1, x = t * n, i = Math.min(Math.floor(x), n - 1);
    return target.copy(this.pts[i]).lerp(this.pts[i + 1], x - i);
  }
  // The tube must be spaced by frame, not by distance travelled: three.js spaces by distance by default,
  // which slid every trail away from the foot, ball and hips whenever the speed changed.
  getPointAt(u, target) { return this.getPoint(u, target); }
  getTangentAt(u, target) { return this.getTangent(u, target); }
}
function makeTrail(pts, frameIdx, radius, color, ghostOpacity, opacity, byVertex = false, tail = 0) {   // tail > 0: only the last `tail` frames, no faint full path
  if (pts.length < 2) return null;
  const perSeg = 6, segs = (pts.length - 1) * perSeg, radial = 8;
  const geo = new THREE.TubeGeometry(new Polyline(pts), segs, radius, radial, false);
  if (byVertex) geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(geo.attributes.position.count * 3).fill(1), 3));
  const mk = (o, tr) => new THREE.MeshBasicMaterial({ color: byVertex ? '#ffffff' : color, vertexColors: byVertex, transparent: tr, opacity: o, depthWrite: false });
  const ghost = new THREE.Mesh(geo, mk(ghostOpacity, true));
  const past = new THREE.Mesh(geo.clone(), mk(opacity, opacity < 1));
  ghost.renderOrder = 1; past.renderOrder = 2;
  if (tail) ghost.visible = false;
  scene.add(ghost, past);
  return {
    update(f) {
      // find position along the polyline for frame f
      let u = 0;
      if (f <= frameIdx[0]) u = 0;
      else if (f >= frameIdx[frameIdx.length - 1]) u = pts.length - 1;
      else for (let k = 0; k < frameIdx.length - 1; k++) {
        if (f >= frameIdx[k] && f <= frameIdx[k + 1]) { u = k + (f - frameIdx[k]) / (frameIdx[k + 1] - frameIdx[k]); break; }
      }
      const done = Math.floor(u * perSeg);
      let from = 0;
      if (tail > 0) {   // where the trail starts: `tail` frames back
        const f0 = f - tail; let u0 = 0;
        if (f0 >= frameIdx[frameIdx.length - 1]) u0 = pts.length - 1;
        else if (f0 > frameIdx[0]) for (let k = 0; k < frameIdx.length - 1; k++) {
          if (f0 >= frameIdx[k] && f0 <= frameIdx[k + 1]) { u0 = k + (f0 - frameIdx[k]) / (frameIdx[k + 1] - frameIdx[k]); break; }
        }
        from = Math.floor(u0 * perSeg);
      }
      past.geometry.setDrawRange(from * radial * 6, Math.max(0, done - from) * radial * 6);
    },
    // colour along the trail: fn(u) with u from 0 to pts.length - 1
    setColors(fn) {
      for (const g of [ghost.geometry, past.geometry]) {
        const arr = g.attributes.color.array;
        for (let sg = 0; sg <= segs; sg++) {
          const c = fn(sg / perSeg);
          for (let r = 0; r <= radial; r++) { const k = (sg * (radial + 1) + r) * 3; arr[k] = c.r; arr[k + 1] = c.g; arr[k + 2] = c.b; }
        }
        g.attributes.color.needsUpdate = true;
      }
    },
    set visible(v) { ghost.visible = v && !tail; past.visible = v; },
  };
}
const ballPts = [], ballIdx = [];
balls.forEach((b, i) => { if (b) { ballPts.push(b); ballIdx.push(i); } });
const ballTrail = makeTrail(ballPts, ballIdx, 0.03, '#ffffff', 0.32, 0.95);
const footPts = [], footIdx = [], footSpeed = [];
parsed.forEach((p, i) => {
  const name = p.kick_toe ? 'kick_toe' : p.kick_ank ? 'kick_ank' : null;
  if (name) { footPts.push(p[name].p); footIdx.push(i); footSpeed.push(normAt('speed', name, i) ?? 0); }
});
const footTrail = makeTrail(footPts, footIdx, 0.013, COL.kick, 0.3, 0.9, true, 10);   // a short tail behind the boot
function paintFootTrail() {
  if (!footTrail) return;
  if (state.colour === 'speed') {
    footTrail.setColors((u) => {
      const k = Math.min(Math.floor(u), footPts.length - 2);
      return rampColor(footSpeed[k] + (footSpeed[k + 1] - footSpeed[k]) * (u - k));
    });
  } else footTrail.setColors(() => LEGS.kick);
}

// contact marker: a ring around the ball at contact, fading in and out
const ring = new THREE.Mesh(new THREE.RingGeometry(0.17, 0.195, 56), new THREE.MeshBasicMaterial({ color: COL.kick, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide }));
if (balls[contactIdx]) ring.position.copy(balls[contactIdx]);
scene.add(ring);
const ballHalo = new THREE.Mesh(new THREE.SphereGeometry(BALL_R * 1.5, 24, 16), new THREE.MeshBasicMaterial({ color: FOCUS, side: THREE.BackSide }));
ballHalo.visible = false; scene.add(ballHalo);

// ---------------------------------------------------------------- the launch
// body point (hips), take-off ring on the ground, trail of the body through the air,
// upward arrow, and faint ghosts of earlier moments. All optional; each is skipped when its data is missing.
const TEAL = '#0b8a7a';
const bodyDot = new THREE.Mesh(new THREE.OctahedronGeometry(1), new THREE.MeshBasicMaterial({ color: TEAL }));
bodyDot.visible = false; bodyDot.matrixAutoUpdate = false; scene.add(bodyDot);
const bodyDotHalo = new THREE.Mesh(new THREE.OctahedronGeometry(1), new THREE.MeshBasicMaterial({ color: '#ffffff', side: THREE.BackSide }));
bodyDotHalo.visible = false; bodyDotHalo.matrixAutoUpdate = false; scene.add(bodyDotHalo);

let bodyTrail = null;
if (TO && hasBody) {
  const pts = [], idx = [];
  bodyPts.forEach((p, i) => { if (p && i >= TO.f - 1e-6) { pts.push(p); idx.push(i); } });
  bodyTrail = makeTrail(pts, idx, 0.014, TEAL, 0.28, 0.9);
}

// where he leaves the ground: the lowest foot point at take-off, dropped to the grass
let toSpot = null;
if (TO) {
  let low = null;
  for (const n of ['kick_toe', 'kick_ank', 'trail_toe', 'trail_ank']) { const j = jointAt(n, TO.f); if (j && (!low || j.p.z < low.z)) low = j.p; }
  const bp = bodyAt(TO.f);
  const src = low || bp;
  if (src) toSpot = new THREE.Vector3(src.x, src.y, 0);
}
const toRing = new THREE.Group();
const toMat = new THREE.MeshBasicMaterial({ color: TEAL, transparent: true, opacity: 0.8, depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -4 });
const toFill = new THREE.MeshBasicMaterial({ color: TEAL, transparent: true, opacity: 0.15, depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -3 });
toRing.add(new THREE.Mesh(new THREE.RingGeometry(0.27, 0.32, 56), toMat), new THREE.Mesh(new THREE.CircleGeometry(0.27, 40), toFill));
toRing.renderOrder = 1; toRing.visible = false;
if (toSpot) { toRing.position.copy(toSpot).setZ(0.03); toRing.visible = true; }
scene.add(toRing);
const toLabelEl = Object.assign(document.createElement('div'), { className: 'cam-label to-label', textContent: 'Take-off' });
toLabelEl.style.display = 'none'; document.getElementById('labels').appendChild(toLabelEl);

// upward arrow at the body point: length follows the upward speed
const arrow = new THREE.Group();
const arrowMat = new THREE.MeshBasicMaterial({ color: TEAL, transparent: true, opacity: 0.95, depthTest: false });
const arrowHaloMat = new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.8, depthTest: false });
const mkAlong = (g) => { g.rotateX(Math.PI / 2); g.translate(0, 0, 0.5); return g; };   // axis along +z, from 0 to 1
const arrowParts = [
  [mkAlong(new THREE.CylinderGeometry(1, 1, 1, 12)), arrowHaloMat, 4], [mkAlong(new THREE.ConeGeometry(1, 1, 16)), arrowHaloMat, 4],
  [mkAlong(new THREE.CylinderGeometry(1, 1, 1, 12)), arrowMat, 5], [mkAlong(new THREE.ConeGeometry(1, 1, 16)), arrowMat, 5],
].map(([g, m, o]) => { const me = new THREE.Mesh(g, m); me.renderOrder = o; arrow.add(me); return me; });
arrow.visible = false; scene.add(arrow);
function setArrow(len, alpha, kPxDist) {
  const head = Math.min(Math.max(0.18, kPxDist * 20), len * 0.5), hw = head * 0.42, sw = Math.max(0.022, kPxDist * 3);
  const [sh, hh, s, h] = arrowParts, halo = 1.5;
  sh.scale.set(sw * halo, sw * halo, len - head + 0.02); hh.scale.set(hw * 1.25, hw * 1.25, head * 1.2); hh.position.z = len - head - 0.01;
  s.scale.set(sw, sw, len - head + 0.01); h.scale.set(hw, hw, head); h.position.z = len - head;
  arrowMat.opacity = 0.95 * alpha; arrowHaloMat.opacity = 0.7 * alpha;
}

// ghosts: a handful of earlier moments, as thin bones and small joints in one instanced draw each
const GH = (() => {
  const [L0, L1] = launchSpan();
  const G = Math.min(5, Math.floor(L1 - L0));
  if (G < 2) return null;
  const idx = [...new Set(Array.from({ length: G }, (_, k) => Math.round(L0 + k * (L1 - L0) / G)))];
  const mat = new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide });
  const sph = new THREE.InstancedMesh(sphereGeo, mat, idx.length * JOINTS.length);
  const cyl = new THREE.InstancedMesh(cylGeo, mat, idx.length * 20);
  const o = new THREE.Object3D(), c = new THREE.Color(), up = new THREE.Vector3(0, 1, 0), d = new THREE.Vector3();
  let ns = 0, nc = 0;
  idx.forEach((fi, k) => {
    const J = {}; for (const n of JOINTS) J[n] = jointAt(n, fi);
    const fade = 0.15 + 0.6 * (k / Math.max(1, idx.length - 1));        // older moments paler
    const tint = (hex) => c.set(hex).lerp(PAPER, 1 - fade);
    for (const n of JOINTS) if (J[n]) {
      const r = n === 'head' ? 0.07 : 0.034;
      o.position.copy(J[n].p); o.quaternion.identity(); o.scale.set(r, r, r); o.updateMatrix();
      sph.setMatrixAt(ns, o.matrix); sph.setColorAt(ns, tint(groupOf(n) === 'kick' ? COL.kick : '#34467a')); ns++;
    }
    for (const [a, b, g] of boneList(J)) {
      d.subVectors(J[b].p, J[a].p); const L = d.length(); if (L < 1e-4) continue;
      o.position.copy(J[a].p); o.quaternion.setFromUnitVectors(up, d.divideScalar(L)); o.scale.set(0.014, L, 0.014); o.updateMatrix();
      if (nc >= cyl.instanceMatrix.count) break;
      cyl.setMatrixAt(nc, o.matrix); cyl.setColorAt(nc, tint(g === 'kick' ? COL.kick : g === 'trail' ? '#7b4bc4' : '#34467a')); nc++;
    }
  });
  sph.count = ns; cyl.count = nc;
  for (const m of [sph, cyl]) { m.frustumCulled = false; m.renderOrder = 0; m.visible = false; scene.add(m); }
  return { mat, meshes: [sph, cyl], idx };
})();

// ---------------------------------------------------------------- broadcast cameras
const CAM_NAMES = { live: 'Main camera', side: 'Side camera', front: 'Far-end camera', low: 'Low camera', goal: 'Goal camera' };
const cams = (data.cameras || []).filter(c => c && c.position && c.look).map(c => ({
  ...c, label: CAM_NAMES[c.name] || (c.name ? c.name[0].toUpperCase() + c.name.slice(1) : 'Camera'),
  pos: new THREE.Vector3(...c.position), at: new THREE.Vector3(...c.look),
  vfov: Number.isFinite(c.fov) ? c.fov : null,
}));
const markers = new THREE.Group(); markers.visible = false; scene.add(markers);
const labelsEl = document.getElementById('labels');
for (const c of cams) {
  const g = new THREE.Group();
  const ink = new THREE.MeshStandardMaterial({ color: '#17203a', roughness: 0.5 });
  const body = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.9, 0.9), ink);
  const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.36, 0.7, 16), ink);
  // orient so local -z looks at the target
  const look = new THREE.Object3D(); look.position.copy(c.pos); look.up.set(0, 0, 1); look.lookAt(c.at);
  body.position.set(0, 0, 0.3); lens.rotation.x = Math.PI / 2; lens.position.set(0, 0, -0.45);
  look.add(body, lens);
  g.add(look);
  // frustum
  const vf = THREE.MathUtils.degToRad(c.vfov || 12), D = 9, hh = Math.tan(vf / 2) * D, hw = hh * 16 / 9;
  const corners = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]].map(([x, y]) => new THREE.Vector3(x, y, -D));
  const fpts = [];
  for (let i = 0; i < 4; i++) { fpts.push(new THREE.Vector3(), corners[i], corners[i], corners[(i + 1) % 4]); }
  const fr = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(fpts), new THREE.LineBasicMaterial({ color: '#17203a', transparent: true, opacity: 0.7 }));
  look.add(fr);
  // sight line
  const sl = new THREE.Line(new THREE.BufferGeometry().setFromPoints([c.pos, c.at]), new THREE.LineDashedMaterial({ color: '#17203a', dashSize: 1.2, gapSize: 0.8, transparent: true, opacity: 0.6 }));
  sl.computeLineDistances();
  g.add(sl);
  markers.add(g);
  const el = document.createElement('div'); el.className = 'cam-label'; el.textContent = c.label; el.style.display = 'none';
  labelsEl.appendChild(el); c.labelEl = el;
}

const kickLabel = { pos: focus.clone(), labelEl: Object.assign(document.createElement('div'), { className: 'cam-label kick-label', textContent: 'Kick' }) };
kickLabel.labelEl.style.display = 'none'; labelsEl.appendChild(kickLabel.labelEl);

// ---------------------------------------------------------------- views
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 1.2;
controls.maxDistance = 450;
controls.maxPolarAngle = Math.PI / 2 - 0.015;
controls.zoomToCursor = false;

const FREE_FOV = 32;
// everything the opening picture should hold: the contact pose, the ghosts and the take-off spot
const frameBox = new THREE.Box3();
for (const j of Object.values(parsed[contactIdx])) if (j) frameBox.expandByPoint(j.p);
if (frameBox.isEmpty()) frameBox.expandByPoint(focus);
if (GH) for (const fi of GH.idx) for (const n of JOINTS) { const j = jointAt(n, fi); if (j) frameBox.expandByPoint(j.p); }
if (toSpot) frameBox.expandByPoint(toSpot);
// Embedded: fit his whole movement to the panel, whatever its shape. The direction (or the camera position) stays; only aim and size change.
const fitPts = [];
for (const fr of parsed) for (const j of Object.values(fr || {})) if (j && j.p) fitPts.push(j.p);
const pad = { left: 0, right: 0, top: 0, bottom: 0 };   // shares of the panel the page covers with text
function fitHalf() {   // usable half-size of the picture, as a share of the full half-size
  return { x: Math.max(0.2, 1 - pad.left - pad.right) * 0.84, y: Math.max(0.2, 1 - pad.top - pad.bottom) * 0.8 };
}
function fitAim(dir, pts = fitPts) {
  const right = new THREE.Vector3().crossVectors(dir, new THREE.Vector3(0, 0, 1)).normalize(), up = new THREE.Vector3().crossVectors(right, dir).normalize();
  const span = (ax) => { let a = Infinity, b = -Infinity; for (const p of pts) { const d = p.dot(ax); a = Math.min(a, d); b = Math.max(b, d); } return [a, b]; };
  const r = span(right), u = span(up), f = span(dir);
  const target = new THREE.Vector3().addScaledVector(right, (r[0] + r[1]) / 2).addScaledVector(up, (u[0] + u[1]) / 2).addScaledVector(dir, (f[0] + f[1]) / 2);
  return { target, halfW: (r[1] - r[0]) / 2 + 0.2, halfH: (u[1] - u[0]) / 2 + 0.2, depth: (f[1] - f[0]) / 2 };
}
function fitFrom(backDir, fov, pts = fitPts) {   // free camera: step back until he (or the given points) fit
  const a = fitAim(backDir.clone().negate().normalize(), pts), h = fitHalf(), t = Math.tan(THREE.MathUtils.degToRad(fov / 2));
  const dist = Math.max(a.halfH / (t * h.y), a.halfW / (t * (window.innerWidth / window.innerHeight) * h.x)) + a.depth;
  return { pos: a.target.clone().addScaledVector(backDir.clone().normalize(), dist), target: a.target, fov };
}
function fitZoom(pos) {   // real camera: stay where it stood, zoom until he fits
  let a = fitAim(focus.clone().sub(pos).normalize()); a = fitAim(a.target.clone().sub(pos).normalize());
  const h = fitHalf(), d = Math.max(1, a.target.distanceTo(pos) - a.depth);
  const t = Math.max(a.halfH / (d * h.y), a.halfW / (d * (window.innerWidth / window.innerHeight) * h.x));
  return { pos: pos.clone(), target: a.target, fov: THREE.MathUtils.radToDeg(2 * Math.atan(t)) };
}
function freeView() {
  if (EMBED && fitPts.length) return fitFrom(new THREE.Vector3(0.5, -1, 0.1), FREE_FOV);
  const aspect = window.innerWidth / window.innerHeight;
  const dir = new THREE.Vector3(0.5, -1, 0.1).normalize();
  const dist0 = 5.4 * THREE.MathUtils.clamp(1.25 / aspect, 1, 1.85);
  const c = frameBox.getCenter(new THREE.Vector3()), sz = frameBox.getSize(new THREE.Vector3());
  const base = focus.clone().add(new THREE.Vector3(-0.15, 0, -0.3));
  // widen only as far as the launch needs; keep the contact pose the centre of interest
  const target = base.clone().lerp(c, 0.7);
  const half = Math.max(sz.z * 0.5 + 0.5, Math.hypot(sz.x, sz.y) * 0.5 * 0.8 / Math.max(1, aspect * 0.8));
  const fit = half / Math.tan(THREE.MathUtils.degToRad(FREE_FOV / 2)) * 1.4;
  const dist = Math.min(Math.max(dist0, fit), 11);
  return { pos: target.clone().addScaledVector(dir, dist), target, fov: FREE_FOV };
}
// close look at the take-off spot, from a little above the ground
function launchView() {
  if (!toSpot) return freeView();
  if (EMBED && fitPts.length) return fitFrom(new THREE.Vector3(0.55, -1, 0.14), FREE_FOV);
  const bp = bodyAt(TO.f) || toSpot.clone().setZ(1);
  const target = toSpot.clone().lerp(bp, 0.55);
  const aspect = window.innerWidth / window.innerHeight;
  const dist = 5.6 * THREE.MathUtils.clamp(1.25 / aspect, 1, 1.85);
  return { pos: target.clone().addScaledVector(new THREE.Vector3(0.55, -1, 0.14).normalize(), dist), target, fov: FREE_FOV };
}
function overview() {
  const box = new THREE.Box3().setFromPoints([focus, ...cams.map(c => c.pos), new THREE.Vector3(0, -34, 0), new THREE.Vector3(105, 34, 0)]);
  const center = box.getCenter(new THREE.Vector3()); center.z = 0;
  const radius = box.getSize(new THREE.Vector3()).length() / 2;
  const dir = new THREE.Vector3(-0.42, -0.72, 0.55).normalize();
  const aspect = window.innerWidth / window.innerHeight;
  const fov = 36, eff = Math.min(fov, THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(fov / 2)) * aspect)));
  const dist = radius / Math.sin(THREE.MathUtils.degToRad(eff / 2)) * 0.72;
  return { pos: center.clone().addScaledVector(dir, dist), target: center, fov };
}
function camView(c) {
  if (EMBED && fitPts.length) return fitZoom(c.pos);
  // keep the whole broadcast 16:9 frame inside the window
  const aspect = window.innerWidth / window.innerHeight;
  const vb = c.vfov || 12;
  const hTan = Math.tan(THREE.MathUtils.degToRad(vb / 2)) * 16 / 9;
  const vNeeded = THREE.MathUtils.radToDeg(2 * Math.atan(hTan / aspect));
  return { pos: c.pos.clone(), target: c.at.clone(), fov: Math.max(vb, vNeeded) };
}

// ---- automatic camera for an embedding page that drives the clock: wide on the cross, in on him for the jump,
// then with the ball to the far post. Shots come from the data (ball track, body frames); any drag ends it.
const bodyIdx = parsed.map((fr, i) => Object.values(fr).some(Boolean) ? i : -1).filter(i => i >= 0);
const BODY_F = bodyIdx.length ? [bodyIdx[0], bodyIdx[bodyIdx.length - 1]] : null;
const ballIdx0 = balls.findIndex(Boolean);
const EV = Object.fromEntries((data.ball_events || []).map(e => [e.type, e]));
const FAR_POST = (() => { const y = EV.deflection ? Math.sign(EV.deflection.xyz[1]) * 3.66 : 3.66; return [new THREE.Vector3(0, y, 0), new THREE.Vector3(0, y, 2.44)]; })();
function ballAtOffset(o) {
  const f = fOfOffset(o);
  if (f != null) return ballAt(f);
  return null;
}
function autoShot(o) {
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
  const commit = CS ? CS.offset : (TO ? TO.offset - 5 : -20);
  const B = commit - 8, A = B - 22, C = BODY_F ? Math.max(6, offsetAt(BODY_F[1])) : 6, D = C + 16;   // stay on him while his body is drawn
  const bNow = ballAtOffset(o);
  const bodyPts = fitPts.filter((_, i) => i % 5 === 0);
  // him and, while it is in the air near him, the ball: both stay in the picture
  const him = bNow && o > -60 && o < D ? fitFrom(new THREE.Vector3(0.5, -1, 0.1), FREE_FOV, [...bodyPts, bNow]) : freeView();
  const firstBall = ballIdx0 >= 0 ? balls[ballIdx0] : null;
  const crossPts = [...bodyPts];
  if (firstBall) crossPts.push(firstBall);
  if (bNow && o < 0) crossPts.push(bNow);
  const cross = fitFrom(new THREE.Vector3(0.25, -1, 0.5), 38, crossPts);
  const goalPts = [...FAR_POST];
  goalPts.push(bNow || ballAtOffset(Math.min(o, frames[N - 1].offset)) || FAR_POST[1]);
  if (EV.bounce) goalPts.push(new THREE.Vector3(...EV.bounce.xyz));
  if (BODY_F && o <= offsetAt(BODY_F[1]) + 2) goalPts.push(...bodyPts);   // keep him in while his body is still drawn
  if (EV.strike && o < D + 10) goalPts.push(new THREE.Vector3(...EV.strike.xyz));
  const goal = fitFrom(new THREE.Vector3(0.85, 0.45, 0.55), 36, goalPts);   // from the pitch, square to the ball's path
  const mix = (p, q, k) => ({ pos: p.pos.clone().lerp(q.pos, k), target: p.target.clone().lerp(q.target, k), fov: THREE.MathUtils.lerp(p.fov, q.fov, k) });
  if (o <= C) return mix(cross, him, smooth(A, B, o));
  return mix(him, goal, smooth(C, D, o));
}
function stepAuto(dt) {
  const v = autoShot(state.raw ?? offsetAt(state.f));
  const k = state.autoSnap || reduceMotion ? 1 : 1 - Math.exp(-dt * 7);
  state.autoSnap = false;
  camera.position.lerp(v.pos, k); controls.target.lerp(v.target, k);
  camera.fov = THREE.MathUtils.lerp(camera.fov, v.fov, k); camera.updateProjectionMatrix();
  camera.lookAt(controls.target);
}

const state = {
  f: contactIdx, playing: false, speed: 0.25, hold: 0, view: 'free', userMoved: false,
  tween: null, driftT: 0, driftBase: null, colour: 'speed',
  ghosts: true, trails: true, arrow: true, ghostA: 0, seek: null, interactive: !EMBED, lastSent: 0, sentF: null, sentAt: -1,
};
let hl = null;   // the keypoint highlighted by pointer, keyboard, table row or tap

function setCamera(v) {
  camera.position.copy(v.pos); controls.target.copy(v.target); camera.fov = v.fov; camera.updateProjectionMatrix();
  controls.update();
}
function flyTo(v, instant) {
  if (instant || reduceMotion) { state.tween = null; setCamera(v); return; }
  state.tween = { from: { pos: camera.position.clone(), target: controls.target.clone(), fov: camera.fov }, to: v, t: 0, dur: 1.3 };
  controls.enabled = false;
}
const ease = (t) => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
function stepTween(dt) {
  const tw = state.tween; if (!tw) return;
  tw.t = Math.min(1, tw.t + dt / tw.dur);
  const k = ease(tw.t);
  // move along an arc: lerp the target, lerp distance and direction separately
  const fromOff = tw.from.pos.clone().sub(tw.from.target), toOff = tw.to.pos.clone().sub(tw.to.target);
  const target = tw.from.target.clone().lerp(tw.to.target, k);
  const dist = THREE.MathUtils.lerp(fromOff.length(), toOff.length(), k);
  const dir = fromOff.normalize().lerp(toOff.normalize(), k).normalize();
  camera.position.copy(target).addScaledVector(dir, dist);
  controls.target.copy(target);
  camera.fov = THREE.MathUtils.lerp(tw.from.fov, tw.to.fov, k);
  camera.updateProjectionMatrix();
  camera.lookAt(target);
  if (tw.t >= 1) { state.tween = null; controls.enabled = state.interactive; setCamera(tw.to); }
}

// ---------------------------------------------------------------- UI
const $ = (id) => document.getElementById(id);
const live = $('live');
if (data.sample) $('sample-note').hidden = false;

const viewsEl = $('views');
const viewButtons = [];
function addViewButton(id, label, key) {
  const b = document.createElement('button');
  b.className = 'chip'; b.textContent = label; b.dataset.view = id; b.setAttribute('aria-pressed', 'false');
  b.title = `${label} (${key})`;
  b.addEventListener('click', () => goView(id));
  viewsEl.appendChild(b); viewButtons.push(b);
}
addViewButton('free', 'Free view', '0');
cams.forEach((c, i) => addViewButton('cam:' + i, c.label.replace(' camera', ''), String(i + 1)));
$('hint-last').textContent = String(Math.max(1, cams.length));

function markView(id) {
  state.view = id;
  for (const b of viewButtons) b.setAttribute('aria-pressed', String(b.dataset.view === id));
}
function goView(id, instant) {
  if (id === 'free') { flyTo(freeView(), instant); state.userMoved = false; state.driftT = 0; state.driftBase = null; state.followBase = null; state.freeD0 = 0; }
  else if (id === 'overview') flyTo(overview(), instant);
  else if (id === 'launch') flyTo(launchView(), instant);
  else { const c = cams[+id.split(':')[1]]; if (!c) return; flyTo(camView(c), instant); }
  markView(id);
  const label = id === 'free' ? 'Free view' : id === 'launch' ? 'Take-off view' : id === 'overview' ? 'Overview with camera positions' : cams[+id.split(':')[1]].label + ' viewpoint';
  live.textContent = label;
}

const camToggle = $('show-cams');
if (!cams.length) camToggle.hidden = true;
function setMarkers(on) {
  markers.visible = on; camToggle.setAttribute('aria-pressed', String(on));
  if (on && (state.view === 'free' || state.view === 'custom')) goView('overview');
  else if (!on && state.view === 'overview') goView('free');
  if (!on) for (const c of [...cams, kickLabel]) c.labelEl.style.display = 'none';
}
camToggle.addEventListener('click', () => setMarkers(!markers.visible));

controls.addEventListener('start', () => {
  state.userMoved = true;
  if (state.tween) { state.tween = null; controls.enabled = state.interactive; }
  if (state.view !== 'custom') markView('custom');
});

// playback controls
const playBtn = $('play'), playIcon = $('play-icon');
function setPlaying(p) {
  state.playing = p; state.hold = 0; if (!p) state.startHold = 0;
  playBtn.setAttribute('aria-label', p ? 'Pause' : 'Play');
  playIcon.setAttribute('d', p ? 'M5 3h3.6v14H5zM11.4 3H15v14h-3.6z' : 'M5 3l12 7-12 7z');
}
playBtn.addEventListener('click', () => {
  if (!state.playing && state.f >= N - 1) state.f = 0;
  setPlaying(!state.playing);
});
const speedBtns = [...document.querySelectorAll('#speeds button')];
function setSpeed(s) {
  state.speed = s;
  for (const b of speedBtns) b.setAttribute('aria-pressed', String(+b.dataset.speed === s));
}
speedBtns.forEach(b => b.addEventListener('click', () => setSpeed(+b.dataset.speed)));

const scrubber = $('scrubber');
scrubber.max = String(N - 1);
const contactMark = $('contact-mark'), takeoffMark = $('takeoff-mark'), firstMark = $('firstsign-mark');
if (!TO) takeoffMark.hidden = true;
firstMark.hidden = !CS;
function jumpTo(f) { state.seek = null; setPlaying(false); state.f = clamp(f, 0, N - 1); live.textContent = timeText(state.f); }
contactMark.addEventListener('click', () => jumpTo(contactIdx));
takeoffMark.addEventListener('click', () => { if (TO) jumpTo(TO.f); });
firstMark.addEventListener('click', () => { if (CS) jumpTo(CS.f); });
// the five jumps (also in the explainer): cross and goal come from the ball track's events
const BEVT = Object.fromEntries((data.ball_events || []).map(e => [e.type, e]));
const JUMPS = {
  cross: BEVT.cross ? fOfOffset(BEVT.cross.offset) : null, first: CS ? CS.f : null, takeoff: TO ? TO.f : null,
  contact: contactIdx, goal: BEVT.goal_line ? fOfOffset(BEVT.goal_line.offset) : null,
};
for (const b of document.querySelectorAll('#jumps [data-jump]')) {
  const f = JUMPS[b.dataset.jump];
  b.hidden = f == null;
  b.addEventListener('click', () => { if (f != null) jumpTo(f); });
}
const evMarks = ['cross', 'goal'].filter(k => JUMPS[k] != null).map(k => {
  const m = Object.assign(document.createElement('span'), { className: `mark ev ${k}`, innerHTML: '<i></i>' });
  m.setAttribute('aria-hidden', 'true'); $('scrub').appendChild(m); return [k, m];
});
function placeMarks() {
  const w = scrubber.clientWidth, thumb = 18;
  const x = (i) => thumb / 2 + (w - thumb) * (N > 1 ? i / (N - 1) : 0);
  contactMark.style.left = x(contactIdx) + 'px';
  for (const [k, m] of (typeof evMarks === 'undefined' ? [] : evMarks)) m.style.left = x(JUMPS[k]) + 'px';
  // if the two labels would touch, the earlier one leans left and the later one right
  const close = TO && Math.abs(x(TO.f) - x(contactIdx)) < 78;
  if (TO) {
    takeoffMark.style.left = x(TO.f) + 'px';
    takeoffMark.classList.toggle('lean', close && TO.f < contactIdx);
    contactMark.classList.toggle('lean', close && TO.f >= contactIdx);
    takeoffMark.classList.toggle('lean-r', close && TO.f >= contactIdx);
    contactMark.classList.toggle('lean-r', close && TO.f < contactIdx);
  }
  if (CS) {
    firstMark.style.left = x(CS.f) + 'px';
    const near = TO && Math.abs(x(CS.f) - x(TO.f)) < 78;   // the first sign leans left and the take-off right when they would touch
    firstMark.classList.toggle('lean', !!near && CS.f < TO.f);
    if (near && CS.f < TO.f) { takeoffMark.classList.remove('lean'); takeoffMark.classList.add('lean-r'); }
  }
  document.querySelectorAll('.keytick').forEach(e => e.remove());
  frames.forEach((fr, i) => {
    if (fr.key && i !== contactIdx && !(TO && Math.abs(i - TO.f) < 0.5) && !(CS && Math.abs(i - CS.f) < 0.5)) {
      const t = document.createElement('i'); t.className = 'keytick'; t.style.left = x(i) + 'px';
      $('scrub').appendChild(t);
    }
  });
}
function timeText(f) {
  const off = offsetAt(f);
  if (TO && Math.abs(off - TO.offset) < 0.5) return 'Take-off';
  if (CS && Math.abs(off - CS.offset) < 0.5) return 'First sign';
  if (Math.abs(off) < 0.5) return 'Contact';
  const t = off / FPS;
  return `${Math.abs(t).toFixed(2)} s ${t < 0 ? 'before' : 'after'} contact`;
}
scrubber.addEventListener('input', () => { state.seek = null; setPlaying(false); state.f = +scrubber.value; });
scrubber.addEventListener('keydown', (e) => {
  let f = null;
  if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') f = Math.ceil(state.f - 1e-6) - 1;
  else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') f = Math.floor(state.f + 1e-6) + 1;
  else if (e.key === 'PageDown') f = state.f - 6; else if (e.key === 'PageUp') f = state.f + 6;
  else if (e.key === 'Home') f = 0; else if (e.key === 'End') f = N - 1;
  if (f === null) return;
  e.preventDefault(); e.stopPropagation(); state.seek = null; setPlaying(false);
  state.f = THREE.MathUtils.clamp(f, 0, N - 1);
});
if (N < 2) { playBtn.hidden = true; $('scrub').hidden = true; $('speeds').hidden = true; }

window.addEventListener('keydown', (e) => {
  if (EMBED) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = e.target.tagName;
  if (e.key === ' ' || e.key === 'k' || e.key === 'K') {
    if (tag === 'BUTTON' && e.key === ' ') return;
    e.preventDefault(); playBtn.click(); return;
  }
  if (tag === 'INPUT') return;
  if (e.key === 'ArrowLeft' || e.key === ',') { setPlaying(false); state.f = Math.max(0, Math.ceil(state.f - 1e-6) - 1); e.preventDefault(); }
  else if (e.key === 'ArrowRight' || e.key === '.') { setPlaying(false); state.f = Math.min(N - 1, Math.floor(state.f + 1e-6) + 1); e.preventDefault(); }
  else if (e.key === '0' || e.key === 'f' || e.key === 'F') goView('free');
  else if (/^[1-9]$/.test(e.key) && cams[+e.key - 1]) goView('cam:' + (+e.key - 1));
  else if (e.key === 'l' || e.key === 'L') setLabels(!jts.classList.contains('labels'));
  else if (e.key === 'm' || e.key === 'M') setPanel(panel.hidden);
  else if ((e.key === 'g' || e.key === 'G') && GH) setGhosts(!state.ghosts);
  else if ((e.key === 't' || e.key === 'T') && TO) jumpTo(TO.f);
  else if ((e.key === 'j' || e.key === 'J') && CS) jumpTo(CS.f);
  else if (e.key === 'c' || e.key === 'C') { if (cams.length) setMarkers(!markers.visible); }
});

// ---------------------------------------------------------------- keypoints: hover, focus, labels, table
const jts = $('jts'), tip = $('tip');
const hlSrc = { ptr: null, kbd: null, row: null, pin: null };
const rows = {};
function setHl(src, name) {
  hlSrc[src] = name;
  const n = hlSrc.ptr ?? hlSrc.kbd ?? hlSrc.row ?? hlSrc.pin ?? null;
  if (n === hl) return;
  if (hl && rows[hl]) rows[hl].tr.classList.remove('hl');
  hl = n;
  if (hl && rows[hl]) rows[hl].tr.classList.add('hl');
  renderer.domElement.style.cursor = hlSrc.ptr ? 'pointer' : '';
}

const JT = {};
for (const name of JOINTS) {
  const b = document.createElement('button');
  b.className = 'jt'; b.type = 'button'; b.hidden = true; b.tabIndex = -1; b.dataset.name = name;
  b.innerHTML = `<span class="jl">${NAMES[name]}</span>`;
  b.addEventListener('focus', () => { rove = name; setHl('kbd', name); });
  b.addEventListener('blur', () => { if (hlSrc.kbd === name) setHl('kbd', null); });
  b.addEventListener('keydown', (e) => {
    const vis = JOINTS.filter(n => !JT[n].btn.hidden), i = vis.indexOf(name);
    let t = null;
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') t = vis[(i + 1) % vis.length];
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') t = vis[(i - 1 + vis.length) % vis.length];
    else if (e.key === 'Home') t = vis[0]; else if (e.key === 'End') t = vis[vis.length - 1];
    else if (e.key === 'Escape') { b.blur(); return; }
    if (t === null) return;
    e.preventDefault(); e.stopPropagation(); JT[t].btn.focus();
  });
  jts.appendChild(b);
  JT[name] = { btn: b, est: null };
}
let rove = 'kick_knee';
$('labels-tog').addEventListener('click', () => setLabels(!jts.classList.contains('labels')));
function setLabels(on) { jts.classList.toggle('labels', on); $('labels-tog').setAttribute('aria-pressed', String(on)); }

// pointer: nearest keypoint on screen within reach of a finger or cursor
function pickAt(x, y, reach) {
  let best = null, bd = reach * reach;
  for (const n in scr) { const s = scr[n]; if (!s || !s.vis) continue; const d = (s.x - x) ** 2 + (s.y - y) ** 2; if (d < bd) { bd = d; best = n; } }
  return best;
}
const cv = renderer.domElement;
let down = null;
cv.addEventListener('pointermove', (e) => {
  if (e.pointerType !== 'mouse' || e.buttons) { if (e.buttons) setHl('ptr', null); return; }
  setHl('ptr', pickAt(e.clientX, e.clientY, 18));
});
cv.addEventListener('pointerleave', () => setHl('ptr', null));
cv.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, t: performance.now(), type: e.pointerType }; });
cv.addEventListener('pointerup', (e) => {
  if (!down || down.type === 'mouse') return;
  if (Math.hypot(e.clientX - down.x, e.clientY - down.y) < 8 && performance.now() - down.t < 600) {
    const n = pickAt(e.clientX, e.clientY, 28);
    setHl('pin', n === hlSrc.pin ? null : n);
  }
});

// the table: fixed row order, built once
const GROUPS = [
  ['Kicking leg', ['kick_hip', 'kick_knee', 'kick_ank', 'kick_toe']],
  ['Trailing leg', ['trail_hip', 'trail_knee', 'trail_ank', 'trail_toe']],
  ['Arms', ['reach_sho', 'reach_elb', 'reach_wri', 'other_sho', 'other_elb', 'other_wri']],
  ['Head', ['head', 'neck']],
  ['Ball', ['ball']],
];
const SHORT = (n) => n === 'ball' ? 'Ball' : NAMES[n].replace(/^(Kicking|Trailing) /, '').replace(/^./, c => c.toUpperCase());
// the body point comes first: hips stand in for the centre of his body
const brows = [];
if (hasBody) {
  const tb = document.createElement('tbody');
  tb.innerHTML = `<tr class="grp long"><th scope="colgroup" colspan="3">Hips (stand-in for his body's centre)</th></tr>`;
  for (const [label, k, sdk, unit, dec] of [['Speed', 'spd', 'spdSd', 'm/s', 1], ['Upward speed', 'up', 'upSd', 'm/s', 1], ['Hip height', 'h', 'hSd', 'm', 2]]) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<th scope="row">${label}</th><td colspan="2" class="bv"><span class="num"></span><small class="u">${unit}</small></td>`;
    brows.push({ tr, k, sdk, dec, el: tr.querySelector('.num'), cache: ['', '', ''] });
    tb.appendChild(tr);
  }
  $('mtable').appendChild(tb);
}
for (const [title, names] of GROUPS) {
  const tb = document.createElement('tbody');
  tb.innerHTML = `<tr class="grp"><th scope="colgroup" colspan="3">${title}</th></tr>`;
  for (const n of names) {
    const tr = document.createElement('tr');
    tr.tabIndex = 0; tr.dataset.name = n;
    tr.innerHTML = `<th scope="row">${SHORT(n)}</th><td class="sp"><span class="bar"><i></i></span><span class="num"></span></td><td class="ac"><span class="num"></span></td>`;
    tr.addEventListener('mouseenter', () => setHl('row', n));
    tr.addEventListener('mouseleave', () => setHl('row', null));
    tr.addEventListener('focus', () => setHl('row', n));
    tr.addEventListener('blur', () => setHl('row', null));
    rows[n] = { tr, bar: tr.querySelector('.bar i'), sp: tr.querySelector('.sp .num'), ac: tr.querySelector('.ac .num'), cache: ['', '', ''] };
    tb.appendChild(tr);
  }
  $('mtable').appendChild(tb);
}
const showNums = !data.sample || TEST_DATA;
$('motion-note').hidden = showNums;
$('testmark').hidden = !(data.sample && TEST_DATA);

function fmt(v, sd, step, dec = 0) {
  const r = (x) => step === 1 ? Math.round(x) : Math.round(x / step) * step;
  const f = (x) => (dec ? r(x).toFixed(dec) : String(r(x))).replace('-', '\u2212');
  const unc = sd != null && Math.abs(v) < sd;
  let t = unc ? '\u22480' : f(v);
  if (sd != null) t += ' \u00b1' + (r(sd) === 0 ? '<' + step : f(sd));
  return { t, unc };
}
function setText(row, k, el, text, cls) {
  if (row.cache[k] !== text + cls) { row.cache[k] = text + cls; el.textContent = text; el.className = 'num' + cls; }
}
let tableF = -1, tableTs = 0, tableShown = false;
function updateTable(f, J, ballOn) {
  for (const n of SERIES) {
    const row = rows[n], present = n === 'ball' ? ballOn : !!J[n];
    row.tr.classList.toggle('est', !!(J[n] && J[n].est));
    const s = present ? normAt('speed', n, f) : null;
    let st = '–', at = '–', sc = '', ac = '', w = 0, col = '#cfc8b8';
    if (n === 'ball' && present) { const v = seriesAt(MOT.ball.spd, f); w = v == null ? 0 : clamp(v / METRICS.speed.max, 0, 1); col = rampHex(w); }
    if (n !== 'ball' && s != null) { w = s; col = rampHex(s); }
    if (present && showNums) {
      const sv = seriesAt(MOT[n].spd, f), sd = seriesAt(MOT[n].spdSd, f);
      const av = seriesAt(MOT[n].acc, f), ad = seriesAt(MOT[n].accSd, f);
      if (sv != null) { const o = fmt(sv, sd, 1); st = o.t; sc = o.unc ? ' unc' : ''; }
      if (av != null) { const o = fmt(av, ad, 10); at = o.t; ac = o.unc ? ' unc' : ''; }
    }
    if (!(present && showNums && st !== '–')) w = 0;
    setText(row, 0, row.sp, st, sc); setText(row, 1, row.ac, at, ac);
    const bw = (w * 100).toFixed(0) + '%';
    if (row.cache[2] !== bw + col) { row.cache[2] = bw + col; row.bar.style.width = bw; row.bar.style.background = col; }
    row.sp.title = sc ? 'Too uncertain to tell from zero' : ''; row.ac.title = ac ? 'Too uncertain to tell from zero' : '';
  }
  for (const b of brows) {
    let t = '–', cls = '';
    const v = showNums ? seriesAt(BODY[b.k], f) : null;
    if (v != null) { const o = fmt(v, seriesAt(BODY[b.sdk], f), b.dec === 2 ? 0.01 : 0.1, b.dec); t = o.t; cls = o.unc ? ' unc' : ''; }
    setText(b, 0, b.el, t, cls);
    b.el.title = cls ? 'Too uncertain to tell from zero' : '';
  }
}

// motion panel
const panel = $('motion'), motionTog = $('motion-tog');
function setPanel(open) {
  panel.hidden = !open; motionTog.setAttribute('aria-pressed', String(open)); tableF = -1;
  layout();
}
motionTog.addEventListener('click', () => setPanel(panel.hidden));
$('motion-close').addEventListener('click', () => { setPanel(false); motionTog.focus(); });

// ghosts toggle
const ghostTog = $('ghosts-tog');
if (!GH) ghostTog.hidden = true;
function setGhosts(on) { state.ghosts = on; ghostTog.setAttribute('aria-pressed', String(on)); }
ghostTog.addEventListener('click', () => setGhosts(!state.ghosts));
setGhosts(true);
function setTrails(on) { state.trails = on; for (const t of [ballTrail, footTrail, bodyTrail]) if (t) t.visible = on; }

// colour mode
const modeBtns = [...document.querySelectorAll('#colours button')];
function setColour(m) {
  state.colour = m;
  for (const b of modeBtns) b.setAttribute('aria-pressed', String(b.dataset.mode === m));
  for (const li of document.querySelectorAll('.legend [data-for]')) li.hidden = li.dataset.for !== m;
  paintFootTrail();
  kickTag.style.display = 'none';
}
modeBtns.forEach(b => b.addEventListener('click', () => setColour(b.dataset.mode)));
$('ramp').style.background = `linear-gradient(to right, ${RAMP.filter((_, i) => i % 8 === 0).map(c => '#' + c.getHexString()).join(',')})`;
const kickTag = Object.assign(document.createElement('div'), { className: 'cam-label kick-label', textContent: 'Kicking leg' });
kickTag.style.display = 'none'; labelsEl.appendChild(kickTag);

// ---------------------------------------------------------------- layout
const intro = $('intro'), dock = $('dock');
function layout() {
  const W = window.innerWidth, H = window.innerHeight;
  renderer.setSize(W, H, false);
  camera.aspect = W / H;
  // shift the picture so the action sits in the part of the window not covered by panels
  const ir = intro.getBoundingClientRect(), dr = dock.getBoundingClientRect();
  let left = 0, right = W, top = 0, bottom = EMBED ? H : dr.top;
  if (!EMBED) { if (W > 720 && ir.bottom > H * 0.35) left = ir.right; else top = ir.bottom; }
  document.documentElement.style.setProperty('--panel-bottom', (H - dr.top + 10) + 'px');
  if (!panel.hidden && W > 720) right = Math.min(right, panel.getBoundingClientRect().left);
  if (EMBED) { left = W * pad.left; right = W * (1 - pad.right); top = H * pad.top; bottom = H * (1 - pad.bottom); }
  const cx = (left + right) / 2 - W / 2, cy = (top + bottom) / 2 - H / 2;
  const pull = EMBED ? 1 : 0.85;
  camera.setViewOffset(W, H, -cx * pull, -cy * pull, W, H);
  camera.updateProjectionMatrix();
  placeMarks();
}
window.addEventListener('resize', () => {
  layout();
  if (EMBED ? state.view !== 'custom' : state.view === 'free' && !state.userMoved) goView(state.view, true);
});

// ---------------------------------------------------------------- loop
const timer = new THREE.Timer();
const _v = new THREE.Vector3();
let lastF = -1, lastLabelUpdate = 0, readySent = false;
// slow motion eases in around take-off and contact; real time (1x) is left alone
function slowFactor(f) {
  if (state.speed >= 1) return 1;
  let bump = 0;
  for (const ev of [contactIdx, TO ? TO.f : null]) {
    if (ev == null) continue;
    const x = Math.min(1, Math.abs(f - ev) / 9);
    bump = Math.max(bump, 1 - x * x * (3 - 2 * x));
  }
  return 1 - 0.72 * bump;
}
let onScreen = true;
if (EMBED && 'IntersectionObserver' in window) new IntersectionObserver((es) => { onScreen = es[es.length - 1].isIntersecting; }, { threshold: 0 }).observe(stage);
function updateLaunch(f, dt, J) {
  const dist = (p) => camera.position.distanceTo(p);
  const kPx = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / window.innerHeight;
  const bp = TO ? bodyAt(f) : null;
  // body point
  bodyDot.visible = bodyDotHalo.visible = !!bp && !state.outside && (state.bodyA ?? 1) > 0.5;
  if (bp) {
    const r = Math.max(0.05, 5 * kPx * dist(bp));
    placeSphere(bodyDot, bp, r); placeSphere(bodyDotHalo, bp, r * 1.35);
  }
  bodyTrail?.update(f);
  // take-off ring: brightest around the moment he leaves the ground
  if (toSpot) {
    const near = Math.max(0, 1 - Math.abs(f - TO.f) / 9);
    toMat.opacity = 0.4 + 0.55 * near; toFill.opacity = 0.08 + 0.2 * near;
    const k = 1 + 0.35 * near * (0.5 + 0.5 * Math.sin(performance.now() / 260));
    toRing.scale.set(k, k, 1);
    if (!EMBED && toLabelEl) {
      const o = toLabelEl._s || (toLabelEl._s = {});
      project(toSpot, o);
      const show = o.vis && dist(toSpot) < 40;
      toLabelEl.style.display = show ? 'block' : 'none';
      if (show) { toLabelEl.style.left = '0'; toLabelEl.style.top = '0'; toLabelEl.style.transform = `translate(${o.x}px, ${o.y + 8}px) translate(-50%, 0)`; }
    }
  }
  // upward arrow while he pushes off
  let alpha = 0, len = 0;
  if (TO && bp && state.arrow) {
    const inn = clamp((f - (TO.f - 3)) / 3, 0, 1), out = clamp((TO.f + 16 - f) / 6, 0, 1);
    let up = hasBody ? seriesAt(BODY.up, f) : null;
    if (up == null) up = fin(TO.up_speed);
    alpha = inn * out;
    if (up != null && up > 0.3 && alpha > 0.01) len = clamp(up * 0.27, 0.2, 1.6);
    else alpha = 0;
    if (alpha > 0) { const kd = kPx * dist(bp); setArrow(len, alpha, kd); arrow.position.copy(bp); }
  }
  arrow.visible = alpha > 0.01 && (state.bodyA ?? 1) > 0.5;
  // ghosts: only while paused, fading in and out
  if (GH) {
    const target = state.ghosts && !state.playing && nearLaunch(state.f) ? 1 : 0;
    const step = dt / 0.35;
    state.ghostA += clamp(target - state.ghostA, -step, step);
    const on = state.ghostA > 0.01;
    GH.mat.opacity = 0.62 * state.ghostA;
    for (const m of GH.meshes) m.visible = on && !state.outside;
  }
}
function postFrame(ts) {
  if (!EMBED || window.parent === window || state.f === state.sentF || ts - state.sentAt < 100) return;
  state.sentF = state.f; state.sentAt = ts;
  const f = state.f, show = !data.sample || TEST_DATA;
  let motion = null, body = null;
  if (show) {
    motion = {};
    for (const n of SERIES) {
      const ok = n === 'ball' ? !!ballAt(f) : !!jointAt(n, f);
      motion[n] = ok ? { speed: seriesAt(MOT[n].spd, f), speed_sd: seriesAt(MOT[n].spdSd, f), accel: seriesAt(MOT[n].acc, f), accel_sd: seriesAt(MOT[n].accSd, f) } : null;
    }
    if (hasBody) body = { speed: seriesAt(BODY.spd, f), speed_sd: seriesAt(BODY.spdSd, f), up_speed: seriesAt(BODY.up, f), up_speed_sd: seriesAt(BODY.upSd, f), height: seriesAt(BODY.h, f), height_sd: seriesAt(BODY.hSd, f) };
  }
  try { window.parent.postMessage({ type: 'kick3d-frame', offset: offsetAt(f), motion, body }, '*'); } catch (e) { /* parent gone */ }
}
function frame(ts) {
  timer.update(ts);
  const dt = Math.min(timer.getDelta(), 0.1);
  if (!onScreen) return;
  if (state.playing && N > 1) {
    if (state.hold > 0) {
      state.hold -= dt;
      if (state.hold <= 0) { state.hold = 0; if (state.f >= N - 1) state.f = 0; }
    } else if (!state.seek) {
      state.f += dt * FPS * state.speed * slowFactor(state.f);
      if (state.f >= N - 1) { state.f = N - 1; state.hold = 1.2; }
    }
  }
  if (state.seek) {
    const sk = state.seek; sk.t = Math.min(1, sk.t + dt / sk.dur);
    state.f = sk.from + (sk.to - sk.from) * ease(sk.t);
    if (sk.t >= 1) { state.f = sk.to; state.seek = null; }
  }
  if (state.startHold > 0) {
    state.startHold -= dt;
    if (state.startHold <= 0) { if (Math.abs(state.f - contactIdx) < 1e-6) state.f = 0; setPlaying(true); }
  }

  if (state.f !== lastF || state.outside !== state.wasOutside) {
    state.wasOutside = state.outside;
    const b = state.outside ? null : ballAt(state.f);
    if (b) { ball.visible = true; ball.position.copy(b); ball.rotation.y = (state.f - contactIdx) * 0.35; } else ball.visible = false;
    ballTrail?.update(state.f); footTrail?.update(state.f);
    ring.material.opacity = Math.max(0, 1 - Math.abs(state.f - contactIdx) / 2.5) * 0.9;
    if (!EMBED) { /* the readout below is page chrome only */ }
    scrubber.value = String(state.f);
    scrubber.style.setProperty('--p', `${(N > 1 ? state.f / (N - 1) : 0) * 100}%`);
    const tt = timeText(state.f);
    $('readout').textContent = tt;
    scrubber.setAttribute('aria-valuetext', tt);
    lastF = state.f;
  }
  ring.quaternion.copy(camera.quaternion);

  // the free view follows the action over the whole range: him (and the ball while it is near him), or the ball alone
  // once his body is gone. Aim and distance only; the angle stays, and a drag ends all of it (userMoved).
  if (!EMBED && state.view === 'free' && !state.userMoved && !state.tween) {
    const fi = clamp(state.f, 0, N - 1), J0 = parsed[Math.round(fi)], bb = ballAt(fi);
    const pts = []; for (const j of Object.values(J0)) if (j) pts.push(j.p);
    const c = new THREE.Vector3();
    let rate = 4, aim = null;
    if (pts.length) {
      for (const p of pts) c.add(p); c.divideScalar(pts.length);
      if (!state.followBase) state.followBase = controls.target.clone().sub(c);   // the free view's aim, relative to him at the start
      if (bb && bb.distanceTo(c) < 2.5) pts.push(bb);
      aim = c.clone().add(state.followBase);
    } else if (bb) {
      pts.push(bb); c.copy(bb); rate = 9;
      aim = bb.clone().add(state.followBase || new THREE.Vector3());
    }
    if (aim) {
      const k = reduceMotion ? 1 : 1 - Math.exp(-dt * rate), d = aim.sub(controls.target).multiplyScalar(k);
      controls.target.add(d); camera.position.add(d);
      const off = camera.position.clone().sub(controls.target);
      if (!state.freeD0) state.freeD0 = off.length();
      let R = 0; for (const p of pts) R = Math.max(R, p.distanceTo(c));
      const want = Math.min(9, Math.max(state.freeD0, J0 && Object.values(J0).some(Boolean) ? 0 : 9, (R + 0.4) / (Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.85)));
      const len = THREE.MathUtils.lerp(off.length(), want, reduceMotion ? 1 : 1 - Math.exp(-dt * 3));
      camera.position.copy(controls.target).add(off.setLength(len));
      if (state.driftBase) state.driftBase.off.setLength(len);
    }
  }
  if (!EMBED && !reduceMotion && state.view === 'free' && !state.userMoved && !state.tween) {
    if (!state.driftBase) state.driftBase = { off: camera.position.clone().sub(controls.target) };
    state.driftT += dt;
    const a = Math.sin(state.driftT * 0.16) * 0.2;
    _v.copy(state.driftBase.off).applyAxisAngle(new THREE.Vector3(0, 0, 1), a);
    camera.position.copy(controls.target).add(_v);
  }

  if (state.view === 'auto' && !state.tween) stepAuto(dt); else if (state.tween) stepTween(dt); else controls.update();
  camera.updateMatrixWorld();
  // thin the haze when the camera is far away, so long views stay readable
  scene.fog.density = 0.0042 * THREE.MathUtils.clamp(40 / camera.position.distanceTo(focus), 0.12, 1);

  // skeleton (every frame: the minimum on-screen size follows the camera)
  const J = updateFigure(state.f);
  // body figures only where there are body frames; fade over the last few frames at each end, never freeze a pose
  const bodyA = state.outside || !BODY_F ? 0 : clamp((Math.min(state.f - BODY_F[0], BODY_F[1] - state.f) + 1) / 4, 0, 1);
  figure.visible = bodyA > 0.01;
  if (bodyA !== state.bodyA) {
    state.bodyA = bodyA;
    const fade = bodyA < 0.999;
    for (const m of [boneMat, boneHaloMat, ...Object.values(jointObjs).flatMap(o => [o.mat, o.haloMat])]) {
      if (m.transparent !== fade) { m.transparent = fade; m.needsUpdate = true; }
      m.opacity = bodyA; m.depthWrite = !fade;
    }
  }
  const W0 = window.innerWidth;
  for (const n of JOINTS) {
    const t = JT[n], j = J[n];
    if (!j) { scr[n] = null; if (!t.btn.hidden) t.btn.hidden = true; continue; }
    const o = scr[n] || (scr[n] = {});
    project(j.p, o); o.est = j.est;
    if (t.btn.hidden) t.btn.hidden = false;
    t.btn.style.transform = `translate(${o.x - 15}px, ${o.y - 15}px)`;
    if (t.est !== j.est) { t.est = j.est; t.btn.setAttribute('aria-label', `${NAMES[n]}, ${j.est ? 'estimated' : 'seen'}`); }
  }
  const bp = ballAt(state.f);
  if (bp) project(bp, scr.ball || (scr.ball = {})); else scr.ball = null;
  ballHalo.visible = !!bp && hl === 'ball'; if (bp) ballHalo.position.copy(bp);
  // one joint is the tab stop; keep it on a joint that is drawn
  if (JT[rove].btn.hidden) rove = JOINTS.find(n => !JT[n].btn.hidden) || rove;
  for (const n of JOINTS) JT[n].btn.tabIndex = n === rove && !EMBED ? 0 : -1;
  // tooltip
  const hs = hl && scr[hl];
  if (hs && hs.vis) {
    const txt = hl === 'ball' ? 'Ball' : `${NAMES[hl]} \u00b7 ${hs.est ? 'estimated' : 'seen'}`;
    if (tip.textContent !== txt) tip.textContent = txt;
    tip.hidden = false;
    tip.style.transform = `translate(${clamp(hs.x, 70, W0 - 70)}px, ${hs.y}px) translate(-50%, calc(-100% - 16px))`;
  } else tip.hidden = true;
  // kicking-leg tag in speed mode
  const kk = scr.kick_knee, kh = scr.kick_hip, kt = scr.kick_toe || scr.kick_ank, hd = scr.head || scr.trail_hip;
  if (state.colour === 'speed' && kk && kk.vis && kh && kt && nearLaunch(state.f, 4) && camera.position.distanceTo(focus) < 30) {
    // beside the leg: step out from the thigh-to-foot line, on the side away from the rest of the body
    let dx = kt.x - kh.x, dy = kt.y - kh.y; const L = Math.hypot(dx, dy) || 1; dx /= L; dy /= L;
    let nx = -dy, ny = dx;
    if (hd && (hd.x - kk.x) * nx + (hd.y - kk.y) * ny > 0) { nx = -nx; ny = -ny; }
    const w = kickTag.offsetWidth || 90, h = kickTag.offsetHeight || 24;
    const gap = 14 + Math.abs(nx) * w / 2 + Math.abs(ny) * h / 2;
    kickTag.style.display = 'block'; kickTag.style.left = '0'; kickTag.style.top = '0';
    kickTag.style.transform = `translate(${kk.x + nx * gap}px, ${kk.y + ny * gap}px) translate(-50%, -50%)`;
  } else kickTag.style.display = 'none';
  // table: about ten times a second while playing, at once when paused or scrubbed
  if (!panel.hidden && (tableF !== state.f) && (!state.playing || ts - tableTs >= 100)) {
    updateTable(state.f, J, !!bp); tableF = state.f; tableTs = ts;
  }

  if (markers.visible) {
    const W = window.innerWidth, H = window.innerHeight;
    for (const c of [...cams, kickLabel]) {
      _v.copy(c.pos).add(new THREE.Vector3(0, 0, 1.2)).project(camera);
      const vis = _v.z < 1 && Math.abs(_v.x) < 1.1 && Math.abs(_v.y) < 1.1 && camera.position.distanceTo(c.pos) > 3;
      c.labelEl.style.display = vis ? 'block' : 'none';
      if (vis) c.labelEl.style.transform = `translate(${(_v.x + 1) / 2 * W}px, ${(1 - _v.y) / 2 * H}px) translate(-50%, -130%)`;
      c.labelEl.style.left = '0'; c.labelEl.style.top = '0';
    }
  }
  updateLaunch(state.f, dt, J);
  renderer.render(scene, camera);
  if (!readySent && EMBED && window.parent !== window) {
    readySent = true;
    try { window.parent.postMessage({ type: 'kick3d-ready', offsets: { first: frames[0].offset, last: frames[N - 1].offset, contact: frames[contactIdx].offset, takeoff: TO ? TO.offset : null, commit: CS ? CS.offset : null }, sample: !!data.sample }, '*'); } catch (e) { /* no parent */ }
  }
  postFrame(ts);

}

// ---------------------------------------------------------------- embed: messages from the page around us
function applyInteractive(on) {
  state.interactive = on;
  stage.style.pointerEvents = on ? '' : 'none';
  if (!state.tween) controls.enabled = on;
}
window.addEventListener('message', (e) => {
  if (!EMBED || window.parent === window || e.source !== window.parent) return;
  const m = e.data;
  if (!m || typeof m !== 'object' || m.type !== 'kick3d') return;
  const bool = (k) => typeof m[k] === 'boolean';
  if (m.colour === 'speed' || m.colour === 'legs') setColour(m.colour);
  if (bool('ghosts') && GH) setGhosts(m.ghosts);
  if (bool('trails')) setTrails(m.trails);
  if (bool('arrow')) state.arrow = m.arrow;
  if (bool('labels')) setLabels(m.labels);
  if (bool('cameras') && cams.length) { markers.visible = m.cameras; camToggle.setAttribute('aria-pressed', String(m.cameras)); if (!m.cameras) for (const c of [...cams, kickLabel]) c.labelEl.style.display = 'none'; }
  if ('highlight' in m && (m.highlight === null || JOINTS.includes(m.highlight) || m.highlight === 'ball')) setHl('pin', m.highlight);
  if (bool('interactive')) applyInteractive(m.interactive);
  if (Number.isFinite(m.rate) && m.rate > 0) setSpeed(clamp(m.rate, 0.02, 8));
  if (m.pad && typeof m.pad === 'object') {
    for (const k of Object.keys(pad)) pad[k] = Number.isFinite(m.pad[k]) ? clamp(m.pad[k], 0, 0.7) : 0;
    layout(); if (typeof m.view !== 'string' && state.view !== 'custom') goView(state.view, true);
  }
  if (typeof m.view === 'string') {
    if (m.view === 'auto') { state.tween = null; markView('auto'); state.view = 'auto'; state.autoSnap = m.instant === true; }
    else if (['free', 'overview'].includes(m.view) || (m.view === 'launch' && TO)) goView(m.view);
    else { const i = cams.findIndex(c => c.name === m.view); if (i >= 0) goView('cam:' + i); }
  }
  if (bool('play')) { if (m.play && state.f >= N - 1) state.f = 0; setPlaying(m.play); }
  const to = fOfOffset(clamp(Number(m.offset), frames[0].offset, frames[N - 1].offset));
  if (Number.isFinite(m.offset)) {
    // outside the data nothing is drawn but the pitch; the automatic camera still follows the moment
    state.raw = m.offset;
    state.outside = m.offset < frames[0].offset - 0.01 || m.offset > frames[N - 1].offset + 0.01;
  }
  if (Number.isFinite(m.offset) && to != null) {
    if (m.play !== true) setPlaying(false);
    if (m.instant === true || !onScreen || reduceMotion || Math.abs(to - state.f) < 0.01) { state.seek = null; state.f = to; }
    else state.seek = { from: state.f, to, t: 0, dur: 0.45 };
  }
});

// ---------------------------------------------------------------- start
setColour('speed');
setLabels(false);
setPanel(window.innerWidth >= 1200);
layout();
setSpeed(0.25);
setPlaying(false);
goView('free', true);
if (!reduceMotion && N > 1 && !EMBED) state.startHold = 1.4;   // show the contact pose, then play
renderer.setAnimationLoop(frame);
if (EMBED) {
  const tag = $('embed-tag');
  tag.textContent = data.sample ? (TEST_DATA ? 'Placeholder motion \u00b7 test data' : 'Placeholder motion') : 'Approximate reconstruction';
  applyInteractive(false); state.startHold = 0;
}
window.__scene = { state, scene, camera, controls, renderer, goView, setMarkers, cams, data, frame, autoShot, ballAtOffset, fitPts };
