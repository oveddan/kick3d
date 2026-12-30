// Ronaldo's overhead kick. World axes: x into the pitch, y along the goal line, z up, metres, origin mid goal line.
// Pitch, goal and light are copied from scene/app.js (the Pulisic viewer).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const S = window.SEQ, T = S.t, N = T.length, $ = (id) => document.getElementById(id);
const clamp = THREE.MathUtils.clamp, small = Math.min(innerWidth, innerHeight) < 600;
const P = S.xyz.map(f => f.map(p => new THREE.Vector3(...p))), BALL = S.ball.map(p => new THREE.Vector3(...p));
const J = Object.fromEntries(S.joints.map((n, i) => [n, i]));
const focus = new THREE.Vector3(11.3, -2.2, 1.1);
const stage = $('stage');
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.toneMappingExposure = 1.0;
stage.appendChild(renderer.domElement);
renderer.domElement.setAttribute('tabindex', '0');
renderer.domElement.setAttribute('role', 'img');
renderer.domElement.setAttribute('aria-label', 'Interactive 3D view of the overhead kick');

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
const BONES = [['neck', 'left_shoulder'], ['neck', 'right_shoulder'], ['left_shoulder', 'left_elbow'], ['left_elbow', 'left_wrist'], ['right_shoulder', 'right_elbow'], ['right_elbow', 'right_wrist'],
  ['neck', 'head'], ['left_shoulder', 'right_shoulder'], ['left_shoulder', 'left_hip'], ['right_shoulder', 'right_hip'], ['left_hip', 'right_hip'], ['left_hip', 'left_knee'], ['left_knee', 'left_ankle'], ['left_ankle', 'left_toe'],
  ['right_hip', 'right_knee'], ['right_knee', 'right_ankle'], ['right_ankle', 'right_toe']];
const LEG = /hip|knee|ankle|toe/, COL = { right: '#d9482b', left: '#7b4bc4', body: '#1d2b4f' }, PALE = new THREE.Color('#d9d4c8');
const colourOf = (n) => new THREE.Color(LEG.test(n) ? (n.startsWith('right') ? COL.right : COL.left) : COL.body);
const mat = (c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.55 });
const dots = S.joints.map(n => { const m = new THREE.Mesh(new THREE.SphereGeometry(n === 'head' ? 0.105 : 0.042, 24, 16), mat(colourOf(n))); m.castShadow = true; scene.add(m); return m; });
const sticks = BONES.map(([a, b]) => { const g = new THREE.CylinderGeometry(0.026, 0.026, 1, 14); g.rotateX(Math.PI / 2); const m = new THREE.Mesh(g, mat(a === 'left_hip' && b === 'right_hip' ? COL.body : colourOf(b === 'left_hip' || b === 'right_hip' ? 'neck' : b))); m.castShadow = true; m.userData.base = m.material.color.clone(); scene.add(m); return m; });
const ball = new THREE.Mesh(new THREE.SphereGeometry(0.11, 32, 20), mat('#ffffff')); ball.castShadow = true; scene.add(ball);
const line = (pts, c, o = 1) => { const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: o })); scene.add(l); return l; };
line(BALL, '#ffffff', 0.9);
const footTrail = line(P.map(p => p[J.right_toe]), COL.right, 0.55);

// ---------------------------------------------------------------- charts
function chart(id, series, unit) {
  const W = 300, H = 74, top = Math.max(...series.flatMap(s => s.v)) * 1.08, x = (i) => i / (N - 1) * W, y = (v) => H - v / top * (H - 4);
  const zero = -T[0] / (T[N - 1] - T[0]) * W;
  $(id).innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true"><line x1="0" x2="${W}" y1="${H - .5}" y2="${H - .5}" stroke="#cfc8b8"/><line x1="${zero}" x2="${zero}" y1="0" y2="${H}" stroke="#a59e8e" stroke-dasharray="3 3"/>`
    + series.map(s => `<polyline fill="none" stroke="${s.c}" stroke-width="2" vector-effect="non-scaling-stroke" points="${s.v.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ')}"/>`).join('') + `<line class="cur" y1="0" y2="${H}" stroke="#17203a" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>`;
  const cur = $(id).querySelector('.cur');
  return (f) => { cur.setAttribute('x1', x(f)); cur.setAttribute('x2', x(f)); };
}
const c1 = chart('hipchart', [{ v: S.hip, c: COL.body }]), c2 = chart('footchart', [{ v: S.toe_speed, c: '#e5a08f' }, { v: S.ankle_speed, c: COL.right }]);
S.notes.forEach(n => { const li = document.createElement('li'); li.textContent = n; $('notes').append(li); });

// ---------------------------------------------------------------- time
let f = 0, playing = !matchMedia('(prefers-reduced-motion: reduce)').matches, rate = 0.1, last = 0;
const at = (a, x) => { const i = clamp(Math.floor(x), 0, N - 2); return a[i] + (a[i + 1] - a[i]) * (x - i); };
const Z = new THREE.Vector3(0, 0, 1), now = S.joints.map(() => new THREE.Vector3());
function draw() {
  const i = clamp(Math.floor(f), 0, N - 2), a = f - i, near = Math.round(f);
  now.forEach((v, j) => { v.lerpVectors(P[i][j], P[i + 1][j], a); dots[j].position.copy(v); dots[j].material.color.copy(S.n[near][j] < 2 ? PALE : colourOf(S.joints[j])); });
  BONES.forEach(([p, q], k) => { const A = now[J[p]], B = now[J[q]], m = sticks[k], d = B.clone().sub(A), L = d.length(); m.position.copy(A).add(B).multiplyScalar(.5); m.scale.set(1, 1, L); m.quaternion.setFromUnitVectors(Z, d.divideScalar(L)); m.material.color.copy(S.n[near][J[p]] < 2 || S.n[near][J[q]] < 2 ? PALE : m.userData.base); });
  ball.position.lerpVectors(BALL[i], BALL[i + 1], a); footTrail.geometry.setDrawRange(0, near + 1);
  const t = at(T, f); $('scrubber').value = f; $('scrubber').setAttribute('aria-valuetext', `${Math.round(t * 1000)} milliseconds from contact`);
  $('time').textContent = `${t < 0 ? '−' : '+'}${Math.abs(t).toFixed(2)} s`; $('hipv').textContent = `${at(S.hip, f).toFixed(2)} m`; $('footv').textContent = `${at(S.ankle_speed, f).toFixed(1)} / ${at(S.toe_speed, f).toFixed(1)} m/s`; c1(f); c2(f);
}
const setPlay = (on) => { playing = on; $('play').textContent = on ? 'Pause' : 'Play'; };
$('scrubber').max = N - 1; $('scrubber').oninput = (e) => { setPlay(false); f = +e.target.value; draw(); };
$('play').onclick = () => setPlay(!playing);
$('contact').onclick = () => { setPlay(false); f = T.reduce((b, t, i) => Math.abs(t) < Math.abs(T[b]) ? i : b, 0); draw(); };
document.querySelectorAll('[data-rate]').forEach(b => b.onclick = () => { rate = +b.dataset.rate; document.querySelectorAll('[data-rate]').forEach(q => q.setAttribute('aria-pressed', q === b)); });
addEventListener('keydown', (e) => { if (e.target.closest('button,input')) return; if (e.key === ' ') { e.preventDefault(); setPlay(!playing); } const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { setPlay(false); f = clamp(Math.round(f) + d, 0, N - 1); draw(); } });

// ---------------------------------------------------------------- cameras
const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true; controls.maxPolarAngle = Math.PI / 2 - 0.01; controls.minDistance = 1.5; controls.maxDistance = 120;
const dir = (s, d) => { const c = new THREE.Vector3(...S.cams[s]).sub(focus).normalize().multiplyScalar(d); const p = focus.clone().add(c); p.z = Math.max(p.z, 0.5); return p; };
const VIEWS = { 'Side': () => focus.clone().add(new THREE.Vector3(1.5, -9, 1.2)), 'Main camera side': () => dir('live', 10), 'Slow-motion side': () => dir('side_slow', 10), 'Behind goal': () => new THREE.Vector3(-7, -1, 4), 'Wide': () => new THREE.Vector3(30, -20, 12), 'Above': () => focus.clone().add(new THREE.Vector3(0.01, 0, 11)) };
const go = (n) => { controls.target.copy(focus); camera.position.copy(VIEWS[n]()); controls.update(); document.querySelectorAll('#views button').forEach(b => b.setAttribute('aria-pressed', b.textContent === n)); };
for (const n of Object.keys(VIEWS)) { const b = document.createElement('button'); b.textContent = n; b.onclick = () => go(n); $('views').append(b); }
function size() { const w = innerWidth, h = innerHeight; renderer.setSize(w, h); camera.aspect = w / h; camera.fov = w < h ? 52 : 34; camera.setViewOffset(w, h, w > 900 ? w * 0.1 : 0, h * 0.06, w, h); camera.updateProjectionMatrix(); }
addEventListener('resize', size); size(); go('Side'); setPlay(playing); if (!playing) f = 46; draw();
renderer.setAnimationLoop((ms) => { const dt = Math.min((ms - last) / 1000, .1); last = ms; if (playing) { f += dt * rate / (T[1] - T[0]); if (f > N - 1) f = 0; draw(); } controls.update(); renderer.render(scene, camera); });
