// One 3D view. The page makes one per clip. World axes: x into the pitch, y along the goal line, z up, metres,
// origin at the middle of the goal line. Pitch, goal, light and ball are copied from v1/scene/app.js.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BONES } from './motion.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const BALL_R = 0.11, FOV = 32, PALE = new THREE.Color('#f4f1ea'), WRONG = new THREE.Color('#c4122f');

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

// stage: element to fill. focus: [x, y, z] the view turns around. joints: names, in the order of the poses.
export function createViewer(stage, { focus: focusXYZ, joints, pitch, label }) {
const PITCH_L = pitch.length, PITCH_W = pitch.width;
const focus = new THREE.Vector3(...focusXYZ);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.toneMapping = THREE.NeutralToneMapping;
stage.prepend(renderer.domElement);
renderer.domElement.setAttribute('role', 'img');
renderer.domElement.setAttribute('aria-label', label);

const SKY = new THREE.Color('#e4e0d5');
const scene = new THREE.Scene();
scene.background = SKY;
scene.fog = new THREE.FogExp2(SKY, 0.0042);
const camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 1500);

scene.add(new THREE.HemisphereLight('#fbf8f0', '#5f7350', 1.55));
const sun = new THREE.DirectionalLight('#fff3df', 2.5);
sun.position.copy(focus).add(new THREE.Vector3(-9, -12, 20));
sun.target.position.copy(focus).setZ(0);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -13, right: 13, top: 13, bottom: -13, near: 1, far: 70 });
sun.shadow.radius = 5; sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.02;
scene.add(sun, sun.target);

// ---------------------------------------------------------------- pitch and goals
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


// ---------------------------------------------------------------- bodies
const J = Object.fromEntries(joints.map((n, i) => [n, i]));
const bones = BONES.map(([a, b]) => [J[a], J[b], /^right_(knee|ankle|toe)$/.test(b)]);   // both men kick with the right leg
const FOOT = new Set([J.right_ankle, J.right_toe]);
// L and R beside the toes and wrists: always on top, always the same size on screen
const letters = Object.fromEntries(['L', 'R'].map((text) => {
  const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d');
  g.font = 'bold 46px system-ui, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.lineJoin = 'round';
  g.lineWidth = 11; g.strokeStyle = '#17203a'; g.strokeText(text, 32, 34); g.fillStyle = '#fff'; g.fillText(text, 32, 34);
  const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace;
  return [text, new THREE.SpriteMaterial({ map, sizeAttenuation: false, depthTest: false, fog: false, toneMapped: false })];
}));
const labels = [];
const sphere = new THREE.SphereGeometry(1, 20, 14);
const cyl = new THREE.CylinderGeometry(1, 1, 1, 12); cyl.translate(0, 0.5, 0);
const up = new THREE.Vector3(0, 1, 0), v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), d = new THREE.Vector3();

function addBody(hex) {
  const colour = new THREE.Color(hex), group = new THREE.Group();
  const mesh = (geo) => { const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: colour, roughness: 0.55 })); m.castShadow = true; group.add(m); return m; };
  const dots = joints.map((n) => { const m = mesh(sphere); m.scale.setScalar(n === 'head' ? 0.09 : 0.036); return m; });
  const sticks = bones.map(() => mesh(cyl));
  scene.add(group);
  const tags = joints.map((n) => {
    if (!/_(toe|wrist)$/.test(n)) return null;
    const s = new THREE.Sprite(letters[n.startsWith('left') ? 'L' : 'R']); s.center.set(-0.15, 0.2); s.renderOrder = 5; s.visible = false; group.add(s); labels.push(s); return s;
  });
  return {
    label(which) { tags.forEach((s, j) => { if (s) s.visible = which.includes(j); }); dirty = true; },   // joint numbers to put a letter beside
    // pose: list of [x, y, z] or null to hide. pale: 1 per joint that is a guess. footWrong: paint the kicking foot red.
    set(pose, pale = null, footWrong = false) {
      group.visible = !!pose; dirty = true;
      if (!pose) return;
      const paint = (m, isPale, isWrong) => { m.color.copy(isWrong ? WRONG : colour); if (isPale) m.color.lerp(PALE, 0.55); };
      tags.forEach((s, j) => s?.position.set(...pose[j]));
      dots.forEach((m, j) => { m.position.set(...pose[j]); paint(m.material, pale?.[j], footWrong && FOOT.has(j)); });
      sticks.forEach((m, k) => {
        const [a, b, kicking] = bones[k];
        v1.set(...pose[a]); v2.set(...pose[b]); d.subVectors(v2, v1);
        const len = Math.max(d.length(), 1e-4), r = kicking ? 0.03 : 0.018;
        m.position.copy(v1); m.scale.set(r, len, r); m.quaternion.setFromUnitVectors(up, d.divideScalar(len));
        paint(m.material, pale?.[a] || pale?.[b], footWrong && FOOT.has(b));
      });
    },
  };
}

// ---------------------------------------------------------------- ball
const ball = new THREE.Mesh(new THREE.SphereGeometry(BALL_R, 40, 28), new THREE.MeshStandardMaterial({ map: ballTexture(), roughness: 0.45 }));
ball.castShadow = true; ball.visible = false; scene.add(ball);
function addBallPath(points) {
  const geo = new THREE.TubeGeometry(new Polyline(points.map((p) => new THREE.Vector3(...p))), (points.length - 1) * 3, 0.018, 8, false);
  const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.6, depthWrite: false }));
  m.renderOrder = 1; scene.add(m); return m;
}

// ---------------------------------------------------------------- views
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.dampingFactor = 0.08;
controls.minDistance = 1.2; controls.maxDistance = 450; controls.maxPolarAngle = Math.PI / 2 - 0.015;
controls.enableZoom = false;   // the page scrolls with the wheel; the view zooms after a click on it
renderer.domElement.addEventListener('pointerdown', () => { controls.enableZoom = true; });
renderer.domElement.addEventListener('pointerleave', (e) => { if (!e.buttons) controls.enableZoom = false; });
let dirty = true, visible = true;
controls.addEventListener('change', () => { dirty = true; });
// from: camera position. half: metres to show above and below the target.
function look(from, target = focusXYZ, half = null) {
  controls.target.set(...target); camera.position.set(...from);
  camera.fov = half ? THREE.MathUtils.radToDeg(2 * Math.atan(half / camera.position.distanceTo(controls.target))) : FOV;
  camera.updateProjectionMatrix(); controls.update(); sizeLabels(); dirty = true;
}
function sizeLabels() { const s = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 22 / (stage.clientHeight || 500); labels.forEach((l) => l.scale.set(s, s, 1)); }   // 22 px
function size() {
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); sizeLabels(); dirty = true;
}
new ResizeObserver(size).observe(stage); size();
new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; }).observe(stage);

return {
  addBody, addBallPath, look,
  setBall(p) { ball.visible = !!p; if (p) ball.position.set(...p); dirty = true; },
  render() { controls.update(); if (dirty && visible) { dirty = false; renderer.render(scene, camera); } },
};
}
