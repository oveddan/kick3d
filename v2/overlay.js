// The video panel: the real picture for the current time, with the 3D bodies drawn over it through that picture's own camera.
import { BONES, project, depthOf, jointName, endJoints, toleranceMs, pictureAt, offsetText, cropAround, toCanvas, inJpeg, cachePlan, placeLetters } from './motion.js';

const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const ZOOM_M = 3.4;           // metres shown from top to bottom when zoomed in, so he keeps one size when the TV camera zooms
const AHEAD = 24, BEHIND = 8, KEEP = 72;   // pictures loaded early on each side, and pictures kept
const AT_ONCE = 5, RETRY_MS = 1000;        // early loads at one time; how soon a failed picture may be asked for again
const WRONG = '#c4122f', DARK = 'rgba(12, 16, 28, .8)';
const HOW = 'No video pictures here. To make them, run python3 v2/make_overlay_data.py (it needs the videos on this machine, and OpenCV).';
const VERDICT = { weak: 'camera weak', fail: 'camera weak (failed its check)', unchecked: 'camera not checked' };

function pale(hex) {   // the same wash as in the 3D view
  const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)), w = [244, 241, 234];
  return `rgb(${c.map((v, k) => Math.round(v + (w[k] - v) * 0.55)).join()})`;
}

// views: overlay.json for this clip, or null. angles: {view: {name, note, badge}}. badge, warn: for every angle of the clip. track: the body the zoom follows.
// bodiesAt(t): [{name, pose, colour, pale, footWrong, letters}] to draw; letters: write L and R. perSecond: time units in one real second.
// describe(body, joint number, t): lines for the box shown when the pointer is on a joint.
export function createVideoPanel(root, { clip, views, angles, start, joints, track, bodiesAt, describe, perSecond, badge = '', warn = '' }) {
  if (!views) { root.append(el('p', { className: 'video-missing', textContent: HOW })); return { show() {}, ready: () => true }; }
  const J = Object.fromEntries(joints.map((n, i) => [n, i]));
  const bones = BONES.map(([a, b]) => [J[a], J[b], /^right_(knee|ankle|toe)$/.test(b)]);
  const foot = new Set([J.right_ankle, J.right_toe]), ends = endJoints(joints);

  const canvas = el('canvas'), g = canvas.getContext('2d'); canvas.setAttribute('role', 'img');
  const used = el('span', { className: 'badge' }), flag = el('span', { className: 'flag', hidden: true }), mark = el('span', { className: 'loading', hidden: true }), empty = el('p', { className: 'empty', hidden: true }), tip = el('div', { className: 'joint', hidden: true });
  const screen = el('div', { className: 'screen' }, canvas, el('div', { className: 'badges' }, used, flag), empty, mark, tip);
  const select = el('select', { ariaLabel: 'Angle' }, ...Object.entries(angles).filter(([v]) => views[v]).map(([v, a]) => el('option', { value: v, textContent: a.name })));
  const check = (text) => { const c = el('input', { type: 'checkbox', checked: true }); c.onchange = repaint; return [c, el('label', {}, c, text)]; };
  const [skeleton, skeletonLabel] = check('Show skeleton'), [zoom, zoomLabel] = check('Zoom in on him');
  const status = el('p', { className: 'small status' }), note = el('p', { className: 'small' });
  root.append(screen, el('div', { className: 'bar' }, el('label', { className: 'group angle' }, 'Angle ', select), skeletonLabel, zoomLabel), status, note);

  let view = null, V = null, tolerance = 0, now = 0, want = -1, spots = [], pointer = null;   // spots: every drawn joint, in page pixels
  let shown = null, bare = false;   // shown: {i, img, url}, the picture on the canvas; bare: drawn without its skeleton, because another one is wanted
  let next = '', loadedOne = false;   // next: the picture playback waits for
  const cache = new Map();   // address -> {img, state, failed}, newest last
  const address = (i) => `frames/${clip}/${view}/${V.frame[i]}.jpg`;
  function picture(i, urgent = true) {
    const url = address(i); let p = cache.get(url);
    if (p?.state === 'missing' && urgent && performance.now() - p.failed > RETRY_MS) { cache.delete(url); p = null; }
    if (p) { cache.delete(url); cache.set(url, p); return p; }
    p = { img: new Image(), state: 'loading', failed: 0 }; cache.set(url, p);
    const done = (state) => { p.state = state; if (state === 'ready') loadedOne = true; else p.failed = performance.now(); if (want >= 0 && url === address(want)) settle(); else preload(); };
    p.img.onerror = () => done('missing'); p.img.onload = () => done('ready'); p.img.fetchPriority = urgent ? 'high' : 'low'; p.img.src = url;
    return p;
  }
  // stop loads nobody wants any more, and let go of the oldest pictures; never the one on the canvas or a wanted one
  function tidy() {
    const near = new Set(); if (want >= 0) for (let i = Math.max(0, want - BEHIND); i <= Math.min(V.t.length - 1, want + AHEAD); i++) near.add(address(i));
    const pinned = new Set([shown?.url, want >= 0 ? address(want) : '', next]);
    const { cancel, drop } = cachePlan([...cache].map(([key, p]) => ({ key, state: p.state })), { pinned, near, keep: KEEP });
    for (const url of cancel) { const { img } = cache.get(url); img.onload = img.onerror = null; img.src = ''; }
    for (const url of [...cancel, ...drop]) cache.delete(url);
  }
  // the pictures around the wanted one, a few at a time, and only once that one is here
  function preload() {
    if (want < 0 || !loadedOne || cache.get(address(want))?.state === 'loading') return;
    let busy = 0; for (const p of cache.values()) busy += p.state === 'loading';
    for (let k = 1; k <= AHEAD + BEHIND && busy < AT_ONCE; k++) {
      const i = k <= AHEAD ? want + k : want + AHEAD - k;
      if (i >= 0 && i < V.t.length && !cache.has(address(i))) { picture(i, false); busy++; }
    }
    tidy();
  }

  function choose(name) {
    view = name; V = views[name]; tolerance = toleranceMs(V.t, perSecond); want = -1; next = ''; used.textContent = angles[name].badge || badge; used.hidden = !used.textContent; note.textContent = angles[name].note;
    canvas.setAttribute('aria-label', `Video picture: ${angles[name].name}, with the 3D body drawn over it`);
  }

  function waiting(text) { mark.hidden = !text; mark.textContent = text; screen.classList.toggle('waiting', !!text); }
  function blank(text) {
    shown = null; g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, canvas.width, canvas.height);
    empty.textContent = text; empty.hidden = !text; flag.hidden = true; waiting(''); spots = []; point();
  }

  // Draws picture i with the bodies of its own time. without: leave the skeleton out, because the page has moved on to another picture.
  function paint(i, img, without = false) {
    shown = { i, img, url: address(i) }; bare = without; empty.hidden = true;
    const t = V.t[i], cam = V.camera[i], cw = canvas.width, ch = canvas.height, dpr = cw / (canvas.clientWidth || cw);
    const at = zoom.checked && track(t), mid = at ? at.map((p) => project(cam, p, V.size)).filter(Boolean) : [];
    const mean = (k) => mid.reduce((s, q) => s + q[k], 0) / mid.length;
    const crop = mid.length ? cropAround(V.size, [mean(0), mean(1)], ZOOM_M * cam[12] / Math.max(0.1, depthOf(cam, at[J.right_hip]))) : cropAround(V.size);
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.drawImage(img, ...inJpeg(crop, img.naturalWidth, V.size[0]), 0, 0, cw, ch);
    flag.textContent = [VERDICT[V.verdict[i]], warn].filter(Boolean).join('; '); flag.hidden = without || !flag.textContent;
    spots = [];
    if (without || !skeleton.checked) { point(); return; }
    g.lineCap = 'round';
    for (const b of bodiesAt(t)) {
      if (!b.pose) continue;
      const q = b.pose.map((p) => { const u = project(cam, p, V.size); return u && toCanvas(crop, cw, u); });
      const colour = (j, k = j) => b.footWrong && foot.has(k) ? WRONG : b.pale?.[j] || b.pale?.[k] ? pale(b.colour) : b.colour;
      const line = ([a, c, kicking], extra, style) => {
        if (!q[a] || !q[c]) return;
        g.beginPath(); g.moveTo(...q[a]); g.lineTo(...q[c]); g.lineWidth = ((kicking ? 4.5 : 2.5) + extra) * dpr; g.strokeStyle = style; g.stroke();
      };
      const dot = (j, extra, style) => { if (q[j]) { g.beginPath(); g.arc(...q[j], ((j === J.head ? 5 : 3) + extra) * dpr, 0, 7); g.fillStyle = style; g.fill(); } };
      bones.forEach((n) => line(n, 2, DARK)); q.forEach((_, j) => dot(j, 1, DARK));
      bones.forEach((n) => line(n, 0, colour(n[0], n[1]))); q.forEach((_, j) => dot(j, 0, colour(j)));
      q.forEach((p, j) => { if (p) spots.push({ b, j, t, x: p[0] / dpr, y: p[1] / dpr }); });
    }
    g.font = `bold ${14 * dpr}px system-ui, sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.lineJoin = 'round'; g.lineWidth = 3.5 * dpr; g.strokeStyle = '#17203a'; g.fillStyle = '#fff';
    const inside = (s) => s.x >= 0 && s.y >= 0 && s.x <= cw / dpr && s.y <= ch / dpr;
    const letters = spots.filter((s) => s.b.letters && ends.includes(s.j) && inside(s)).map(({ b, j, x, y }) => ({ body: b.name, joint: j, letter: joints[j].startsWith('left') ? 'L' : 'R', x, y }));
    for (const { letter, lx, ly } of placeLetters(letters)) { g.strokeText(letter, lx * dpr, ly * dpr); g.fillText(letter, lx * dpr, ly * dpr); }
    point();
  }

  // the box for the joint under the pointer; checked again after every picture, because the joints move
  function point() {
    let hit = null, best = 14;
    if (pointer) for (const s of spots) { const d = Math.hypot(s.x - pointer[0], s.y - pointer[1]); if (d < best) { best = d; hit = s; } }
    tip.hidden = !hit; canvas.style.cursor = hit ? 'pointer' : ''; if (!hit) return;
    tip.replaceChildren(el('b', { textContent: jointName(joints[hit.j]) + (hit.b.name ? `, ${hit.b.name}` : '') }), ...describe(hit.b, hit.j, hit.t).map((text) => el('span', { textContent: text })));
    const W = canvas.clientWidth, H = canvas.clientHeight, w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = `${Math.max(4, Math.min(W - w - 4, hit.x + 16 + w > W ? hit.x - 16 - w : hit.x + 16))}px`; tip.style.top = `${Math.max(4, Math.min(H - h - 4, hit.y + 12))}px`;
  }
  canvas.onpointermove = canvas.onpointerdown = (e) => { const r = canvas.getBoundingClientRect(); pointer = [e.clientX - r.left, e.clientY - r.top]; point(); };
  canvas.onpointerleave = (e) => { if (e.pointerType !== 'touch') { pointer = null; point(); } };   // after a tap the box stays

  function repaint() { if (shown) paint(shown.i, shown.img, bare); else show(now); }

  const find = (t) => pictureAt(V, t, perSecond, tolerance);
  function show(t) {
    now = t; next = ''; const hit = find(t); want = hit ? hit.i : -1;
    if (hit) picture(want);
    settle(); tidy();
  }
  // Puts the wanted picture on the canvas. Until it is here, the last picture stays, dimmed and without a skeleton.
  function settle() {
    if (want < 0) { blank('No footage at this moment for this angle.'); status.textContent = 'No footage at this moment for this angle.'; return; }
    const i = want, p = picture(i, false), name = `video frame ${V.frame[i]}`;
    if (p.state === 'loading') {
      if (shown && !bare) paint(shown.i, shown.img, true);
      waiting(`Loading ${name}`); status.textContent = `Loading ${name}`; return;
    }
    if (p.state === 'missing') { blank(loadedOne ? `Video frame ${V.frame[i]} did not load. Move away and back to try again.` : HOW); status.textContent = ''; preload(); return; }
    waiting(''); paint(i, p.img); preload();
    const outside = track(V.t[i])?.every((x) => { const q = project(V.camera[i], x, V.size); return !q || q[0] < 0 || q[1] < 0 || q[0] > V.size[0] || q[1] > V.size[1]; });
    status.textContent = `${outside ? 'He is outside this picture. ' : ''}Video frame ${V.frame[i]}: ${offsetText(find(now).ms)}`;
  }
  // for playback: is the picture for time t here (or known not to exist)? If not, ask for it.
  function ready(t) {
    const hit = find(t); if (!hit) return true;
    next = address(hit.i); return picture(hit.i, false).state !== 'loading';
  }

  select.value = views[start] ? start : select.value; choose(select.value);
  select.onchange = () => { choose(select.value); blank(''); show(now); };
  new ResizeObserver(() => {
    const r = Math.min(window.devicePixelRatio || 1, 2), w = Math.round(screen.clientWidth * r); if (!w) return;
    canvas.width = w; canvas.height = Math.round(w * V.size[1] / V.size[0]); repaint();   // setting the size clears it
  }).observe(screen);
  return { show, ready };
}
