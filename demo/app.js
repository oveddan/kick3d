/* The explainer. One clock (this page) drives the 3D scene (scene/EMBED.md) and every replay angle, frame-exact. */
(() => {
'use strict';
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const q = new URLSearchParams(location.search);
const TEST = q.has('testdata');
const mq = matchMedia('(prefers-reduced-motion: reduce)');
const reduce = { get matches() { return mq.matches || q.has('reducemotion'); } };   // ?reducemotion forces it, for testing
if (q.has('reducemotion')) document.documentElement.classList.add('rm');
const DATA = window.KICK_DATA || null;
const REPLAY = window.REPLAY;
const FIGS = window.FIGS || {};
const FACTS = window.FIG_FACTS || {};
const FPS = (REPLAY && REPLAY.fps) || 60;
const VIEWS = [['live', 'Main'], ['side', 'Side'], ['front', 'Far end'], ['low', 'Low'], ['goal', 'In-goal']];
const SCENE_VIEWS = new Set(['live', 'side', 'front', 'low']);
const NAME = Object.fromEntries(VIEWS);
const RMIN = REPLAY.range ? REPLAY.range[0] : Math.min(...VIEWS.map(([v]) => REPLAY.views[v].first));
const RMAX = REPLAY.range ? REPLAY.range[1] : Math.max(...VIEWS.map(([v]) => REPLAY.views[v].last));
let sample = DATA ? !!DATA.sample : true;

/* ------------------------------------------------------------------ facts from data */
const fmt = (v, d = 1) => (v == null || !isFinite(v)) ? '–' : v.toFixed(d);
const setFact = (n, t) => $$(`[data-fact="${n}"]`).forEach(el => { el.textContent = t; });
if (FACTS.rays_max_miss_cm != null) setFact('rays_max_miss_cm', fmt(FACTS.rays_max_miss_cm));
if (FACTS.vote_dropped != null) setFact('vote_dropped', String(FACTS.vote_dropped));
if (FACTS.cam_dist_m && FACTS.cam_dist_m.front) setFact('cam_front', String(FACTS.cam_dist_m.front));
const TAKEOFF = DATA && DATA.takeoff ? DATA.takeoff.offset : null;
const COMMIT = DATA && DATA.commit ? DATA.commit.offset : null;   // first visible sign of the jump, shown only when present
const BEV = Object.fromEntries(((DATA && DATA.ball_events) || []).map(e => [e.type, e]));
const CROSS = BEV.cross ? BEV.cross.offset : -110;                     // read from the ball track; -110 until it is there
const GOAL = BEV.goal_line ? BEV.goal_line.offset : (BEV.deflection ? BEV.deflection.offset : null);
// moments with a jump button and a mark on the scrubber; each only when the data has it
const MOMENTS = [['cross', 'Cross', CROSS], ['first', 'First sign', COMMIT], ['takeoff', 'Take-off', TAKEOFF], ['contact', 'Contact', 0], ['goal', 'Goal', GOAL]]
  .filter(m => m[2] != null && m[2] >= RMIN && m[2] <= RMAX).map(([id, name, o]) => ({ id, name, o: Math.round(o) }));
// the finish, from the ball track only
(function ballFacts() {
  if (!DATA) return;
  const f1 = DATA.frames.find(f => f.offset === 1), v = f1 && f1.motion && f1.motion.ball && f1.motion.ball.speed;
  if (v != null) { setFact('ball_out', v.toFixed(0)); setFact('ball_kmh', (v * 3.6).toFixed(0)); }
  const six = (DATA.ball_events || []).filter(e => e.type === 'bounce' && e.xyz[0] <= 5.5 && Math.abs(e.xyz[1]) <= 3.66 + 5.5);
  setFact('bounces', ['no times', 'once', 'twice', 'three times'][six.length] || `${six.length} times`);
  const d = BEV.deflection, st = BEV.strike;
  if (d) {
    const far = st ? Math.sign(d.xyz[1]) !== Math.sign(st.xyz[1]) : true, inside = Math.abs(d.xyz[1]) < 3.66;
    setFact('post_side', `${inside ? 'inside' : 'outside'} of the ${far ? 'far' : 'near'} post`);
    setFact('post_s', (d.offset / FPS).toFixed(2));
  }
})();
function dataFacts() {
  if (!DATA) return;
  const f0 = DATA.frames.reduce((a, b) => Math.abs(b.offset) < Math.abs(a.offset) ? b : a);
  const j = f0.joints, seen = k => j[k] && j[k].status === 'seen';
  if (seen('kick_toe')) setFact('toe_h', fmt(j.kick_toe.xyz[2]));
  if (seen('kick_hip') && seen('trail_hip')) setFact('hip_h', fmt((j.kick_hip.xyz[2] + j.trail_hip.xyz[2]) / 2));
  const up = DATA.takeoff && DATA.takeoff.up_speed;
  $('[data-ro="up"]').textContent = (!sample || TEST) && up != null ? fmt(up) : '–';
  if (COMMIT != null) { $('#ro-first').hidden = false; $('[data-ro="first"]').textContent = (!sample || TEST) ? fmt(-COMMIT / FPS, 2) : '–'; }
}
dataFacts();

/* ------------------------------------------------------------------ plates (diagrams over the stage) */
const PLATES = {
  lines: { html: `<figure>${FIGS.lines_side || ''}<figcaption>Side camera at contact. Orange: pitch lines of known size, drawn through the solved camera.</figcaption></figure>` },
  rays: { html: `<figure>${FIGS.rays || ''}<figcaption>From above. Each line runs from a solved camera through the models’ mark on his kicking toe.</figcaption></figure>` },
  vote: { cls: 'sq', html: `<figure>${FIGS.vote || ''}<figcaption>Main camera at contact, magnified. White dots: four models’ marks. Skeleton: the vote. Orange rings: the fifth model, on the defender.</figcaption></figure>` },
};
const platesEl = $('#plates');
for (const [id, p] of Object.entries(PLATES)) {
  const el = document.createElement('div');
  el.className = 'plate ' + (p.cls || ''); el.dataset.plate = id; el.innerHTML = p.html;
  for (const path of $$('.fg-hi, .fg-ray', el)) path.setAttribute('pathLength', '1');
  for (const svg of $$('svg', el)) {           // ids inside inlined SVGs must stay unique
    const pre = id + '-';
    for (const n of $$('[id]', svg)) {
      const old = n.id; n.id = pre + old;
      for (const r of $$(`[clip-path="url(#${old})"]`, svg)) r.setAttribute('clip-path', `url(#${pre + old})`);
      if (svg.getAttribute('aria-labelledby')) svg.setAttribute('aria-labelledby', svg.getAttribute('aria-labelledby').split(' ').map(x => x === old ? pre + old : x).join(' '));
    }
  }
  platesEl.appendChild(el);
}

/* ------------------------------------------------------------------ replay frames, loaded progressively */
const imgs = {};
for (const [v] of VIEWS) imgs[v] = {};
(function load() {
  const order = [];
  for (let o = -28; o <= 0; o++) order.push(['low', o]);            // the opening plays the low camera first
  for (let o = RMIN; o <= RMAX; o++) order.push(['live', o]);         // then the main camera, the whole move
  for (let d = 0; d <= RMAX - RMIN; d++) for (const [v] of VIEWS) for (const o of d ? [-d, d] : [0]) order.push([v, o]);
  const seen = new Set();
  const todo = order.filter(([v, o]) => { const k = v + o; if (seen.has(k) || !REPLAY.views[v].frames[o]) return false; seen.add(k); return true; });
  let i = 0;
  const next = () => {
    if (i >= todo.length) return;
    const [v, o] = todo[i++];
    const im = new Image();
    im.onload = im.onerror = () => { imgs[v][o] = im.naturalWidth ? im : null; dirty = true; next(); };
    im.src = `frames/${v}/${o >= 0 ? '+' : ''}${o}.jpg`;
  };
  for (let k = 0; k < 6; k++) next();
})();
function frameImage(v, o) {   // the exact frame, or (while it loads) the nearest loaded one within a few frames
  if (!REPLAY.views[v].frames[o]) return null;
  for (let d = 0; d < 6; d++) for (const k of d ? [o - d, o + d] : [o]) if (imgs[v][k]) return imgs[v][k];
  return null;
}

/* ------------------------------------------------------------------ 3D joints and projection */
const FBY = new Map(((DATA && DATA.frames) || []).map(f => [f.offset, f]));
function jointsAt(o) { return FBY.get(o) || null; }
const VIEW_DT = (DATA && (DATA.view_offsets || DATA.time_offsets)) || {};   // per-view clock offsets, frames, if the fit carries them
function lerp3(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
function poseAt(o) {   // joints and ball at a fractional offset; nothing where the data has nothing
  const a = FBY.get(Math.floor(o)), b = FBY.get(Math.ceil(o)), t = o - Math.floor(o);
  if (!a && !b) return null;
  const pick = (pa, pb) => pa && pb ? lerp3(pa, pb, t) : (t < 0.5 ? pa : pb) || null;
  const joints = {};
  for (const k of new Set([...Object.keys((a && a.joints) || {}), ...Object.keys((b && b.joints) || {})])) {
    const p = pick(a && a.joints[k] && a.joints[k].xyz, b && b.joints[k] && b.joints[k].xyz);
    if (p) joints[k] = p;
  }
  return { joints, ball: pick(a && a.ball, b && b.ball) };
}
function speedAt(o, k) {
  const a = jointsAt(o - 1), b = jointsAt(o + 1);
  const pa = a && (k === 'ball' ? a.ball : a.joints[k] && a.joints[k].xyz), pb = b && (k === 'ball' ? b.ball : b.joints[k] && b.joints[k].xyz);
  return pa && pb ? Math.hypot(pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]) * FPS / 2 : null;
}
function project(cam, p) {
  const R = cam.R, d = [p[0] - cam.pos[0], p[1] - cam.pos[1], p[2] - cam.pos[2]];
  const z = R[6] * d[0] + R[7] * d[1] + R[8] * d[2];
  if (z < 0.05) return null;
  const x = (R[0] * d[0] + R[1] * d[1] + R[2] * d[2]) / z, y = (R[3] * d[0] + R[4] * d[1] + R[5] * d[2]) / z;
  const b = 1 + cam.k1 * (x * x + y * y);
  return [cam.focal * x * b + 960, cam.focal * y * b + 540];
}
function heat(t) {
  t = Math.max(0, Math.min(1, t));
  const st = [[58, 12, 110], [140, 40, 140], [217, 72, 43], [240, 190, 60]];
  const x = t * 3, i = Math.min(2, Math.floor(x)), u = x - i;
  return `rgb(${st[i].map((c, j) => Math.round(c + (st[i + 1][j] - c) * u)).join(',')})`;
}
const legColour = k => k.startsWith('kick') ? '#ff5a2e' : k.startsWith('trail') ? '#a27cf0' : '#e8ecf7';

/* ------------------------------------------------------------------ drawing one angle into a canvas (cover fit) */
function drawAngle(cv, v, o, skel, contain = false) {   // contain: the whole crop shows (letterboxed), so ball and player stay in frame
  const dpr = Math.min(2, devicePixelRatio || 1), w = cv.clientWidth, h = cv.clientHeight;
  if (!w || !h) return;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = '#11182b'; g.fillRect(0, 0, w, h);
  const fr = REPLAY.views[v].frames[o];
  if (!fr) {   // this camera was not showing this moment
    g.fillStyle = '#9aa3bd'; g.font = `600 ${Math.max(10, Math.min(15, w / 26))}px -apple-system, system-ui, sans-serif`;
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText('Not filmed from here', w / 2, h / 2); g.textAlign = 'start';
    return;
  }
  const im = frameImage(v, o);
  const IW = 960, IH = 540;
  const s = (contain ? Math.min : Math.max)(w / IW, h / IH), ox = (w - IW * s) / 2, oy = (h - IH * s) / 2;
  if (im) g.drawImage(im, ox, oy, IW * s, IH * s);
  if (!skel || !fr.cam || !DATA) return;
  const sc = IW / fr.crop[2];
  const to = p => { const q2 = project(fr.cam, p); return q2 && [ox + (q2[0] - fr.crop[0]) * sc * s, oy + (q2[1] - fr.crop[1]) * sc * s]; };
  const ov = o + (+VIEW_DT[v] || 0);
  const J = poseAt(ov);
  const real = !sample || TEST;
  const lw = Math.max(1.5, Math.min(4, w / 260));
  g.lineCap = g.lineJoin = 'round';
  // the ball's path so far, through this frame's camera
  const path = [];
  for (let k = Math.max(RMIN, Math.floor(ov) - 200); k <= Math.floor(ov); k++) { const f = FBY.get(k); if (f && f.ball) { const p = to(f.ball); if (p) path.push(p); } }
  if (J && J.ball) { const p = to(J.ball); if (p) path.push(p); }
  if (path.length > 1) {
    g.strokeStyle = 'rgba(10,14,28,.5)'; g.lineWidth = lw + 2; g.beginPath(); path.forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p)); g.stroke();
    g.strokeStyle = '#fff6c9'; g.lineWidth = Math.max(1.2, lw * 0.7); g.beginPath(); path.forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p)); g.stroke();
  }
  if (J && J.ball) { const p = to(J.ball); if (p) { g.strokeStyle = '#ffd23a'; g.lineWidth = 2; g.beginPath(); g.arc(p[0], p[1], lw * 2.2 + 2, 0, 7); g.stroke(); } }
  if (!J) return;
  const JJ = { joints: Object.fromEntries(Object.entries(J.joints).map(([k, xyz]) => [k, { xyz }])) };
  for (const [a, b] of DATA.bones) {
    const A = JJ.joints[a], B = JJ.joints[b]; if (!A || !B) continue;
    const pa = to(A.xyz), pb = to(B.xyz); if (!pa || !pb) continue;
    const col = real ? heat(((speedAt(o, a) || 0) + (speedAt(o, b) || 0)) / 2 / 20) : legColour(b);
    g.strokeStyle = 'rgba(10,14,28,.55)'; g.lineWidth = lw + 2.5; g.beginPath(); g.moveTo(...pa); g.lineTo(...pb); g.stroke();
    g.strokeStyle = col; g.lineWidth = lw; g.beginPath(); g.moveTo(...pa); g.lineTo(...pb); g.stroke();
  }
  for (const k in JJ.joints) {
    const p = to(JJ.joints[k].xyz); if (!p) continue;
    g.fillStyle = real ? heat((speedAt(o, k) || 0) / 20) : legColour(k);
    g.beginPath(); g.arc(p[0], p[1], lw * 0.9 + 1, 0, 7); g.fill();
  }
}

/* ------------------------------------------------------------------ the player */
const P = { offset: 0, playing: false, rate: 0.25, big: '3d', skel: false, stopAt: null, loop: null, sentOffset: null };
const player = $('#player'), bigEl = $('#big'), bigCv = $('#bigcanvas'), frameEl = $('#scene'), tilesEl = $('#tiles');
const scrub = $('#scrub'), timeEl = $('#time'), playBtn = $('#b-play'), skelBtn = $('#b-skel');
scrub.min = RMIN; scrub.max = RMAX;
let dirty = true, heroFading = false;

const tiles = {};
const t3 = document.createElement('button');
t3.type = 'button'; t3.className = 'tile tile-3d'; t3.dataset.view = '3d'; t3.setAttribute('aria-pressed', 'true');
t3.innerHTML = '<span>3D</span>'; t3.setAttribute('aria-label', 'Show the 3D scene large');
tilesEl.appendChild(t3); tiles['3d'] = t3;
for (const [v, label] of VIEWS) {
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'tile'; b.dataset.view = v; b.setAttribute('aria-pressed', 'false');
  b.setAttribute('aria-label', `Show the ${label.toLowerCase()} camera large`);
  b.innerHTML = `<canvas aria-hidden="true"></canvas><span>${label}</span>`;
  tilesEl.appendChild(b); tiles[v] = b;
}

function placeScene() {
  const pr = player.getBoundingClientRect();
  // never let the scene shrink to nothing (it would lose its camera); hide it behind the big angle instead
  let r = (P.big === '3d' ? bigEl : t3).getBoundingClientRect();
  if (r.width < 20 || r.height < 20) r = bigEl.getBoundingClientRect();
  Object.assign(frameEl.style, { left: (r.left - pr.left) + 'px', top: (r.top - pr.top) + 'px', width: r.width + 'px', height: r.height + 'px' });
  frameEl.classList.toggle('is-big', P.big === '3d'); frameEl.classList.toggle('is-tile', P.big !== '3d');
}
new ResizeObserver(() => { placeScene(); dirty = true; }).observe(player);
new ResizeObserver(() => placeScene()).observe(tilesEl);

function setBig(v, moveCamera = true) {
  P.big = v;
  for (const [k, b] of Object.entries(tiles)) b.setAttribute('aria-pressed', String(k === v));
  $('#biglabel').textContent = v === '3d' ? '3D reconstruction' : `${NAME[v]} camera`;
  if (moveCamera && SCENE_VIEWS.has(v)) post({ view: v });
  placeScene(); dirty = true;
}
function setOffset(o, fromUser) {
  o = Math.max(RMIN, Math.min(RMAX, o));
  if (fromUser) automationOff();
  P.offset = o; dirty = true;
}
function setPlaying(on) {
  P.playing = on;
  playBtn.textContent = on ? '❚❚' : '▶'; playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play');
}
function setRate(r) {
  P.rate = r;
  for (const b of $$('[data-rate]')) b.setAttribute('aria-pressed', String(+b.dataset.rate === r));
}
function setSkel(on) { P.skel = on; skelBtn.setAttribute('aria-pressed', String(on)); dirty = true; }
function label(o) {
  const t = Math.abs(o / FPS).toFixed(2);
  const m = MOMENTS.find(x => x.o === o);
  if (m) return o === 0 ? 'Contact' : `${m.name} · ${o > 0 ? '+' : '−'}${t} s`;
  return `Frame ${o > 0 ? '+' : '−'}${Math.abs(o)} · ${o > 0 ? '+' : '−'}${t} s`;
}
function render() {
  const o = Math.round(P.offset);
  scrub.value = String(o);
  timeEl.textContent = label(o);
  const skelHere = P.skel;
  if (P.big !== '3d') drawAngle(bigCv, P.big, o, skelHere, current !== 'open');
  bigCv.style.visibility = P.big === '3d' && !heroFading ? 'hidden' : 'visible';
  for (const [v] of VIEWS) drawAngle($('canvas', tiles[v]), v, o, skelHere);
  if (ready && P.sentOffset !== P.offset) { P.sentOffset = P.offset; send({ offset: P.offset, instant: true }); }
}
let lastT = performance.now();
function tick(t) {
  const dt = Math.min(0.05, (t - lastT) / 1000); lastT = t;
  if (P.playing) {
    let o = P.offset + dt * FPS * P.rate;
    if (P.stopAt != null && o >= P.stopAt) { o = P.stopAt; setPlaying(false); const cb = P.onStop; P.stopAt = null; P.onStop = null; if (cb) cb(); }
    else if (P.loop && o > P.loop[1]) o = P.loop[0];
    else if (o >= RMAX) { o = RMAX; setPlaying(false); }
    P.offset = o; dirty = true;
  }
  if (dirty) { dirty = false; render(); }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

/* ------------------------------------------------------------------ the 3D scene in the iframe */
const sceneURL = '../scene/kick3d.html?embed=1' + (TEST ? '&testdata' : '');
let ready = false, offsets = null;
const want = {};
function send(msg) { if (ready && frameEl.contentWindow) frameEl.contentWindow.postMessage(Object.assign({ type: 'kick3d' }, msg), '*'); }
function post(msg) { Object.assign(want, msg); send(msg); }
function loadScene(url) { ready = false; frameEl.classList.remove('ready'); frameEl.src = url; }
loadScene(sceneURL);
addEventListener('message', e => {
  if (e.source !== frameEl.contentWindow || !e.data) return;
  const m = e.data;
  if (m.type === 'kick3d-ready') {
    ready = true; offsets = m.offsets || null; sample = !!m.sample;
    document.body.classList.toggle('sample', sample);
    dataFacts(); ticks();
    frameEl.classList.add('ready'); $('#loading').classList.add('gone');
    send(Object.assign({}, want, { play: false, offset: P.offset, instant: true }));
    P.sentOffset = P.offset;
  } else if (m.type === 'kick3d-frame' && m.motion && current === 'strike') bars(m);
});
document.body.classList.toggle('sample', sample);
function ticks() {
  const pc = o => (100 * (o - RMIN) / (RMAX - RMIN)) + '%';
  $('#ticks').innerHTML = MOMENTS.map(m => `<i class="t-${m.id}" style="left:${pc(m.o)}" title="${m.name}"></i>`).join('');
  $('#jumps').innerHTML = MOMENTS.map(m => `<button class="tb" type="button" data-jump="${m.o}">${m.name}</button>`).join('');
  const fs = $('#b-first-step'); if (fs) fs.hidden = COMMIT == null;
}
ticks();

/* ------------------------------------------------------------------ speed bars (strike step) */
const KICK = [['kick_hip', 'Hip'], ['kick_knee', 'Knee'], ['kick_ank', 'Ankle'], ['kick_toe', 'Toe'], ['ball', 'Ball']];
const barsEl = $('#bars');
for (const [k, l] of KICK) {
  const r = document.createElement('div'); r.className = 'bar-r'; r.setAttribute('role', 'row'); r.dataset.j = k;
  r.innerHTML = `<span class="nm" role="rowheader">${l}</span><span class="trk" role="cell"><i class="fill"></i><i class="peak"></i><span class="val">–</span></span><span class="pk" role="cell">–</span>`;
  barsEl.appendChild(r);
}
let peaks = {}, peakAt = {};
function resetBars() {
  peaks = {}; peakAt = {};
  for (const r of $$('.bar-r')) { $('.fill', r).style.width = 0; $('.peak', r).style.opacity = 0; $('.val', r).textContent = '–'; $('.pk', r).textContent = '–'; }
  $('#order').textContent = '';
}
function bars(m) {
  for (const [k] of KICK) {
    const r = $(`.bar-r[data-j="${k}"]`), v = m.motion[k] && m.motion[k].speed;
    if (v == null) continue;
    const w = Math.min(100, 100 * v / 30) + '%';
    $('.fill', r).style.width = w; $('.fill', r).style.background = heat(v / 30); $('.val', r).textContent = fmt(v);
    if (peaks[k] == null || v > peaks[k]) { peaks[k] = v; peakAt[k] = m.offset; const pk = $('.peak', r); pk.style.opacity = 1; pk.style.left = w; $('.pk', r).textContent = fmt(v) + ' m/s'; }
  }
  const legs = KICK.slice(0, 4).filter(([k]) => peakAt[k] != null);
  if (legs.length === 4) {
    const order = [...legs].sort((a, b) => peakAt[a[0]] - peakAt[b[0]]).map(x => x[1].toLowerCase());
    $('#order').textContent = order.join() === 'hip,knee,ankle,toe' ? 'Each joint peaked after the one above it: the speed travelled from hip to toe.' : '';
  }
}

/* ------------------------------------------------------------------ story steps */
const BASE = { view: 'free', colour: 'legs', ghosts: false, cameras: false, labels: false, trails: false, arrow: false, highlight: null, interactive: false };
const STEPS = {
  open:    { big: 'low', scene: { view: 'low' } },
  replays: { big: 'live', scene: { view: 'auto', trails: true } },
  lines:   { plate: 'lines' },
  cameras: { big: '3d', scene: { view: 'overview', cameras: true } },
  joints:  { plate: 'rays' },
  vote:    { plate: 'vote' },
  launch:  { big: '3d', scene: { view: 'launch', trails: true, arrow: true, ghosts: true } },
  strike:  { big: '3d', scene: { view: 'free', colour: 'speed', trails: true }, skel: true },
  post:    { big: '3d', scene: { view: 'auto', trails: true } },
  explore: { big: '3d', scene: { view: 'auto', colour: 'speed', trails: true, interactive: true }, full: true },
};
let current = null, timers = [];
// the part of the 3D panel the explain-card covers in the full-width step: the scene frames him in what is left
function coverPad() {
  const card = $('.explore-head'), st = frameEl.getBoundingClientRect();
  if (!card || !st.width || getComputedStyle(card).display === 'none') return {};
  const r = card.getBoundingClientRect();
  if (r.top > st.top + st.height * 0.5) return { bottom: Math.min(0.45, Math.max(0, (st.bottom - r.top + 24) / st.height)) };
  return { right: Math.min(0.45, Math.max(0, (st.right - r.left + 24) / st.width)) };
}
function repad() { if (current === 'explore') post({ pad: coverPad() }); }
addEventListener('resize', () => setTimeout(repad, 150));
const later = (fn, ms) => timers.push(setTimeout(fn, ms));
function automationOff() { timers.forEach(clearTimeout); timers = []; P.stopAt = null; P.onStop = null; P.loop = null; }
function playTo(from, to, rate, done) {
  automationOff();
  setOffset(from); setRate(rate);
  if (reduce.matches) { setOffset(Math.min(to, 0)); setPlaying(false); if (done) done(); return; }   // still: rest on contact
  setPlaying(false);
  later(() => { P.stopAt = to; P.onStop = done; setPlaying(true); }, 450);
}
const SCRIPTS = {
  open() {
    frameEl.classList.add('hero-hidden');
    setBig('low', false);
    if (reduce.matches) { automationOff(); setPlaying(false); setOffset(0); return; }   // still: the real frame at contact
    playTo(-28, 0, 0.4, () => later(() => {
      heroFading = true; setBig('3d', false); frameEl.classList.remove('hero-hidden');
      setTimeout(() => { heroFading = false; dirty = true; }, 1000);
    }, 500));
  },
  replays() { if (reduce.matches) { automationOff(); setOffset(0); return; } playTo(RMIN, RMAX, 1); },   // the whole move once, real speed
  post() { playTo(0, Math.min(RMAX, Math.round((GOAL ?? 57) + 14)), 0.5); },
  launch() { playTo(Math.max(RMIN, -36), 0, 0.35); },
  firstsign() { automationOff(); setPlaying(false); if (COMMIT != null) setOffset(Math.round(COMMIT), true); },
  strike() { resetBars(); playTo(-10, 12, 0.1); },
};
function enter(id) {
  const s = STEPS[id]; if (!s) return;
  automationOff(); setPlaying(false);
  current = id;
  frameEl.classList.remove('hero-hidden');
  const wide = id === 'open' || !!s.full, wasWide = document.body.classList.contains('at-hero') || document.body.classList.contains('full');
  document.body.classList.toggle('at-hero', id === 'open');
  document.body.classList.toggle('full', !!s.full);
  // the stage changes width over 0.7 s; frame the 3D camera again once it has settled
  if (wide !== wasWide) setTimeout(() => { repad(); if (want.view) send({ view: want.view }); }, 800);
  document.body.classList.toggle('interactive', !!(s.scene && s.scene.interactive));
  for (const p of $$('.plate')) p.classList.toggle('on', p.dataset.plate === s.plate);
  for (const st of $$('.step')) st.classList.toggle('active', st.dataset.step === id);
  const hero = id === 'open', narrow = innerWidth < 800;
  post(Object.assign({}, BASE, s.scene || {}, { pad: hero ? (narrow ? { bottom: 0.46 } : { left: 0.45 }) : id === 'explore' ? coverPad() : {} }));
  if (s.big) setBig(s.big, false);
  setSkel(!!s.skel);
  if (SCRIPTS[id]) SCRIPTS[id]();
  else { setRate(0.25); setOffset(0); }
}
const io = new IntersectionObserver(es => {
  for (const e of es) if (e.isIntersecting && e.target.dataset.step !== current) enter(e.target.dataset.step);
}, { rootMargin: '-45% 0px -55% 0px' });
$$('.step').forEach(s => io.observe(s));
enter('open');
if (q.get('step')) { const st = $(`.step[data-step="${q.get('step')}"]`); if (st) setTimeout(() => st.scrollIntoView({ block: 'center' }), 300); }   // ?step=<id>: open at a step (previews)
window.__demo = { P, enter, get current() { return current; }, get ready() { return ready; }, imgs };

/* ------------------------------------------------------------------ controls */
tilesEl.addEventListener('click', e => { const b = e.target.closest('.tile'); if (b) { automationOff(); setBig(b.dataset.view, true); } });
playBtn.addEventListener('click', () => { automationOff(); if (!P.playing && P.offset >= RMAX) setOffset(RMIN); setPlaying(!P.playing); });
$('#b-prev').addEventListener('click', () => { setPlaying(false); setOffset(Math.round(P.offset) - 1, true); });
$('#b-next').addEventListener('click', () => { setPlaying(false); setOffset(Math.round(P.offset) + 1, true); });
$('#jumps').addEventListener('click', e => { const b = e.target.closest('[data-jump]'); if (b) { setPlaying(false); setOffset(+b.dataset.jump, true); } });
skelBtn.addEventListener('click', () => setSkel(!P.skel));
scrub.addEventListener('input', () => { setPlaying(false); setOffset(+scrub.value, true); });
for (const b of $$('[data-rate]')) b.addEventListener('click', () => setRate(+b.dataset.rate));
document.addEventListener('click', e => {
  const b = e.target.closest('[data-act]'); if (!b) return;
  const st = b.closest('.step'); if (st && st.dataset.step !== current) enter(st.dataset.step);
  if (SCRIPTS[b.dataset.act]) SCRIPTS[b.dataset.act]();
});
document.addEventListener('keydown', e => {
  if (current === 'open' || e.altKey || e.metaKey || e.ctrlKey) return;
  const t = e.target;
  if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')) return;
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); setPlaying(false); setOffset(Math.round(P.offset) + (e.key === 'ArrowRight' ? 1 : -1), true); }
  else if (e.key === ' ' && player.contains(t)) { e.preventDefault(); playBtn.click(); }
});
document.addEventListener('focusin', e => { const st = e.target.closest && e.target.closest('.step'); if (st && st.dataset.step !== current) enter(st.dataset.step); });
})();
