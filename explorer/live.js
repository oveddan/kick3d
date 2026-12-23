// The live page: events in, picture out. The event format is in README.md. Events with an unknown "step" are ignored.
import { pack, projectIn, line, skeleton, scene, at } from './geometry.js';

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const { pitch: PITCH, bones: BONES } = await (await fetch('data.json')).json();
const CONFIG = await (await fetch('api/config')).json();
const CALM = matchMedia('(prefers-reduced-motion: reduce)');
const css = getComputedStyle(document.documentElement), colour = (k) => css.getPropertyValue(`--${k}`).trim();
const AUTO = colour('auto'), GOOD = colour('good'), BODY = colour('body');
const COCO = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [11, 12], [5, 11], [6, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
const bonesFor = (q) => q.length === 17 ? COCO : q.length === 12 ? COCO.map((e) => e.map((i) => i - 5)) : BONES;
const video = $('video'), canvas = $('draw'), g = canvas.getContext('2d');

// ---- what is known so far
const fresh = () => ({
  meta: null, shots: [], cutsDone: false, pick: new Map(), contact: new Map(), camera: new Map(), joints: new Map(), body: new Map(),
  got: null, gotFrom: 0, base: null, speed: 1, first: {}, last: {}, done: null, over: false, failed: false, mode: null, unknownSeen: new Set(),
});
let S = fresh(), stream = null, blob = null, ticket = 0;
const kicks = () => [...S.pick].filter(([, p]) => p.picked).map(([i]) => i).sort((a, b) => a - b);
const frames = () => S.meta?.frames ?? (S.shots.length ? S.shots[S.shots.length - 1][1] + 1 : 1);
const now = () => performance.now() / 1000;
const seconds = () => S.done ? S.done.seconds ?? S.done.t : S.base === null ? 0 : S.over ? S.stopT : (now() - S.base) * S.speed;

// ---- one handler per kind of event. To add a step, add a handler (and a line in STAGES if it should show in the strip).
const HANDLE = {
  upload(e) { got('Upload', e.percent); },
  download(e) { got('Download', e.percent, e.saved); },
  video(e) { if (S.got) S.got.done = true; S.meta = e; if (!blob) load(e.url); grab.src = blob ?? e.url; fit(); },
  started(e) {
    S.base = now(); S.speed = e.speed ?? 1; S.mode = e.mode;
    $('replay').hidden = e.mode !== 'replay'; $('replay').textContent = e.timing === 'staged' ? 'REPLAY, staged times' : 'REPLAY';
  },
  cuts(e) {
    if (e.shots) S.shots = e.shots;
    const end = S.shots[S.shots.length - 1]?.[1] ?? 0;
    S.cutsDone = e.partial === false || (e.partial !== true && end >= frames() - 5);
  },
  pick(e) {
    S.pick.set(e.shot, e);
    describe(e);
    if (e.picked) { thumb(e.shot, S.shots[e.shot] ? (S.shots[e.shot][0] + S.shots[e.shot][1]) >> 1 : 0); if (!busy()) play(e.shot); }
  },
  contact(e) {
    S.contact.set(e.shot, e);
    if (e.frame != null) { thumb(e.shot, e.frame); show({ shot: e.shot, frame: e.frame, why: 'contact', ms: 1500 }); }
  },
  camera(e) {
    S.camera.set(e.shot, e);
    if (e.accepted && e.camera) { e.c = pack(e.camera); thumb(e.shot, e.frame); show({ shot: e.shot, frame: e.frame, why: 'solved', ms: 3600 }); }
    else if (e.frame != null) show({ shot: e.shot, frame: e.frame, why: 'refused', ms: 900 });
  },
  joints(e) {      // one frame {frame, xy} or many {frames: {"123": [[x, y], ...]}}
    const m = S.joints.get(e.shot) ?? {}; S.joints.set(e.shot, m);
    Object.assign(m, e.frames ?? (e.frame != null ? { [e.frame]: e.xy } : {}));
    if (!busy()) play(e.shot);
  },
  body3d(e) {      // frames: frame numbers of the video, xyz: 16 joints in metres for each, ball: a point for each (optional)
    if (!e.frames?.length) return;
    S.body.set(e.shot, { t: e.frames, xyz: e.xyz, ball: e.ball && { t: e.frames, xyz: e.ball } }); lastBody = e.shot;
  },
  done(e) { S.done = e; },
  error(e) { fail(e.message); },
  end() { S.stopT = seconds(); S.over = true; stream?.close(); tour(); },
};
const SHOWN = { cuts: 0, pick: 1, contact: 2, camera: 3, joints: 4, body3d: 5 };
function handle(e) {
  const h = Object.hasOwn(HANDLE, e.step) && HANDLE[e.step];
  if (!h) { if (!S.unknownSeen.has(e.step)) { S.unknownSeen.add(e.step); console.info('No handler for step', e.step); } return; }
  if (typeof e.t === 'number' && S.base !== null) {
    S.base = Math.min(S.base, now() - e.t / S.speed);       // after a reload old events come in a burst: the latest one sets the clock
    if (e.step in SHOWN) { S.first[e.step] ??= e.t; S.last[e.step] = e.t; }
  }
  h(e); paint();
}
function describe(p) {
  const b = $('verdict'); b.textContent = p.picked ? `${p.shot + 1}  Kick` : `${p.shot + 1}  Not the kick`; b.className = p.picked ? 'kick' : '';
  $('says').textContent = short(p.description);
}
function got(name, percent, saved) { if (!S.got) S.gotFrom = now(); S.got = { name, percent, saved, took: now() - S.gotFrom }; }
function short(s = '') {      // the first sentence, cut at a word
  s = s.split(/(?<=[a-z)])[.;] /)[0].replace(/\.$/, '');
  return s.length <= 110 ? s : `${s.slice(0, 110).replace(/[\s,]+\S*$/, '')}...`;
}
function fail(message) { S.failed = true; $('error').textContent = message; $('error').hidden = false; }

// ---- the stage strip, the tally, the timeline, the chips
const STAGES = [      // name, event, how many so far, out of how many, is the step before it finished
  ['Cut into shots', 'cuts', () => S.shots.length, () => null, () => S.base !== null],
  ['Pick the kick', 'pick', () => S.pick.size, () => S.shots.length, () => S.cutsDone],
  ['Find the contact', 'contact', () => S.contact.size, () => kicks().length, () => stageDone(1)],
  ['Solve the camera', 'camera', () => S.camera.size, () => kicks().length, () => stageDone(2)],
  ['Joints', 'joints', () => S.joints.size, () => null, () => false],
  ['3D', 'body3d', () => S.body.size, () => null, () => false],
];
function stageDone(i) {
  const [, step, n, of] = STAGES[i];
  if (i === 0) return S.cutsDone || (!!S.done && n() > 0);
  if (i > 3) return !!S.done && n() > 0;
  return step in S.last ? stageDone(i - 1) && n() >= of() : i > 1 && stageDone(i - 1) && of() === 0;
}
const cells = [null, ...STAGES].map((s) => { const c = el('li', {}, el('b', { textContent: s?.[0] ?? '' }), el('span')); c.style.flexGrow = !s ? 0.6 : s[1] === 'joints' || s[1] === 'body3d' ? 0.55 : 1; $('stages').append(c); return c; });
const setText = (e, t) => { if (e.textContent !== t) e.textContent = t; };
const setClass = (e, c) => { if (e.className !== c) e.className = c; };
function strip() {
  const c = cells[0]; c.hidden = !S.got;
  if (S.got) { setText(c.firstChild, S.got.name); setClass(c, S.got.done ? 'done' : S.failed ? 'failed' : 'running'); setText(c.lastChild, S.got.done ? (S.got.saved ? 'saved copy' : `${S.got.took.toFixed(1)} s`) : `${Math.round(S.got.percent)}%`); }
  STAGES.forEach(([, step, n, of, ready], i) => {
    const c = cells[i + 1], done = stageDone(i), seen = step in S.first, from = i === 0 ? 0 : Math.min(S.first[step] ?? Infinity, stageDone(i - 1) ? S.last[STAGES[i - 1][1]] ?? Infinity : Infinity);
    let cls = '', text = i > 3 ? 'next' : 'waiting';
    if (done) { cls = 'done'; text = seen ? `${Math.max(0, S.last[step] - from).toFixed(1)} s` : 'none'; }
    else if (S.over && S.failed && (seen || ready())) { cls = 'failed'; text = 'stopped'; }
    else if (S.over) text = i > 3 ? 'next' : 'not run';
    else if (seen || ready()) { cls = 'running'; text = of() ? `${n()} of ${of()}` : n() ? `${n()} shot${n() === 1 ? '' : 's'}` : i === 0 ? `${seconds().toFixed(0)} s` : 'running'; }
    setClass(c, cls); setText(c.lastChild, text);
  });
  setText($('clock'), seconds().toFixed(1));
  $('scan').classList.toggle('on', S.base !== null && !S.cutsDone && !S.over);
}
function tally() {
  const some = (n, one, many = `${one}s`) => [n, n === 1 ? one : many];
  const hits = [...S.contact.values()].filter((c) => c.frame != null).length, cams = [...S.camera.values()].filter((c) => c.accepted).length, usable = S.done?.usable_shots;
  const [n, what] = usable ? some(usable.length, 'shot usable for 3D', 'shots usable for 3D') : S.camera.size ? some(cams, 'camera solved', 'cameras solved') : S.contact.size ? some(hits, 'contact found', 'contacts found')
    : S.pick.size ? some(kicks().length, 'kick shot') : S.shots.length ? some(S.shots.length, 'shot') : ['', ''];
  setText($('count'), String(n)); setText($('what'), what);
}
const nodes = new Map();      // kept from one event to the next, so each new thing moves in once
function node(key, make, parent) { let n = nodes.get(key); if (!n) { n = make(); nodes.set(key, n); parent.append(n); } n.seen = true; return n; }
function timeline() {
  const pc = (f) => `${100 * f / frames()}%`, here = view?.shot;
  for (const n of nodes.values()) n.seen = false;
  S.shots.forEach(([a, b], i) => {
    const p = S.pick.get(i), c = S.contact.get(i), cam = S.camera.get(i);
    const s = node(`s${a}`, () => el('button', { type: 'button' }), $('blocks'));
    s.style.left = pc(a); s.style.width = pc(b + 1 - a); s.onclick = () => pin(i); setText(s, String(i + 1)); s.title = p ? short(p.description) : `Shot ${i + 1}`;
    setClass(s, `shot${p ? p.picked ? ' kick' : ' no' : ''}${here === i ? ' now' : ''}`);
    if (c?.frame != null) node(`c${i}`, () => el('span', { className: 'mark' }), $('blocks')).style.left = pc(c.frame);
    if (cam && cam.frame != null) {
      const m = node(`k${i}`, () => el('span', { className: `badge ${cam.accepted ? 'solved' : 'refused'}`, textContent: cam.accepted ? '\u2713' : '\u00d7', title: cam.accepted ? 'Camera solved' : 'Camera refused' }), $('blocks'));
      m.style.left = pc(c?.frame ?? cam.frame);
    }
  });
  for (const i of kicks()) {
    const c = S.contact.get(i), cam = S.camera.get(i);
    const b = node(`t${i}`, () => { const b = el('button', { type: 'button' }, el('canvas', { width: 320, height: 180 }), el('b', { textContent: i + 1 }), el('i')); b.onclick = () => pin(i); return b; }, $('kicks'));
    b.style.order = i;
    const [cls, text] = cam?.accepted ? ['solved', 'Camera'] : cam?.frame != null ? ['refused', 'Camera missed'] : c ? c.frame != null ? ['contact', 'Contact'] : ['', 'Contact missed'] : ['', ''];
    setClass(b, `${cls}${here === i ? ' now' : ''}`); setText(b.lastChild, text);
  }
  for (const [k, n] of nodes) if (!n.seen) { n.remove(); nodes.delete(k); }
}
function paint() { strip(); tally(); timeline(); document.body.dataset.phase = !S.meta && !blob && !S.got && !S.base ? 'empty' : S.done?.usable_shots ? 'done' : 'run'; }

// ---- thumbnails: a second copy of the video, never shown, that jumps from frame to frame
const grab = el('video', { muted: true, preload: 'auto', playsInline: true }), wants = new Map(); let grabbing = null;
function thumb(shot, frame) { wants.set(shot, frame); nextThumb(); }
function nextThumb() {
  if (grabbing || !S.meta || !wants.size) return;
  if (grab.readyState < 1) return;
  const [shot, frame] = wants.entries().next().value; wants.delete(shot); grabbing = { shot, since: now() };
  grab.currentTime = (frame + 0.25) / S.meta.fps;
}
grab.onloadedmetadata = nextThumb;
grab.onseeked = () => { const c = grabbing && nodes.get(`t${grabbing.shot}`)?.querySelector('canvas'); if (c) c.getContext('2d').drawImage(grab, 0, 0, c.width, c.height); grabbing = null; nextThumb(); };

// ---- the director: which part of the video is on show
// view: null = the whole clip; {shot, a, b} = loop that shot; {shot, frame, why, until} = hold one frame
let view = null, queue = [], pinned = false, settled = true, since = 0, lastBody = null, touring = false;
const busy = () => pinned || queue.length > 0 || view?.frame != null;
function seek(f) { settled = false; video.currentTime = (Math.max(0, f) + 0.25) / S.meta.fps; }
function play(shot) {
  const s = S.shots[shot]; if (!s || !S.meta) return;
  view = { shot, a: s[0], b: s[1] }; video.loop = false; seek(s[0] + 2); run(); label();
}
function whole() { view = null; video.loop = true; run(); label(); }
function run() { video.play().catch(() => {}); }
function hold(v) { view = { ...v, until: null }; video.pause(); video.loop = false; seek(v.frame); label(); }
function show(v) {
  if (pinned) return;
  if (v.why === 'refused' && busy()) return;      // the badge says it; do not keep the audience waiting for it
  queue.push(v);
  while (queue.length > 3) { const i = queue.findIndex((q) => q.why !== 'solved'); queue.splice(Math.max(0, i), 1); }
}
function best(shot) {      // what to hold for a shot: its solved camera, else its contact
  const c = S.contact.get(shot), k = S.camera.get(shot);
  return k?.accepted ? { shot, frame: k.frame, why: 'solved' } : c?.frame != null ? { shot, frame: c.frame, why: 'contact' } : null;
}
function pin(shot) {
  if (!S.meta) return;
  if (pinned && view?.shot === shot) { pinned = false; view.frame != null ? play(shot) : whole(); if (S.over) pinned = true; paint(); return; }
  pinned = true; queue = []; const v = best(shot); v ? hold(v) : play(shot); paint();
}
function tour() { touring = !!S.done && [...S.camera.values()].some((c) => c.accepted); if (!touring && !busy()) whole(); }      // after the end: go round the solved cameras
function step() {
  if (!S.meta) { strip(); return; }
  const t = now(), f = video.currentTime * S.meta.fps;
  if (view?.frame != null) {
    if (settled && view.until === null) view.until = t + (view.ms ?? 1e9) / 1000;
    if (!pinned && view.until !== null && t > view.until) {
      const from = view;
      if (queue.length) hold(queue.shift());
      else if (touring) { play(from.shot); view.tour = t + 4; seek(from.frame); }
      else play(from.shot);
      paint();
    }
  } else {
    if (view && settled && !video.seeking && (f >= view.b - 1 || f < view.a - 2 || video.ended)) { seek(view.a + 2); run(); }
    if (!pinned && queue.length) { hold(queue.shift()); paint(); }
    else if (!pinned && touring && t > (view?.tour ?? 0)) {
      const good = [...S.camera.values()].filter((c) => c.accepted).map((c) => c.shot).sort((a, b) => a - b);
      hold({ ...best(good.find((s) => s > (view?.shot ?? -1)) ?? good[0]), ms: 4500 }); paint();
    }
  }
  strip();
}
setInterval(step, 50);
video.onseeked = () => { settled = true; since = now(); render(); };
function label() {
  if (S.pick.has(view?.shot)) describe(S.pick.get(view.shot));
  const F = $('flash'), w = view?.why; F.className = w ?? '';
  if (!w) { F.replaceChildren(); return; }
  F.replaceChildren({ contact: 'Contact', solved: 'Camera solved', refused: 'Camera refused' }[w]);
  const c = S.contact.get(view.shot)?.frame, d = c != null ? view.frame - c : 0;
  if (w === 'solved' && d) F.append(el('small', { textContent: `${Math.abs(d)} frames ${d > 0 ? 'after' : 'before'} contact` }));
}

// ---- drawing on the video
let W = 0, H = 0;
const size = () => S.meta?.size ?? [video.videoWidth || 1920, video.videoHeight || 1080];
function fit() {
  const s = $('stage'), [w, h] = size(), k = Math.min(s.clientWidth / w, s.clientHeight / h), r = devicePixelRatio || 1;
  W = w * k; H = h * k; $('frame').style.width = `${W}px`; $('frame').style.height = `${H}px`;
  canvas.width = W * r; canvas.height = H * r; g.setTransform(r, 0, 0, r, 0, 0); render();
}
let shownFrame = 0;
function render() {
  if (!W || !S.meta) return;
  g.clearRect(0, 0, W, H); g.lineCap = g.lineJoin = 'round';
  if (!settled) return;      // the picture still belongs to another frame
  const f = view?.frame ?? shownFrame, cam = S.camera.get(view?.shot), box = size();
  const scaled = (from) => (p) => p && [(p[0] + 0.5) * W / from[0], (p[1] + 0.5) * H / from[1]];
  if (view?.why === 'solved' && cam?.c && cam.frame === f) {
    const cs = cam.camera.size ?? box, to = scaled(cs), grow = CALM.matches ? 1 : Math.min(1, (now() - since) / 1.1), u = W / 1000;
    for (const [c, w] of [['#0c0e1299', 6 * u], [AUTO, 3 * u]]) for (const l of PITCH) line(g, l.slice(0, Math.max(2, Math.ceil(l.length * grow))).map((p) => to(projectIn(cam.c, p, cs))), c, w);
    const b = S.body.get(view.shot), q = b && at(b, f, 4);
    if (q) skeleton(g, q.map((p) => to(projectIn(cam.c, p, cs))), BONES, BODY, 4 * u);
  }
  const J = S.joints.get(view?.shot), j = J && (J[f] ?? (video.paused ? null : J[f - 1]));
  if (j) skeleton(g, j.map(scaled(box)), bonesFor(j), GOOD, W / 300);
}
if ('requestVideoFrameCallback' in video) { const tick = (_, m) => { if (S.meta) shownFrame = Math.round(m.mediaTime * S.meta.fps); video.requestVideoFrameCallback(tick); }; video.requestVideoFrameCallback(tick); }
let turn = -0.9, tilt = 0.22, held = null, hadBody = false;
const three = $('three');
three.onpointerdown = (e) => { held = [e.clientX, e.clientY]; three.setPointerCapture(e.pointerId); };
three.onpointermove = (e) => { if (!held) return; turn -= (e.clientX - held[0]) * 0.01; tilt = Math.max(0.02, Math.min(1.5, tilt + (e.clientY - held[1]) * 0.008)); held = [e.clientX, e.clientY]; };
three.onpointerup = three.onpointercancel = () => { held = null; };
function draw3d() {
  const b = S.body.get(S.body.has(view?.shot) ? view.shot : lastBody);
  $('three-label').textContent = b ? '3D' : '3D next';
  if (!b) { if (hadBody) three.width = three.width; hadBody = false; return; }
  hadBody = true;
  const a = b.t[0], n = Math.max(1, b.t[b.t.length - 1] - a), f = a + (now() * (S.meta?.fps ?? 50) / 4) % n;      // its own loop, quarter speed
  if (!held && !CALM.matches) turn += 0.003;
  scene(three, { pitch: PITCH, bones: BONES, body: at(b, f, 1e9), ball: b.ball && at(b.ball, f, 1e9), turn, tilt, colour: BODY });
}
(function loop() {
  if (S.meta) $('playhead').style.left = `${100 * Math.min(1, video.currentTime * S.meta.fps / frames())}%`;
  render(); draw3d(); requestAnimationFrame(loop);
}());

// ---- starting a run
function load(url) { video.src = url; video.loop = true; run(); }
video.onerror = () => { if (video.getAttribute('src')) fail('This browser cannot play the video'); };
video.onloadedmetadata = fit;
function reset() {
  stream?.close(); stream = null; if (blob) URL.revokeObjectURL(blob); blob = null; S = fresh(); ticket++;
  view = null; queue = []; pinned = touring = false; settled = true; lastBody = null; wants.clear(); grabbing = null;
  for (const v of [video, grab]) { v.pause(); v.removeAttribute('src'); v.load(); }
  for (const n of nodes.values()) n.remove(); nodes.clear();
  for (const id of ['verdict', 'says', 'flash']) $(id).textContent = ''; $('verdict').className = $('flash').className = '';
  $('error').hidden = $('replay').hidden = true; g.clearRect(0, 0, W, H); ask(false);
}
async function start(source) {
  const mine = ticket;
  try {
    const r = await (await fetch('api/run', { method: 'POST', body: JSON.stringify({ source, mode: $('mode').value }) })).json();
    if (mine !== ticket) return;
    if (r.error) { fail(r.error); paint(); return; }
    history.replaceState(null, '', `#${r.run}`); listen(r.run);
  } catch { fail('No answer from the server'); paint(); }
}
function listen(id) {
  stream = new EventSource(`api/events?run=${encodeURIComponent(id)}`);
  stream.onmessage = (m) => { $('error').hidden = !S.failed; handle(JSON.parse(m.data)); };
  stream.onerror = () => { if (stream.readyState === 2) { history.replaceState(null, '', location.pathname); if (!S.meta) { reset(); paint(); } else fail('Lost the server'); } };
}
function dropFile(file) {
  reset(); const mine = ticket;
  blob = URL.createObjectURL(file); load(blob); HANDLE.upload({ percent: 0 }); paint();
  const x = new XMLHttpRequest(); x.open('POST', `api/upload?name=${encodeURIComponent(file.name)}`);
  x.upload.onprogress = (e) => { if (mine === ticket) { HANDLE.upload({ percent: 100 * e.loaded / e.total }); paint(); } };
  x.onloadend = () => {
    if (mine !== ticket) return;
    let r = {}; try { r = JSON.parse(x.responseText); } catch { /* no answer */ }
    if (!r.path) { fail(r.error ?? 'Upload failed'); S.over = true; paint(); } else start(r.path);
  };
  x.send(file);
}
const ask = (on) => { document.body.classList.toggle('asking', on); $('cancel').hidden = !on; if (on) $('source').focus(); };
$('drop').onsubmit = (e) => { e.preventDefault(); const s = $('source').value.trim(); if (!s && $('mode').value !== 'replay') { $('source').focus(); return; } reset(); paint(); start(s); };
$('new').onclick = () => ask(true); $('cancel').onclick = () => ask(false);
const NAMES = { replay: 'Replay', 'cuts-live': 'Live, cuts only', live: 'Live' };
$('mode').append(...CONFIG.modes.map((m) => el('option', { value: m, textContent: NAMES[m] ?? m, selected: m === CONFIG.mode })));
let depth = 0;
addEventListener('dragenter', (e) => { e.preventDefault(); depth++; document.body.classList.add('dragging'); });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('dragleave', () => { if (--depth <= 0) { depth = 0; document.body.classList.remove('dragging'); } });
addEventListener('drop', (e) => {
  e.preventDefault(); depth = 0; document.body.classList.remove('dragging');
  const file = e.dataTransfer.files[0], link = e.dataTransfer.getData('text/uri-list') || e.dataTransfer.getData('text/plain');
  if (file) dropFile(file); else if (link) { reset(); paint(); start(link.trim().split('\n')[0]); }
});
addEventListener('keydown', (e) => {
  if (e.target.matches?.('input, select')) return;
  const list = kicks(), i = list.indexOf(view?.shot);
  if (e.key === 'n') ask(true); else if (e.key === 'Escape') { ask(false); pinned = false; if (view?.frame != null && view.until === null) view.until = 0; else if (view?.until > now() + 1e5) view.until = 0; }
  else if (e.key === 'ArrowRight' && list.length) pin(list[(i + 1) % list.length]); else if (e.key === 'ArrowLeft' && list.length) pin(list[(Math.max(i, 0) - 1 + list.length) % list.length]);
  else if (e.key === ' ') video.paused ? (view?.frame != null ? (pinned = true, play(view.shot), paint()) : run()) : video.pause(); else return;
  e.preventDefault();
});
new ResizeObserver(fit).observe($('stage'));
paint(); if (location.hash.length > 1) listen(location.hash.slice(1));
