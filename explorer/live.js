// The live page: events in, picture out. The event format is in README.md. Events with an unknown "step" are ignored.
import { pack, projectIn, depthOf, line, skeleton, scene, at } from './geometry.js';

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const { pitch: PITCH, bones: BONES } = await (await fetch('data.json')).json();
const CONFIG = await (await fetch('api/config')).json();
const CALM = matchMedia('(prefers-reduced-motion: reduce)');
const css = getComputedStyle(document.documentElement), colour = (k) => css.getPropertyValue(`--${k}`).trim();
const AUTO = colour('auto'), GOOD = colour('good'), BODY = colour('body'), SOLID = colour('solid'), TRAIL = colour('ball');
const COCO = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [11, 12], [5, 11], [6, 12], [11, 13], [13, 15], [12, 14], [14, 16], [15, 17], [16, 18]];      // 17 and 18: the toes, where the run has them
const withToes = (q, from, i) => { const t = [from.left_toe, from.right_toe].map((p) => (i === undefined ? p : p?.[i]) ?? null); return q && [...q, ...t]; };
const bonesFor = (q) => q.length >= 17 ? COCO : q.length === 12 ? COCO.map((e) => e.map((i) => i - 5)) : BONES;
const video = $('video'), canvas = $('draw'), g = canvas.getContext('2d');

// ---- what is known so far
const fresh = () => ({
  meta: null, shots: [], cutsDone: false, pick: new Map(), contact: new Map(), camera: new Map(), joints: new Map(), looked: new Map(), crops: new Map(), body: new Map(), poses: new Set(), solid: null, seq: null, seqRuns: false, ball: null,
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
  joints(e) {      // `pose_name`: the model that drew them. one frame {frame, xy} or many {frames: {"123": [[x, y], ...]}}
    const m = S.joints.get(e.shot) ?? {}; S.joints.set(e.shot, m); if (e.pose_name) S.poses.add(e.pose_name);
    Object.assign(m, e.frames ?? (e.frame != null && e.xy ? { [e.frame]: withToes(e.xy, e) } : {}));
    S.looked.set(e.shot, !!(e.frames ?? e.xy)); if (e.crop) S.crops.set(e.shot, e.crop);
    if (e.frame == null) { if (!busy()) play(e.shot); return; }
    if (view?.shot === e.shot && view.frame === e.frame) { label(); if (view.until) view.until = Math.max(view.until, now() + 2.5); }      // he appears on the picture already on show
    else if (e.xy && !queue.some((q) => q.shot === e.shot)) show({ shot: e.shot, frame: e.frame, why: 'joints', ms: 2500 });
  },
  body3d(e) {      // one body at the kick {verdict, joints: 17 in metres, views}; or many: frames: frame numbers of the video, xyz: 16 joints in metres for each, ball: a point for each (optional)
    if (e.verdict) {
      S.solid = e = { ...e, joints: withToes(e.joints, e) }; verdict3d(e);
      for (const v of e.views ?? []) if (v.used && v.xy) S.joints.set(v.shot, { ...S.joints.get(v.shot), [v.frame]: withToes(v.xy, v) });      // the person and the sides the views agreed on
      label(); return;
    }
    if (!e.frames?.length) return;
    S.body.set(e.shot, { t: e.frames, xyz: e.xyz, ball: e.ball && { t: e.frames, xyz: e.ball } }); lastBody = e.shot;
  },
  body3d_seq_started() { S.seqRuns = true; },
  body3d_seq(e) {      // the body through the kick: {verdict, times: seconds from contact, joints: 17 in metres for each time, views: [{shot, used, frames, cameras}, one of each for every time]}
    S.seqRuns = false; S.seq = e = { ...e, joints: e.joints && e.joints.map((q, i) => withToes(q, e, i)) }; seqAt = 0; seqPlays = !CALM.matches; verdictSeq(e); if (!e.joints) return;
    for (const v of e.views) if (v.used && v.frames.some((f) => f != null)) film.want(v);
    if (!pinned) { queue = []; const v = e.views.find((v) => v.used && v.shot === e.reference_shot) ?? e.views.find((v) => v.used); if (v) showSeq(v.shot, SEQ_LOOP * 2); }
  },
  ball(e) {      // after the sequence: {verdict, radius, contact: {position}, launch: {use, start, velocity, speed_kmh}, views: [{shot, frame, xy, flight: [{frame, xy}]}]}, xy in a 1920x1080 picture
    if (e.launch?.use && e.verdict !== 'good') e = { ...e, launch: { ...e.launch, use: false } };      // runs stored before `use` asked for a good verdict
    S.ball = e; for (const old of document.querySelectorAll('#verdict3d .shotspeed')) old.remove();
    if (!e.contact) $('verdict3d').append(el('div', { className: 'shotspeed' }, 'Ball: not found', el('p', { textContent: /^failed: POST/.test(e.why?.[0]) ? 'SAM 3 did not answer' : short(e.why?.[0]) })));
    else if (e.launch?.use) $('verdict3d').append(el('div', { className: 'shotspeed' }, 'Ball ', el('b', { textContent: `${e.launch.speed_kmh} km/h` }), ` ${Math.round(e.launch.speed_ms)} m/s, ${e.verdict}`));
    else $('verdict3d').append(el('div', { className: 'shotspeed' }, el('p', { textContent: 'Ball found, speed not reliable' })));
  },
  done(e) { S.done = e; },
  error(e) { fail(e.message); },
  end() { S.stopT = seconds(); S.over = true; stream?.close(); tour(); },
};
const SHOWN = { cuts: 0, pick: 1, contact: 2, camera: 3, joints: 4, body3d: 5, body3d_seq: 6 };
function handle(e) {
  const h = Object.hasOwn(HANDLE, e.step) && HANDLE[e.step];
  if (!h) { if (!S.unknownSeen.has(e.step)) { S.unknownSeen.add(e.step); console.info('No handler for step', e.step); } return; }
  if (typeof e.t === 'number' && S.base !== null) {
    S.base = Math.min(S.base, now() - e.t / S.speed);       // after a reload old events come in a burst: the latest one sets the clock
    if (e.step in SHOWN) { S.first[e.step] ??= e.t - (e.seconds ?? 0); S.last[e.step] = e.t; }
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
  ['Joints', 'joints', () => S.looked.size, () => S.looked.size ? solved().length : null, () => false],
  ['3D', 'body3d', () => S.solid ? 1 : S.body.size, () => null, () => S.looked.size > 0 && stageDone(4)],
  ['Motion', 'body3d_seq', () => S.seq ? 1 : 0, () => null, () => S.seqRuns],      // only shown in runs that have it
];
const solved = () => [...S.camera.values()].filter((c) => c.accepted);
function stageDone(i) {
  const [, step, n, of] = STAGES[i];
  if (i === 0) return S.cutsDone || (!!S.done && n() > 0);
  if (step === 'body3d_seq') return !!S.seq;
  if (i > 3 && S.solid) return true;
  if (i === 4 && S.looked.size) return stageDone(3) && n() >= (of() ?? 0);
  if (i > 3) return !!S.done && n() > 0;
  return step in S.last ? stageDone(i - 1) && n() >= of() : i > 1 && stageDone(i - 1) && of() === 0;
}
const cells = [null, ...STAGES].map((s) => { const c = el('li', {}, el('b', { textContent: s?.[0] ?? '' }), el('span')); c.style.flexGrow = !s ? 0.6 : s[1] === 'joints' || s[1].startsWith('body3d') ? 0.55 : 1; $('stages').append(c); return c; });
const poseShort = (name) => /fine-tuned/.test(name) ? 'Fine-tuned' : name.split(' ')[0];      // stock RF-DETR keeps the plain name
const setText = (e, t) => { if (e.textContent !== t) e.textContent = t; };
const setClass = (e, c) => { if (e.className !== c) e.className = c; };
function strip() {
  const c = cells[0]; c.hidden = !S.got;
  if (S.got) { setText(c.firstChild, S.got.name); setClass(c, S.got.done ? 'done' : S.failed ? 'failed' : 'running'); setText(c.lastChild, S.got.done ? (S.got.saved ? 'saved copy' : `${S.got.took.toFixed(1)} s`) : `${Math.round(S.got.percent)}%`); }
  STAGES.forEach(([, step, n, of, ready], i) => {
    const c = cells[i + 1], done = stageDone(i), seen = step in S.first, from = i === 0 ? 0 : Math.min(S.first[step] ?? Infinity, stageDone(i - 1) ? S.last[STAGES[i - 1][1]] ?? Infinity : Infinity);
    let cls = '', text = i > 3 ? 'next' : 'waiting';
    if (step === 'body3d_seq') c.hidden = !S.seq && !S.seqRuns;
    if (done && (step === 'body3d' ? S.solid : step === 'body3d_seq' ? S.seq : null)?.verdict === 'refused') { cls = 'failed'; text = 'refused'; }
    else if (done) { cls = 'done'; text = seen ? `${Math.max(0, S.last[step] - from).toFixed(1)} s` : 'none'; }
    else if (S.over && S.failed && (seen || ready())) { cls = 'failed'; text = 'stopped'; }
    else if (S.over) text = i > 3 ? 'next' : 'not run';
    else if (seen || ready()) { cls = 'running'; text = of() ? `${n()} of ${of()}` : n() ? `${n()} shot${n() === 1 ? '' : 's'}` : i === 0 ? `${seconds().toFixed(0)} s` : 'running'; }
    if (step === 'joints') { c.title = [...S.poses].join(' and '); if (seen && S.poses.size) text = `${S.poses.size > 1 ? 'Mixed' : poseShort([...S.poses][0])} ${text}`; c.style.flexGrow = /^Fine/.test(text) ? 0.9 : 0.55; }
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
    const [cls, text] = cam?.accepted ? ['solved', S.looked.has(i) ? S.looked.get(i) ? 'Joints' : 'Joints missed' : 'Camera'] : cam?.frame != null ? ['refused', 'Camera missed'] : c ? c.frame != null ? ['contact', 'Contact'] : ['', 'Contact missed'] : ['', ''];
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
const busy = () => pinned || queue.length > 0 || view?.frame != null || !!view?.seq;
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
const seqView = (shot) => S.seq?.joints ? S.seq.views.find((v) => v.shot === shot && v.used && v.frames.some((f) => f != null)) : null;
function showSeq(shot, ms) { view = { shot, seq: seqView(shot), until: ms ? now() + ms : 1e12 }; film.first(shot); video.pause(); video.loop = false; settled = true; label(); }
function pin(shot) {
  if (!S.meta) return;
  if (pinned && view?.shot === shot) { pinned = false; view.seq || view.frame != null ? play(shot) : whole(); if (S.over) pinned = true; paint(); return; }
  pinned = true; queue = []; if (seqView(shot)) { showSeq(shot); paint(); return; }
  const v = best(shot); v ? hold(v) : play(shot); paint();
}
function tour() { if (S.seq?.joints) { if (!busy()) showSeq(S.seq.reference_shot, SEQ_LOOP); return; } touring = !!S.done && [...S.camera.values()].some((c) => c.accepted); if (!touring && !busy()) whole(); }      // after the end: go round the solved cameras
function step() {
  if (!S.meta) { strip(); return; }
  const t = now(), f = video.currentTime * S.meta.fps;
  if (view?.seq) {      // the next view, or whatever waits, once it has been round
    if (!pinned && (queue.length || t > view.until)) {
      const all = S.seq.views.filter((v) => seqView(v.shot)).map((v) => v.shot);
      if (queue.length) hold(queue.shift()); else showSeq(all[(all.indexOf(view.shot) + 1) % all.length], SEQ_LOOP);
      paint();
    }
  } else if (view?.frame != null) {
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
  if (view?.seq) { F.className = 'seq'; F.replaceChildren('3D on the picture', el('small', { id: 'moment' })); return; }
  if (!w) { F.replaceChildren(); return; }
  F.replaceChildren({ contact: 'Contact', solved: 'Camera solved', refused: 'Camera refused', joints: 'Joints' }[w]);
  const c = S.contact.get(view.shot)?.frame, d = c != null ? view.frame - c : 0;
  if (w === 'solved' && d) F.append(el('small', { textContent: `${Math.abs(d)} frames ${d > 0 ? 'after' : 'before'} contact` }));
  if (w === 'refused' || w === 'contact' || !S.joints.get(view.shot)?.[view.frame]) return;
  const v = S.solid?.joints && S.solid.views.find((x) => x.shot === view.shot && x.used);
  if (w === 'solved') F.append(el('small', { className: 'k2d', textContent: 'Joints in this picture' }));
  if (v) F.append(el('small', { className: 'k3d', textContent: `3D body, ${v.miss_px.toFixed(v.miss_px < 10 ? 1 : 0)} px off` }));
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
  if (view?.seq) { renderSeq(); return; }
  if (!settled) return;      // the picture still belongs to another frame
  const f = view?.frame ?? shownFrame, cam = S.camera.get(view?.shot), box = size();
  const scaled = (from) => (p) => p && [(p[0] + 0.5) * W / from[0], (p[1] + 0.5) * H / from[1]];
  let over = null;
  if ((view?.why === 'solved' || view?.why === 'joints') && cam?.c && cam.frame === f) {
    const cs = cam.camera.size ?? box, to = scaled(cs), grow = CALM.matches ? 1 : Math.min(1, (now() - since) / 1.1), u = W / 1000;
    for (const [c, w] of [['#0c0e1299', 6 * u], [AUTO, 3 * u]]) for (const l of PITCH) line(g, l.slice(0, Math.max(2, Math.ceil(l.length * grow))).map((p) => to(projectIn(cam.c, p, cs))), c, w);
    const b = S.body.get(view.shot), q = b && at(b, f, 4);
    if (q) skeleton(g, q.map((p) => to(projectIn(cam.c, p, cs))), BONES, BODY, 4 * u);
    if (S.solid?.joints && S.solid.views.some((v) => v.shot === view.shot && v.used)) over = S.solid.joints.map((p) => p && to(projectIn(cam.c, p, cs)));
  }
  const J = S.joints.get(view?.shot), j = J && (J[f] ?? (video.paused ? null : J[f - 1]));
  if (j) skeleton(g, j.map(scaled(box)), bonesFor(j), GOOD, W / 300);
  if (over) skeleton(g, over.map((p, i) => i < 5 ? null : p), sureBones(), SOLID, W / 550);      // thinner, on top: green shows where they differ
  const ball = view?.frame === f ? seenBall(view.shot, f, cam?.c) : null;
  if (ball) ring([(ball.xy[0] + 0.5) * W / 1920, (ball.xy[1] + 0.5) * H / 1080], ball.r * W / 1920, W / 550);
  if (j && view?.frame === f && S.crops.has(view.shot)) closeUp(S.crops.get(view.shot), j, over, box, ball);
}
// ---- the ball: where it was at contact, then along the flight worked out for it
const FLIGHT = 0.21;      // seconds after contact the flight was measured over
const flightAt = (t) => S.ball.launch.start.map((x, k) => x + S.ball.launch.velocity[k] * t - (k === 2 ? 4.905 * t * t : 0));
function ballAt(t) {      // null: not known then
  if (!S.ball?.contact) return null;
  return t <= 0.009 ? S.ball.contact.position : S.ball.launch?.use && t <= FLIGHT ? flightAt(t) : null;
}
function seenBall(shot, frame, c) {      // {xy, r}: the ball as found in this picture, in 1920x1080 pixels
  const v = S.ball?.contact && S.ball.views.find((x) => x.shot === shot); if (!v || !c) return null;
  const xy = v.at_contact && v.frame === frame ? v.xy : S.ball.launch?.use ? v.flight.find((f) => f.frame === frame)?.xy : null;
  return xy && { xy, r: Math.max(5, 1.5 * S.ball.radius * c[12] / depthOf(c, S.ball.contact.position)) };
}
function ring(q, r, w) {
  for (const [col, k] of [['#0c0e12b0', w + 3], ['#fff', w]]) { g.beginPath(); g.arc(q[0], q[1], r, 0, 7); g.strokeStyle = col; g.lineWidth = k; g.stroke(); }
}
function closeUp(crop, j, over, [w, h], ball) {      // the kicker enlarged in the corner away from him, with the same joints
  const X = j.filter(Boolean).map((p) => p[0]), Y = j.filter(Boolean).map((p) => p[1]), half = Math.max(Math.max(...X) - Math.min(...X), Math.max(...Y) - Math.min(...Y)) * 0.75;
  const mid = [(Math.max(...X) + Math.min(...X)) / 2, (Math.max(...Y) + Math.min(...Y)) / 2], x0 = Math.max(crop[0], mid[0] - half), y0 = Math.max(crop[1], mid[1] - half), x1 = Math.min(crop[2], mid[0] + half), y1 = Math.min(crop[3], mid[1] + half);
  const e = H * 0.62, a = Math.min(e / (x1 - x0), e / (y1 - y0)), bw = (x1 - x0) * a, bh = (y1 - y0) * a, left = (x0 + x1) / 2 > w / 2 ? W * 0.012 : W * 0.988 - bw, top = H * 0.98 - bh;
  g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.strokeRect(x0 * W / w, y0 * H / h, (x1 - x0) * W / w, (y1 - y0) * H / h);
  g.save(); g.beginPath(); g.rect(left, top, bw, bh); g.clip(); g.imageSmoothingQuality = 'high';
  g.drawImage(video, x0, y0, x1 - x0, y1 - y0, left, top, bw, bh);
  const from = (p) => p && [left + (p[0] + 0.5 - x0) * a, top + (p[1] + 0.5 - y0) * a], back = (p) => p && from([p[0] * w / W - 0.5, p[1] * h / H - 0.5]);
  skeleton(g, j.map((p, i) => i < 5 && j.length >= 17 ? null : from(p)), bonesFor(j), GOOD, e / 60);
  if (over) skeleton(g, over.map((p, i) => i < 5 ? null : back(p)), sureBones(), SOLID, e / 110);
  if (ball) ring(from([(ball.xy[0] + 0.5) * w / 1920 - 0.5, (ball.xy[1] + 0.5) * h / 1080 - 0.5]), ball.r * w / 1920 * a, e / 110);
  g.restore(); g.strokeRect(left, top, bw, bh);
}
// ---- the 3D body through the kick: one clock for the 3D panel and the picture
const SLOW = 6, REST = 0.8;      // times slower than life; seconds held at the end
const SEQ_LOOP = 0.75 * SLOW + REST;
let seqAt = 0, seqPlays = true, seqTime = now(), seqRest = 0;      // seqAt: seconds since the first moment
const seqSpan = () => S.seq.times[S.seq.times.length - 1] - S.seq.times[0];
const seqIndex = () => { const t = S.seq.times[0] + seqAt; let k = 0; S.seq.times.forEach((x, i) => { if (Math.abs(x - t) < Math.abs(S.seq.times[k] - t)) k = i; }); return k; };
function seqTick() {
  const t = now(), d = Math.min(0.1, t - seqTime); seqTime = t; if (!S.seq?.joints) return;
  if (seqPlays && !scrubbing) {
    if (seqAt >= seqSpan()) { seqRest += d; if (seqRest > REST) { seqAt = 0; seqRest = 0; } } else seqAt = Math.min(seqSpan(), seqAt + d / SLOW);
  }
  $('scrub').value = 1000 * seqAt / seqSpan(); setText($('playseq'), seqPlays ? '\u275a\u275a' : '\u25b6');
  const s = S.seq.times[seqIndex()], m = $('moment'), say = Math.abs(s) < 0.009 ? 'Contact' : `${Math.abs(s).toFixed(2)} s ${s < 0 ? 'before' : 'after'} contact`;
  setText($('when'), say); if (m) setText(m, say);
}
function bodyAt() {      // between two moments: in proportion
  const T = S.seq.times, t = T[0] + seqAt; let i = 0; while (i < T.length - 2 && T[i + 1] <= t) i++;
  const w = Math.max(0, Math.min(1, (t - T[i]) / (T[i + 1] - T[i]))), A = S.seq.joints[i], B = S.seq.joints[i + 1];
  return A.map((p, j) => p && B[j] ? p.map((v, k) => v + (B[j][k] - v) * w) : null);
}
let scrubbing = false;
$('scrub').oninput = () => { seqAt = $('scrub').value / 1000 * seqSpan(); seqRest = 0; seqPlays = false; };
$('scrub').onpointerdown = () => { scrubbing = true; }; $('scrub').onpointerup = $('scrub').onpointercancel = () => { scrubbing = false; };
$('playseq').onclick = () => { seqPlays = !seqPlays; if (seqPlays && seqAt >= seqSpan()) seqAt = 0; };
const film = {      // the pictures of each view, taken once from a hidden copy of the video, so that they can follow the 3D body without waiting
  video: el('video', { muted: true, preload: 'auto', playsInline: true }), shots: new Map(), todo: [], now: null,
  want(v) {
    const pts = v.frames.map((f, i) => f == null ? [] : S.seq.joints[i].filter(Boolean).map((p) => projectIn(v.cameras[i], p, [1920, 1080])).filter(Boolean));
    const side = 1.35 * Math.max(...pts.filter((q) => q.length).flatMap((q) => [0, 1].map((k) => Math.max(...q.map((p) => p[k])) - Math.min(...q.map((p) => p[k])))));
    const mid = pts.map((q) => q.length ? [0, 1].map((k) => (Math.max(...q.map((p) => p[k])) + Math.min(...q.map((p) => p[k]))) / 2) : null);
    this.shots.set(v.shot, { pics: new Map(), side, mid });
    v.frames.forEach((f, i) => { if (f != null && !this.todo.some((x) => x.f === f)) this.todo.push({ shot: v.shot, f, i }); });
    if (this.video.getAttribute('src') !== (blob ?? S.meta.url)) this.video.src = blob ?? S.meta.url;
    this.next();
  },
  first(shot) { this.todo.sort((a, b) => (b.shot === shot) - (a.shot === shot)); },
  next() {
    if (this.now || !this.todo.length || this.video.readyState < 1) return;
    this.now = this.todo.shift(); this.video.currentTime = (this.now.f + 0.25) / S.meta.fps;
  },
  take() {
    const x = this.now, s = x && this.shots.get(x.shot); this.now = null;
    if (s) {
      const [w, h] = size(), k = w / 1920, big = el('canvas', { width: 1280, height: 720 }), near = el('canvas'), c = s.mid[x.i], n = Math.round(Math.min(900, s.side * k));
      big.getContext('2d').drawImage(this.video, 0, 0, 1280, 720);
      near.width = near.height = Math.max(1, n);
      near.getContext('2d').drawImage(this.video, (c[0] - s.side / 2) * k, (c[1] - s.side / 2) * h / 1080, s.side * k, s.side * h / 1080, 0, 0, n, n);
      s.pics.set(x.f, { big, near, c });
    }
    this.next();
  },
  clear() { this.shots.clear(); this.todo = []; this.now = null; this.video.removeAttribute('src'); this.video.load(); },
};
film.video.onloadedmetadata = () => film.next(); film.video.onseeked = () => film.take();
function renderSeq() {
  const v = view.seq, have = film.shots.get(view.shot); if (!have) return;
  let i = seqIndex(); const near = (k) => v.frames[k] != null && have.pics.has(v.frames[k]);
  if (!near(i)) { let best = -1; for (let k = 0; k < v.frames.length; k++) if (near(k) && (best < 0 || Math.abs(k - i) < Math.abs(best - i))) best = k; if (best < 0) return; i = best; }      // not read yet, or this view does not have that moment: the nearest one it has
  const pic = have.pics.get(v.frames[i]), J = S.seq.joints[i], foot = S.seq.names.indexOf(S.seq.kicking_foot), on = (p) => p && projectIn(v.cameras[i], p, [1920, 1080]);
  const path = S.seq.joints.slice(0, i + 1).map((q) => on(q[foot])), q = J.map((p, k) => k < 5 ? null : on(p));
  g.drawImage(pic.big, 0, 0, W, H);
  const to = (p) => p && [(p[0] + 0.5) * W / 1920, (p[1] + 0.5) * H / 1080];
  line(g, path.map(to), TRAIL, W / 420); skeleton(g, q.map(to), COCO, SOLID, W / 420);
  const ball = seenBall(view.shot, v.frames[i], v.cameras[i]); if (ball) ring(to(ball.xy), ball.r * W / 1920, W / 550);
  const e = H * 0.62, left = pic.c[0] > 960 ? W * 0.012 : W * 0.988 - e, top = H * 0.98 - e, a = e / have.side, back = (p) => p && [left + (p[0] + 0.5 - pic.c[0] + have.side / 2) * a, top + (p[1] + 0.5 - pic.c[1] + have.side / 2) * a];
  g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.strokeRect(...to([pic.c[0] - have.side / 2, pic.c[1] - have.side / 2]), have.side * W / 1920, have.side * H / 1080);
  g.save(); g.beginPath(); g.rect(left, top, e, e); g.clip(); g.imageSmoothingQuality = 'high'; g.drawImage(pic.near, left, top, e, e);
  line(g, path.map(back), TRAIL, e / 90); skeleton(g, q.map(back), COCO, SOLID, e / 100); if (ball) ring(back(ball.xy), ball.r * a, e / 110); g.restore(); g.strokeRect(left, top, e, e);
}
const sureBones = () => { const no = new Set(S.solid.doubtful.map((n) => S.solid.names.indexOf(n))); return COCO.filter(([a, b]) => !no.has(a) && !no.has(b)); };
if ('requestVideoFrameCallback' in video) { const tick = (_, m) => { if (S.meta) shownFrame = Math.round(m.mediaTime * S.meta.fps); video.requestVideoFrameCallback(tick); }; video.requestVideoFrameCallback(tick); }
let turn = -0.9, tilt = 0.22, held = null, hadBody = false;
const three = $('three');
three.onpointerdown = (e) => { held = [e.clientX, e.clientY]; three.setPointerCapture(e.pointerId); };
three.onpointermove = (e) => { if (!held) return; turn -= (e.clientX - held[0]) * 0.01; tilt = Math.max(0.02, Math.min(1.5, tilt + (e.clientY - held[1]) * 0.008)); held = [e.clientX, e.clientY]; };
three.onpointerup = three.onpointercancel = () => { held = null; };
function verdict3d(e) {
  const V = $('verdict3d'), n = (e.views ?? []).filter((v) => v.used).length; V.hidden = !e; if (!e) return;
  V.className = e.verdict;
  V.replaceChildren(el('b', { textContent: { good: '3D: good', rough: '3D: rough', refused: 'No 3D' }[e.verdict] }), ...(e.joints ? [el('span', { textContent: `${n} views` })] : []),
    ...(e.verdict === 'good' ? [] : [el('p', { textContent: e.verdict === 'refused' ? reason(e) : `${reason(e)}${e.doubtful.length ? '. Dashed: not sure' : ''}` })]));
}
function verdictSeq(e) {
  $('seqbar').hidden = !e.joints;
  if (!e.joints) { $('verdict3d').append(el('p', { className: 'noseq', textContent: `No motion: ${reason(e)}` })); return; }
  const V = $('verdict3d'), n = e.views.filter((v) => v.used).length; V.hidden = false; V.className = e.verdict;
  V.replaceChildren(el('b', { textContent: `3D: ${e.verdict}` }), el('span', { textContent: `${n} views` }), ...(e.verdict === 'good' ? [] : [el('p', { textContent: reason(e) })]));
}
function reason(e) {      // the first failed check in a few words; the event has them all
  const w = e.why?.[0] ?? '', say = [['views at each', 'Too few views'], ['length, s', 'Short'], ['limbs keep', 'Limb lengths drift'], ['joints found', 'Joints missing'], ['shaking', 'It shakes'], ['speed of each', 'Replay speed unsure'], ['kicking foot', 'Foot speed unlikely'],
    ['same body', 'Differs from the body at contact'], ['no 3D body', 'No body at contact'], ['no joints', 'No joints'], ['fewer than 2', 'Needs 2 views'], ['all views', 'Needs 2 cameras'], ['views:', 'Too few views agree'], ['body joints', 'Joints missing'], ['miss against', 'Off the pictures'], ['standing height', 'Wrong height'], ['left and right limbs', 'Left and right limbs differ'],
    ['left is left', 'Left or right unclear'], ['joints without', 'Views disagree on some joints'], ['no limb', 'One limb seen twice'], ['feet', 'Feet below the grass'], ['on the pitch', 'Off the pitch']];
  if (/^(no|only 1) view/.test(w)) return 'Needs 2 views';
  return say.find(([k]) => w.startsWith(k))?.[1] ?? short(w.charAt(0).toUpperCase() + w.slice(1));
}
function solid3d(e, seq) {      // the body at the kick, on a patch of grass, with the pitch lines near it
  const w = three.clientWidth, h = three.clientHeight, r = devicePixelRatio || 1, c = three.getContext('2d'); if (!w || !h) return;
  if (three.width !== Math.round(w * r) || three.height !== Math.round(h * r)) { three.width = Math.round(w * r); three.height = Math.round(h * r); }
  c.setTransform(r, 0, 0, r, 0, 0); c.clearRect(0, 0, w, h); c.lineCap = c.lineJoin = 'round';
  const J = e.joints, have = J.filter(Boolean), mid = seq?.mid ?? [0, 1].map((k) => have.reduce((s, p) => s + p[k], 0) / have.length);
  const ct = Math.cos(turn), st = Math.sin(turn), cp = Math.cos(tilt), sp = Math.sin(tilt), far = 7, top = seq ? $('verdict3d').offsetHeight : 0, room = seq ? Math.max(60, h - top - $('seqbar').offsetHeight - 16) : h, f = seq ? Math.min(room * 2.7, w * 3.4) : Math.min(h * 1.9, w * 3.4);      // with controls: between the verdict and the controls
  const to = (p) => { const x = p[0] - mid[0], y = p[1] - mid[1], z = p[2] - 0.8, a = x * ct + y * st, d = -x * st + y * ct, k = far + d * cp - z * sp; return k < 0.5 ? null : [w / 2 + f * a / k, top + room * (seq ? 0.55 : 0.6) - f * (z * cp + d * sp) / k, k]; };
  const disc = (p, size, col) => { const q = p && to(p); if (q) { c.beginPath(); c.arc(q[0], q[1], size * f / q[2], 0, 7); c.fillStyle = col; c.fill(); } };
  c.beginPath(); for (let i = 0; i < 48; i++) { const q = to([mid[0] + 3.5 * Math.cos(i / 48 * 2 * Math.PI), mid[1] + 3.5 * Math.sin(i / 48 * 2 * Math.PI), 0]); if (q) c.lineTo(q[0], q[1]); } c.fillStyle = '#1f5b36'; c.fill();
  for (const l of PITCH) line(c, l.map((p) => Math.hypot(p[0] - mid[0], p[1] - mid[1]) < 16 ? to(p) : null), '#dfe5ee', 2.5);
  if (seq) { line(c, seq.path.map((p) => p && to(p)), `${TRAIL}55`, 3); line(c, seq.path.slice(0, seq.now + 1).concat([seq.foot]).map((p) => p && to(p)), TRAIL, 6); }
  const sure = new Set(seq ? COCO : sureBones()), low = (p) => p && to([p[0], p[1], 0]);
  for (const [a, b] of COCO) if (J[a] && J[b]) line(c, [low(J[a]), low(J[b])], '#0c0e1270', 6);
  const neck = J[5] && J[6] && J[5].map((v, k) => (v + J[6][k]) / 2), face = J.slice(0, 5).filter(Boolean), head = face.length ? [0, 1, 2].map((k) => face.reduce((s, p) => s + p[k], 0) / face.length) : null;
  for (const b of COCO) if (J[b[0]] && J[b[1]]) { const ok = sure.has(b); c.setLineDash(ok ? [] : [4, 9]); line(c, [to(J[b[0]]), to(J[b[1]])], ok ? SOLID : `${SOLID}aa`, ok ? 7 : 4); }
  c.setLineDash([]);
  if (neck && head) line(c, [to(neck), to(head)], SOLID, 7);
  disc(head, 0.11, SOLID);
  const t = seq ? seq.t : 0, ball = ballAt(t), q = ball && to(ball), size = q && Math.max(4, S.ball.radius * f / q[2]);
  if (!q) return;
  if (t > 0.009) line(c, Array.from({ length: 12 }, (_, i) => to(flightAt(t * i / 11))), '#ffffff80', 2.5);
  c.beginPath(); c.arc(q[0], q[1], size, 0, 7); c.lineWidth = 2;
  if (t < -0.009) { c.strokeStyle = '#ffffff90'; c.stroke(); }      // before contact: only where it will be hit
  else { c.fillStyle = '#fff'; c.fill(); c.strokeStyle = '#0c0e12'; c.stroke(); }
}
let seqFrame = null;      // where the 3D panel looks: along with the body, smoothly
function draw3d() {
  if (S.seq?.joints) {
    const e = S.seq, foot = e.names.indexOf(e.kicking_foot);
    if (seqFrame?.of !== e) {
      const mean = (ps) => [0, 1].map((k) => ps.reduce((s, p) => s + p[k], 0) / ps.length), at = e.joints.map((q) => mean(q.filter(Boolean)));
      seqFrame = { of: e, at: at.map((_, i) => mean(at.slice(Math.max(0, i - 6), i + 7))), path: e.joints.map((q) => q[foot]) };
    }
    $('three-label').textContent = ''; hadBody = true; if (!held && !CALM.matches) turn += 0.0015;
    const J = bodyAt(), T = e.times[0] + seqAt, now = Math.max(0, e.times.findLastIndex((x) => x <= T)), a = seqFrame.at[now], b = seqFrame.at[now + 1] ?? a, w = now + 1 < e.times.length ? (T - e.times[now]) / (e.times[now + 1] - e.times[now]) : 0;
    solid3d({ joints: J }, { mid: a.map((v, k) => v + (b[k] - v) * w), path: seqFrame.path, now, foot: J[foot], t: T }); return;
  }
  if (S.solid && !S.body.size) {
    $('three-label').textContent = '';
    if (!S.solid.joints) { if (hadBody) three.width = three.width; hadBody = false; return; }
    if (!held && !CALM.matches) turn += 0.003;
    hadBody = true; solid3d(S.solid); return;
  }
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
  seqTick(); render(); draw3d(); requestAnimationFrame(loop);
}());

// ---- starting a run
function load(url) { video.src = url; video.loop = true; run(); }
video.onerror = () => { if (video.getAttribute('src')) fail('This browser cannot play the video'); };
video.onloadedmetadata = fit;
function reset() {
  stream?.close(); stream = null; if (blob) URL.revokeObjectURL(blob); blob = null; S = fresh(); ticket++;
  view = null; queue = []; pinned = touring = false; settled = true; lastBody = null; wants.clear(); grabbing = null; film.clear(); $('seqbar').hidden = true;
  for (const v of [video, grab]) { v.pause(); v.removeAttribute('src'); v.load(); }
  for (const n of nodes.values()) n.remove(); nodes.clear();
  for (const id of ['verdict', 'says', 'flash']) $(id).textContent = ''; $('verdict').className = $('flash').className = '';
  $('error').hidden = $('replay').hidden = $('verdict3d').hidden = true; g.clearRect(0, 0, W, H); ask(false);
}
async function start(source) {
  const mine = ticket;
  try {
    const r = await (await fetch('api/run', { method: 'POST', body: JSON.stringify({ source, mode: $('mode').value, ...(CONFIG.poses && $('mode').value === 'live' ? { pose: $('pose').value } : {}) }) })).json();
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
$('pose').append(...Object.entries(CONFIG.poses ?? {}).map(([k, name]) => el('option', { value: k, textContent: name, selected: k === CONFIG.pose })));
const poseShows = () => { $('pose').hidden = !CONFIG.poses || $('mode').value !== 'live'; };      // only a live run draws joints anew; a server from before this choice has no `poses`
$('mode').onchange = poseShows; poseShows();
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
  else if (e.key === ' ' && view?.seq) seqPlays = !seqPlays; else if (e.key === ' ') video.paused ? (view?.frame != null ? (pinned = true, play(view.shot), paint()) : run()) : video.pause(); else return;
  e.preventDefault();
});
new ResizeObserver(fit).observe($('stage'));
paint(); if (location.hash.length > 1) listen(location.hash.slice(1));
