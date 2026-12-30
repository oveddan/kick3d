import { project, depthOf, at } from './geometry.js';

const D = await (await fetch('data.json')).json();
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const css = getComputedStyle(document.documentElement), C = Object.fromEntries(['auto', 'auto2', 'hand', 'bad', 'body'].map((k) => [k, css.getPropertyValue(`--${k}`).trim()]));
const BALL = '#fff27a', video = $('video'), VIEWS = Object.keys(D.contact);

// ---- what can be drawn on the video, and what each step turns on
const DRAW = {
  pitch: ['Pitch, hand camera', C.hand], autopitch: ['Pitch, auto camera', C.auto], sam: ['SAM 3D Body', C.auto], rf: ['RF-DETR', C.auto2],
  marks: ['Hand marks', C.hand], body: ['3D body', C.body], ball: ['Ball', BALL], zoom: ['Zoom', '#e9edf3'],
};
const STEPS = [
  { name: 'Cut into shots', go: 2802, draw: [], rows: ['shots', 'ours', 'transnet'],
    say: 'Splits the video where the picture changes. On 8 videos, TransNetV2 found 117 of 122 changes with 1 false alarm; ours 114 with 10.' },
  { name: 'Pick the kick shots', go: 2640, draw: [], rows: ['picker'], quote: true,
    say: 'A vision model picks the shots that show the kick: 67 of 67 on 6 videos with hand-labelled cuts. Not tested on unseen videos.' },
  { name: 'Find the contact', go: 3206, draw: ['zoom'], rows: ['contact'],
    say: 'Finds the frame where foot meets ball. On target in 20 of 31 tries (2 videos, 11 shots), so the frames in use were set by hand.' },
  { name: 'Find the camera', go: 273, draw: ['pitch', 'autopitch'], rows: ['camera'],
    say: 'Works out where the camera stood from the pitch lines. Automatic: 3 of 6 new shots at contact, about 2 px from the hand one. In use: by hand.' },
  { name: 'Find the joints', go: 273, draw: ['sam', 'rf', 'marks', 'zoom'], rows: ['joints'],
    say: 'SAM 3D Body places every joint, even a hidden foot, but never says how sure it is. Stock RF-DETR is often wrong near contact.' },
  { name: 'Combine into 3D', go: 3206, draw: ['body', 'ball', 'zoom'], rows: ['body', 'camera', 'joints'],
    say: 'Joins three angles into one 3D body, drawn back onto the picture here. The body is good; the feet are the weak part.' },
  { name: 'Show it', go: 3180, draw: ['body', 'ball', 'zoom'], rows: ['body'], big: true,
    say: 'Press play, and drag the 3D view to turn it. The seven steps have never run as one chain without hand help.' },
];
const on = new Set();
let step = 0, frame = 0, wanted = null, span = [0, D.frames - 1], zoomedTo = null;

// ---- lookups
const shotAt = (f) => D.shots.find((s) => f >= s.a && f <= s.b);
const transAt = (f) => D.transitions.find((t) => t.type !== 'cut' && f >= t.a && f <= t.b);
const viewAt = (f) => D.hand[f]?.v ?? shotAt(f)?.view ?? null;
const timeAt = (f) => D.hand[f]?.t ?? null;                         // real frames from contact
// SAM 3D Body and RF-DETR ran on every 2nd frame. While playing, a result stays up for one more frame; paused, only the exact frame counts.
const perFrame = (set, f) => set[f] ?? (video.paused ? null : set[f - 1] ?? null);
const autoBody = (t) => t === null ? null : at(D.body.auto, t), handBody = (t) => t === null ? null : at(D.body.hand, t, 1.6);
const bodyAt = (t) => { const a = autoBody(t); return a ? { p: a, colour: C.body, by: 'auto' } : (a || handBody(t)) ? { p: handBody(t), colour: C.hand, by: 'hand' } : null; };
const ballAt = (t) => t === null ? null : at(D.ball, t);

// ---- the video
const clampF = (f) => Math.max(0, Math.min(D.frames - 1, Math.round(f)));
function seek(f) { frame = wanted = clampF(f); video.currentTime = (frame + 0.25) / D.fps; panel(); render(); }
function arrived(f) { if (video.seeking) return; wanted = null; if (f !== frame) { frame = clampF(f); panel(); } render(); }
let heard = 0;   // when the browser last named the frame on show
if ('requestVideoFrameCallback' in video) {
  const tick = (_, m) => { heard = performance.now(); arrived(Math.round(m.mediaTime * D.fps)); video.requestVideoFrameCallback(tick); };
  video.requestVideoFrameCallback(tick);
}
// Browsers without that call, or with the page in the background: read the clock instead.
const byClock = () => { if (performance.now() - heard > 150 && !video.seeking) arrived(clampF(Math.floor(video.currentTime * D.fps + 1e-3))); };
const poll = () => { if (!video.paused) byClock(); requestAnimationFrame(poll); }; poll();
video.ontimeupdate = byClock;
video.onseeked = () => { if (wanted !== null) { wanted = null; render(); } };
video.onplay = video.onpause = () => { $('play').textContent = video.paused ? 'Play' : 'Pause'; byClock(); render(); };
const nudge = (n) => { video.pause(); seek(frame + n); };
const toggle = () => video.paused ? video.play() : video.pause();
$('back').onclick = () => nudge(-1); $('next').onclick = () => nudge(1); $('play').onclick = toggle;
$('slow').onclick = () => { video.playbackRate = video.playbackRate === 1 ? 0.25 : 1; speed(); };
const speed = () => { const s = video.playbackRate !== 1; $('slow').classList.toggle('on', s); $('slow').textContent = s ? '0.25x' : '1x'; };
addEventListener('keydown', (e) => {
  if (e.key === 'ArrowLeft') nudge(e.shiftKey ? -10 : -1); else if (e.key === 'ArrowRight') nudge(e.shiftKey ? 10 : 1);
  else if (e.key === ' ') { if (e.target.tagName === 'BUTTON') e.target.blur(); toggle(); } else if (e.key >= '1' && e.key <= '7') choose(+e.key - 1); else return;
  e.preventDefault();
});

// ---- drawing on the video
const canvas = $('draw'), g = canvas.getContext('2d');
let W = 0, H = 0;
function fit() {
  const s = $('stage'), w = Math.min(s.clientWidth, s.clientHeight * 16 / 9);
  $('frame').style.width = `${w}px`; $('frame').style.height = `${w * 9 / 16}px`;
  const r = devicePixelRatio || 1; W = w; H = w * 9 / 16; canvas.width = W * r; canvas.height = H * r; g.setTransform(r, 0, 0, r, 0, 0);
  render();
}
// the part of the 1920 x 1080 picture on show: [left, top, scale]
function lens() {
  const base = W / 1920, t = timeAt(frame), p = on.has('zoom') && handBody(t);
  if (!p) return [0, 0, base];
  const cam = D.hand[frame].c, hip = p[8].map((v, i) => (v + p[9][i]) / 2), m = project(cam, hip);
  if (!m || m[0] < 0 || m[1] < 0 || m[0] > 1920 || m[1] > 1080) return [0, 0, base];
  const s = Math.max(base, Math.min(9 * base, H / (2.9 * cam[12] / depthOf(cam, hip)))), w = W / s, h = H / s;
  return [Math.max(0, Math.min(1920 - w, m[0] - w / 2)), Math.max(0, Math.min(1080 - h, m[1] - h / 2)), s];
}
function render() {
  if (!W) return;
  const [x0, y0, s] = lens(), base = W / 1920, k = s / base;
  video.style.transform = `translate(${-x0 * s}px, ${-y0 * s}px) scale(${k})`;
  const to = (p) => p && [(p[0] + 0.5 - x0) * s, (p[1] + 0.5 - y0) * s], notes = [];
  g.clearRect(0, 0, W, H); g.lineCap = g.lineJoin = 'round';
  // While a jump is still loading, the picture belongs to another frame: draw nothing on it.
  if (wanted === null) drawAll(to, s, notes);
  $('notes').replaceChildren(...notes.map((n) => el('span', { textContent: n })));
  const near = VIEWS.find((v) => D.contact[v] === frame), mix = transAt(frame);
  $('flash').textContent = near ? 'Contact' : mix ? { dissolve: 'Two shots mixed', sting: 'Graphic between shots' }[mix.type] : '';
  $('clock').textContent = `Frame ${frame}   ${(frame / D.fps).toFixed(2)} s`;
  $('head').style.left = `calc(174px + (100% - 174px) * ${(frame - span[0]) / (span[1] - span[0])})`; $('head').hidden = frame < span[0] || frame > span[1];
  three();
}
const path = (pts, colour, width, dash = []) => {
  g.setLineDash(dash); g.beginPath(); let pen = false;
  for (const p of pts) { if (p) { pen ? g.lineTo(...p) : g.moveTo(...p); } pen = !!p; }
  g.strokeStyle = colour; g.lineWidth = width; g.stroke(); g.setLineDash([]);
};
const dot = (p, r, colour, edge = '#0c0e12') => { if (!p) return; g.beginPath(); g.arc(...p, r, 0, 7); g.fillStyle = colour; g.fill(); g.strokeStyle = edge; g.lineWidth = 1; g.stroke(); };
function skeleton(q, bones, colour, width = 2.5) {
  for (const [a, b] of bones) if (q[a] && q[b]) path([q[a], q[b]], '#0c0e12b0', width + 2);
  for (const [a, b] of bones) if (q[a] && q[b]) path([q[a], q[b]], colour, width);
  q.forEach((p) => dot(p, width + 0.8, colour));
}
const COCO = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [11, 12], [5, 11], [6, 12], [11, 13], [13, 15], [12, 14], [14, 16]].map((e) => e.map((i) => i - 5));
function drawAll(to, s, notes) {
  const h = D.hand[frame], a = D.auto[frame], t = timeAt(frame), kick = !!viewAt(frame);
  const pick = STEPS[step].quote && D.picker.find((p) => frame >= p.a && frame <= p.b);
  if (pick) notes.push(`${pick.picked ? 'Picked' : 'Left out'}. The model said: ${pick.says}`);
  if (on.has('pitch')) {
    if (h) {
      if (h.q !== 'good') notes.push(h.q === 'fail' || h.q === 'unchecked' ? 'Hand camera failed its check here' : 'Hand camera is weak here');
      for (const l of D.pitch) path(l.map((p) => to(project(h.c, p))), C.hand, 2.5, h.q === 'fail' ? [6, 6] : []);
    } else notes.push('No camera for this frame');
  }
  if (on.has('autopitch')) {
    if (a?.c) { for (const l of D.pitch) path(l.map((p) => to(project(a.c, p))), C.auto, 1.4); notes.push(`Automatic camera: ${a.px.toFixed(1)} px from the hand one on average`); }
    else if (a) notes.push('Automatic camera refused here'); else if (kick) notes.push('Automatic camera not tried on this frame');
  }
  if (on.has('rf')) {
    const q = perFrame(D.rf, frame);
    if (q) {
      const p = q.map(to);
      q.forEach((j, i) => { g.beginPath(); g.ellipse(...p[i], j[2] * s, j[3] * s, j[4], 0, 7); g.fillStyle = `${C.auto2}26`; g.fill(); g.strokeStyle = C.auto2; g.lineWidth = 1.2; g.stroke(); });
      skeleton(p, COCO, C.auto2, 1.4);
    }
  }
  if (on.has('sam')) { const q = perFrame(D.sam, frame); if (q) skeleton(q.map(to), D.bones, C.auto, 2); }
  const lack = [on.has('sam') && !perFrame(D.sam, frame) && 'SAM 3D Body', on.has('rf') && !perFrame(D.rf, frame) && 'RF-DETR'].filter(Boolean);
  if (lack.length && video.paused) notes.push(`${lack.join(' and ')} not run on this frame`);
  if (on.has('body')) {
    const b = bodyAt(t);
    if (b) { skeleton(b.p.map((p) => to(project(h.c, p))), D.bones, b.colour); notes.push(b.by === 'auto' ? '3D body from automatic joints, cameras by hand' : '3D body from hand marks'); if (h.v === 'low' || h.v === 'goal') notes.push('This angle was not used to build it'); }
    else notes.push('No 3D body for this frame');
  }
  if (on.has('ball')) {
    const b = ballAt(t), q = b && project(h.c, b);
    if (q) { const r = Math.max(5, 0.11 * h.c[12] / depthOf(h.c, b) * s), p = to(q); g.beginPath(); g.arc(...p, r, 0, 7); g.strokeStyle = '#0c0e12'; g.lineWidth = 4; g.stroke(); g.strokeStyle = BALL; g.lineWidth = 2; g.stroke(); }
    else notes.push('No ball for this frame');
  }
  if (on.has('marks')) {
    const m = perFrame(D.marks, frame);
    if (m) for (const q of m) { const [x, y] = to(q), r = 6; for (const [c, w] of [['#0c0e12', 5], [C.hand, 2.5]]) { path([[x - r, y - r], [x + r, y + r]], c, w); path([[x - r, y + r], [x + r, y - r]], c, w); } }
    else if (video.paused) notes.push('No hand marks on this frame');
  }
  if (on.has('zoom') && !handBody(t)) notes.push('Zoom has no player position here');
}

// ---- the 3D view: goal, box, body and ball, seen from a camera you can turn
const tc = $('three'), q3 = tc.getContext('2d');
let turn = -0.9, tilt = 0.22, held = null;
tc.onpointerdown = (e) => { held = [e.clientX, e.clientY]; tc.setPointerCapture(e.pointerId); };
tc.onpointermove = (e) => { if (!held) return; turn -= (e.clientX - held[0]) * 0.01; tilt = Math.max(0.02, Math.min(1.5, tilt + (e.clientY - held[1]) * 0.008)); held = [e.clientX, e.clientY]; three(); };
tc.onpointerup = tc.onpointercancel = () => { held = null; };
function three() {
  const w = tc.clientWidth, h = tc.clientHeight, r = devicePixelRatio || 1; if (!w || !h) return;
  if (tc.width !== Math.round(w * r) || tc.height !== Math.round(h * r)) { tc.width = Math.round(w * r); tc.height = Math.round(h * r); }
  q3.setTransform(r, 0, 0, r, 0, 0); q3.clearRect(0, 0, w, h); q3.lineCap = 'round';
  const t = timeAt(frame), b = bodyAt(t), ball = ballAt(t), aim = b ? [(b.p[8][0] + b.p[9][0]) / 2, (b.p[8][1] + b.p[9][1]) / 2, 1.1] : [7, 0, 1.1];
  const ct = Math.cos(turn), st = Math.sin(turn), cp = Math.cos(tilt), sp = Math.sin(tilt), far = 7.5, f = h * 1.55;
  const to = (p) => { const x = p[0] - aim[0], y = p[1] - aim[1], z = p[2] - aim[2], a = x * ct + y * st, d = -x * st + y * ct; const depth = far + d * cp - z * sp; return depth < 0.3 ? null : [w / 2 + f * a / depth, h / 2 - f * (z * cp + d * sp) / depth, depth]; };
  const line = (a, c, colour, width) => { const p = to(a), q = to(c); if (!p || !q) return; q3.beginPath(); q3.moveTo(p[0], p[1]); q3.lineTo(q[0], q[1]); q3.strokeStyle = colour; q3.lineWidth = width; q3.stroke(); };
  for (const l of D.pitch) for (let i = 1; i < l.length; i++) line(l[i - 1], l[i], l[i][2] > 0.1 || l[i - 1][2] > 0.1 ? '#dfe5ee' : '#4d5a6c', l[i][2] > 0.1 ? 3 : 1.5);
  $('three-label').textContent = b ? '3D result. Drag to turn it.' : 'No 3D for this frame';
  if (b) {
    line([b.p[8][0], b.p[8][1], 0], [b.p[8][0] + 0.01, b.p[8][1], 0], '#000a', 14);
    for (const [i, j] of D.bones) line(b.p[i], b.p[j], b.colour, 5);
    const n = to(b.p[0]); if (n) { q3.beginPath(); q3.arc(n[0], n[1], 0.12 * f / n[2], 0, 7); q3.fillStyle = b.colour; q3.fill(); }
  }
  const o = ball && to(ball); if (o) { q3.beginPath(); q3.arc(o[0], o[1], 0.11 * f / o[2], 0, 7); q3.fillStyle = BALL; q3.fill(); }
}

// ---- the timeline
const ROWS = [
  ['shots', 'Shots', 'hand', 'by hand'], ['ours', 'Cuts, our detector', 'auto', 'auto'], ['transnet', 'Cuts, TransNetV2', 'auto', 'auto'], ['picker', 'Kick shots picked', 'auto', 'auto'],
  ['contact', 'Contact frame', 'both', 'both'], ['camera', 'Camera', 'both', 'both'], ['joints', 'Joints', 'both', 'both'], ['body', '3D body', 'both', 'both'],
];
const KIND = { live: 'Live play', replay_main_action: 'Replay of the kick', celebration: 'Celebration', crowd_bench: 'Crowd or bench', other: 'Other' };
const tracks = {};
for (const [id, name, tag, word] of ROWS) {
  const track = tracks[id] = el('div', { className: 'track' });
  $('timeline').append(el('div', { className: 'row', id: `row-${id}` }, el('div', { className: 'name' }, name, el('span', { className: `tag ${tag}`, textContent: word })), track));
}
$('timeline').append(el('div', { id: 'head' }));
const runs = (frames, gap = 2) => { const out = []; for (const f of frames.map(Number).sort((a, b) => a - b)) { const l = out[out.length - 1]; if (l && f - l[1] <= gap) l[1] = f; else out.push([f, f]); } return out; };
function timeline() {
  const [A, B] = span, pc = (f) => 100 * (f - A) / (B - A);
  const put = (id, a, b, tip, style, go = null) => {   // a block from frame a to b
    if (b < A || a > B) return;
    const e = el('div'); Object.assign(e.style, { left: `${pc(a)}%`, width: `${Math.max(0, pc(b) - pc(a))}%`, top: 0, height: '100%', ...style });
    e.dataset.tip = tip; if (go !== null) e.dataset.go = go; tracks[id].append(e);
  };
  const tick = (id, f, tip, colour, style = {}) => put(id, f, f, tip, { width: '3px', marginLeft: '-1.5px', background: colour, ...style }, f);
  const spot = (id, f, tip, colour, top, style = {}) => put(id, f, f, tip, { width: '6px', height: '6px', marginLeft: '-3px', borderRadius: '50%', top: `${top}px`, background: colour, ...style }, f);
  for (const t of Object.values(tracks)) t.replaceChildren();
  for (const s of D.shots) put('shots', s.a, s.b, `${s.view ? D.names[s.view] : KIND[s.kind]}, frames ${s.a} to ${s.b}`, { background: s.view ? '#b9821f' : '#4b4230', borderRight: '1px solid #0c0e12' });
  for (const t of D.transitions) t.type === 'cut' ? tick('shots', t.a, `Straight cut at frame ${t.a}`, '#fff', { width: '2px' })
    : put('shots', t.a, t.b, t.type === 'sting' ? 'Graphic between shots' : `Dissolve: two shots mixed, frames ${t.a} to ${t.b}`, { minWidth: '5px', background: 'repeating-linear-gradient(45deg, #fff 0 2px, #6b5a35 2px 5px)' });
  for (const id of ['ours', 'transnet']) {
    for (const c of D.cuts[id].found) tick(id, c.f, c.ok ? `Found, frame ${c.f}` : `False alarm, frame ${c.f}`, c.ok ? C.auto : C.bad);
    for (const f of D.cuts[id].missed) tick(id, f, `Missed, frame ${f}`, 'transparent', { border: `1px solid ${C.bad}`, width: '6px' });
  }
  for (const p of D.picker) put('picker', p.a, p.b, `${p.picked ? 'Picked' : 'Left out'}. The model said: ${p.says}`, { background: p.picked ? C.auto : '#232a35', borderRight: '1px solid #0c0e12' });
  for (const [v, c] of Object.entries(D.finder)) {
    c.runs.forEach((x, i) => { if (x.f !== null) spot('contact', x.f, `Automatic try ${i + 1}: frame ${x.f}, ${x.ok ? 'on target' : 'off target'}`, x.ok ? C.auto : C.bad, 0.5 + 5.5 * i, { marginLeft: '3px', width: '5px', height: '5px' }); });
    const none = c.runs.filter((x) => x.f === null).length;
    tick('contact', c.hand, `${D.names[v]}: set by hand, frame ${c.hand}. ${none ? `${none} of 3 automatic tries gave no frame.` : ''}`, C.hand);
  }
  for (const [a, b] of runs(Object.keys(D.hand).filter((f) => D.hand[f].q === 'good'))) put('camera', a, b, 'Camera solved with hand-marked lines', { background: C.hand, height: '7px', minWidth: '1px' });
  for (const [a, b] of runs(Object.keys(D.hand).filter((f) => D.hand[f].q !== 'good'), 1)) put('camera', a, b, 'Camera by hand, weak or failed its check', { background: `${C.hand}66`, height: '7px', minWidth: '1px' });
  for (const [f, a] of Object.entries(D.auto)) spot('camera', +f, a.ok ? `Automatic camera accepted, frame ${f}` : `Automatic camera refused, frame ${f}`, a.ok ? C.auto : C.bad, 9);
  for (const [a, b] of runs(Object.keys(D.sam))) put('joints', a, b, 'SAM 3D Body joints, every 2nd frame', { background: C.auto, height: '5px' });
  for (const [a, b] of runs(Object.keys(D.rf))) put('joints', a, b, 'RF-DETR joints, every 2nd frame', { background: C.auto2, height: '5px', top: '6px' });
  for (const f of Object.keys(D.marks)) put('joints', +f, +f, `Hand marks, frame ${f}`, { background: C.hand, top: '12px', height: '5px', width: '2px' }, +f);
  const has = (fn) => runs(Object.keys(D.hand).filter((f) => fn(D.hand[f].t)));
  for (const [a, b] of has(handBody)) put('body', a, b, '3D body from hand marks', { background: `${C.hand}88`, top: '9px', height: '8px' });
  for (const [a, b] of has(autoBody)) put('body', a, b, '3D body from automatic joints, cameras by hand', { background: C.body, height: '8px' });
  render();
}
function frameUnder(e) { const r = tracks.shots.getBoundingClientRect(); return span[0] + (e.clientX - r.left) / r.width * (span[1] - span[0]); }
let drag = false;
$('timeline').onpointerdown = (e) => { if (!e.target.closest('.track')) return; drag = true; video.pause(); seek(e.target.dataset.go ?? frameUnder(e)); };
addEventListener('pointermove', (e) => {
  if (drag) seek(Math.max(span[0], Math.min(span[1], frameUnder(e))));
  const text = e.target.dataset?.tip, tip = $('tip'); tip.hidden = !text; if (!text) return;
  tip.textContent = text; tip.style.left = `${Math.min(innerWidth - tip.offsetWidth - 8, e.clientX + 10)}px`; tip.style.top = `${e.clientY - tip.offsetHeight - 12}px`;
});
addEventListener('pointerup', () => { drag = false; });
function setSpan(s) { zoomedTo = s; span = s ? [Math.max(0, s.a - 12), Math.min(D.frames - 1, s.b + 12)] : [0, D.frames - 1]; $('span').textContent = s ? 'Show the whole video' : 'Zoom timeline to this shot'; timeline(); }
$('span').onclick = () => setSpan(zoomedTo ? null : shotAt(frame) ?? null);

// ---- the panel for the shot under the playhead
const chip = (kind, text) => el('span', { className: `chip ${kind}`, textContent: text });
function checks(s) {
  const i = D.shots.indexOf(s), v = s.view, none = () => [chip('none', 'not run')], edges = [i - 1, i].filter((k) => k >= 0 && k < D.transitions.length);
  const cut = edges.every((k) => D.cuts.transnet.hit[k] && D.cuts.ours.hit[k]), p = D.picker.find((p) => p.a <= (s.a + s.b) / 2 && p.b >= (s.a + s.b) / 2), right = p.picked === !!v;
  const out = [[chip(cut ? 'auto' : 'bad', cut ? 'auto, worked' : 'auto, failed')], [chip(right ? 'auto' : 'bad', right ? (v ? 'auto, picked' : 'auto, left out') : 'auto, failed')]];
  if (!v) return [...out, none(), none(), none(), none(), none()];
  const c = D.finder[v], good = c.runs.filter((r) => r.ok).length, a = D.auto[D.contact[v]], cam = D.hand[D.contact[v]], joints = D.sam[D.contact[v]];
  out.push([chip(good ? 'auto' : 'bad', `auto ${good} of ${c.runs.length}`), chip('hand', 'by hand')]);
  out.push(cam ? [chip(a.ok ? 'auto' : 'bad', a.ok ? 'auto, worked' : 'auto, failed'), chip('hand', 'by hand')] : none());
  out.push(joints ? [chip('auto', 'auto, weak feet')] : none());
  out.push(joints ? [chip('auto', 'auto joints'), chip('hand', 'hand camera')] : [chip('none', 'angle not used')]);
  out.push(cam ? [chip('auto', 'shown')] : none());
  return out;
}
let last = '';
function panel() {
  const s = shotAt(frame), v = s?.view ?? null, key = `${s?.a}/${step}`;
  if (key === last) return; last = key;
  for (const b of $('jumps').children) b.classList.toggle('on', b.dataset.v === v);
  if (!s) { $('shot').replaceChildren(el('h2', { textContent: 'Between two shots' })); return; }
  $('shot').replaceChildren(el('h2', { textContent: v ? D.names[v] : KIND[s.kind] }),
    el('table', {}, ...checks(s).map((c, i) => el('tr', { className: i === step ? 'on' : '' }, el('td', { textContent: `${i + 1}  ${STEPS[i].name}` }), el('td', {}, ...c)))));
}
const SHORT = { live: 'Live', front: 'Front', side: 'Side', low: 'Low', goal: 'In-goal', close: 'Close' };
$('jumps').append(...VIEWS.map((v) => { const b = el('button', { textContent: SHORT[v], title: `${D.names[v]}: go to its contact frame, ${D.contact[v]}` }); b.dataset.v = v; b.onclick = () => { video.pause(); seek(D.contact[v]); if (zoomedTo) setSpan(shotAt(frame)); }; return b; }));

// ---- steps, toggles, legend
function chips() { for (const b of $('toggles').children) { const v = on.has(b.dataset.k); b.classList.toggle('on', v); b.setAttribute('aria-pressed', v); } }
$('toggles').append(...Object.entries(DRAW).map(([k, [name, c]]) => { const b = el('button', {}, el('i'), name); b.dataset.k = k; b.style.setProperty('--c', c); b.onclick = () => { on.has(k) ? on.delete(k) : on.add(k); chips(); render(); }; return b; }));
function choose(i) {
  step = i; const s = STEPS[i]; on.clear(); s.draw.forEach((k) => on.add(k)); chips(); video.pause();
  [...$('steps').children].forEach((b, k) => { b.classList.toggle('on', k === i); b.setAttribute('aria-current', k === i ? 'step' : 'false'); });
  $('sentence').textContent = $('sentence').title = s.say; document.body.classList.toggle('show3d', !!s.big);
  for (const [id] of ROWS) $(`row-${id}`).classList.toggle('on', s.rows.includes(id));
  frame = s.go; setSpan(i >= 2 ? shotAt(s.go) : null); fit(); seek(s.go);
}
$('steps').append(...STEPS.map((s, i) => { const b = el('button', {}, el('b', { textContent: i + 1 }), s.name); b.onclick = () => choose(i); return b; }));
$('legend').append(...[[C.auto, 'automatic'], [C.hand, 'by hand'], [C.bad, 'failed or wrong'], [C.auto2, 'RF-DETR, with 2-sigma ellipse (its own guess of its error)'], [C.body, '3D body, automatic joints']].map(([c, t]) => { const i = el('i'); i.style.background = c; return el('span', {}, i, t); }));

new ResizeObserver(fit).observe($('stage')); new ResizeObserver(three).observe(tc);
video.playbackRate = video.defaultPlaybackRate = 0.25; speed();
const start = () => choose(0);
video.readyState >= 1 ? start() : video.addEventListener('loadedmetadata', start, { once: true });
