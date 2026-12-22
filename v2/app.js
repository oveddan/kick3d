import { createViewer } from './viewer.js';
import { createVideoPanel } from './overlay.js';
import { bodyAt, flagsAt, pointAt, meanDistanceCm, footWrong, FOOT_WRONG, sideLabels, fitFigures } from './motion.js';

const HAND = '#2a5bd7', AUTO = '#d9650b';
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const load = async (url) => { const r = await fetch(url, { cache: 'no-store' }); return r.ok ? r.json() : null; };
const overlay = load('overlay.json').catch(() => null);   // null: made by make_overlay_data.py, may not be here
const signed = (x, digits = 0) => `${x < -1e-9 ? '−' : x > 1e-9 ? '+' : ''}${Math.abs(x).toFixed(digits)}`;

function centreOf(track) {   // middle of the space the body moves through
  const lo = [Infinity, Infinity, Infinity], hi = lo.map((x) => -x);
  for (const f of track.xyz) for (const p of f) p.forEach((v, k) => { lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v); });
  return lo.map((v, k) => (v + hi[k]) / 2);
}

const HOLD = 2;   // longest the clock waits for a video picture, in seconds; after that it moves on and the panel says it is loading
// Play, step, speed, views and the slider: the same for both clips. perSecond: time units in one real second.
// ready(t): false while the video picture for t is loading; playing waits for it, so that 3D and video stay in step.
function createPlayer(root, { perSecond, step, domain, rate, views, viewer, timeText, draw, ready }) {
  let t = 0, playing = false, [a, b] = domain, last = 0, held = 0;
  const range = root.querySelector('input[type=range]'), readout = root.querySelector('.time');
  const button = (text, onclick, title = '') => el('button', { type: 'button', textContent: text, onclick, title });
  const choose = (group, chosen) => group.querySelectorAll('button').forEach((q) => q.setAttribute('aria-pressed', String(q === chosen)));

  const play = button('Play', () => setPlaying(!playing)); play.className = 'primary';
  const speeds = el('span', { className: 'group' }, 'Speed ');
  for (const [text, r] of [['1×', 1], ['¼×', 0.25], ['⅒×', 0.1]]) {
    const q = button(text, () => { rate = r; choose(speeds, q); }); speeds.append(q); q.setAttribute('aria-pressed', String(r === rate));
  }
  root.querySelector('.controls').append(play,
    button('‹', () => seek(Math.round(t / step) * step - step), 'One step back'), button('›', () => seek(Math.round(t / step) * step + step), 'One step forward'),
    button('Contact', () => seek(0)), speeds);
  const viewBar = root.querySelector('.views');
  Object.entries(views).forEach(([name, args], i) => {
    const q = button(name, () => { viewer.look(...args); choose(viewBar, q); }); viewBar.append(q);
    q.setAttribute('aria-pressed', String(!i)); if (!i) viewer.look(...args);
  });

  function setPlaying(on) { playing = on; play.textContent = on ? 'Pause' : 'Play'; if (on && t >= b) t = a; }
  function show() {
    range.value = t; range.setAttribute('aria-valuetext', timeText(t)); readout.textContent = timeText(t); draw(t);
  }
  function seek(x) { setPlaying(false); t = Math.min(b, Math.max(a, x)); show(); }
  function setDomain(d) { [a, b] = d; range.min = a; range.max = b; t = Math.min(b, Math.max(a, t)); show(); }
  range.step = 'any'; range.oninput = () => seek(+range.value);
  range.onkeydown = (e) => { const s = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key]; if (s) { e.preventDefault(); seek(Math.round(t / step) * step + s * step); } };
  setDomain(domain);
  requestAnimationFrame(function loop(ms) {
    const dt = Math.min((ms - last) / 1000, 0.1); last = ms;
    if (playing) {
      let next = t + dt * rate * perSecond; if (next > b) next = a;
      held = ready(next) ? 0 : held + dt;
      if (!held || held > HOLD) { t = next; show(); }
    }
    viewer.render(); requestAnimationFrame(loop);
  });
  return { seek, setDomain, get t() { return t; } };
}

// ---------------------------------------------------------------- Pulisic
async function pulisic() {
  const D = await load('pulisic.json');
  if (!D) throw new Error('pulisic.json did not load.');
  const root = $('pulisic'), focus = centreOf(D.auto), on = { hand: true, auto: true };
  const viewer = createViewer(root.querySelector('.stage'), { focus, joints: D.joints, pitch: { length: 105, width: 68 }, label: '3D view of Pulisic’s bicycle kick. Drag to turn.' });
  const hand = viewer.addBody(HAND), auto = viewer.addBody(AUTO);
  viewer.addBallPath(D.ball.xyz);
  const from = (x, y, z) => [[focus[0] + x, focus[1] + y, focus[2] + z]];
  const cam = (name) => [D.cameras.find((c) => c.name === name).position, focus, 1.7];
  const views = {
    Free: from(3, -6, 0.7), 'Main camera': cam('live'), 'Side camera': cam('side'), 'Far-end camera': cam('front'),
    'Behind goal': from(-7, 1, 1.5), Above: from(-0.01, 0, 8), 'Whole ball path': [[30, -10, 13], [3, 3, 1], 9],
  };

  const used = 'Used to fit the automatic body', unused = 'Not used for the automatic body', fitted = `${used}.`, unseen = 'Not used for the automatic body, so for that body this is an outside look.';
  const lettersFor = (h, a) => ($('label-pulisic').checked ? sideLabels(D.joints, [h, a]) : [[], []]);
  const video = createVideoPanel(root.querySelector('.video'), {
    clip: 'pulisic', views: (await overlay)?.pulisic, start: 'side', joints: D.joints, perSecond: D.fps, track: (t) => bodyAt(D.hand, t),
    angles: {
      side: { name: 'Side camera', badge: used, note: `Replay from the side, high up. ${fitted}` },
      live: { name: 'Main camera', badge: used, note: `The live picture. ${fitted}` },
      front: { name: 'Far-end camera', badge: used, note: `Replay from the far end of the pitch. ${fitted}` },
      low: { name: 'Low side camera (not used for the automatic body)', badge: unused, note: `Replay from near the ground. ${unseen}` },
      goal: { name: 'In-goal camera (not used for the automatic body)', badge: unused, note: `Slowed replay from inside the goal; its camera is only roughly known. ${unseen}` },
    },
    bodiesAt(t) {
      const h = on.hand ? bodyAt(D.hand, t) : null, a = on.auto ? bodyAt(D.auto, t) : null, letters = $('label-pulisic').checked;
      return [{ name: 'hand-marked body', pose: h, colour: HAND, pale: flagsAt(D.hand, t), letters }, { name: 'automatic body', pose: a, colour: AUTO, footWrong: footWrong(t), letters }];
    },
    describe(b, j, t) {
      const h = bodyAt(D.hand, t), a = bodyAt(D.auto, t);
      return [h && a ? `${(100 * Math.hypot(...h[j].map((v, k) => v - a[j][k]))).toFixed(1)} cm between the two bodies here` : 'No automatic body at this moment to compare with',
        ...(b.pale?.[j] ? ['Estimated, not seen'] : [])];
    },
  });

  const KICK = [D.auto.t[0], D.auto.t.at(-1)];
  const WHOLE = [Math.min(D.hand.t[0], D.ball.t[0]), Math.max(D.hand.t.at(-1), D.ball.t.at(-1))];   // the ball is seen after the body
  let domain = KICK;
  const share = (t) => (t - domain[0]) / (domain[1] - domain[0]);
  const dist = []; for (let t = KICK[0]; t <= KICK[1]; t++) dist.push([t, meanDistanceCm(bodyAt(D.hand, t), bodyAt(D.auto, t))]);

  // marks above the slider, bands below it, and the chart: one shared time axis
  const NAMES = { cross: 'Cross', strike: 'Contact', bounce: 'Bounce', deflection: 'Far post' };
  const marks = [...D.events.filter((e) => NAMES[e.type]).map((e) => [NAMES[e.type], e.t]), ['Take-off', D.takeoff]];
  const chart = $('chart'), H = 120, TOP = 20;
  function layout() {
    $('marks').replaceChildren(...marks.filter(([, t]) => t >= domain[0] && t <= domain[1]).map(([name, t]) => {
      const m = el('button', { type: 'button', textContent: name, onclick: () => player.seek(t) });
      m.style.left = `${100 * share(t)}%`; if (share(t) < 0.03) m.className = 'first'; return m;
    }));
    const span = (id, a, b) => { $(id).style.left = `${100 * share(a)}%`; $(id).style.width = `${100 * (share(b) - share(a))}%`; };
    span('band-auto', ...KICK); span('band-wrong', FOOT_WRONG.after, FOOT_WRONG.before);
    const W = chart.clientWidth || 800, x = (t) => share(t) * W, y = (v) => H - (v / TOP) * H;
    let s = `<rect x="${x(FOOT_WRONG.after)}" width="${x(FOOT_WRONG.before) - x(FOOT_WRONG.after)}" y="0" height="${H}" fill="#c4122f" opacity=".1"/>`;
    for (const v of [0, 5, 10, 15, 20]) s += `<line x1="0" x2="${W}" y1="${y(v)}" y2="${y(v)}" stroke="#ddd6c8"/><text x="-8" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
    const every = domain === KICK ? 10 : 30;
    for (let t = Math.ceil(domain[0] / every) * every; t <= domain[1]; t += every) s += `<text x="${x(t)}" y="${H + 17}" text-anchor="middle">${signed(t)}</text>`;
    s += `<polyline fill="none" stroke="#17203a" stroke-width="2" stroke-linejoin="round" points="${dist.map(([t, v]) => `${x(t).toFixed(1)},${y(v).toFixed(1)}`).join(' ')}"/>`;
    s += `<line id="cursor" y1="0" y2="${H}" stroke="#17203a" stroke-dasharray="3 3"/><circle id="dot" r="5" fill="#17203a" stroke="#fbfaf6" stroke-width="2"/>`;
    chart.innerHTML = s;
  }
  function draw(t) {
    const h = bodyAt(D.hand, t), a = bodyAt(D.auto, t), wrong = footWrong(t), cm = meanDistanceCm(h, a);
    hand.set(on.hand ? h : null, flagsAt(D.hand, t));
    auto.set(on.auto ? a : null, null, wrong);
    const [forHand, forAuto] = lettersFor(on.hand ? h : null, on.auto ? a : null); hand.label(forHand); auto.label(forAuto);
    viewer.setBall(pointAt(D.ball, t)); video.show(t);
    $('note').hidden = !(on.auto && (wrong || !a)); $('note').classList.toggle('wrong', wrong);
    $('note').textContent = wrong ? 'Automatic body: the kicking foot (red) is wrong at −4 and −2. Every moment between −6 and 0 is affected. At −6 and 0 it is right.' : 'No automatic body here. It covers −30 to +30 only.';
    $('distance').textContent = cm == null ? 'no automatic body here' : `${cm.toFixed(1)} cm`;
    const W = chart.clientWidth || 800, X = share(t) * W, cur = $('cursor'), dot = $('dot');
    cur.setAttribute('x1', X); cur.setAttribute('x2', X);
    dot.style.display = cm == null ? 'none' : ''; if (cm != null) { dot.setAttribute('cx', X); dot.setAttribute('cy', H - (cm / TOP) * H); }
  }
  let player = null; layout();
  player = createPlayer(root, { perSecond: D.fps, step: 1, domain, rate: 0.1, views, viewer, draw, ready: video.ready, timeText: (t) => `Frame ${signed(Math.abs(t - Math.round(t)) < 0.05 ? Math.round(t) : t, Math.abs(t - Math.round(t)) < 0.05 ? 0 : 1)}  (${signed(t / D.fps, 2)} s)` });
  new ResizeObserver(() => { layout(); draw(player.t); }).observe(chart);

  for (const k of ['hand', 'auto']) $(`show-${k}`).onchange = (e) => { on[k] = e.target.checked; draw(player.t); };
  $('label-pulisic').onchange = () => draw(player.t);
  for (const [id, d] of [['range-kick', KICK], ['range-whole', WHOLE]]) $(id).onclick = () => {
    domain = d; layout(); player.setDomain(d);
    $('range-kick').setAttribute('aria-pressed', String(d === KICK)); $('range-whole').setAttribute('aria-pressed', String(d === WHOLE));
  };
  const tAt = (e) => { const r = chart.getBoundingClientRect(); return domain[0] + Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (domain[1] - domain[0]); };
  chart.onpointerdown = (e) => { chart.setPointerCapture(e.pointerId); player.seek(Math.round(tAt(e))); };
  chart.onpointermove = (e) => {
    const t = Math.round(tAt(e)), d = dist.find(([q]) => q === t), tip = $('tip');
    if (e.buttons) player.seek(t);
    tip.hidden = !d; if (d) { tip.textContent = `Frame ${signed(t)}: ${d[1].toFixed(1)} cm`; tip.style.left = `${100 * share(t)}%`; }
  };
  chart.onpointerleave = () => { $('tip').hidden = true; };
  const row = (head, cells) => el('tr', {}, el('th', { textContent: head, scope: 'row' }), ...cells.map((c) => el('td', { textContent: c })));
  const even = dist.filter(([t]) => D.auto.t.includes(t));
  $('numbers').append(row('Frame', even.map(([t]) => signed(t))), row('cm', even.map(([, v]) => v.toFixed(1))));
}

// ---------------------------------------------------------------- Ronaldo
async function ronaldo() {
  const D = await load('ronaldo.json').catch(() => null);
  if (!D) return;   // the page already says "not ready yet"
  const root = $('ronaldo'); $('ronaldo-missing').hidden = true; $('ronaldo-ready').hidden = false;
  const focus = centreOf(D.auto);
  const viewer = createViewer(root.querySelector('.stage'), { focus, joints: D.joints, pitch: D.pitch, label: '3D view of Ronaldo’s overhead kick, rough. Drag to turn.' });
  const body = viewer.addBody(AUTO); if (D.ball) viewer.addBallPath(D.ball.xyz);
  const from = (x, y, z) => [[focus[0] + x, focus[1] + y, focus[2] + z]];
  const letters = (pose) => ($('label-ronaldo').checked ? sideLabels(D.joints, [pose])[0] : []);
  const video = createVideoPanel(root.querySelector('.video'), {
    clip: 'ronaldo', badge: 'Used to fit this body', warn: 'camera fails the player check', views: (await overlay)?.ronaldo, start: 'side_slow', joints: D.joints, perSecond: 1, track: (t) => bodyAt(D.auto, t),
    angles: {
      side_slow: { name: 'Side, slow motion', note: 'Replay from the side opposite the main camera, at a third of real speed: a picture every 13 ms. It stops 0.31 s after contact, where he drops out of the picture.' },
      live: { name: 'Main camera, live', note: 'The live picture from the stand, at real speed: a picture every 40 ms.' },
      high_wide: { name: 'High and wide', note: 'Replay from high in the stand on the main camera’s side, at real speed: a picture every 40 ms.' },
      behind: { name: 'Behind the goal', note: 'Replay from high behind the goal, at real speed: a picture every 40 ms.' },
      pitch_level: { name: 'Pitch level, slow motion', note: 'Replay from the ground beside the goal, at a third of real speed: a picture every 13 ms.' },
    },
    bodiesAt: (t) => { const pose = bodyAt(D.auto, t); return [{ pose, colour: AUTO, pale: flagsAt(D.auto, t), letters: $('label-ronaldo').checked }]; },
    describe(b, j, t) {
      const f = fitFigures(D.auto, j, t); if (!f) return [];
      const n = f.shots, miss = f.miss;
      if (n === undefined && miss === undefined) return ['The body file has no figures for this joint'];
      return [`Figures from ${signed(f.at, 2)} s, the nearest fitted moment:`,
        n === undefined ? 'The body file does not say how many shots were used' : `Used from ${n} of ${D.n_views ?? 5} shots${n < 2 ? ', so partly filled in' : ''}`,
        miss === undefined ? 'The body file has no miss figure' : miss === null ? 'No shot kept this joint, so no miss figure'
          : `Typical miss ${miss.toFixed(1)}% of his height, only in the pictures the fit kept. Not an independent accuracy check.`];
    },
  });
  $('ronaldo-source').textContent = `Body file of ${D.made}${D.pictures ? `, made from ${D.pictures} pictures` : ''}.`;
  const player = createPlayer(root, {
    perSecond: 1, step: 0.02, domain: [D.auto.t[0], D.auto.t.at(-1)], rate: 0.1, viewer, ready: video.ready,
    views: { Side: from(1.5, -8, 0.6), 'Other side': from(1.5, 8, 0.6), 'Behind goal': from(-8, 1, 1.5), Above: from(-0.01, 0, 8) },
    timeText: (t) => `${signed(t, 2)} s from contact`,
    draw(t) { const pose = bodyAt(D.auto, t); body.set(pose, flagsAt(D.auto, t)); body.label(letters(pose)); viewer.setBall(D.ball ? pointAt(D.ball, t) : null); video.show(t); },
  });
  $('label-ronaldo').onchange = () => player.seek(player.t);
}

for (const [run, id] of [[pulisic, 'pulisic'], [ronaldo, 'ronaldo']]) run().catch((e) => {
  console.error(e); $(id).prepend(el('p', { className: 'error', textContent: `This view did not load: ${e.message}` }));
});
