// "Step 3 up close": the automatic camera, one stage at a time, on one accepted and one refused shot. All shapes and numbers come from autocam.json (made by build_autocam.py).
import { cropAround } from './motion.js';
const root = document.getElementById('autocam');
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const pct = (x, digits = 0) => `${(100 * x).toFixed(digits)}%`;
const AUTO = '#ff8a2b', HAND = '#4d8dff', ON = '#7fe3ff', OFF = '#ff3b4e', FOUND = '#ffe14d', NET = '#ff7ad9';

const SHOT = { high_wide: 'High and wide', pitch_level: 'Pitch level' };
const NAME = { goal_line: 'Goal line', six_front: 'Six-yard box, front', six_left: 'Six-yard box, side', six_right: 'Six-yard box, side', box_front: 'Penalty box, front', box_left: 'Penalty box, side', box_right: 'Penalty box, side',
  touch_left: 'Touchline', touch_right: 'Touchline', halfway: 'Halfway line', arc: 'Penalty arc', centre_circle: 'Centre circle', penalty_spot: 'Penalty spot', post_left: 'Goalpost', post_right: 'Goalpost', crossbar: 'Crossbar' };
const TINT = { goal: '#ffe14d', six: '#7fe3ff', box: '#ffa45c', touch: '#c9a6ff', arc: '#ff9ad5', penalty: '#ffffff', post: '#9dff8a', crossbar: '#9dff8a' };
const tint = (n) => TINT[n.split('_')[0]] ?? '#ffffff';

// ---- shapes, in the pixels of the 1920 x 1080 picture. Widths and letters are in screen pixels (see --u in the style sheet).
const path = (pts, colour, w = 2, cls = '') => `<path class="${cls}" pathLength="1" d="M${pts.map((p) => p.join(' ')).join('L')}" stroke="${colour}" style="--w:${w}"/>`;
const casing = (pts, w) => path(pts, '#0b1326', w, 'casing');
const dot = ([x, y], colour, r = 4) => `<circle cx="${x}" cy="${y}" style="--r:${r}" fill="${colour}"/>`;
const outline = (cam, colour, w, cls = '') => Object.values(cam).flat().map((p) => path(p, colour, w, cls)).join('');
const pairs = (list) => list.map(([a, b, c, d]) => `M${a} ${b}L${c} ${d}`).join('');
const lineOf = (seg) => [[seg[0], seg[1]], [seg[2], seg[3]]];
const badge = (x, y, n, name, colour) => `<g class="tag" transform="translate(${x} ${y})"><g class="px"><circle r="9" fill="${colour}"/><text class="n" text-anchor="middle" y="4">${n}</text><text class="name" x="${x > 1450 ? -13 : 13}" y="4" text-anchor="${x > 1450 ? 'end' : 'start'}">${name}</text></g></g>`;

function matched(s) {
  return Object.entries(s.found).map(([n, pts], i) => {
    const inside = pts.filter(([x, y]) => x > 40 && x < 1880 && y > 40 && y < 1040), m = (inside.length ? inside : pts)[Math.floor((inside.length || pts.length) / 2)];
    return { n, i: i + 1, pts, at: m, colour: tint(n) };
  });
}

// the pitch from above, goal at the top; numbered lines are the ones found in the picture
function pitchMap(D, s) {
  const P = (pts) => pts.map(([x, y]) => [y, x]), found = matched(s), hit = new Map(found.map((f) => [f.n, f]));
  let a = '', b = '';
  for (const [n, L] of Object.entries(D.pitch)) for (const p of L) {
    const f = hit.get(n), d = `M${P(p).map((q) => q.join(' ')).join('L')}`;
    a += `<path d="${d}" stroke="${f ? f.colour : '#8fa38f'}" stroke-width="${f ? 0.9 : 0.35}"/>`;
    if (f) { const [x, y] = P(p)[n.startsWith('touch') ? 15 : Math.floor(p.length * (n === 'goal_line' ? 0.25 : 0.5))]; b += `<circle cx="${x}" cy="${y}" r="1.9" fill="${f.colour}"/><text x="${x}" y="${y + 0.95}">${f.i}</text>`; }
  }
  const spot = hit.get('penalty_spot'); if (spot) b += `<circle cx="0" cy="11" r="1.9" fill="${spot.colour}"/><text x="0" y="11.95">${spot.i}</text>`;
  return `<svg class="map" viewBox="-37 -3 74 34" role="img" aria-label="The pitch from above. Found: ${found.map((f) => `${f.i} ${NAME[f.n]}`).join(', ')}.">${a}${b}</svg>`;
}

// the place where the two cameras disagree most: one part of the picture, boxed on the big view and shown enlarged beside it
const gapBox = ({ worst: { auto, hand } }) => cropAround([1920, 1080], [(auto[0] + hand[0]) / 2, (auto[1] + hand[1]) / 2], 54);
function zoom(s, missing) {
  if (missing) return '<p class="small">The largest gap is in the white box. It cannot be enlarged, because the picture is missing.</p>';
  const { auto, hand } = s.worst, { x, y, w, h } = gapBox(s);
  return `<svg class="zoom" viewBox="${x} ${y} ${w} ${h}" role="img" aria-label="The spot where the two cameras differ most, enlarged"><image href="${s.picture}" width="1920" height="1080"/>
    <g fill="none" stroke-width=".7">${[[s.hand, HAND], [s.auto, AUTO]].map(([c, col]) => Object.values(c).flat().map((p) => `<path stroke="${col}" d="M${p.map((q) => q.join(' ')).join('L')}"/>`).join('')).join('')}
    <path stroke="#fff" stroke-width=".5" d="M${auto.join(' ')}L${hand.join(' ')}"/></g><circle cx="${auto[0]}" cy="${auto[1]}" r="1.3" fill="${AUTO}"/><circle cx="${hand[0]}" cy="${hand[1]}" r="1.3" fill="${HAND}"/></svg><p class="small">The largest gap (white box), enlarged.</p>`;
}
const key = (...items) => `<p class="key">${items.map(([c, t]) => `<span><i style="background:${c}"></i>${t}</span>`).join('')}</p>`;
const facts = (rows) => `<dl class="facts">${rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('')}</dl>`;

function checks(D, s) {
  const c = s.check, L = D.limits, row = (what, value, limit, ok) => `<tr class="${ok === false ? 'bad' : ''}"><th scope="row">${what}</th><td>${value}</td><td>${limit}</td><td>${ok === null ? 'skipped' : ok ? 'pass' : 'fail'}</td></tr>`;
  return `<table class="checks"><thead><tr><th>Check</th><th>Here</th><th>Limit</th><th></th></tr></thead><tbody>
    ${row('Markings confirmed on paint', c.n, `min ${L.n}`, c.n >= L.n)}
    ${row('Drawn lines that lie on paint', pct(c.P), `min ${pct(L.P)}`, c.P >= L.P)}
    ${row('Goal frame matched', c.goal === null ? 'out of view' : pct(c.goal), `min ${pct(L.goal)}`, c.goal === null ? null : c.goal >= L.goal)}
    ${row('Miss on a marking left out of the solve (median)', `${c.loo.toFixed(1)} px`, `max ${L.loo.toFixed(0)} px`, c.loo <= L.loo)}
    ${row('Position uncertainty, share of distance', pct(c.sd, 1), `max ${pct(L.sd)}`, c.sd <= L.sd)}</tbody></table>`;
}

// ---- the stages. Each one: tab, sentence, shapes over the picture, and what stands beside it.
function stages(D, s) {
  const model = s.way === 'learned_MV', box = gapBox(s), f = matched(s), v = s.vs_hand, c = s.check, more = (t) => `<p class="small">${t}</p>`;
  return [
    { tab: 'Picture', who: '', text: 'One TV picture, at the moment of contact.', side: more('Nobody has marked anything on it. The method’s settings were not tuned on this shot. Its picture had been looked at beforehand, and there is no run history to prove more.') },
    { tab: 'Paint', who: 'code', paint: true, text: 'Our code finds the grass, then thin bright streaks with grass on both sides, and joins them into lines.',
      svg: s.lines.map((l) => path(lineOf(l), FOUND, 2.5, 'draw')).join(''),
      side: key(['#5b8f45', 'Grass'], ['#ffffff', 'Bright streak'], [FOUND, `Line (${s.lines.length} found)`]) + more('It does not know yet which pitch line is which, and some of these are not pitch lines at all.') },
    { tab: 'Model', who: 'out', text: s.net.camera ? 'A pitch model, PnLCalib, points at the crossings and line ends it recognises, and names them.' : 'The pitch model, PnLCalib, recognises too little here to give a camera.',
      svg: s.net.lines.map((l) => casing(lineOf(l.slice(1)), 4) + path(lineOf(l.slice(1)), NET, 2, 'draw')).join('') + s.net.points.map((p) => dot(p, '#0b1326', 6) + dot(p, NET, 4.5)).join(''),
      side: key([NET, `${s.net.points.length} point${s.net.points.length === 1 ? '' : 's'}, ${s.net.lines.length} line${s.net.lines.length === 1 ? '' : 's'}`])
        + more(s.net.camera ? 'Shown: every point and line it gives at least 15% confidence, except lines shorter than 25 px. It looks at the picture on its own, without the lines from the step before.' : 'Shown: every point and line it gives at least 15% confidence, except lines shorter than 25 px. So the lines from the step before have to do the job alone.') },
    { tab: 'Match', who: 'code', text: model ? 'The model’s names give a rough camera, and our code then finds each marking’s own paint close to where that camera expects it.' : `Our code tries the found lines as different pitch lines, which gives ${s.tried.toLocaleString('en')} possible cameras, and keeps the one that fits the paint best.`,
      svg: f.map((m) => casing(m.pts, 6) + path(m.pts, m.colour, 3, 'draw')).join('') + f.map((m) => badge(...m.at, m.i, NAME[m.n], m.colour)).join(''),
      side: `${pitchMap(D, s)}<p class="small">The pitch from above, goal at the top. Same number, same line.</p><p class="small names">${f.map((m) => `${m.i} ${NAME[m.n]}`).join(' · ')}</p>` },
    { tab: 'Camera', who: 'code', text: 'Solving for position, direction and zoom gives a camera. The pitch lines drawn through it, from this goal’s end up to the centre circle, should land on the paint.',
      svg: outline(s.hand, HAND, 4) + outline(s.auto, AUTO, 1.5, 'draw') + `<rect class="spot" x="${box.x}" y="${box.y}" width="${box.w}" height="${box.h}"/>`,
      side: (missing) => key([AUTO, 'Automatic camera'], [HAND, 'Hand-solved camera']) + zoom(s, missing)
        + facts([['Average gap', `${v.mean_px.toFixed(1)} px`], ['Largest gap', `${v.max_px.toFixed(1)} px`], ['Camera position', `${v.position_m.toFixed(1)} m apart`], ['Zoom', `${Math.abs(v.focal_pct).toFixed(1)}% apart`]])
        + more('In pixels of the 1920 × 1080 picture. The hand camera is not ground truth, so this is disagreement, not error.') },
    { tab: c.accepted ? 'Accepted' : 'Refused', who: 'code', text: c.accepted ? 'The camera passes every check, so it is accepted; the hand camera plays no part in this.' : 'One check fails, so the camera is refused; the hand camera plays no part in this.',
      svg: `<path class="casing" d="${pairs([...s.on_paint.hit, ...s.on_paint.miss])}" stroke="#0b1326" style="--w:5"/><path d="${pairs(s.on_paint.hit)}" stroke="${ON}" style="--w:2.5"/><path d="${pairs(s.on_paint.miss)}" stroke="${OFF}" style="--w:2.5"/>`,
      side: key([ON, 'Drawn line on paint'], [OFF, 'No paint found there']) + checks(D, s)
        + more(c.accepted ? `The checks are not perfect: the median hides single misses, and here the worst left-out marking was missed by ${c.loo_worst.toFixed(1)} px.`
          : `This refusal was too strict. The camera is only ${v.mean_px.toFixed(1)} px from the hand one, but from this low the far lines are too thin to find: even the hand camera gets only ${pct(s.hand_P)} on paint.`) },
  ];
}

function build(D) {
  const steps = D.shots.flatMap((s) => stages(D, s).map((g, i, all) => ({ ...g, s, i, of: all.length })));
  const q = (sel) => root.querySelector(sel), H = D.headline; let at = 0;
  q('.headline').textContent = `Tested on ${H.shots} shots that its settings were not tuned on (their pictures had been looked at beforehand, and there is no run history to prove more), the method got an accepted camera for ${H.accepted} at the moment of contact and refused the other ${H.shots - H.accepted}. Here is one of each. The hand-solved cameras it is compared with are not ground truth.`;
  const tabs = steps.map((g, k) => el('button', { type: 'button', textContent: `${g.i + 1} ${g.tab}`, onclick: () => go(k) }));
  q('.walk-nav').append(...D.shots.map((s) => {
    const label = el('span', { id: `walk-shot-${s.shot}`, textContent: `Ronaldo, ${SHOT[s.shot].toLowerCase()}` }), group = el('div', { className: 'group' }, label, ...tabs.filter((_, k) => steps[k].s === s));
    group.setAttribute('role', 'group'); group.setAttribute('aria-labelledby', label.id); return group;
  }));
  const [back, next] = ['Back', 'Next'].map((t, k) => el('button', { type: 'button', textContent: t, className: k ? 'primary' : '', onclick: () => go(at + (k ? 1 : -1)) }));
  const count = el('span', { className: 'small' }); q('.walk-move').append(back, next, count);
  const screen = q('.screen'), svg = q('.screen svg'), imgs = {}, failed = new Set();
  for (const src of D.shots.flatMap((s) => [s.picture, s.paint])) {
    const m = el('img', { src, alt: '', onerror: () => { m.remove(); failed.add(src); go(at); } }); imgs[src] = m; svg.before(m);
  }
  new ResizeObserver(() => { const w = screen.clientWidth; if (w) { screen.style.setProperty('--u', 1920 / w); screen.classList.toggle('narrow', w < 560); root.classList.toggle('narrow', w < 560); } }).observe(screen);
  const WHO = { code: '<span class="chip code">Our code</span>', out: '<span class="chip out">Outside model</span>', '': '' };
  function go(k) {
    at = Math.min(steps.length - 1, Math.max(0, k)); const g = steps[at], place = `Ronaldo, ${SHOT[g.s.shot].toLowerCase()}`;
    tabs.forEach((t, i) => (i === at ? t.setAttribute('aria-current', 'step') : t.removeAttribute('aria-current')));
    for (const [src, m] of Object.entries(imgs)) m.classList.toggle('on', src === (g.paint ? g.s.paint : g.s.picture));
    svg.innerHTML = g.svg ?? ''; svg.setAttribute('aria-label', `${place}, frame ${g.s.frame}. ${g.text}`);
    q('.walk-shot').textContent = `${place}, frame ${g.s.frame}`;
    q('.walk-verdict').textContent = g.i === g.of - 1 ? g.tab : ''; q('.walk-verdict').hidden = g.i !== g.of - 1; q('.walk-verdict').classList.toggle('no', !g.s.check.accepted);
    q('.walk-text').innerHTML = `${WHO[g.who]}<p><b>${g.text}</b></p>`; q('.walk-side').innerHTML = typeof g.side === 'function' ? g.side(failed.has(g.s.picture)) : g.side;
    q('.walk-missing').hidden = !failed.has(g.paint ? g.s.paint : g.s.picture);
    back.disabled = !at; next.disabled = at === steps.length - 1; next.textContent = g.i === g.of - 1 && at < steps.length - 1 ? 'Next: a refused shot' : 'Next'; count.textContent = `Step ${g.i + 1} of ${g.of}`;
  }
  // plain arrows only: with a modifier they belong to the browser (Alt+Left goes back). From a stage button, step from that button.
  root.addEventListener('keydown', (e) => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (!d || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    const on = tabs.indexOf(e.target); e.preventDefault(); go((on < 0 ? at : on) + d); if (on >= 0) tabs[at].focus();
  });
  q('.walk').hidden = false; go(0);
}

fetch('autocam.json', { cache: 'no-store' }).then((r) => { if (!r.ok) throw new Error('autocam.json did not load.'); return r.json(); }).then(build)
  .catch((e) => { console.error(e); root.append(el('p', { className: 'error', textContent: `This walkthrough did not load: ${e.message}` })); });
