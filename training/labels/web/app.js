"use strict";
const $ = id => document.getElementById(id), canvas = $("canvas"), ctx = canvas.getContext("2d");
const COLOR = { left: "#4cc9f0", right: "#ffa62b", nose: "#ffffff" };
const BONES = [["shoulder", "elbow"], ["elbow", "wrist"], ["hip", "knee"], ["knee", "ankle"], ["ankle", "heel"], ["heel", "big_toe"], ["ankle", "big_toe"], ["shoulder", "hip"]];
const CLIPS = { yamal: "Lamine Yamal", seriea: "Serie A", yfb: "Bellingham", rnvd: "De Bruyne", pfof: "Vinícius", pulisic: "Pulisic", ronaldo: "Ronaldo" };
const VIDEO = { yamal: ["7fq5-PfVlCg", 59.94], seriea: ["4ow3pfN9g88", 50], yfb: ["yfbTTmvIGG0", 59.94], pfof: ["PfofPAS4M2I", 59.94], rnvd: ["RNVDMLhgVbk", 25], ronaldo: ["Nt8198a0acA", 25] };      // YouTube id and frames a second; Pulisic is a local file only
const LEGS = ["hip", "knee", "ankle", "big_toe", "heel"], FACE = ["nose", "eye", "ear"], FEET = ["ankle", "big_toe", "heel"];
const side = j => j.split("_")[0], part = j => j.includes("_") ? j.slice(j.indexOf("_") + 1) : j, other = j => j.startsWith("left_") ? "right_" + part(j) : j.startsWith("right_") ? "left_" + part(j) : j;
const colour = j => COLOR[side(j)], word = j => j.replace("big_toe", "toe").replace(/_/g, " ");

let S, P, J, img, near = {}, film = 0, view, cur = null, drag = null, mouse = null, undo = [], rev = 0, dpr = 1, hide = false, feet = false, moving = false, saving = Promise.resolve();

// ---- time on this picture: only while the page is in front, and a pause longer than 60 s counts as 60 s
let spent = 0, last = 0;
const tick = () => { const t = performance.now(); if (!document.hidden) spent += Math.min(60, (t - last) / 1000); last = t; };
document.addEventListener("visibilitychange", () => { if (document.hidden) { spent += Math.min(60, (performance.now() - last) / 1000); } last = performance.now(); });

// ---- server
async function get(url) { const r = await fetch(url), d = await r.json(); if (!r.ok) throw new Error(d.error); return d; }
function fail(e) { $("error").textContent = "NOT saved: " + (e instanceof TypeError ? "the server does not answer. Is it running?" : e.message); $("error").hidden = false; $("saved").textContent = "NOT saved"; }
// Saves go out one after the other; each carries the whole picture, so the newest one always holds everything.
function save(status, action) {
  tick(); const id = P.id, body = { id, status, action, joints: structuredClone(J), seconds: spent, ...(sides && { sides: { ...flip } }) }; $("saved").textContent = "Saving";
  const job = saving.catch(() => {}).then(async () => {
    const r = await fetch("/api/save", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body, rev }) }), d = await r.json();
    if (!r.ok) throw new Error(d.error);
    rev = d.rev; const row = S.pictures.find(p => p.id === id); if (sides) row.sides = status; else row.status = status; row.seconds = d.seconds; $("saved").textContent = "Saved"; $("error").hidden = true;
  });
  saving = job; job.catch(fail); return job;
}

// ---- moving between pictures
const ASKED = new URLSearchParams(location.search).get("q"), sides = ASKED === "sides" || ASKED === "sides2";      // the sides check: only "are left and right the right way round?"
let flip = null, sidesQueue = [];       // flip: which groups are exchanged against the proposal
let more = false;                       // false: the short list; true: everything, flagged first
const queue = () => sides ? sidesQueue : more || !S.shortlist?.length ? S.pictures : S.shortlist.map(id => S.pictures.find(p => p.id === id)), open = p => (sides ? p.sides : p.status) === "open", sidesLeft = () => (S.sides || []).map(id => S.pictures.find(p => p.id === id)).filter(p => p.status === "open" && p.sides === "open").length, sidesMin = n => Math.max(1, Math.round(n * 5 / 60));
const image = src => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error("a picture did not load")); i.src = src; });
const ready = {};                       // the next picture is fetched ahead, so Enter feels immediate
const fetchPic = id => ready[id] ||= Promise.all([get("/api/picture/" + id), image(`/crops/${id}.png`)]).catch(e => { delete ready[id]; throw e; });
function next(after) { const q = queue(), i = q.findIndex(p => p.id === after); return (q.slice(i + 1).find(open) || q.find(open) || {}).id; }
async function load(id) {
  if (!id) return finished();
  if (moving) return; moving = true;
  try {
    const [p, im] = await fetchPic(id); delete ready[id];
    P = p; img = im; $("done").hidden = true; near = {}; film = 0; $("when").textContent = "this frame"; cur = null; drag = null; undo = []; feet = placing = false; if (!sides) $("hint").textContent = HINT; const c = p.correction; rev = c ? c.rev : 0; spent = sides ? c?.sides?.seconds || 0 : c ? c.seconds : 0; flip = { arms: false, legs: false, face: false, ...c?.sides?.swapped, hips: c?.joints?.left_hip?.how === "swap" }; last = performance.now();
    J = {}; for (const [n, j] of Object.entries(p.joints)) J[n] = { xy: [...j.xy], state: "seen", by: "model", how: null };
    if (c) for (const n in c.joints) { const { xy, state, by, how } = c.joints[n]; J[n] = { xy: [...xy], state, by, how }; }
    size(); fit(); render(); canvas.focus();
    const n = next(id); if (n && n !== id) fetchPic(n).catch(() => {});
    if (!sides) for (const d of p.near) image(`/crops/near/${id}${d > 0 ? "+" : ""}${d}.jpg`).then(i => { if (P.id === id) near[d] = i; }).catch(() => {});
  } catch (e) { fail(e); } finally { moving = false; }
}
function finished() { P = null; for (const n of ["what", "saved"]) $(n).textContent = ""; $("tags").replaceChildren(); header(); $("more").hidden = sides || more || !S.pictures.some(open); const n = sides ? 0 : sidesLeft(); $("sidesA").hidden = !n; $("sidesA").textContent = `Sides check (optional, about ${sidesMin(n)} min)`; $("done").hidden = false;
  const q = queue(), last = q.map((p, i) => [p, i]).filter(([p]) => !open(p)).slice(-8).reverse(); $("recentT").hidden = !last.length;      // the last pictures answered, newest first, to reopen
  $("recent").replaceChildren(...last.map(([p, i]) => { const b = document.createElement("button"), im = new Image(); im.src = `/crops/${p.id}.png`; im.alt = ""; b.append(im, `Picture ${i + 1}: ${CLIPS[p.clip] || p.clip}`); b.title = p.id; b.onclick = () => load(p.id); return b; })); }
async function leave(status, action, go) { if (!P || moving) return; try { await save(status, action); go(); } catch { /* the red line says so; stay here */ } }
function accept() { const id = P.id; if (!sides) for (const n in J) if (J[n].by === "model") J[n].by = "confirmed"; leave("done", "accept", () => load(next(id))); }
function drop() { const id = P.id; leave("dropped", "drop", () => load(next(id))); }
function back() { const q = queue(), i = q.findIndex(p => p.id === P.id); saving.catch(() => {}).then(() => { if (i > 0) load(q[i - 1].id); }); }

// ---- changes
function change(action, f) { if (!P || film) return; undo.push({ J: structuredClone(J) }); f(); save("open", action).catch(() => {}); render(); }
function swap(all) {
  change(all ? "swap body" : "swap legs", () => { for (const n of Object.keys(P.joints).concat(Object.keys(J)).filter((n, i, a) => n.startsWith("left_") && a.indexOf(n) === i && (all || LEGS.includes(part(n))))) {
    const o = other(n), a = J[n], b = J[o]; if (b) J[n] = { ...b, by: "moved", how: "swap" }; else delete J[n]; if (a) J[o] = { ...a, by: "moved", how: "swap" }; else delete J[o]; } if (cur) cur = other(cur); });
}
// In the sides check a swap only exchanges names: "by" stays, because nobody looked at the positions. The face goes with the arms.
const GROUP = n => part(n) === "hip" ? "hips" : LEGS.includes(part(n)) ? "legs" : FACE.includes(part(n)) ? "face" : "arms";
function exchange(...groups) {
  const was = structuredClone(J); for (const g of groups) flip[g] = !flip[g];
  for (const n of S.names) if (other(n) !== n && groups.includes(GROUP(n))) { const j = was[other(n)]; if (j) J[n] = { ...j, how: j.by === "model" ? (flip[GROUP(n)] ? "swap" : null) : j.how }; else delete J[n]; }
  save("open", "sides: swap " + groups.join(", ")).catch(() => {}); render();
}
// Feet points the models did not give: t asks for them one after the other, one click each.
const HINT = $("hint").textContent, missing = () => ["left_big_toe", "left_heel", "right_big_toe", "right_heel"].filter(n => !J[n]);
let placing = false;
function place(on) { placing = on && !film && missing().length > 0; if (placing) { cur = missing()[0]; if (!feet) { feet = true; fit(); } } else if (on === false && feet) { feet = false; fit(); cur = null; } $("hint").textContent = placing ? `Click the ${/toe/.test(cur) ? "front tip of the boot" : "back of the heel"} of his ${side(cur).toUpperCase()} foot. x: not in the picture. t: stop.` : HINT; render(); }
function mark(state) { if (cur && !J[cur] && state === "absent") { const n = cur; change(`${n} absent`, () => { J[n] = { xy: [...J[side(n) + "_ankle"].xy], state, by: "moved", how: "key" }; }); if (placing) place(missing().length > 0); return; }
  if (!cur || !J[cur]) return; change(`${cur} ${state}`, () => { const j = J[cur]; J[cur] = { ...j, state: j.state === state ? "seen" : state, by: "moved", how: "key" }; }); }
function undoOne() { const u = undo.pop(); if (!u) return; J = u.J; if (placing) cur = missing()[0]; save("open", "undo").catch(() => {}); render(); }

// ---- side panel
const GUESS = 20;                       // seconds a picture, until he has done three
function header() {
  if (sides) { const q = queue(), n = q.filter(open).length; $("count").textContent = n ? `${n} to do, about ${sidesMin(n)} min` : "Done"; $("bar").firstChild.style.width = 100 * (q.length - n) / (q.length || 1) + "%"; return; }
  const q = queue(), left = q.filter(open).length, t = S.pictures.filter(p => !open(p)).map(p => p.seconds).filter(x => x > 0).slice(-60), pace = t.length >= 3 ? t.reduce((a, b) => a + b, 0) / t.length : GUESS;
  $("count").textContent = more ? "Optional pictures" : left ? `${left} to do, about ${Math.max(1, Math.round(pace * left / 60))} min` : "Done"; $("bar").hidden = more; $("bar").firstChild.style.width = 100 * (q.length - left) / q.length + "%";
}
function render() {
  header(); const row = S.pictures.find(p => p.id === P.id);
  const ids = sides ? S[ASKED] : queue().map(p => p.id), k = ids.indexOf(P.id);
  $("what").textContent = `${k >= 0 ? `Picture ${k + 1} of ${ids.length}: ` : ""}${CLIPS[P.clip] || P.clip}, ${P.view || "view not named"}, frame ${P.frame}, ${P.offset > 0 ? "+" : ""}${P.offset} from the kick (${P.id})`;
  const v = VIDEO[P.clip]; $("vid").hidden = !v; if (v) $("vid").href = `https://www.youtube.com/watch?v=${v[0]}&t=${Math.max(0, Math.floor(P.frame / v[1]) - 2)}s`;
  $("tags").replaceChildren(...[[P.queue === "rest", "not flagged", "check"], [P.split === "test", "test picture", ""], [row.status === "done", "done", "done"], [row.status === "dropped", "dropped", "bad"]].filter(t => t[0]).map(([, t, c]) => Object.assign(document.createElement("span"), { className: "tag " + c, textContent: t })));
  $("pics").textContent = P.picture_flags.some(f => f.startsWith("sides: legs")) ? "Left and right leg swapped? (l)" : P.picture_flags.some(f => f.startsWith("sides")) ? "Left and right arm swapped? (s)" : P.picture_flags.join("; ");
  const flagged = n => P.joints[n]?.flags.length || !J[n], names = S.names.filter(n => n === cur || flagged(n) || (J[n] && J[n].by === "moved")).sort((a, b) => !!flagged(b) - !!flagged(a));
  $("joints").replaceChildren(...names.map(n => { const b = document.createElement("button"), j = J[n]; b.style.setProperty("--c", colour(n)); b.className = flagged(n) ? "flag" : ""; b.setAttribute("aria-pressed", n === cur);
    b.append(word(n), Object.assign(document.createElement("small"), { textContent: !j ? "missing: click it in" : j.state === "absent" ? "not there" : j.state === "hidden" ? "hidden" : j.state === "unsure" ? "hard to tell" : j.how === "swap" ? "swapped" : j.how ? "moved" : (P.joints[n]?.flags[0] || "") })); b.title = (P.joints[n]?.flags || []).join(", "); b.onclick = () => { cur = n; render(); canvas.focus(); }; return b; }));
  $("place").hidden = !missing().length; draw();
}

// ---- the picture. Video pixel v (whole number = middle of a pixel) sits at (v - crop corner + 0.5) * scale in the crop, and there times z plus o on the screen.
const toCrop = v => [(v[0] - P.crop[0] + .5) * P.scale, (v[1] - P.crop[1] + .5) * P.scale], toVideo = c => [c[0] / P.scale + P.crop[0] - .5, c[1] / P.scale + P.crop[1] - .5];
const scr = v => { const c = toCrop(v); return [c[0] * view.z + view.x, c[1] * view.z + view.y]; }, un = s => toVideo([(s[0] - view.x) / view.z, (s[1] - view.y) / view.z]);
function size() { const r = canvas.getBoundingClientRect(); dpr = devicePixelRatio || 1; canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr); canvas.w = r.width; canvas.h = r.height; }
function fit() {
  let a = [0, 0], b = [img.width, img.height];
  const f = sides ? S.names.filter(n => J[n] && !FACE.includes(part(n)) && part(n) !== "heel").map(n => toCrop(J[n].xy)) : feet ? S.names.filter(n => J[n] && J[n].state !== "absent" && FEET.includes(part(n))).map(n => toCrop(J[n].xy)) : [];
  if (f.length) { const X = f.map(p => p[0]), Y = f.map(p => p[1]), m = .08 * Math.max(img.width, img.height); a = [Math.min(...X) - m, Math.min(...Y) - m]; b = [Math.max(...X) + m, Math.max(...Y) + m]; }
  const z = Math.min(canvas.w / (b[0] - a[0]), canvas.h / (b[1] - a[1])); view = { z, x: canvas.w / 2 - (a[0] + b[0]) / 2 * z, y: canvas.h / 2 - (a[1] + b[1]) / 2 * z };
}
function zoom(by, p) { const z = Math.min(60, Math.max(.3, view.z * by)), k = z / view.z; view = { z, x: p[0] - (p[0] - view.x) * k, y: p[1] - (p[1] - view.y) * k }; draw(); }
const shown = n => J[n] && J[n].state !== "absent";
function draw() {
  if (!P || !view) return; const pic = film ? near[film] : img; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = "#000"; ctx.fillRect(0, 0, canvas.w, canvas.h); ctx.imageSmoothingQuality = "high";
  ctx.drawImage(pic, view.x, view.y, img.width * view.z, img.height * view.z);
  if (film || hide) return;
  const line = (p, q, c, w = 2) => { ctx.globalAlpha = .6; ctx.strokeStyle = c; ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(...p); ctx.lineTo(...q); ctx.stroke(); ctx.globalAlpha = 1; };
  if (sides) return limbs();
  for (const s of ["left", "right"]) for (const [a, b] of BONES) if (shown(`${s}_${a}`) && shown(`${s}_${b}`)) line(scr(J[`${s}_${a}`].xy), scr(J[`${s}_${b}`].xy), COLOR[s]);
  for (const k of ["shoulder", "hip"]) if (shown("left_" + k) && shown("right_" + k)) line(scr(J["left_" + k].xy), scr(J["right_" + k].xy), "#cfd6dd", 1.5);
  if (shown("nose") && shown("left_shoulder") && shown("right_shoulder")) { const l = J.left_shoulder.xy, r = J.right_shoulder.xy; line(scr([(l[0] + r[0]) / 2, (l[1] + r[1]) / 2]), scr(J.nose.xy), "#cfd6dd", 1.5); }     // the neck: computed
  for (const n of S.names) if (shown(n)) dot(n);
  if (drag && drag.joint && drag.moved) lens();
}
function limbs() {
  const at = n => scr(J[n].xy), way = (p, q, c, w) => { ctx.strokeStyle = c; ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(...p); ctx.lineTo(...q); ctx.stroke(); }, all = [];
  for (const k of ["shoulder", "hip"]) if (shown("left_" + k) && shown("right_" + k)) all.push([at("left_" + k), at("right_" + k), "#cfd6dd"]);
  for (const s of ["left", "right"]) for (const [a, b] of BONES) if (a !== "heel" && b !== "heel" && shown(`${s}_${a}`) && shown(`${s}_${b}`)) all.push([at(`${s}_${a}`), at(`${s}_${b}`), COLOR[s]]);
  ctx.lineCap = "round"; for (const [p, q] of all) way(p, q, "#000", 8); for (const [p, q, c] of all) way(p, q, c, 5); ctx.lineCap = "butt";
}
function dot(n) {
  const j = J[n], [x, y] = scr(j.xy), c = colour(n), small = FACE.includes(part(n)), r = small ? 3 : 5; ctx.lineWidth = 2;
  if (drag && drag.joint === n && drag.moved) { ctx.strokeStyle = c; ctx.beginPath(); ctx.arc(x, y, 12, 0, 7); ctx.stroke(); return; }
  ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.strokeStyle = "#000"; ctx.stroke(); if (j.state === "hidden") { ctx.setLineDash([3, 2]); ctx.strokeStyle = c; ctx.stroke(); ctx.setLineDash([]); } else if (j.state === "unsure") { ctx.setLineDash([1, 2]); ctx.strokeStyle = c; ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = c; ctx.font = "bold 13px sans-serif"; ctx.fillText("?", x + r + 2, y + 4); } else { ctx.fillStyle = c; ctx.fill(); }
  if (P.joints[n]?.flags.length && j.by === "model") { ctx.strokeStyle = "#ff4d6d"; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(x, y, 11, 0, 7); ctx.stroke(); }
  if (n === cur) { ctx.strokeStyle = "#fff"; ctx.beginPath(); ctx.arc(x, y, 14, 0, 7); ctx.stroke(); }
  if (n === cur || n === hover) { ctx.font = "600 14px system-ui"; ctx.lineWidth = 4; ctx.strokeStyle = "#000"; ctx.strokeText(word(n), x + 17, y + 5); ctx.fillStyle = c; ctx.fillText(word(n), x + 17, y + 5); }
}
let hover = null;
// A round magnifier beside the cursor; its cross is the exact spot that will be saved.
function lens() {
  const R = 95, [mx, my] = mouse, x = mx + (mx > canvas.w - 2 * R - 60 ? -R - 45 : R + 45), y = Math.min(canvas.h - R - 5, Math.max(R + 5, my - 60)), z = view.z * 3.5, c = [(mx - view.x) / view.z, (my - view.y) / view.z];
  ctx.save(); ctx.beginPath(); ctx.arc(x, y, R, 0, 7); ctx.fillStyle = "#000"; ctx.fill(); ctx.clip(); ctx.drawImage(img, x - c[0] * z, y - c[1] * z, img.width * z, img.height * z);
  for (const [w, s] of [[3, "#000"], [1, colour(drag.joint)]]) { ctx.lineWidth = w; ctx.strokeStyle = s; ctx.beginPath(); for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(x + dx * 7, y + dy * 7); ctx.lineTo(x + dx * 30, y + dy * 30); } ctx.stroke(); }
  ctx.restore(); ctx.lineWidth = 2; ctx.strokeStyle = colour(drag.joint); ctx.beginPath(); ctx.arc(x, y, R, 0, 7); ctx.stroke();
}
function hit(p) {
  let best = null, d0 = 16;
  for (const n of S.names) if (shown(n)) { const s = scr(J[n].xy), d = Math.hypot(s[0] - p[0], s[1] - p[1]) - (n === cur ? 5 : 0) - (P.joints[n]?.flags.length ? 2 : 0) + (FACE.includes(part(n)) ? 5 : 0); if (d < d0) { d0 = d; best = n; } }
  return best;
}
const pos = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", e => { if (sides || e.button || !P || moving) return; const p = pos(e); canvas.setPointerCapture(e.pointerId); mouse = p; drag = { start: p, last: p, joint: film || hide || placing ? null : hit(p), moved: false }; if (drag.joint) drag.from = [...J[drag.joint].xy]; });
canvas.addEventListener("pointermove", e => {
  if (sides || !P || moving) return; const p = pos(e); mouse = p;
  if (!drag) { const h = film ? null : hit(p); if (h !== hover) { hover = h; draw(); } return; }
  if (!drag.moved && Math.hypot(p[0] - drag.start[0], p[1] - drag.start[1]) > 3) { drag.moved = true; if (drag.joint) cur = drag.joint; }
  if (drag.moved && drag.joint) J[drag.joint].xy = un(p); else if (drag.moved) { view.x += p[0] - drag.last[0]; view.y += p[1] - drag.last[1]; }
  drag.last = p; draw();
});
canvas.addEventListener("pointerup", e => {
  const d = drag; drag = null; if (!d || !P) return;
  if (d.moved && d.joint) { const to = un(pos(e)), n = d.joint; J[n].xy = d.from; const c = [Math.min(P.crop[2] - .5, Math.max(P.crop[0] - .5, to[0])), Math.min(P.crop[3] - .5, Math.max(P.crop[1] - .5, to[1]))]; return change("drag " + n, () => { J[n] = { xy: c, state: J[n].state, by: "moved", how: "drag" }; }); }
  if (d.moved) return draw();
  if (cur && !J[cur] && !d.joint) { const to = un(d.start), n = cur; if (to[0] < P.crop[0] - .5 || to[0] > P.crop[2] - .5 || to[1] < P.crop[1] - .5 || to[1] > P.crop[3] - .5) return; change("place " + n, () => { J[n] = { xy: to, state: "seen", by: "moved", how: "drag" }; }); if (placing) place(missing().length > 0); return; }
  cur = d.joint; render();
});
canvas.addEventListener("pointercancel", () => { if (drag && drag.joint && drag.moved) J[drag.joint].xy = drag.from; drag = null; draw(); });
canvas.addEventListener("wheel", e => { e.preventDefault(); if (P && !drag && !sides) zoom(Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * .006), pos(e)); }, { passive: false });
new ResizeObserver(() => { if (P && view) { size(); fit(); draw(); } }).observe(canvas);

// ---- frames before and after, all pictures, keys
function step(d) { if (!P) return; const all = [...P.near.filter(k => near[k]), 0].sort((a, b) => a - b), i = Math.min(all.length - 1, Math.max(0, all.indexOf(film) + d)); film = all[i]; $("when").textContent = film ? `${film > 0 ? "+" : ""}${film} frames` : "this frame"; draw(); }
const zoomFeet = () => { feet = !feet; fit(); draw(); };
function grid() {
  const g = $("grid"); if (!g.hidden) { g.hidden = true; canvas.focus(); return; } g.hidden = false; const parts = [["flagged", "Flagged: to look at"], ["rest", "Not flagged, nearest the kick first: the flags miss some mistakes"]];
  g.replaceChildren(...parts.flatMap(([q, t]) => [Object.assign(document.createElement("h3"), { textContent: t }), ...S.pictures.filter(p => p.queue === q).map(p => { const b = document.createElement("button"), i = document.createElement("img"); i.loading = "lazy"; i.src = `/crops/${p.id}.png`; i.alt = ""; b.className = p.status; b.append(i, `${p.clip} ${p.score || ""}`); b.onclick = () => { g.hidden = true; load(p.id); }; return b; })]));
}
const help = () => $("help").open ? $("help").close() : $("help").showModal();
const KEYS = { enter: accept, " ": accept, s: () => swap(true), l: () => swap(false), h: () => mark("hidden"), n: () => mark("unsure"), x: () => mark("absent"), u: undoOne, b: back, d: drop, t: () => place(!placing), ",": () => step(-1), ".": () => step(1), z: zoomFeet, v: () => { hide = true; draw(); }, g: grid };
const SIDES = { enter: accept, " ": accept, s: () => exchange("arms", "legs", "hips", "face"), l: () => exchange("legs", "hips"), h: () => exchange("hips"), w: () => { const id = P.id; leave("done", "sides: answered, a joint is in the wrong place", () => load(next(id))); }, a: () => exchange("arms", "face"), d: drop, b: back };
document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase(); if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && k === "z" && !sides && P && !moving && !drag && !$("help").open && $("grid").hidden) { e.preventDefault(); return undoOne(); }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (sides) { if (SIDES[k] && P && !moving) { e.preventDefault(); if (!e.repeat) SIDES[k](); } return; } if (k === "?") { e.preventDefault(); return help(); }
  if (!$("grid").hidden && !$("help").open && (k === "escape" || k === "g")) { e.preventDefault(); return grid(); }
  if ($("help").open || !KEYS[k] || !P || moving || drag) return; if (!$("grid").hidden && k !== "g") return;
  if (e.target.tagName === "BUTTON" && (k === "enter" || k === " ")) return;
  e.preventDefault(); if (!e.repeat) KEYS[k]();
});
document.addEventListener("keyup", e => { if (e.key.toLowerCase() === "v") { hide = false; draw(); } });
document.addEventListener("click", e => { const b = e.target.closest("button"); if (b && e.detail > 0 && $("grid").hidden && !$("help").open) canvas.focus(); });      // or Enter would press the button again
$("place").onclick = () => P && place(!placing); $("ok").onclick = () => P && accept(); $("undoB").onclick = () => P && undoOne(); $("feet").onclick = () => P && zoomFeet(); $("helpB").onclick = help; $("gridB").onclick = () => { $("help").close(); grid(); }; $("more").onclick = () => { more = true; load(next(null)); };
for (const b of $("film").querySelectorAll("button")) b.onclick = () => step(+b.dataset.d);

(async () => { try { if (ASKED === "blind") throw new Error("the server must be restarted for this page"); S = await get("/api/state");
  if (sides) {
    if (!S[ASKED]) throw new Error("the server must be restarted for the sides check");
    document.body.className = "sides"; $("ask").hidden = false; $("hint").innerHTML = "<kbd>Enter</kbd> yes &nbsp; <kbd>s</kbd> swap all &nbsp; <kbd>l</kbd> swap legs &nbsp; <kbd>h</kbd> swap hips only &nbsp; <kbd>a</kbd> swap arms &nbsp; <kbd>w</kbd> sides right now, but a joint is in the wrong place &nbsp; <kbd>d</kbd> cannot tell &nbsp; <kbd>b</kbd> back";
    sidesQueue = S[ASKED].map(id => S.pictures.find(p => p.id === id)).filter(p => p.status === "open");
  }
  await load((!sides && new URLSearchParams(location.search).get("id")) || next(null)); } catch (e) { fail(e); } })();      // /?id=NAME opens one picture to correct its joints
