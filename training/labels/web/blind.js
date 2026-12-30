"use strict";
// Marking the legs from nothing. This page never asks the server for a model's proposal or an earlier correction, so it cannot show one.
const $ = id => document.getElementById(id), canvas = $("canvas"), ctx = canvas.getContext("2d");
const COLOR = { left: "#4cc9f0", right: "#ffa62b" }, side = n => n.split("_")[0], part = n => n.slice(n.indexOf("_") + 1);
const WORD = { hip: "HIP", knee: "KNEE", ankle: "ANKLE", big_toe: "BIG TOE (tip of the boot)" }, SHORT = { hip: "hip", knee: "knee", ankle: "ankle", big_toe: "big toe" };
const STATE = { seen: "marked", hidden: "hidden, guessed", unsure: "hard to tell", absent: "not there" }, GUESS = 30, GRAB = 14, VIDEO = ["7fq5-PfVlCg", 59.94];
let S, P, J = {}, img, near = {}, film = 0, view, drag = null, mouse = null, undo = [], rev = 0, dpr = 1, hidden = false, moving = false, saving = Promise.resolve(), spent = 0, last = 0;

const tick = () => { const t = performance.now(); if (!document.hidden) spent += Math.min(60, (t - last) / 1000); last = t; };
document.addEventListener("visibilitychange", () => { if (document.hidden) spent += Math.min(60, (performance.now() - last) / 1000); last = performance.now(); });
const todo = () => S.names.find(n => !J[n]), open = p => p.status !== "done", placed = n => J[n] && J[n].xy;
function fail(e) { $("error").textContent = "NOT saved: " + (e instanceof TypeError ? "the server does not answer. Is it running?" : e.message); $("error").hidden = false; $("saved").textContent = "NOT saved"; }
function save(status, action) {
  tick(); const p = P, body = { id: p.id, status, action, joints: structuredClone(J), seconds: spent }; $("saved").textContent = "Saving";
  const job = saving.catch(() => {}).then(async () => {
    const r = await fetch("/api/blind/save", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body, rev }) }), d = await r.json();
    if (!r.ok) throw new Error(d.error);
    rev = d.rev; p.status = status; p.mark = d; $("saved").textContent = "Saved"; $("error").hidden = true;
  });
  saving = job; job.catch(fail); return job;
}
const image = src => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error("a picture did not load")); i.src = src; });
function next(p) { const q = S.pictures, i = q.indexOf(p); return q.slice(i + 1).find(open) || q.find(open); }
async function load(p) {
  if (!p) { P = null; header(); $("what").textContent = $("saved").textContent = ""; $("ask").textContent = ""; $("vid").hidden = true; $("done").hidden = false; return; }
  if (moving) return; moving = true;
  try {
    const im = await image(`/crops/${p.id}.png`); P = p; img = im; near = {}; film = 0; drag = null; undo = []; hidden = false; $("done").hidden = true;
    const m = p.mark; rev = m ? m.rev : 0; spent = m ? m.seconds : 0; last = performance.now(); J = {}; if (m) for (const n of S.names) if (m.joints[n]) J[n] = { xy: m.joints[n].xy, state: m.joints[n].state };
    size(); fit(); render(); canvas.focus(); const n = next(p); if (n && n !== p) image(`/crops/${n.id}.png`).catch(() => {});
    for (const d of p.near) image(`/crops/near/${p.id}${d > 0 ? "+" : ""}${d}.jpg`).then(i => { if (P === p) near[d] = i; }).catch(() => {});
  } catch (e) { fail(e); } finally { moving = false; }
}
function change(action, f) { undo.push(structuredClone(J)); f(); hidden = false; save("open", action).catch(() => {}); render(); }
function skip(state) { const n = todo(); if (P && n && !film && !drag) change(`${n} ${state}`, () => { J[n] = { xy: null, state }; }); }
function guess() { if (P && todo() && !film && !drag) { hidden = !hidden; render(); } }
function undoOne() { if (!P || drag) return; if (hidden) { hidden = false; return render(); } if (undo.length) J = undo.pop(); else { const n = S.names.filter(n => J[n]).pop(); if (!n) return; delete J[n]; } save("open", "undo").catch(() => {}); render(); }
async function accept() { if (!P || moving || drag || todo()) return; const p = P; try { await save("done", "accept"); load(next(p)); } catch { /* the red line says so; stay here */ } }
function back() { const i = P ? S.pictures.indexOf(P) : S.pictures.length; if (i > 0 && !moving && !drag) saving.catch(() => {}).then(() => load(S.pictures[i - 1])); }

function header() {
  const q = S.pictures, left = q.filter(open).length, t = q.filter(p => !open(p)).map(p => p.mark.seconds), pace = t.length >= 3 ? t.reduce((a, b) => a + b, 0) / t.length : GUESS;
  $("count").textContent = left ? `${left} to do, about ${Math.max(1, Math.round(pace * left / 60))} min` : "Done"; $("bar").firstChild.style.width = 100 * (q.length - left) / q.length + "%";
}
function render() {
  header(); const n = todo(), ask = $("ask"); $("what").textContent = `Picture ${S.pictures.indexOf(P) + 1} of ${S.pictures.length}: Lamine Yamal, ${P.view}, frame ${P.frame} (${P.id})`;
  $("vid").hidden = false; $("vid").href = `https://www.youtube.com/watch?v=${VIDEO[0]}&t=${Math.max(0, Math.floor(P.frame / VIDEO[1]) - 2)}s`;
  if (film) ask.textContent = "Another frame, only to look at. Go back to this frame to click."; else if (!n) ask.innerHTML = "All 8 answered. <small>Drag a point to fix it, or Enter for the next picture.</small>";
  else { const b = document.createElement("b"); b.className = side(n) === "left" ? "L" : "R"; b.textContent = `his ${side(n).toUpperCase()} ${WORD[part(n)]}`; ask.replaceChildren(hidden ? "Hidden. Click your best guess of " : "Click ", b); }
  $("list").replaceChildren(...S.names.map(k => { const d = document.createElement("div"), s = document.createElement("small"); d.style.setProperty("--c", COLOR[side(k)]); d.className = k === n ? "now" : ""; s.textContent = J[k] ? STATE[J[k].state] : k === n ? "now" : ""; d.append(`${side(k)} ${SHORT[part(k)]}`, s); return d; }));
  $("when").textContent = film ? `${film > 0 ? "+" : ""}${film} frames` : "this frame"; for (const b of ["hB", "nB", "xB"]) $(b).disabled = !n || !!film; $("ok").disabled = !!n; draw();
}

// Same arithmetic as app.js: video pixel v (whole number = middle of a pixel) sits at (v - crop corner + 0.5) * scale in the crop, and there times z plus an offset on the screen.
const scr = v => [(v[0] - P.crop[0] + .5) * P.scale * view.z + view.x, (v[1] - P.crop[1] + .5) * P.scale * view.z + view.y];
const un = s => [(s[0] - view.x) / view.z / P.scale + P.crop[0] - .5, (s[1] - view.y) / view.z / P.scale + P.crop[1] - .5];
const inside = v => v[0] >= P.crop[0] - .5 && v[0] <= P.crop[2] - .5 && v[1] >= P.crop[1] - .5 && v[1] <= P.crop[3] - .5;
function size() { const r = canvas.getBoundingClientRect(); dpr = devicePixelRatio || 1; canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr); canvas.w = r.width; canvas.h = r.height; }
function fit() { const z = Math.min(canvas.w / img.width, canvas.h / img.height); view = { z, x: (canvas.w - img.width * z) / 2, y: (canvas.h - img.height * z) / 2 }; }
function draw() {
  if (!P) return; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = "#000"; ctx.fillRect(0, 0, canvas.w, canvas.h); ctx.imageSmoothingQuality = "high"; ctx.drawImage(film ? near[film] : img, view.x, view.y, img.width * view.z, img.height * view.z);
  if (film) return;
  for (const n of S.names) if (placed(n) && !(drag && drag.joint === n)) { const [x, y] = scr(J[n].xy); ctx.beginPath(); ctx.arc(x, y, 5, 0, 7); ctx.lineWidth = 4; ctx.strokeStyle = "#000"; ctx.stroke(); if (J[n].state === "hidden") { ctx.lineWidth = 2; ctx.strokeStyle = COLOR[side(n)]; ctx.stroke(); } else { ctx.fillStyle = COLOR[side(n)]; ctx.fill(); } }
  if (drag) lens();
}
function lens() {
  const R = 95, c = COLOR[side(drag.joint)], [mx, my] = mouse, x = mx + (mx > canvas.w - 2 * R - 60 ? -R - 45 : R + 45), y = Math.min(canvas.h - R - 5, Math.max(R + 5, my - 60)), z = view.z * 3.5, at = [(mx - view.x) / view.z, (my - view.y) / view.z];
  ctx.save(); ctx.beginPath(); ctx.arc(x, y, R, 0, 7); ctx.fillStyle = "#000"; ctx.fill(); ctx.clip(); ctx.drawImage(img, x - at[0] * z, y - at[1] * z, img.width * z, img.height * z);
  for (const [w, s] of [[3, "#000"], [1, c]]) { ctx.lineWidth = w; ctx.strokeStyle = s; ctx.beginPath(); for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(x + dx * 7, y + dy * 7); ctx.lineTo(x + dx * 30, y + dy * 30); } ctx.stroke(); }
  ctx.restore(); ctx.lineWidth = 2; ctx.strokeStyle = c; ctx.beginPath(); ctx.arc(x, y, R, 0, 7); ctx.stroke();
}
const pos = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
canvas.addEventListener("pointerdown", e => {
  if (e.button || !P || moving || film || drag) return; mouse = pos(e); let n = todo();      // while joints are missing a click always places the next one: feet are too close together to guess
  if (!n) { const near = S.names.filter(placed).map(k => [Math.hypot(...scr(J[k].xy).map((v, i) => v - mouse[i])), k]).sort((a, b) => a[0] - b[0])[0]; if (!near || near[0] > GRAB) return; n = near[1]; }
  canvas.setPointerCapture(e.pointerId); drag = { joint: n, start: mouse, old: !!J[n] }; draw();
});
canvas.addEventListener("pointermove", e => { if (drag) { mouse = pos(e); draw(); } });
canvas.addEventListener("pointerup", e => {
  const d = drag; drag = null; if (!d || !P) return; const p = pos(e), v = un(p); if (!inside(v) || (d.old && Math.hypot(p[0] - d.start[0], p[1] - d.start[1]) < 2)) return draw();
  change(`${d.old ? "drag" : "place"} ${d.joint}`, () => { J[d.joint] = { xy: v, state: d.old ? J[d.joint].state : hidden ? "hidden" : "seen" }; });
});
canvas.addEventListener("pointercancel", () => { drag = null; draw(); });
canvas.addEventListener("wheel", e => { e.preventDefault(); if (!P || drag) return; const p = pos(e), z = Math.min(60, Math.max(.3, view.z * Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * .006))), k = z / view.z; view = { z, x: p[0] - (p[0] - view.x) * k, y: p[1] - (p[1] - view.y) * k }; draw(); }, { passive: false });
new ResizeObserver(() => { if (P && view) { size(); fit(); draw(); } }).observe(canvas);

function step(d) { if (!P || drag) return; const all = [...P.near.filter(k => near[k]), 0].sort((a, b) => a - b); film = all[Math.min(all.length - 1, Math.max(0, all.indexOf(film) + d))]; render(); }
const KEYS = { enter: accept, " ": accept, h: guess, n: () => skip("unsure"), x: () => skip("absent"), u: undoOne, b: back, ",": () => step(-1), ".": () => step(1) };
document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase(); if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && k === "z") { e.preventDefault(); return undoOne(); }
  if (e.metaKey || e.ctrlKey || e.altKey || !KEYS[k] || !P || moving) return; if (e.target.tagName === "BUTTON" && (k === "enter" || k === " ")) return;
  e.preventDefault(); if (!e.repeat) KEYS[k]();
});
document.addEventListener("click", e => { if (e.target.closest("button") && e.detail > 0) canvas.focus(); });
for (const [b, f] of [["hB", guess], ["nB", () => skip("unsure")], ["xB", () => skip("absent")], ["undoB", undoOne], ["ok", accept], ["again", back]]) $(b).onclick = f;
for (const b of $("film").querySelectorAll("button")) b.onclick = () => step(+b.dataset.d);

(async () => { try { const r = await fetch("/api/blind"), d = await r.json(); if (!r.ok) throw new Error(d.error); S = d; await load(S.pictures.find(open)); } catch (e) { fail(e); } })();
