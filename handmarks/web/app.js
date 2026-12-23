"use strict";
const $ = id => document.getElementById(id), C = Coords;
const canvas = $("canvas"), ctx = canvas.getContext("2d");
const COLOR = { right: "#ffa62b", left: "#4cc9f0", head: "#ffffff" };
const WORD = { placed: "placed", hidden: "hidden", cant_tell: "can't tell" };
const HINT = {
  ankle: "The middle of the ankle joint, not the heel.", toe: "The front tip of the boot, not the toes inside it.",
  head: "The centre of the head, not the nose.", shoulder: "The centre of the shoulder joint.", elbow: "The centre of the elbow.",
  wrist: "The centre of the wrist, not the hand.", hip: "The hip joint, deep inside the top of the leg.", knee: "The centre of the knee.",
};
const FIG = { head: [60, 18], right_shoulder: [42, 46], left_shoulder: [78, 46], right_elbow: [30, 72], left_elbow: [90, 72], right_wrist: [22, 97], left_wrist: [98, 97],
  right_hip: [50, 100], left_hip: [70, 100], right_knee: [47, 136], left_knee: [73, 136], right_ankle: [45, 169], left_ankle: [75, 169], right_toe: [31, 181], left_toe: [89, 181] };
const BONES = [["shoulder", "elbow"], ["elbow", "wrist"], ["hip", "knee"], ["knee", "ankle"], ["ankle", "toe"]];

let S, P, info, img, view, cur = null, busy = false, loupeOn = true, mouse = null, drag = null, base = 1, dpr = 1, armed = false, lastPlace = -1e9;
let who = localStorage.getItem("handmarks.who") || "", sticky = localStorage.getItem("handmarks.feetOnly") === "1";

const side = j => j.split("_")[0], part = j => j.split("_").pop();
const name = j => part(j) === "toe" ? side(j) + " toe tip" : j.replace("_", " ");
const cap = s => s[0].toUpperCase() + s.slice(1);
const open = () => P.active.filter(j => !P.marks[j]);
const checking = () => P.stage === "check" && !P.kept;

// ---- time spent on the current joint, not counting time in another tab
let spent = 0, since = performance.now();
const seconds = () => (spent + (document.hidden ? 0 : performance.now() - since)) / 1000;
const restart = () => { spent = 0; since = performance.now(); };
document.addEventListener("visibilitychange", () => { if (document.hidden) spent += performance.now() - since; else since = performance.now(); });

// ---- server
async function get(url) { const r = await fetch(url), d = await r.json(); if (!r.ok) throw new Error(d.error); return d; }
// The order the pictures are shown in; written by order.py, the same as order.json. Marks are kept per picture, so it does not affect them.
const ORDER = ["live_+028", "side_-006", "front_-030", "live_-020", "side_+026", "front_+004", "live_+000", "side_-010", "front_+026", "live_-016", "side_-020", "front_+000", "live_+012", "side_+014", "front_-026", "live_-030", "side_+002", "front_-016", "live_+024", "side_-030", "front_-006", "live_+008", "side_-014", "front_+014", "live_+018", "side_-002", "front_-020", "live_-012", "side_+010", "front_+022", "live_-026", "side_+018", "front_+008", "live_+004", "side_-026", "front_-010"];
// "Feet done": the feet are locked, no other joint was marked, and the person moved on. Step 2 is then not done, which is not the same as hidden or can't tell.
const feetDone = (stage, skipped, others) => stage === "check" && skipped && !others;
const others = d => Object.keys(d.marks).filter(j => !S.feet.includes(j)).length;
function adopt(d) { d.kept = feetDone(d.stage, d.skipped, others(d)); if (d.kept) d.active = S.feet; return d; }
async function state() { const d = await get("/api/state"), at = id => ORDER.indexOf(id); d.pictures.sort((a, b) => at(a.id) - at(b.id)); for (const p of d.pictures) p.kept = feetDone(p.stage, p.skipped, p.counts.body.placed + p.counts.body.hidden + p.counts.body.cant_tell); return d; }
function fail(text) { $("error").firstElementChild.textContent = text; $("error").hidden = false; }
async function post(action, body) {
  const r = await fetch("/api/" + action, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ picture: P.picture, rev: P.rev, who, seconds: seconds(), zoom: view.z, ...body }) });
  const d = await r.json(); if (!r.ok) throw new Error(d.error); return d;
}
async function send(action, body = {}) {
  if (busy) return false;
  busy = true; $("saved").textContent = "Saving";
  try {
    let d;
    if (action === "feet only") {              // a lock and a skip, both signed "(feet only)": the file then says that the guesses were not on the screen
      const by = { who: who.slice(0, 48) + " (feet only)" }; d = await post("lock", by); d = await post("skip", { ...by, rev: d.rev });
    } else d = await post(action, body);
    P = adopt(d); S = await state().catch(() => S); info = S.pictures.find(p => p.id === P.picture); $("saved").textContent = "Saved"; $("error").hidden = true; return true;
  } catch (e) { $("saved").textContent = "NOT saved"; fail("Not saved: " + (e instanceof TypeError ? "the server does not answer. Is it running?" : e.message)); return false; }
  finally { busy = false; }
}

// ---- moving between pictures
function nextId(after) {
  const n = S.pictures.length, i = after ? S.pictures.findIndex(p => p.id === after) : -1;
  const ring = [...Array(n).keys()].map(k => S.pictures[(i + 1 + k) % n]).filter(p => !p.finished && !p.kept && p.id !== after);
  const self = S.pictures.filter(p => p.id === after && !p.finished && !p.kept);
  return (ring.find(p => !p.skipped) || ring[0] || self[0] || {}).id;
}
async function load(id) {
  if (!id) return summary();
  if (busy) return;
  busy = true;                  // nothing is saved while a picture is on its way: a late answer would put the old picture's marks over the new one
  let d, im = new Image();
  try { d = await get("/api/picture/" + encodeURIComponent(id)); await new Promise((ok, no) => { im.onload = ok; im.onerror = () => no(new Error("the picture did not load")); im.src = `/crops/${encodeURIComponent(id)}.png`; }); } catch (e) { return fail(e.message); } finally { busy = false; }
  const again = P && P.picture === id && view; P = adopt(d); info = S.pictures.find(p => p.id === id); img = im; $("error").hidden = true; $("saved").textContent = ""; localStorage.setItem("handmarks.last", id); $("thumb").src = `/thumbs/${encodeURIComponent(id)}.jpg`;
  show("work"); size(); if (!again) reset();
  cur = open()[0] || null; armed = false; drag = null; restart(); render(); canvas.focus();
}
function show(which) { for (const k of ["work", "summary", "intro"]) $(k).hidden = k !== which; $("keys").hidden = which !== "work"; }
function summary() {
  show("summary"); header(); const L = S.pictures, full = L.filter(p => p.finished).length, feet = L.filter(p => p.kept).length, done = full + feet, sum = (g, s) => L.reduce((a, p) => a + p.counts[g][s], 0);
  $("sumTitle").textContent = done === L.length ? "All 36 pictures are done" : `${done} of ${L.length} pictures done`;
  $("sumText").textContent = done === L.length ? "Everything is saved. You can close this page." : "Everything so far is saved."; $("sumDone").textContent = `Fully done: ${full}. Feet done, other joints not done: ${feet}.` + (feet ? " To do the other joints of one, choose its number at the top." : "");
  $("sumRows").replaceChildren(...[["Feet", "feet"], ["Other joints", "body"]].map(([t, g]) => { const r = document.createElement("tr"); for (const v of [t, sum(g, "placed"), sum(g, "hidden"), sum(g, "cant_tell")]) r.insertCell().textContent = v; return r; }));
  $("sumMore").textContent = `Skipped for now: ${L.filter(p => p.skipped && !p.kept).length}. Pictures whose feet were reopened: ${L.filter(p => p.reopened).length}.`;
  $("sumGo").hidden = done === L.length;
}

// ---- actions
async function put(joint, status, more = {}) {
  if (!joint || busy || P.kept) return;
  if (await send("mark", { joint, status, ...more })) { cur = open()[0] || null; restart(); }
  render();
}
async function simple(action) { if (busy) return; if (await send(action)) { cur = open()[0] || null; restart(); } armed = false; render(); }
const accept = () => { if (checking() && cur) put(cur, "placed", { origin: "accepted" }); };
const acceptRest = () => { if (checking() && open().length) simple("accept_rest"); };
async function go() {
  if (busy || open().length) return;
  if (P.kept) return load(nextId(P.picture));
  if (!checking()) return sticky && !others(P) ? feetOnly() : simple("lock");
  if (await send("finish")) load(nextId(P.picture)); else render();
}
async function feetOnly() { if (!busy && await send("feet only")) load(nextId(P.picture)); else render(); }
// The second button of step 1: whichever of the two ways on is not the one under Enter.
function other() {
  if (busy) return;
  if (P.kept) { P.kept = false; P.active = S.others; cur = open()[0] || null; armed = false; restart(); return render(); }        // step 2 after all; the feet stay locked
  if (!checking() && !open().length && !others(P)) return sticky ? simple("lock") : feetOnly();
}
async function skip() { if (!busy && !P.kept && await send("skip")) load(nextId(P.picture)); }
function reopen() {
  if (P.stage !== "check") return;
  if (!armed) { armed = true; $("reopen").textContent = "Sure? Changes get flagged"; return; }
  simple("reopen");
}

// ---- side panel
const buttons = {};
function header() {
  const done = S.pictures.filter(p => p.finished).length, feet = S.pictures.filter(p => p.kept).length, i = P ? S.pictures.findIndex(p => p.id === P.picture) : -1, work = !$("work").hidden;
  $("where").textContent = work ? `Picture ${i + 1} of ${S.pictures.length}` : "Hand marks"; $("stage").textContent = `${done} fully done, ${feet} feet done` + (work ? ` · ${info.view} angle · ${P.kept ? "Feet done" : checking() ? "Step 2: check the rest" : P.stage === "reopened" ? "Feet reopened (changes are flagged)" : "Step 1: feet"}` : "");
  $("bar").setAttribute("aria-valuenow", done + feet); $("bar").setAttribute("aria-valuetext", `${done} fully done, ${feet} feet done`); [done, feet].forEach((n, k) => $("bar").children[k].style.width = 100 * n / S.pictures.length + "%");
  if (!$("dots").children.length) S.pictures.forEach((p, k) => { const b = document.createElement("button"); b.textContent = k + 1; b.onclick = () => { if (!busy) load(p.id); }; $("dots").append(b); });
  S.pictures.forEach((p, k) => { const b = $("dots").children[k], begun = p.counts.feet.placed + p.counts.feet.hidden + p.counts.feet.cant_tell > 0; b.className = p.finished ? "done" : p.kept ? "feet" : p.skipped ? "skipped" : begun ? "part" : "";
    b.setAttribute("aria-current", work && k === i); b.setAttribute("aria-label", b.title = `Picture ${k + 1}, ${p.finished ? "fully done" : p.kept ? "feet done, other joints not done" : p.skipped ? "skipped" : begun ? "started" : "not started"}`); });
}
function render() {
  header(); const left = open(), c2 = checking(); if (cur && !P.active.includes(cur)) cur = left[0] || null;
  document.querySelectorAll(".s2").forEach(e => e.hidden = !c2);
  $("joint").textContent = cur ? "His " + (cur === "head" ? "head" : name(cur)).toUpperCase() : c2 ? "All joints decided" : P.kept ? "Feet done" : "All four foot points set"; $("joint").className = cur && cur !== "head" ? (side(cur) === "right" ? "R" : "L") : "";
  $("ask").textContent = cur ? (c2 ? "Is this mark right?" : P.marks[cur] ? "Mark again" : "Click on") : c2 ? "Step 2 finished" : P.kept ? "The other joints are not done" : "Step 1 finished";
  $("hint").textContent = cur ? HINT[part(cur)] + (c2 ? " Accept it, or drag it." : "") : c2 ? "Look once more, then go to the next picture." : P.kept ? "You can still do them. The feet stay locked." : "Orange on HIS right foot, blue on HIS left? Then lock. Later changes are flagged.";
  $("accept").hidden = $("acceptRest").hidden = !c2; $("reopen").hidden = P.stage !== "check"; $("other").hidden = c2 || !P.kept && others(P) > 0; $("other").disabled = left.length > 0; $("skip").hidden = $("undo").hidden = P.kept;
  $("other").firstElementChild.textContent = P.kept ? "Do the other joints" : sticky ? "Also check the other joints" : "Feet only: skip the other joints"; $("sticky").checked = sticky;
  $("accept").disabled = $("hidden").disabled = $("cant").disabled = !cur;
  $("acceptRest").disabled = !left.length; $("undo").disabled = !P.can_undo; $("skip").disabled = !!P.finished_at; if (!armed) $("reopen").textContent = "Reopen feet";
  $("go").innerHTML = (c2 || P.kept ? "Next picture" : sticky && !others(P) ? "Lock the feet, next picture" : "Lock the feet and go on") + " <kbd>Enter</kbd>"; $("go").disabled = left.length > 0;
  if ($("joints").dataset.stage !== String(c2)) { $("joints").dataset.stage = c2; $("joints").replaceChildren(...P.active.map(j => { const b = buttons[j] = document.createElement("button"); b.append(document.createElement("span"), document.createElement("i")); if (j === "head") b.className = "wide"; b.onclick = () => { if (busy || P.kept) return; cur = j; restart(); render(); }; return b; }));
    if (!c2) $("joints").replaceChildren(...["right_ankle", "left_ankle", "right_toe", "left_toe"].map(j => buttons[j])); }
  for (const j of P.active) { const b = buttons[j], m = P.marks[j]; b.children[0].textContent = cap(name(j)); b.children[0].className = j === "head" ? "" : side(j) === "right" ? "R" : "L"; b.children[1].textContent = m ? (c2 && m.status === "placed" ? (m.origin === "accepted" ? "accepted" : "moved") : WORD[m.status]) : "open"; b.setAttribute("aria-pressed", j === cur); }
  figure(); draw();
}
function figure() {
  const line = (a, b, s) => `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${s}" stroke-width="5" stroke-linecap="round"/>`, g = "#76828f"; let h = line(FIG.right_shoulder, FIG.left_shoulder, g) + line(FIG.right_hip, FIG.left_hip, g) + line([60, 28], [60, 100], g) + `<circle cx="60" cy="18" r="11" fill="${g}"/>`;
  for (const s of ["right", "left"]) for (const [a, b] of BONES) h += line(FIG[`${s}_${a}`], FIG[`${s}_${b}`], s === "right" ? "#8a6a3a" : "#3c7387");
  h += `<text x="4" y="124" fill="${COLOR.right}" font-size="11">HIS R</text><text x="86" y="124" fill="${COLOR.left}" font-size="11">HIS L</text>`;
  if (cur) { const [x, y] = FIG[cur], c = COLOR[side(cur)]; h += `<circle cx="${x}" cy="${y}" r="11" fill="none" stroke="${c}" stroke-width="2"/><circle cx="${x}" cy="${y}" r="6" fill="${c}"/>`; }
  $("body").innerHTML = h;
}

// ---- the picture
function size() { const r = $("stageBox").getBoundingClientRect(); dpr = devicePixelRatio || 1; canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr); canvas.w = r.width; canvas.h = r.height; if (info) base = Math.min(r.width, r.height) / (info.crop[2] - info.crop[0]); }
function reset() { view = C.fit(info.crop, info.box, canvas.w, canvas.h, 1.5); view.auto = true; }
function zoom(by, p) { view = C.zoomAt(view, p || [canvas.w / 2, canvas.h / 2], by, base * .8, 40); draw(); }
function pan(dx, dy) { view = { ...view, auto: false, ox: view.ox + dx, oy: view.oy + dy }; draw(); }
// Where a joint is drawn, in frame pixels. Only joints of the step in hand are drawn: in step 2 the feet are not on the picture.
function at(j) { if (drag && drag.joint === j) return drag.xy; const m = P.marks[j]; return m && m.status === "placed" ? [m.x, m.y] : checking() ? P.proposals[j] : null; }
function draw() {
  if (!P || !img || !view || $("work").hidden) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = "#000"; ctx.fillRect(0, 0, canvas.w, canvas.h); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, view.ox, view.oy, img.width * view.z, img.height * view.z);
  const scr = j => { const p = at(j); return p && C.frameToScreen(info.crop, view, p); };
  if (checking()) for (const s of ["right", "left"]) for (const [a, b] of BONES.slice(0, 3)) { const p = scr(`${s}_${a}`), q = scr(`${s}_${b}`); ctx.globalAlpha = .45; ctx.strokeStyle = COLOR[s]; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(...p); ctx.lineTo(...q); ctx.stroke(); ctx.globalAlpha = 1; }
  for (const j of P.active) { const p = scr(j); if (p) ring(p, j, P.marks[j]); }
  if (loupeOn) magnify();
}
function ring([x, y], j, m) {
  const c = COLOR[side(j)], off = m && m.status !== "placed" && !(drag && drag.joint === j), on = j === cur; ctx.save(); ctx.globalAlpha = off ? .4 : 1;
  ctx.setLineDash(m ? [] : [4, 3]); for (const [w, s] of [[4, "#000"], [2, c]]) { ctx.lineWidth = w; ctx.strokeStyle = s; ctx.beginPath(); ctx.arc(x, y, on ? 10 : 7, 0, 7); ctx.stroke(); }
  ctx.setLineDash([]); ctx.fillStyle = c; ctx.beginPath(); ctx.arc(x, y, drag && drag.joint === j && drag.moved ? 0 : 1.6, 0, 7); ctx.fill();
  if (off) { ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x - 7, y + 7); ctx.lineTo(x + 7, y - 7); ctx.stroke(); }
  const t = on || !checking() ? cap(name(j)) : j === "head" ? "head" : side(j)[0].toUpperCase() + " " + part(j); ctx.font = `${on ? "600 14" : "11"}px system-ui`; ctx.lineWidth = 3; ctx.strokeStyle = "#000"; const l = side(j) === "right", tx = l ? x - 13 - ctx.measureText(t).width : x + 13; ctx.strokeText(t, tx, y + 4); ctx.fillText(t, tx, y + 4); ctx.restore();
}
// The magnifier in the side column: the picture around the pointer, four times larger than on the main picture. Same view numbers as the click.
function magnify() {
  const l = $("lens"), r = l.getBoundingClientRect(); if (!r.width) return;
  const W = Math.round(r.width * dpr), H = Math.round(r.height * dpr); if (l.width !== W || l.height !== H) { l.width = W; l.height = H; }
  const x = l.getContext("2d"), cx = r.width / 2, cy = r.height / 2; x.setTransform(dpr, 0, 0, dpr, 0, 0); x.fillStyle = "#000"; x.fillRect(0, 0, r.width, r.height);
  $("lensNote").textContent = mouse ? "This is the spot under your cursor" : "Move the cursor over the picture"; if (!mouse) return;
  const z = Math.min(48, view.z * 4), c = C.screenToCrop(view, mouse); x.imageSmoothingQuality = "high"; x.drawImage(img, cx - c[0] * z, cy - c[1] * z, img.width * z, img.height * z);
  for (const [w, s] of [[3, "#000"], [1, "#fff"]]) { x.lineWidth = w; x.strokeStyle = s; x.beginPath(); for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { x.moveTo(cx + dx * 8, cy + dy * 8); x.lineTo(cx + dx * 26, cy + dy * 26); } x.stroke(); }
}
const pos = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
function hit(p) {
  let best = null, d0 = 14;
  for (const j of P.active) { const q = at(j); if (!q) continue; const s = C.frameToScreen(info.crop, view, q), d = Math.hypot(s[0] - p[0], s[1] - p[1]) - (j === cur ? 6 : 0); if (d < d0) { d0 = d; best = j; } }
  return best;
}
const inside = f => f[0] >= info.crop[0] - .5 && f[0] <= info.crop[2] - .5 && f[1] >= info.crop[1] - .5 && f[1] <= info.crop[3] - .5;
canvas.addEventListener("pointerdown", e => {
  if (e.button || busy) return; const p = pos(e), j = P.kept ? null : hit(p); canvas.setPointerCapture(e.pointerId); mouse = p;
  drag = { start: p, last: p, joint: j, xy: j && at(j), moved: false };
});
canvas.addEventListener("pointermove", e => {
  const p = pos(e); mouse = p;
  if (drag) {
    if (!drag.moved && Math.hypot(p[0] - drag.start[0], p[1] - drag.start[1]) > 4) drag.moved = true;
    if (drag.moved && drag.joint) drag.xy = C.screenToFrame(info.crop, view, p);      // the mark goes to the pointer itself, as with a click
    else if (drag.moved) { view = { ...view, auto: false, ox: view.ox + p[0] - drag.last[0], oy: view.oy + p[1] - drag.last[1] }; }
    drag.last = p;
  }
  draw();
});
canvas.addEventListener("pointerup", async e => {
  const d = drag; if (!d) return; const p = pos(e);
  if (d.moved && d.joint) { d.xy = C.screenToFrame(info.crop, view, p); if (inside(d.xy)) await put(d.joint, "placed", { origin: "dragged", x: d.xy[0], y: d.xy[1] }); drag = null; return render(); }
  drag = null; if (d.moved) return draw();
  if (!checking() && cur) {                                   // step 1: a click places the joint asked for, also on top of another mark
    const f = C.screenToFrame(info.crop, view, p), t = performance.now(); if (!inside(f) || t - lastPlace < 250) return draw();   // the second half of a double click is not a mark
    lastPlace = t; return put(cur, "placed", { origin: "clicked", x: f[0], y: f[1] });
  }
  if (d.joint) { cur = d.joint; restart(); render(); }
});
canvas.addEventListener("pointercancel", () => { drag = null; draw(); });
canvas.addEventListener("pointerleave", () => { mouse = null; draw(); });
canvas.addEventListener("wheel", e => { e.preventDefault(); if (!drag) zoom(Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * .006), pos(e)); }, { passive: false });
new ResizeObserver(() => { if ($("work").hidden || !view) return; if (view.auto) { size(); reset(); return draw(); } const c = C.screenToCrop(view, [canvas.w / 2, canvas.h / 2]); size(); view = { z: view.z, ox: canvas.w / 2 - c[0] * view.z, oy: canvas.h / 2 - c[1] * view.z }; draw(); }).observe($("stageBox"));

// ---- buttons and keys
const toggleLoupe = () => { loupeOn = !loupeOn; $("loupe").setAttribute("aria-pressed", loupeOn); $("loupe").textContent = (loupeOn ? "Hide" : "Show") + " magnifier"; $("magnifier").hidden = !loupeOn; draw(); };
const fitView = () => { reset(); draw(); }, flag = s => cur && put(cur, s);
const ON = { accept, acceptRest, go, skip, reopen, other, undo: () => P.can_undo && simple("undo"), hidden: () => flag("hidden"), cant: () => flag("cant_tell"), zoomIn: () => zoom(1.3), zoomOut: () => zoom(1 / 1.3), zoomFit: fitView, loupe: toggleLoupe,
  help: () => { $("name").value = who; show("intro"); header(); $("name").focus(); }, toSummary: summary, sumGo: () => load(nextId()), retry: async () => { try { S = await state(); load(P ? P.picture : nextId()); } catch { fail("The server does not answer. Start it again, then reload."); } } };
for (const k in ON) $(k).addEventListener("click", ON[k]);
$("sticky").addEventListener("change", () => { sticky = $("sticky").checked; localStorage.setItem("handmarks.feetOnly", sticky ? "1" : "0"); if (!$("work").hidden) { render(); canvas.focus({ focusVisible: false }); } });
// After a mouse click the button must not keep the keyboard, or Enter would press it again.
document.addEventListener("click", e => { const b = e.target.closest("button"); if (b && e.detail > 0 && !$("work").hidden) canvas.focus({ focusVisible: false }); });
const KEYS = { h: ON.hidden, t: ON.cant, u: ON.undo, s: skip, f: other, a: acceptRest, " ": accept, enter: go, "+": ON.zoomIn, "=": ON.zoomIn, "-": ON.zoomOut, 0: fitView, m: toggleLoupe, arrowleft: () => pan(60, 0), arrowright: () => pan(-60, 0), arrowup: () => pan(0, 60), arrowdown: () => pan(0, -60) };
document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase(); if ($("work").hidden || e.target.tagName === "INPUT") return;
  if ((e.metaKey || e.ctrlKey) && k === "z" && !e.shiftKey) { e.preventDefault(); if (!e.repeat) ON.undo(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey || !KEYS[k]) return;
  if (e.target.tagName === "BUTTON" && (k === "enter" || k === " ")) return;       // a focused button keeps its own keys
  e.preventDefault(); if (e.repeat && !k.startsWith("arrow") && !"+-=".includes(k)) return; KEYS[k]();
});
$("who").addEventListener("submit", e => { e.preventDefault(); const n = $("name").value.trim(); if (!n) return; who = n; localStorage.setItem("handmarks.who", who); load(P && !P.finished_at ? P.picture : nextId()); });

(async () => { try { S = await state(); } catch (e) { return fail("Could not load: " + e.message); } $("sticky").checked = sticky; const last = S.pictures.find(p => p.id === localStorage.getItem("handmarks.last") && !p.finished && !p.skipped && Object.values(p.counts.feet).some(n => n)); if (who) load(last ? last.id : nextId()); else { show("intro"); header(); $("name").focus(); } })();
