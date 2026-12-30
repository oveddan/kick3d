// node --test handmarks/tests/pointer.test.js        needs Google Chrome (or CHROME=/path/to/chrome); no packages, no network
//
// Drives the real page in headless Chrome over a synthetic picture in which every pixel tells its own place: red = its column,
// green = its row in the crop. For each pointer position it compares three things, all in original-frame pixels:
//   seen   the place whose colour is on the screen at the pointer
//   lens   the place whose colour is on the screen at the magnifier's crosshair
//   saved  what the server wrote to the marks file after a click there
// Colours are read from screenshots, so the canvas's own arithmetic is not trusted.
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path"), { CHROME, sleep, start } = require("./chrome.js");
// where the crosshair is on the screen, given the pointer; LENS_AT is for older versions of the page
const LENS_AT = process.env.LENS_AT || "(r => [r.left + r.width / 2, r.top + r.height / 2])(document.getElementById('lens').getBoundingClientRect())";
const LIMIT = 0.5;

test("screen, magnifier and saved mark agree", { skip: !fs.existsSync(CHROME) && "Chrome not found", timeout: 180000 }, async t => {
  const { tmp, frames, port, cdp, js, mouse, left, until, shot } = await start(t);
  const rows = []; let k = 0;
  for (const dpr of [1, 2, 1.5]) for (const [w, h] of [[1210, 900], [700, 700]]) for (const scrolled of [false, true]) {
    const f = frames.filter(f => f.view !== "front")[k++];       // these crops are 256 wide, so a colour stands for one place only
    await cdp("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: dpr, mobile: false });
    await cdp("Page.navigate", { url: `http://127.0.0.1:${port}/?${k}` }); await until(`location.search === "?${k}" && !!S`, "the page");
    await js("who = 'test'; 1"); await js(`load(${JSON.stringify(f.id)})`); await until("!!P && !document.getElementById('work').hidden", "the picture");
    if (scrolled) assert.ok(await js("document.body.style.marginTop = '260px'; document.documentElement.scrollTop = 173; window.scrollY") > 100, "the page did not scroll");
    await sleep(100); const box = await js("(r => [r.left, r.top, r.width, r.height])(canvas.getBoundingClientRect())"), mid = [box[0] + box[2] / 2, box[1] + box[3] / 2];
    for (let step = 0; step < 4; step++) {
      for (let i = 0; i < step; i++) await mouse("mouseWheel", mid[0] + 20, mid[1] - 30, { deltaX: 0, deltaY: -60 });
      if (step > 1) { const a = [mid[0] - 40, mid[1] + 60]; await mouse("mousePressed", ...a, left); await mouse("mouseMoved", a[0] + 9, a[1] - 7, left); await mouse("mouseMoved", a[0] + 23, a[1] - 31, left); await mouse("mouseReleased", a[0] + 23, a[1] - 31, left); }
      const p = [Math.round(mid[0] + [-37, 25, 6, -52][step]), Math.round(mid[1] + [21, -44, 58, -9][step])];
      await mouse("mouseMoved", p[0] - 1, p[1]); await mouse("mouseMoved", ...p); const im = await shot(), seen = im.px(p[0] * dpr, p[1] * dpr);
      const c = await js(LENS_AT), four = [[-3, 0], [3, 0], [0, -3], [0, 3]].map(([x, y]) => im.px((c[0] + x) * dpr, (c[1] + y) * dpr)), lens = [0, 1].map(i => four.reduce((a, q) => a + q[i], 0) / 4);
      const j = ["right_ankle", "right_toe", "left_ankle", "left_toe"][step];
      await mouse("mousePressed", ...p, left); await mouse("mouseReleased", ...p, left);
      await until(`!!P.marks[${JSON.stringify(j)}] && !busy`, `the mark ${j}, dpr ${dpr}, ${w} wide, scrolled ${scrolled}`); await sleep(260);
      const m = JSON.parse(fs.readFileSync(path.join(tmp, "marks", f.id + ".json"))).marks[j], saved = [m.x - f.crop[0], m.y - f.crop[1]], off = q => Math.max(Math.abs(q[0] - saved[0]), Math.abs(q[1] - saved[1]));
      rows.push({ dpr, w, scrolled, zoom: m.zoom, saved: saved.map(v => +v.toFixed(2)) + "", seen: seen.slice(0, 2) + "", lens: lens + "", seenOff: off(seen), lensOff: off(lens), blue: Math.max(...four.map(q => Math.abs(q[2] - 128))) });
    }
    // dragging a mark: it must land under the pointer too, also when it was not picked up at its exact centre
    const at = await js("C.frameToScreen(info.crop, view, [P.marks.left_toe.x, P.marks.left_toe.y])"), g = [Math.round(box[0] + at[0]) + 5, Math.round(box[1] + at[1]) - 4], e = [g[0] + 40, g[1] + 33];
    if (!process.env.LENS_AT) {
      await mouse("mouseMoved", ...g); await mouse("mousePressed", ...g, left); await mouse("mouseMoved", g[0] + 20, g[1] + 9, left); await mouse("mouseMoved", ...e, left);
      const im = await shot(), c = await js(LENS_AT), four = [[-3, 0], [3, 0], [0, -3], [0, 3]].map(([x, y]) => im.px((c[0] + x) * dpr, (c[1] + y) * dpr)), lens = [0, 1].map(i => four.reduce((a, q) => a + q[i], 0) / 4);
      await mouse("mouseReleased", ...e, left); await until("P.marks.left_toe.origin === 'dragged' && !busy", "the drag");
      const m = await js("P.marks.left_toe"), want = await js(`C.screenToFrame(info.crop, view, [${e[0] - box[0]}, ${e[1] - box[1]}])`);
      const saved = [m.x - f.crop[0], m.y - f.crop[1]]; assert.ok(Math.hypot(m.x - want[0], m.y - want[1]) < 0.02, "a dragged mark is not under the pointer"); assert.ok(Math.max(Math.abs(lens[0] - saved[0]), Math.abs(lens[1] - saved[1])) <= LIMIT, "the magnifier is off while dragging");
    }
  }
  const worst = n => Math.max(...rows.map(r => r[n]));
  t.diagnostic(`${rows.length} positions; furthest from the saved mark, in picture pixels: screen ${worst("seenOff").toFixed(2)}, magnifier ${worst("lensOff").toFixed(2)}`);
  if (process.env.SHOW) console.table(rows);
  // a screen colour is a whole number, so reading it back can itself be off by half a step
  assert.ok(worst("seenOff") <= LIMIT + 0.5, "the saved mark is not the pixel under the pointer"); assert.ok(worst("blue") < 12, "the magnifier was not where it should be"); assert.ok(worst("lensOff") <= LIMIT, "the magnifier does not show the pixel that is saved");
});
