// node --test handmarks/tests/feetonly.test.js        needs Google Chrome, as pointer.test.js
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path"), { CHROME, sleep, start } = require("./chrome.js");

test("feet only: locked, step 2 not done, counted apart, step 2 possible later", { skip: !fs.existsSync(CHROME) && "Chrome not found", timeout: 120000 }, async t => {
  const { tmp, port, cdp, js, mouse, left, until, key } = await start(t), file = id => JSON.parse(fs.readFileSync(path.join(tmp, "marks", id + ".json")));
  const FEET = ["left_ankle", "left_toe", "right_ankle", "right_toe"], others = d => Object.keys(d.marks).filter(j => !FEET.includes(j));
  await cdp("Emulation.setDeviceMetricsOverride", { width: 1210, height: 900, deviceScaleFactor: 1, mobile: false });
  const open = async () => { await cdp("Page.navigate", { url: `http://127.0.0.1:${port}/?${Math.random()}` }); await until("typeof S === 'object' && !!S && (!who || !!P)", "the page"); };
  const press = async (k, then) => { await key(k); await until(then + " && !busy", `${k} -> ${then}`); await sleep(60); };
  const feet = async () => { for (let n = 1; n <= 4; n++) await press("h", `Object.keys(P.marks).length === ${n}`); };
  const text = i => js(`document.getElementById("${i}").innerText`), shown = i => js(`!!document.getElementById("${i}").offsetParent`);
  await open(); await js("localStorage.setItem('handmarks.who', 'test'); 1"); await open(); const ids = await js("ORDER");

  // the button is there only once all four points are set
  assert.equal(await js("P.picture"), ids[0]); assert.ok(await js("document.getElementById('other').disabled")); await key("f"); await sleep(150); assert.equal(await js("P.picture"), ids[0]);
  await js("window.seen = []; const ring0 = ring; ring = (p, j, m) => { seen.push(j); ring0(p, j, m); }; 1");
  await feet(); assert.match(await text("other"), /Feet only: skip the other joints F/); const before = file(ids[0]).marks;
  await press("f", `P.picture === '${ids[1]}'`);
  let d = file(ids[0]); assert.deepEqual(d.marks, before); assert.deepEqual([d.stage, d.skipped, d.finished_at, others(d).length], ["check", true, null, 0]); assert.deepEqual(d.history.slice(-2).map(h => [h.type, h.who]), [["lock", "test (feet only)"], ["skip", "test (feet only)"]]);
  assert.ok(await js("seen.every(j => S.feet.includes(j))"), "a guess was drawn");

  // from here on: Enter does it, also after a reload, and it can be switched back
  await js("document.getElementById('sticky').click(); 1"); await feet(); assert.match(await text("go"), /next picture/); await press("Enter", `P.picture === '${ids[2]}'`); assert.equal(others(file(ids[1])).length, 0);
  await open(); assert.ok(await js("sticky && document.getElementById('sticky').checked")); assert.equal(await js("P.picture"), ids[2]);
  await feet(); assert.match(await text("other"), /Also check/); await js("document.getElementById('sticky').click(); 1"); assert.match(await text("go"), /go on/);
  await press("Enter", "checking()"); await press("a", "Object.keys(P.marks).length === 15"); await press("Enter", `P.picture === '${ids[3]}'`);

  // counted apart
  assert.match(await text("stage"), /1 fully done, 2 feet done/); await js("summary(); 1"); assert.match(await text("sumTitle"), /^3 of 36/); assert.match(await text("sumDone"), /Fully done: 1\. Feet done, other joints not done: 2/); assert.match(await text("sumMore"), /Skipped for now: 0/);

  // opened again: no guesses and no editing until asked, then step 2 with the feet still locked
  await js(`load('${ids[0]}'); 1`); await until(`P.picture === '${ids[0]}'`, "the first picture"); await sleep(100); const rev = await js("P.rev"); assert.equal(await text("joint"), "Feet done");
  await js("canvas.focus(); 1"); const c = await js("(r => [r.left + r.width / 2, r.top + r.height / 2])(canvas.getBoundingClientRect())"); await mouse("mousePressed", ...c, left); await mouse("mouseReleased", ...c, left); for (const k of ["h", "t", "a", "u", "s"]) await key(k); await sleep(200); assert.equal(await js("P.rev"), rev);
  await press("f", "checking()"); assert.equal(await js("P.active.join()"), await js("S.others.join()")); await press("a", "Object.keys(P.marks).length === 15"); await press("Enter", `P.picture !== '${ids[0]}'`);
  d = file(ids[0]); assert.ok(d.finished_at); for (const j of FEET) assert.deepEqual(d.marks[j], before[j]); assert.deepEqual(d.reopened, []); assert.match(await text("stage"), /2 fully done, 1 feet done/);
  assert.equal(await shown("error"), false);
  assert.equal(await js("load(ORDER[5]); send('skip')"), false, "a save went out while the next picture was loading");
});
