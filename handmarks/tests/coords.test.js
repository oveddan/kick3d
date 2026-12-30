// node --test handmarks/tests/coords.test.js
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path");
const C = require("../web/coords.js"), frames = JSON.parse(fs.readFileSync(path.join(__dirname, "../frames.json"))).frames;
const near = (a, b, e = 1e-9) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < e, `${a} != ${b}`));

test("the first crop pixel's centre is the crop corner's index", () => { near(C.cropToFrame([365, 447, 621, 703], [.5, .5]), [365, 447]); near(C.cropToFrame([365, 447, 621, 703], [0, 0]), [364.5, 446.5]); });
test("same mapping as foottest/grid.py: x + a / 1000 * s - .5", () => { const s = 256; near(C.cropToFrame([10, 20, 266, 276], [.3 * s, .7 * s]), [10 + 300 / 1000 * s - .5, 20 + 700 / 1000 * s - .5]); });
test("frame -> screen -> frame, every picture, after zooms and pans", () => {
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (const f of frames) for (let k = 0; k < 50; k++) {
    let v = C.fit(f.crop, f.box, 700 + 600 * rnd(), 400 + 500 * rnd(), 1.5);
    for (let i = 0; i < 6; i++) { v = C.zoomAt(v, [900 * rnd(), 600 * rnd()], .5 + 1.5 * rnd(), .5, 40); v.ox += 200 * rnd() - 100; v.oy += 200 * rnd() - 100; }
    const p = [f.crop[0] + 256 * rnd(), f.crop[1] + 256 * rnd()]; near(C.screenToFrame(f.crop, v, C.frameToScreen(f.crop, v, p)), p, 1e-6);
  }
});
test("zooming keeps the point under the cursor", () => { const v = { z: 3, ox: 12, oy: -40 }, p = [321, 123]; near(C.screenToCrop(C.zoomAt(v, p, 1.7, .5, 40), p), C.screenToCrop(v, p)); });
