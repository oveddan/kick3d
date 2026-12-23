// Drives the real page in headless Chrome, without packages. Every crop is a synthetic picture: red = the column, green = the row.
const fs = require("fs"), os = require("os"), path = require("path"), zlib = require("zlib");
const { spawn } = require("child_process");
const HERE = path.join(__dirname, ".."), CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const WEB = process.env.WEB || path.join(HERE, "web");      // another copy of the page, to test an older version
const sleep = ms => new Promise(r => setTimeout(r, ms));

function png(w, h, at) {
  const raw = Buffer.alloc(h * (w * 3 + 1)); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) raw.set(at(x, y), y * (w * 3 + 1) + 1 + x * 3);
  const chunk = (t, d) => { const b = Buffer.concat([Buffer.from(t), d]), o = Buffer.alloc(b.length + 8); o.writeUInt32BE(d.length); b.copy(o, 4); o.writeUInt32BE(zlib.crc32(b), b.length + 4); return o; };
  const head = Buffer.alloc(13); head.writeUInt32BE(w); head.writeUInt32BE(h, 4); head.set([8, 2, 0, 0, 0], 8);
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", head), chunk("IDAT", zlib.deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}
function unpng(b) {
  let w, h, n; const z = []; for (let i = 8; i < b.length;) { const len = b.readUInt32BE(i), t = b.toString("latin1", i + 4, i + 8), d = b.subarray(i + 8, i + 8 + len); if (t === "IHDR") { w = d.readUInt32BE(0); h = d.readUInt32BE(4); n = d[9] === 6 ? 4 : 3; } if (t === "IDAT") z.push(d); i += len + 12; }
  const r = zlib.inflateSync(Buffer.concat(z)), s = w * n, o = Buffer.alloc(h * s);
  for (let y = 0; y < h; y++) for (let x = 0, f = r[y * (s + 1)]; x < s; x++) {
    const a = x >= n ? o[y * s + x - n] : 0, u = y ? o[(y - 1) * s + x] : 0, c = x >= n && y ? o[(y - 1) * s + x - n] : 0, p = a + u - c, A = Math.abs(p - a), U = Math.abs(p - u), D = Math.abs(p - c);
    o[y * s + x] = r[y * (s + 1) + 1 + x] + [0, a, u, (a + u) >> 1, A <= U && A <= D ? a : U <= D ? u : c][f];
  }
  return { w, h, px: (x, y) => { const i = Math.floor(y) * s + Math.floor(x) * n; return [o[i], o[i + 1], o[i + 2]]; } };
}

module.exports = { CHROME, sleep, async start(t) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "handmarks-pointer-")), kids = []; let ws; t.after(async () => { if (ws) ws.close(); await sleep(200); for (const k of kids) { if (k.stderr) k.stderr.destroy(); k.kill(); k.unref(); } await sleep(500); fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 5 }); });
  for (const f of ["server.py", "frames.json", "proposals.json"]) fs.copyFileSync(path.join(HERE, f), path.join(tmp, f));
  fs.cpSync(WEB, path.join(tmp, "web"), { recursive: true }); fs.mkdirSync(path.join(tmp, "crops")); fs.mkdirSync(path.join(tmp, "thumbs"));
  const frames = JSON.parse(fs.readFileSync(path.join(tmp, "frames.json"))).frames, port = 20000 + process.pid % 20000;
  for (const f of frames) { const s = f.crop[2] - f.crop[0], im = png(s, s, (x, y) => [x % 256, y % 256, 128]); fs.writeFileSync(path.join(tmp, "crops", f.id + ".png"), im); fs.writeFileSync(path.join(tmp, "thumbs", f.id + ".jpg"), im); }
  kids.push(spawn("python3", [path.join(tmp, "server.py"), "--port", port], { stdio: "ignore" }));
  const chrome = spawn(CHROME, ["--headless=new", "--remote-debugging-port=0", "--user-data-dir=" + path.join(tmp, "chrome"), "--no-first-run", "--disable-extensions", "--force-color-profile=srgb", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] }); kids.push(chrome);
  const root = await new Promise((ok, no) => { let s = ""; chrome.stderr.on("data", d => { s += d; const m = s.match(/ws:\/\/([^/]+)\//); if (m) ok(m[1]); }); chrome.on("exit", () => no(new Error("Chrome stopped: " + s))); });
  ws = new WebSocket((await (await fetch(`http://${root}/json/list`)).json()).find(p => p.type === "page").webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let id = 0; const wait = {}; ws.onmessage = e => { const m = JSON.parse(e.data); if (wait[m.id]) { wait[m.id](m); delete wait[m.id]; } };
  const cdp = (method, params = {}) => new Promise((ok, no) => { wait[++id] = m => m.error ? no(new Error(method + ": " + m.error.message)) : ok(m.result); ws.send(JSON.stringify({ id, method, params })); });
  const js = async expression => { const r = await cdp("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(expression + ": " + JSON.stringify(r.exceptionDetails.exception)); return r.result.value; };
  const mouse = (type, x, y, more = {}) => cdp("Input.dispatchMouseEvent", { type, x, y, ...more }), left = { button: "left", buttons: 1, clickCount: 1 };
  const until = async (e, what) => { for (let i = 0; i < 100; i++) { if (await js(e).catch(() => false)) return; await sleep(50); } throw new Error("waited for " + what); };
  const shot = async () => { await js("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(1))))"); return unpng(Buffer.from((await cdp("Page.captureScreenshot", { format: "png" })).data, "base64")); };
  await cdp("Page.enable");

  return { tmp, frames, port, cdp, js, mouse, left, until, shot, key: async (key, more = {}) => { const text = key === "Enter" ? "\r" : key.length === 1 ? key : undefined; await cdp("Input.dispatchKeyEvent", { type: "keyDown", key, text, windowsVirtualKeyCode: key === "Enter" ? 13 : key.toUpperCase().charCodeAt(0), ...more }); await cdp("Input.dispatchKeyEvent", { type: "keyUp", key }); } };
} };
