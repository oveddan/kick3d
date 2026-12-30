"""Stub rehearsal of late/mark_late.py: real ask.py loaded, read_key and call replaced; never `op`, never the network; writes only to the system's temporary folder.
Checks: one key request per process, the cap stops a run and a new process resumes, all 108 answers saved and mapped to the right pixels, a nothing-left run asks no key."""
import base64, hashlib, json, os, random, shutil, sys, tempfile
from pathlib import Path
os.environ["PATH"] = "/usr/bin:/bin"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np
import mark_late as me
ms = me.ms; mark = ms.mark; rng = random.Random(3)
OUT = Path(tempfile.gettempdir()) / "kick3d_sequence_rehearsal_late"; shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True)
ask = mark._ask_module(); S = {"key": 0, "calls": 0}; FAKE = "test-key-not-real"
def rk(): S["key"] += 1; return FAKE
ask.read_key = rk
TRUTH = {n: [100 + 40 * i, 200 + 30 * (i % 6)] for i, n in enumerate(ms.JOINTS)}; IMG = {}
def call(path, key=None, body=None):
    S["calls"] += 1; assert key == FAKE and path == "chat/completions" and body["model"] == "google/gemini-4-argon"
    c = body["messages"][0]["content"]; assert "after the strike" in c[0]["text"] and "may be falling, lying, kneeling or standing" in c[0]["text"] and "keep the same labels" in c[0]["text"]
    rot = IMG[hashlib.sha256(base64.b64decode(c[1]["image_url"]["url"].split(",", 1)[1])).hexdigest()]; r = rng.random()
    if r < .1: return {"error": {"message": "HTTP 402 (injected)"}}
    if r < .15: raise ConnectionResetError("injected")
    if r < .2: return {"choices": [{"message": {"content": "no"}}], "usage": {"cost": .02}}
    pts = {n: {"xy": (mark.rot_fwd(xy) if rot else xy), "status": "visible"} for n, xy in ((n, [x + rng.gauss(0, 1), y + rng.gauss(0, 1)]) for n, (x, y) in TRUTH.items())}
    return {"choices": [{"message": {"content": json.dumps({"points": pts})}}], "usage": {"cost": 0.02}}
ask.call = call
def proc(budget):
    r = me.LateRun(out=OUT, budget=budget, sleep=lambda s: None); r.estimate = lambda: {}
    for v, k in r.pairs():
        for rot in (0, 90): IMG[hashlib.sha256(r.make_crop(v, k, rot).read_bytes()).hexdigest()] = rot
    return r
r1 = proc(1.2); ok1 = r1.run(); d1 = 108 - len(r1.missing()); print(f"run 1: finished={ok1} saved {d1}/108 key requests {r1.key_requests} spent ${r1.total_cost():.2f}")
assert not ok1 and 0 < d1 < 108 and r1.key_requests == 1 and S["key"] == 1
r2 = proc(3.0); ok2 = r2.run()
while not ok2: r2 = proc(3.0); ok2 = r2.run()   # a reply unreadable three times stays missing by design; another process finishes it
print(f"run 2: finished={ok2} saved {108 - len(r2.missing())}/108 total key requests {S['key']}")
before = S["calls"]; r3 = proc(3.0); assert r3.run() and r3.key_requests == 0 and S["calls"] == before
errs = []
for f in r2.raw.glob("*.json"):
    d = json.load(open(f)); x0, y0, s = d["box"]
    for n, p in d["points"].items():
        if p["xy_grid"] is not None: errs.append(np.hypot(*(np.array(p["xy_grid"]) - TRUTH[n]))); assert np.allclose(p["xy_frame"], [x0 + p["xy_grid"][0] / 1000 * s, y0 + p["xy_grid"][1] / 1000 * s])
assert len(list(r2.raw.glob("*.json"))) == 108 and max(errs) < 8 and not (HERE / "raw").exists() and not (HERE / "cost.log").exists() and not any(("__90.json" in f.name) and int(f.name.split("__")[2]) >= me.UPRIGHT_FROM for f in r2.raw.glob("*.json"))
print(f"LATE REHEARSAL PASSED: 108 answers, max mapping error {max(errs):.1f} grid units, key requests {S['key']} over {S['key']} processes")
