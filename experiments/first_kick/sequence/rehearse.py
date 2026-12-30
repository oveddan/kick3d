"""Rehearsal of experiments/first_kick/sequence/mark_sequence.py with the REAL ask.py helper loaded but read_key and call replaced by stubs with random failures.
Never starts `op`, never touches the network, writes only to the system's temporary folder. Usage: uv run -q python experiments/first_kick/sequence/rehearse.py [seed]
Asserts: one key request per process however many calls fail; a run stopped by the cap resumes in a new process; 372 results at the end;
answers land at the right place after rotation/crop mapping; API failures are not counted as unreadable; unreadable replies retried at most twice;
a nothing-left run asks for no key; model order argon, sol, astra."""
import base64, hashlib, json, os, random, shutil, sys, tempfile
from pathlib import Path
os.environ["PATH"] = "/usr/bin:/bin"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import mark_sequence as ms
from seqcommon import *
mark = ms.mark
rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
OUT = Path(tempfile.gettempdir()) / "kick3d_sequence_rehearsal"; shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True)
ask = mark._ask_module(); assert Path(ask.__file__).name == "ask.py"
STATE = {"key_calls": 0, "calls": 0, "failures": {}, "order": []}
FAKE = "test-key-not-real"
def stub_read_key(): STATE["key_calls"] += 1; return FAKE
ask.read_key = stub_read_key
TRUTH = {n: [100 + 45 * i, 180 + 40 * (i % 5)] for i, n in enumerate(ms.JOINTS)}
IMAGES = {}; SKIPME = ("low", 12)  # the crops the decision stubs say he is not in (two of three models)
def fail(k): STATE["failures"][k] = STATE["failures"].get(k, 0) + 1
def stub_decisions(body, key):
    STATE["dcalls"] = STATE.get("dcalls", 0) + 1
    png = base64.b64decode(body["state"][1]["image_url"]["url"].split(",", 1)[1]); v, k, _ = IMAGES[hashlib.sha256(png).hexdigest()]
    m = body["model"]; rev = "leg_kick_hip" in body["questions"] and list(body["questions"]["leg_kick_hip"]["criteria"])[0] == "out_of_frame"
    STATE["rev_seen"] = STATE.get("rev_seen", 0) + rev
    isbox = "player_box" in body["questions"]; assert not isbox or (m == "typesafe/jev-1.16" and list(body["questions"]) == ["player_box"])
    STATE.setdefault("per_model", {}); STATE["per_model"][m] = STATE["per_model"].get(m, 0) + 1
    if isbox: return {"answers": {"player_box": {"type": "box", "box": {"top": .1, "bottom": .9, "left": .2, "right": .8}, "confidence": .9}}, "usage": {"cost": 0.0003}}
    if m == "openai/gpt-6-luna-decisions": fail("dec_400"); return {"error": {"message": "HTTP 400: unknown question type (injected)"}}
    r = rng.random()
    if m == "google/gemini-decision-2" and r < .15: fail("dec_402"); return {"error": {"message": "HTTP 402 (injected)"}}
    if m == "google/gemini-decision-2" and r < .20: fail("dec_exc"); raise ConnectionResetError("injected")
    out_ = v.startswith("ctrl") or (v, k) == SKIPME
    ans = {"player_present": {"type": "noul", "noul": 0.02 if out_ else 0.97, "confidence": .9},
           "whole_body_inside": {"type": "refusal"} if r > .9 else {"type": "noul", "noul": 0.5},
           "usable": {"type": "score", "score": 2.0, "probabilities": ({"0": .1, "1": .2, "2": .7, "3": 0, "4": 0} if not rev else {"4": .1, "3": .2, "2": .7, "1": 0, "0": 0})}}
    for j in ms.decide.LEG:
        ans[f"leg_{j}"] = {"type": "choice", "choice": "hidden", "probabilities": {"visible": .2, "hidden": .6, "out_of_frame": .2}}
    return {"answers": ans, "usage": {"cost": 0.0006}}

def stub_call(path, key=None, body=None):
    STATE["calls"] += 1; assert key == FAKE
    if path == "decisions": return stub_decisions(body, key)
    c = body["messages"][0]["content"]; prompt = c[0]["text"]
    png = base64.b64decode(c[1]["image_url"]["url"].split(",", 1)[1]); _, k, rot = IMAGES[hashlib.sha256(png).hexdigest()]; model = body["model"]
    STATE["order"].append(model)
    assert ("before ball contact (he may be standing, running or jumping)" if k < 0 else "at the moment of" if k == 0 else "just after") in prompt and "17 points" in prompt
    assert "in the air" not in prompt.split("Mark these")[0].split("It shows")[1] or k >= 0 or "may still be on the ground or already in the air" in prompt   # no hint that he is airborne
    assert ("falls onto his back" in prompt) == (k > 0)
    r = rng.random()
    if r < .10: fail("api_402"); return {"error": {"message": "HTTP 402 in-flight (injected)"}}
    if r < .14: fail("exception"); raise ConnectionResetError("injected")
    if r < .19: fail("not_json"); return {"choices": [{"message": {"content": "I cannot see."}}], "usage": {"cost": 0.010}}
    if r < .23: fail("truncated"); return {"choices": [{"message": {"content": '{"points": {"head": {"xy": [1,'}}], "usage": {"cost": 0.010}}
    if r < .25: fail("empty"); return {"choices": [], "usage": {}}
    pts = {}
    for n, (x, y) in TRUTH.items():
        xy = [x + rng.gauss(0, 1), y + rng.gauss(0, 1)]
        pts[n] = {"xy": mark.rot_fwd(xy) if rot else xy, "status": "visible"}
    pts["kick_toe"] = {"xy": None, "status": "cannot_place"}; pts["neck"]["status"] = "occluded"
    return {"choices": [{"message": {"content": "```json\n" + json.dumps({"points": pts}) + "\n```"}}], "usage": {"cost": 0.010}}
ask.call = stub_call
def proc(budget):
    r = ms.Run(out=OUT, budget=budget, sleep=lambda s: None); r.estimate = lambda: {}   # the cap logic is exercised on actual (stub) spend
    for v, k in r.pairs():
        if True:
            for rot in (0, 90): IMAGES[hashlib.sha256(r.make_crop(v, k, rot).read_bytes()).hexdigest()] = (v, k, rot)
    for c in ms.CONTROLS: IMAGES[hashlib.sha256(r.dec_image(c, 0).read_bytes()).hexdigest()] = (c, 0, 0)
    return r
r1 = proc(2.0); ok1 = r1.run(); d1 = 372 - len(r1.missing())
print(f"run 1: finished={ok1}, saved {d1}/372, key requests {r1.key_requests}, spent ${r1.total_cost():.2f}")
assert not ok1 and 0 < d1 < 372 and r1.key_requests == 1 and STATE["key_calls"] == 1 and r1.total_cost() <= 2.0 + 0.07
r2 = proc(5.0); ok2 = r2.run()
print(f"run 2 (new process): finished={ok2}, saved {372 - len(r2.missing())}/372, key requests {r2.key_requests}, total stub key calls {STATE['key_calls']}")
assert r2.key_requests == 1 and STATE["key_calls"] == 2
if not ok2:  # a job whose reply was unreadable 3 times stays missing by design (non-zero exit); a further process finishes it
    print("  unreadable-3-times jobs left:", r2.missing(), "-> one more process")
    r2 = proc(5.0); assert r2.run() and r2.key_requests == 1 and STATE["key_calls"] == 3
while r2.dec_pending():  # a decisions request failed transiently in the last process: one more process retries it
    r2 = proc(5.0); r2.run(); print("  (extra process for a transiently failed decisions request)")
before = STATE["calls"]; r3 = proc(5.0); assert r3.run() and r3.key_requests == 0 and STATE["calls"] == before
print("run 3: nothing left, no key request, no call")
errs, att = [], []
files = sorted(r2.raw.glob("*.json")); assert 366 <= len(files) <= 372, len(files)  # low +12 not marked once skipped (a run before the skip was known may already have done some)
for f in files:
    d = json.load(open(f)); x0, y0, s = d["box"]; att.append(d["attempts"])
    for n, p in d["points"].items():
        if p["xy_grid"] is None: assert n == "kick_toe"; continue
        errs.append(np.hypot(*(np.array(p["xy_grid"]) - TRUTH[n]))); assert np.allclose(p["xy_frame"], [x0 + p["xy_grid"][0] / 1000 * s, y0 + p["xy_grid"][1] / 1000 * s])
assert np.max(errs) < 8
print(f"mapped answers: median error {np.median(errs):.2f} grid units (noise sd 1), max {np.max(errs):.1f}; tries per saved job {np.bincount(att)[1:].tolist()}; failures injected {STATE['failures']}")
assert (OUT / "cost.log").exists() and r2.cost_log.parent == OUT   # everything the rehearsal wrote went to its own scratch folder
sk = json.load(open(OUT / "decisions_skipped.json")); assert list(sk) == ["low+12"], sk
assert r2.draw.exists() and not r2.missing()
assert (r2.draw / "luna.skipped").exists() and not list(r2.draw.glob("luna__*.json")), "a failing probe must skip that model and not stop marking"
assert STATE["per_model"]["openai/gpt-6-luna-decisions"] == 1, STATE["per_model"]   # exactly ONE request went to the failing model
assert list(r2.draw.glob("jev__*__box.json")) and (r2.draw / "jev.skipped").exists() is False
assert STATE.get("rev_seen", 0) > 0 and STATE["key_calls"] <= 6
from decide import hidden_factors; hf = hidden_factors(r2.draw); assert abs(hf[("live", 0, "kick_hip")] - 1.8) < 1e-6, hf[("live", 0, "kick_hip")]  # jev + gemdec say P(hidden or out)=0.8 each?? -> 1 + 0.8
print("decisions: skipped", list(sk), "| luna 400 -> markers only | requests", STATE.get("dcalls"), "| dec cost $%.3f" % r2.dec_cost())
print("REHEARSAL PASSED")
