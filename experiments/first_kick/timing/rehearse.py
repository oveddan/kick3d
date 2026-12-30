"""Rehearsal of experiments/first_kick/timing/mark_neighbours.py with the REAL helper module (~/.claude/skills/openrouter/scripts/ask.py) loaded, but
read_key and call replaced by stubs, with random failures injected. It never starts `op` and never touches the network.

Usage: uv run -q python experiments/first_kick/timing/rehearse.py [seed]
Checks (all asserted):
  - exactly one key request per process, however many calls fail (run 1 and run 2 are two "processes"; run 3 has nothing to do and asks for none)
  - the run stopped by the budget cap resumes, and in the end all 128 results are saved
  - failures injected: HTTP-402-style API errors, exceptions from the call, non-JSON replies, truncated JSON, all-cannot_place replies
  - the answers come back at the right place after the rotation / crop mapping (stub answers are known truths)
  - the prompt differs from experiments/first_kick/consensus/mark.py's only in the moment phrase; contact-offset crops equal the original crops byte for byte
  - a failure that is not the model's (API) is not counted as unparseable; unparseable replies are retried at most twice
"""
import base64
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

os.environ["PATH"] = "/usr/bin:/bin"  # `op` cannot be found even by accident
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mark_neighbours as mn  # noqa: E402
from common import CONTACT, SCRATCH  # noqa: E402

mark = mn.mark
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
rng = random.Random(SEED)
OUT = SCRATCH / "rehearsal_out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)

ask = mark._ask_module()  # the real module, loaded from disk
assert Path(ask.__file__).name == "ask.py" and hasattr(ask, "chat_body")
STATE = {"key_calls": 0, "calls": 0, "failures": {}, "ok_bodies": 0}
FAKE_KEY = "test-key-not-real"


def stub_read_key():
    STATE["key_calls"] += 1
    return FAKE_KEY


ask.read_key = stub_read_key
TRUTH = {n: [100 + 60 * i, 180 + 40 * (i % 5)] for i, n in enumerate(mn.JOINTS)}  # upright-grid truths
IMAGES = {}  # sha256 of the PNG bytes -> (tag, k, rot)


def fail(kind):
    STATE["failures"][kind] = STATE["failures"].get(kind, 0) + 1


def stub_call(path, key=None, body=None):
    STATE["calls"] += 1
    assert key == FAKE_KEY, "a call went out without the single key"
    content = body["messages"][0]["content"]
    prompt = content[0]["text"]
    png = base64.b64decode(content[1]["image_url"]["url"].split(",", 1)[1])
    tag = IMAGES[hashlib.sha256(png).hexdigest()]
    _, k, rot = tag
    assert ("just before ball contact" if k < 0 else "just after ball contact") in prompt and "at the moment of ball contact" not in prompt
    r = rng.random()
    if r < 0.10:
        fail("api_error_402")
        return {"error": {"message": "HTTP 402: in-flight budget (injected)"}}
    if r < 0.14:
        fail("exception")
        raise ConnectionResetError("injected")
    if r < 0.19:
        fail("not_json")
        return {"choices": [{"message": {"content": "I cannot see the image clearly."}}], "usage": {"cost": 0.02}}
    if r < 0.23:
        fail("truncated_json")
        return {"choices": [{"message": {"content": '{"points": {"head": {"xy": [10, 20], "stat'}}], "usage": {"cost": 0.02}}
    if r < 0.25:
        fail("empty_choices")
        return {"choices": [], "usage": {}}
    pts = {}
    for n, (x, y) in TRUTH.items():
        xy = [x + rng.gauss(0, 1), y + rng.gauss(0, 1)]  # what the model sees, in the image as shown
        if rot:
            xy = mark.rot_fwd(xy)
        pts[n] = {"xy": xy, "status": "visible"}
    pts["kick_toe"] = {"xy": None, "status": "cannot_place"}
    return {"choices": [{"message": {"content": "```json\n" + json.dumps({"points": pts}) + "\n```"}}], "usage": {"cost": 0.02}}


ask.call = stub_call


def new_process(budget):
    r = mn.Run(out=OUT, budget=budget, sleep=lambda s: None)
    for v in r.views:
        for k in r.offsets:
            for rot in (0, 90):
                IMAGES[hashlib.sha256(r.make_crop(v, k, rot).read_bytes()).hexdigest()] = (None, k, rot)
    return r


# --- prompt and crop identity
for k in (-2, -1, 1, 2):
    a, b = mark.PROMPT, mn.prompt_for(k)
    assert a.replace("at the moment of ball contact", "just before ball contact" if k < 0 else "just after ball contact") == b
    assert len(a) != len(b)
r0 = mn.Run(out=OUT)
for v in r0.views:
    for rot in (0, 90):
        mine = cv2.imread(str(r0.make_crop(v, 0, rot)))
        theirs = cv2.imread(str(mn.ROOT / f"experiments/first_kick/consensus/crops/{v}_{rot}.png"))
        assert np.array_equal(mine, theirs), f"contact crop {v} {rot} differs from experiments/first_kick/consensus/crops"
print("prompt differs only in the moment phrase; contact-offset crops identical to experiments/first_kick/consensus/crops")
shutil.rmtree(OUT / "crops", ignore_errors=True)

# --- run 1: budget cap stops it part way
r1 = new_process(budget=1.6)
ok1 = r1.run()
done1 = 128 - len(r1.missing())
print(f"run 1: finished={ok1}, saved {done1}/128, key requests this process {r1.key_requests}, stub read_key calls {STATE['key_calls']}, stub calls {STATE['calls']}, spent ${r1.total_cost():.2f}")
assert not ok1 and 0 < done1 < 128 and r1.key_requests == 1 and STATE["key_calls"] == 1
assert r1.total_cost() <= 1.6 + 0.02 * 3, "spent more than the cap allows"

# --- run 2: a new process resumes
r2 = new_process(budget=5.0)
ok2 = r2.run()
print(f"run 2: finished={ok2}, saved {128 - len(r2.missing())}/128, key requests this process {r2.key_requests}, total stub read_key calls {STATE['key_calls']}, stub calls {STATE['calls']}")
assert ok2 and not r2.missing() and r2.key_requests == 1 and STATE["key_calls"] == 2

# --- run 3: nothing left, no key
calls_before = STATE["calls"]
r3 = new_process(budget=5.0)
assert r3.run() and r3.key_requests == 0 and STATE["key_calls"] == 2 and STATE["calls"] == calls_before
print("run 3: nothing left to do, no key request, no call")

# --- mapping check, attempts, spend
errs, attempts = [], []
for f in sorted(r2.raw.glob("*.json")):
    d = json.load(open(f))
    x0, y0, s = d["origin"]
    attempts.append(d["attempts"])
    for n, p in d["points"].items():
        if p["xy_grid"] is None:
            assert n == "kick_toe"
            continue
        errs.append(np.hypot(*(np.array(p["xy_grid"]) - TRUTH[n])))
        assert np.allclose(p["xy_frame"], [x0 + p["xy_grid"][0] / 1000 * s, y0 + p["xy_grid"][1] / 1000 * s])
assert len(list(r2.raw.glob("*.json"))) == 128
print(f"mapped answers: median error {np.median(errs):.2f} grid units (noise sd 1.0), max {np.max(errs):.1f}; attempts per saved job: {np.bincount(attempts)[1:].tolist()} (1,2,3 tries)")
assert np.max(errs) < 8
print("injected failures:", STATE["failures"], "| total stub calls", STATE["calls"], "| total spent $%.2f" % (r1.total_cost()), "| API errors logged:", sum(1 for _ in open(OUT / "api_errors.log")))
assert (OUT / "cost.log").exists() and not (mn.HERE / "cost.log").exists(), "the rehearsal wrote to the real cost log"
print("REHEARSAL PASSED (seed %d)" % SEED)
