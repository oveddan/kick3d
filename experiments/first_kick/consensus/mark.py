"""Ask several vision models to mark joints on upscaled crops; save raw replies; map answers back to full-frame pixels.

Usage (ONE process: the 1Password key is read once, held in memory, never written anywhere):
  uv run -q python experiments/first_kick/consensus/mark.py all --dry            # fake caller, writes experiments/first_kick/consensus/raw_dry, no key
  uv run -q python experiments/first_kick/consensus/mark.py all                  # axis check (skipped if axis_check.json exists) + all requests; resumable
  uv run -q python experiments/first_kick/consensus/mark.py cost                 # total spend so far

Protocol (fixed before any 3D): see experiments/first_kick/consensus/README.md.
Coordinates asked for: [x, y] on a 0-1000 grid of the image as shown (x right, y down). Rotated variant: the crop is turned 90 degrees
clockwise before sending; answers are mapped back with rot_back().
"""
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/first_kick/consensus"
RAW = OUT / "raw"
ASK = Path.home() / ".claude/skills/openrouter/scripts/ask.py"
BUDGET = 5.6  # stop launching new requests above this (hard limit 6)

CROPS = {"live": (395, 465, 240), "side": (900, 395, 220), "front": (400, 510, 300), "low": (760, 300, 600)}
VIEWS = tuple(CROPS)
MODELS = {  # short name -> OpenRouter id
    "argon": "google/gemini-4-argon",
    "neon": "google/gemini-4-neon",
    "astra": "openai/gpt-6.3-astra",
    "sol": "openai/gpt-6.2-sol",
    "opus": "anthropic/claude-opus-5.5",
}
JOINTS = ["head", "reach_sho", "reach_elb", "reach_wri", "kick_hip", "kick_knee", "kick_ank", "kick_toe",
          "trail_hip", "trail_knee", "trail_ank", "trail_toe", "ball"]
SIZE = 1100

COORD_RULE = ("Coordinates are [x, y] on a 0-1000 grid over the whole image as shown to you: x = 0 is the left edge and x = 1000 the right edge, "
              "y = 0 is the top edge and y = 1000 the bottom edge.")

PROMPT = """This image is a zoomed crop from a soccer broadcast replay frame. The crop may be shown rotated by 90 degrees; mark what you see in the image as shown.

It shows the player of the USA team wearing number 10 (dark navy kit) performing a bicycle kick, at the moment of ball contact. His body is in the air. One arm reaches down toward the ground (the "reaching arm"; the other arm may be hidden). One leg swings up and strikes the ball (the "kicking leg"); the other leg is the "trailing leg". A defender or other players may overlap or hide parts of him; mark only this player.

Mark these 13 points. Definitions:
- head: centre of the head.
- reach_sho, reach_elb, reach_wri: shoulder joint, elbow joint and wrist of the reaching arm.
- kick_hip, trail_hip: the hip joint (centre of the femoral head, where the thigh meets the pelvis; not the edge of the shorts and not mid-thigh), of the kicking leg and of the trailing leg.
- kick_knee, trail_knee: the knee joint centre.
- kick_ank, trail_ank: the ankle joint, at the level of the ankle bones (malleoli), not the boot.
- kick_toe, trail_toe: the tip of the boot.
- ball: the centre of the ball.

""" + COORD_RULE + """
Give each point a status: "visible" (you can see it), "occluded" (hidden, but you can estimate where it is; give your best estimate) or "cannot_place" (no reasonable estimate; use null for xy).

Reply with strict JSON only, no other text, in this form:
{"points": {"head": {"xy": [x, y], "status": "visible"}, "reach_sho": {...}, ... all 13 names ...}}"""

SYN_PROMPT = """The image shows three filled circles on a plain background: one red, one blue and one green. For each circle give the centre.

""" + COORD_RULE + """
Reply with strict JSON only: {"red": [x, y], "blue": [x, y], "green": [x, y]}"""


def rot_fwd(xy):
    """Unrotated grid point -> point in the image rotated 90 degrees clockwise (both on a 0-1000 grid, square image)."""
    x, y = xy
    return [1000.0 - y, x]


def rot_back(uv):
    """Point in the clockwise-rotated image -> unrotated grid point. Inverse of rot_fwd."""
    u, v = uv
    return [v, 1000.0 - u]


def grid_to_frame(view, xy):
    ox, oy, side = CROPS[view]
    return [ox + xy[0] / 1000.0 * side, oy + xy[1] / 1000.0 * side]


def frame_to_grid(view, xy):
    ox, oy, side = CROPS[view]
    return [(xy[0] - ox) / side * 1000.0, (xy[1] - oy) / side * 1000.0]


def make_crop(view, rot, path):
    ox, oy, s = CROPS[view]
    img = cv2.imread(str(ROOT / f"experiments/first_kick/frames/bicycle/{view}.png"))
    c = img[oy:oy + s, ox:ox + s]
    c = cv2.resize(c, (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4)
    if rot:
        c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(str(path), c, [cv2.IMWRITE_PNG_COMPRESSION, 3])


def parse_json(text):
    text = re.sub(r"\n\ncost: \$[\d.]+\s*$", "", text.strip())
    m = re.search(r"\{.*\}", text, re.S)
    if m is None:
        raise ValueError("no JSON in reply")
    return json.loads(m.group(0))


def cost_of(text):
    m = re.search(r"cost: \$([\d.]+)\s*$", text.strip())
    return float(m.group(1)) if m else 0.0


def total_cost():
    f = OUT / ("cost_dry.log" if FAKE else "cost.log")
    return sum(json.loads(l)["cost"] for l in f.read_text().splitlines()) if f.exists() else 0.0


ASKMOD = None
KEY = None  # held in memory only, obtained once per process through ask.py's own key function
FAKE = False


def _ask_module():
    global ASKMOD
    if ASKMOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("openrouter_ask", ASK)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        ASKMOD = module  # only published once fully loaded
    return ASKMOD


def get_key():
    global KEY
    if KEY is None:
        KEY = _ask_module().read_key()  # one 1Password prompt per process
    return KEY


def fake_call(model, prompt_text):
    """Dry-run stand-in: returns plausible JSON, never touches the network or the key."""
    if "red, one blue" in prompt_text:
        return {"choices": [{"message": {"content": '{"red": [200, 700], "blue": [800, 300], "green": [450, 150]}'}}], "usage": {"cost": 0.0}}
    pts = {n: {"xy": [500, 500], "status": "visible"} for n in JOINTS}
    pts["kick_toe"] = {"xy": None, "status": "cannot_place"}
    return {"choices": [{"message": {"content": "```json\n" + json.dumps({"points": pts}) + "\n```"}}], "usage": {"cost": 0.0}}


def api_reply(model, prompt_text, image):
    """One chat call from this process. API-level failures (HTTP 402 in-flight budget, timeouts) back off and retry without counting
    as unparseable retries. Returns (text, cost)."""
    if FAKE:
        r = fake_call(model, prompt_text)
    else:
        m = _ask_module()
        body = m.chat_body(MODELS[model], prompt_text, [Path(image)])
        r = None
        for k in range(10):
            if total_cost() >= BUDGET:
                raise RuntimeError("budget reached")
            r = m.call("chat/completions", get_key(), body)
            if r.get("choices"):
                break
            msg = m.reply_text(r, get_key())
            with open(OUT / "api_errors.log", "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {model} try {k}: {msg[:300]}\n")
            time.sleep(15 + 15 * k)
        if not r.get("choices"):
            raise RuntimeError("api failed")
    text = str(r["choices"][0]["message"]["content"])
    return text, float(r.get("usage", {}).get("cost") or 0.0)


def ask(model, prompt_text, image, tag):
    """Raw reply saved to RAW/<tag>.txt, cost logged. Returns (text, cost)."""
    text, c = api_reply(model, prompt_text, image)
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{tag}.txt").write_text(text + f"\n\ncost: ${c:.4f}")
    with open(OUT / ("cost.log" if not FAKE else "cost_dry.log"), "a") as f:
        f.write(json.dumps({"tag": tag, "model": MODELS[model], "cost": c}) + "\n")
    return text, c


def synthetic():
    """Known dots, asymmetric so that [x,y] and [y,x] differ. Result: experiments/first_kick/consensus/axis_check.json."""
    if (OUT / "axis_check.json").exists():
        print("axis_check.json exists; reusing")
        return
    truth = {"red": [200, 700], "blue": [800, 300], "green": [450, 150]}
    img = np.full((SIZE, SIZE, 3), 235, np.uint8)
    cols = {"red": (0, 0, 220), "blue": (220, 60, 0), "green": (0, 170, 0)}
    for k, (x, y) in truth.items():
        cv2.circle(img, (int(x / 1000 * SIZE), int(y / 1000 * SIZE)), 40, cols[k], -1, cv2.LINE_AA)
    p = OUT / "synthetic.png"
    cv2.imwrite(str(p), img)

    def one(m):
        for attempt in range(3):
            try:
                text, c = ask(m, SYN_PROMPT, p, f"{m}__synthetic" + (f"_retry{attempt}" if attempt else ""))
                return m, parse_json(text), c
            except RuntimeError as e:  # API/budget problem, not a model failure
                return m, {"error": "api: " + str(e)}, 0.0
            except Exception as e:  # unparseable: retry (at most twice)
                last = str(e)
        return m, {"error": last}, 0.0

    with ThreadPoolExecutor(5) as pool:
        res = list(pool.map(one, MODELS))
    out = {}
    for m, ans, c in res:
        if "error" in ans:
            out[m] = {"answer": ans, "convention": "unparseable"}
            continue
        err_xy = np.mean([np.linalg.norm(np.array(ans[k]) - truth[k]) for k in truth])
        err_yx = np.mean([np.linalg.norm(np.array(ans[k])[::-1] - truth[k]) for k in truth])
        out[m] = {"answer": ans, "err_xy": err_xy, "err_yx": err_yx, "swap": bool(err_yx < err_xy), "convention": "yx" if err_yx < err_xy else "xy"}
    out["_truth"] = truth
    (OUT / "axis_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({m: {k: v for k, v in o.items() if k != "answer"} for m, o in out.items() if m != "_truth"}, indent=1))


def run(models):
    axis = json.loads((OUT / "axis_check.json").read_text())
    (OUT / "crops").mkdir(exist_ok=True)
    jobs = []
    for v in VIEWS:
        for rot in (0, 90):
            p = OUT / "crops" / f"{v}_{rot}.png"
            make_crop(v, rot, p)
            for m in models:
                if not (RAW / f"{m}__{v}__{rot}.json").exists():
                    jobs.append((m, v, rot, p))

    def one(job):
        m, v, rot, p = job
        for attempt in range(3):  # retry only unparseable replies, at most twice
            tag = f"{m}__{v}__{rot}" + (f"__retry{attempt}" if attempt else "")
            try:
                text, c = ask(m, PROMPT, p, tag)
                ans = parse_json(text)
                pts = ans["points"]
                out = {}
                for n in JOINTS:
                    e = pts.get(n)
                    if e is None:
                        out[n] = {"status": "cannot_place", "xy_grid": None}
                        continue
                    xy = e.get("xy")
                    st = e.get("status", "visible")
                    if xy is None or st == "cannot_place":
                        out[n] = {"status": "cannot_place", "xy_grid": None}
                        continue
                    xy = [float(xy[0]), float(xy[1])]
                    if axis[m]["swap"]:
                        xy = xy[::-1]
                    if rot:
                        xy = rot_back(xy)
                    out[n] = {"status": st, "xy_grid": xy, "xy_frame": grid_to_frame(v, xy)}
                (RAW / f"{m}__{v}__{rot}.json").write_text(json.dumps({"points": out, "tag": tag, "attempts": attempt + 1}, indent=1))
                return m, v, rot, "ok"
            except RuntimeError as e:  # API/budget trouble: not the model's fault, not counted, rerun resumes
                return m, v, rot, "API_PENDING " + str(e)
            except (ValueError, KeyError, TypeError, IndexError) as e:  # the reply itself could not be read
                last = repr(e)[:200]
            except Exception as e:  # our code or the network: not the model's fault
                return m, v, rot, "API_PENDING " + repr(e)[:200]
        return m, v, rot, "UNPARSEABLE " + last

    if not jobs:
        print("nothing left to do")
        return True
    if not FAKE:
        get_key()  # load the helper and fetch the key once, before any threads start
    for round_number in range(3):  # repeat unfinished jobs here, so a failure never needs a second key prompt
        with ThreadPoolExecutor(3) as pool:
            results = []
            for r in pool.map(one, jobs):
                print(r, f"total ${total_cost():.3f}", flush=True)
                results.append(r)
        jobs = [j for j, r in zip(jobs, results) if r[3].startswith("API_PENDING")]
        if not jobs or total_cost() >= BUDGET:
            break
        time.sleep(0 if FAKE else 20)
    missing = [f"{m}__{v}__{rot}" for m in models for v in VIEWS for rot in (0, 90) if not (RAW / f"{m}__{v}__{rot}.json").exists()]
    print(f"missing {len(missing)}: {missing}")
    return not missing


if __name__ == "__main__":
    cmd = sys.argv[1]
    if "--dry" in sys.argv:  # fake caller, separate raw dir, never touches the key
        FAKE = True
        RAW = OUT / "raw_dry"
    if cmd == "all":  # axis check (if missing) + every model, view and variant, in this one process
        synthetic()  # reuses axis_check.json if present (it is: all five models answered [x, y])
        ms = sys.argv[sys.argv.index("--models") + 1].split(",") if "--models" in sys.argv else list(MODELS)
        sys.exit(0 if run(ms) else 1)
    elif cmd == "cost":
        print(f"${total_cost():.4f}")
