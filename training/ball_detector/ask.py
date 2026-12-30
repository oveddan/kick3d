"""SAM 3 on crops round the kicker, four crops to a call. Answers are kept, so a second run makes no calls.
    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B training/ball_detector/ask.py [most calls]"""
import base64, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; W = HERE / "work"; A = W / "sam"; A.mkdir(parents=True, exist_ok=True); LOG = W / "sam_calls.jsonl"; LOCK = threading.Lock()
sys.path.insert(0, str(ROOT / "tools/keyhelper")); import client     # noqa: E402
load = lambda p: json.loads(Path(p).read_text()); TILE, CAP = 504, 700; URL = "https://serverless.roboflow.com/sam3/concept_segment"
T = load(ROOT / "training/labels/work/tracks.json"); Q = {q["id"]: q["tall"] for q in load(ROOT / "training/labels/proposals.json")["pictures"]}; P = load(ROOT / "training/labels/pictures.json")["pictures"]
calls = lambda: len(LOG.read_text().splitlines()) if LOG.exists() else 0


def look(r):
    """Fills in r: pixels per metre at the kicker, his ankles (if followed there), the crop [x0, y0, side]."""
    near = [(abs(p["frame"] - r["frame"]), Q[p["id"]]) for p in P if p["shot"] == r["shot"]]; r["ppm"] = (min(near)[1] if near else 1.6 * max(r["box"][3] - r["box"][1], r["box"][2] - r["box"][0])) / 1.75
    f = min(T[r["shot"]], key=lambda k: abs(int(k) - r["frame"])); xy = np.array(T[r["shot"]][f]["xy"], float); on = abs(int(f) - r["frame"]) <= 3
    r["ankles"] = xy[15:17].tolist() if on else None; c = xy[13:17].mean(0) if on else np.array([(r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2])
    side = float(np.clip(2 * r["ppm"] * (1.9 + 10 * max(0, r["t"]) + 2 * max(0, -r["t"] - .3)), 160, 1080)); r["crop"] = [int(np.clip(c[0] - side / 2, 0, 1920 - side)), int(np.clip(c[1] - side / 2, 0, 1080 - side)), int(side)]


def jobs(rows):
    """One call: four crops, or one whole where the ball would be under 13 px in a quarter. Whole ones only every other picture."""
    small = lambda r: 0.22 * r["ppm"] * TILE / r["crop"][2] < 13; four, one = [r for r in rows if not small(r)], [r for r in rows if small(r)]
    return [four[i:i + 4] for i in range(0, len(four), 4)] + [[r] for r in one]


def ask(job):
    f = A / ("__".join(r["id"] for r in job) + ".json")
    if f.exists(): return load(f)
    n = 2 if len(job) > 1 else 1; size = 1008 // n; sheet = np.zeros((1008, 1008, 3), np.uint8)
    for i, r in enumerate(job):
        x, y, s = r["crop"]; c = cv2.imread(str(W / "frames" / (r["id"] + ".jpg")))[y:y + s, x:x + s]; sheet[i // n * size:i // n * size + size, i % n * size:i % n * size + size] = cv2.resize(c, (size, size), interpolation=cv2.INTER_CUBIC if s < size else cv2.INTER_AREA)
    body = json.dumps({"image": {"type": "base64", "value": base64.b64encode(cv2.imencode(".jpg", sheet, [1, 94])[1].tobytes()).decode()}, "model_id": "sam3/sam3_final", "prompts": [{"type": "text", "text": "soccer ball"}], "output_prob_thresh": 0.1, "format": "polygon"}).encode()
    for k in range(2):
        with LOCK:
            if calls() >= CAP: raise SystemExit("call cap reached")
            LOG.open("a").write(json.dumps(dict(t=time.time(), what=f.stem)) + "\n")
        t = time.time(); status, _, raw = client.request("POST", URL, {"Content-Type": "application/json", "Accept": "application/json"}, body, 90)
        if status == 200: break
        if status == 429 or status < 500: raise SystemExit("HTTP %d %r" % (status, raw[:200]))
        time.sleep(2)
    else: return None
    out = {r["id"]: [] for r in job}
    for p in (p for q in json.loads(raw)["prompt_results"] for p in q["predictions"]):
        rings = [np.array(m, np.float32) for m in p.get("masks") or [] if len(m) >= 3]
        if not rings: continue
        ring = max(rings, key=cv2.contourArea); c = ring.mean(0); i = int(min(c[1] // size, n - 1)) * n + int(min(c[0] // size, n - 1))
        if i >= len(job): continue
        x, y, s = job[i]["crop"]; ring = (ring - [i % n * size, i // n * size]) * s / size + [x, y]; short, long = sorted(cv2.minAreaRect(ring.astype(np.float32))[1]); lo, hi = ring.min(0), ring.max(0)
        out[job[i]["id"]].append(dict(box=[round(float(v), 1) for v in (*lo, *hi)], conf=round(float(p["confidence"]), 3), short=float(short), long=float(long), area=float(cv2.contourArea(ring.astype(np.float32)))))
    out = dict(found=out, seconds=round(time.time() - t, 3)); f.write_text(json.dumps(out)); return out


if __name__ == "__main__":
    rows = [r for r in load(W / "picked.json") if r["t"] is not None]
    for r in rows: look(r)
    done = {k for f in A.glob("*.json") for k in load(f)["found"]}; seen = {l for f in (W / "skipped.json",) if f.exists() for l in load(f)}; new = [r for r in rows if r["id"] not in done | seen]
    J = jobs(new); (W / "skipped.json").write_text(json.dumps(sorted(seen | ({r["id"] for r in new} - {r["id"] for j in J for r in j})))); wide = [dict(r, id=r["id"], crop=[0, 0, 1920]) for r in rows if r["frame"] == r["contact"]]; print("pictures", len(rows), "calls needed", len(J), "of four", sum(len(j) > 1 for j in J)); most = int((sys.argv + ["0"])[1]); J = J[::max(1, len(J) // most)][:most] if most else []
    with ThreadPoolExecutor(4) as pool: ans = list(pool.map(ask, J))
    found = {k: v for a in ans if a for k, v in a["found"].items()}; print("asked", len(found), "with a mask", sum(bool(v) for v in found.values()), "calls so far", calls(), "median s", np.median([a["seconds"] for a in ans if a]) if ans else None)
    (W / "looks.json").write_text(json.dumps(rows))
