"""The same SAM 3 questions as ask.py, sent again for the pictures whose mask outline is needed: ask.py kept only its box and size. -> work/rings/<same name>.json
    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B training/ball_detector/remask.py [most calls]"""
import base64, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
import whole
from whole import HERE, JOB, LABEL, LOOK, NEAR, W
sys.path.insert(0, str(HERE.parents[1] / "tools/keyhelper")); import client     # noqa: E402
OUT = W / "rings"; OUT.mkdir(exist_ok=True); LOG = W / "rings_calls.jsonl"; LOCK = threading.Lock(); URL = "https://serverless.roboflow.com/sam3/concept_segment"


def ask(stem):
    f = OUT / (stem + ".json")
    if f.exists(): return
    job = [LOOK[i] for i in stem.split("__")]; n = 2 if len(job) > 1 else 1; size = 1008 // n; sheet = np.zeros((1008, 1008, 3), np.uint8)
    for i, r in enumerate(job):
        x, y, s = r["crop"]; c = cv2.imread(str(W / "frames" / (r["id"] + ".jpg")))[y:y + s, x:x + s]; sheet[i // n * size:i // n * size + size, i % n * size:i % n * size + size] = cv2.resize(c, (size, size), interpolation=cv2.INTER_CUBIC if s < size else cv2.INTER_AREA)
    body = json.dumps({"image": {"type": "base64", "value": base64.b64encode(cv2.imencode(".jpg", sheet, [1, 94])[1].tobytes()).decode()}, "model_id": "sam3/sam3_final", "prompts": [{"type": "text", "text": "soccer ball"}], "output_prob_thresh": 0.1, "format": "polygon"}).encode()
    for k in range(2):
        with LOCK: LOG.open("a").write(json.dumps(dict(t=time.time(), what=stem)) + "\n")
        status, _, raw = client.request("POST", URL, {"Content-Type": "application/json", "Accept": "application/json"}, body, 90)
        if status == 200: break
        if status == 429 or status < 500: raise SystemExit("HTTP %d %r" % (status, raw[:200]))
        time.sleep(2)
    else: print("no answer", stem); return
    out = {r["id"]: [] for r in job}
    for p in (p for q in json.loads(raw)["prompt_results"] for p in q["predictions"]):
        rings = [np.array(m, np.float32) for m in p.get("masks") or [] if len(m) >= 3]
        if not rings: continue
        ring = max(rings, key=cv2.contourArea); c = ring.mean(0); i = int(min(c[1] // size, n - 1)) * n + int(min(c[0] // size, n - 1))
        if i < len(job): x, y, s = job[i]["crop"]; ring = (ring - [i % n * size, i // n * size]) * s / size + [x, y]; out[job[i]["id"]].append(dict(conf=round(float(p["confidence"]), 3), ring=np.round(ring, 2).tolist()))
    f.write_text(json.dumps(out))


if __name__ == "__main__":
    ids = [i for i, r in LABEL.items() if i in LOOK and r["boxes"] and whole.kind(i) in ("part", "no mask")] + [i for i in LOOK if abs(whole.off(i)) <= NEAR]
    stems = sorted({JOB[i] for i in ids}); stems = [s for s in stems if not (OUT / (s + ".json")).exists()][:int((sys.argv + ["150"])[1])]; print("calls", len(stems))
    with ThreadPoolExecutor(4) as pool: list(pool.map(ask, stems))
    R = {k: v for f in OUT.glob("*.json") for k, v in json.loads(f.read_text()).items()}; far = []
    for k, v in R.items():
        for m in whole.FOUND[k]:
            b = [min((max(abs(a - b) for a, b in zip(m["box"], [*np.min(q["ring"], 0), *np.max(q["ring"], 0)])) for q in v), default=99)]; far += b if m["conf"] >= .3 else []
    print("pictures", len(R), "stored boxes found again within 1 px: %d of %d" % (sum(x <= 1 for x in far), len(far)))
