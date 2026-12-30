"""Ask SAM 3D Body again with each hand-marked picture slightly changed. From the project folder:

    KICK3D_KEYHELPER=http://127.0.0.1:8798 .venv/bin/python -B experiments/body/sam3d_confidence/run.py            # all calls (resumes, never pays twice)
    ... experiments/body/sam3d_confidence/run.py --limit 1                                                          # one call only

Use the root .venv: its cv2 cuts crops byte-identical to the stored originals. Calls go only through the key helper.
Crops go to work/, raw answers to answers/ (picture URLs removed), one line per paid call to cost.log.
"""
import argparse, base64, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools/keyhelper"))
import client  # noqa: E402

SRC = ROOT / "experiments/body/baseline/sam3d/out_kick"
URL = "https://queue.fal.run/fal-ai/sam-3/3d-body"
HARD_LIMIT, PRICE = 170, 0.02
VARIANTS = ["up_left", "down_right", "larger", "mirrored"]
REPEATS = ["live_+000", "side_-002", "front_+000"]      # sent again unchanged, to measure run-to-run noise
SHIFT, GROW = 0.08, 1.15
LOCK, STOP = threading.Lock(), threading.Event()

J = lambda p: json.loads(Path(p).read_text())
ENT = {e["id"]: e for e in J(SRC / "index.json")["entries"]}
PICS = sorted(J(ROOT / "handmarks/score/predictions.json")["pictures"], key=lambda i: (abs(ENT[i]["offset"]) > 6, i))


def box(e, variant):
    """crop [x0, y0, x1, y1] in the video frame for one variant"""
    x0, y0, x1, _ = e["crop"]; s = x1 - x0; d = round(SHIFT * s)
    if variant == "up_left": x0, y0 = x0 - d, y0 - d
    elif variant == "down_right": x0, y0 = x0 + d, y0 + d
    elif variant == "larger":
        g = round(GROW * s); x0, y0, s = x0 - (g - s) // 2, y0 - (g - s) // 2, g
    return [x0, y0, x0 + s, y0 + s]


def cut(img, b):
    """crop, black outside the picture"""
    x0, y0, x1, y1 = b
    out = np.zeros((y1 - y0, x1 - x0) + img.shape[2:], img.dtype)
    a, c, d, f = max(0, x0), max(0, y0), min(img.shape[1], x1), min(img.shape[0], y1)
    out[c - y0:f - y0, a - x0:d - x0] = img[c:f, a:d]
    return out


def make_inputs():
    """-> job id -> (jpg path, mask path). Repeats use the stored files themselves."""
    (HERE / "work").mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(ROOT / "video/pulisic-bicycle-kick.mp4"))
    jobs = {f"{i}__repeat": (SRC / "crops" / f"{i}.jpg", SRC / "crops" / f"{i}_mask.png") for i in REPEATS}
    for i in PICS:
        e = ENT[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, e["frame"]); ok, frame = cap.read(); assert ok, i
        x0, y0, x1, y1 = e["crop"]
        same = cv2.imencode(".jpg", frame[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        assert same == (SRC / "crops" / f"{i}.jpg").read_bytes(), f"{i}: cannot rebuild the stored crop; use the root .venv"
        mask = np.zeros(frame.shape[:2], np.uint8)
        mask[y0:y1, x0:x1] = cv2.imread(str(SRC / "crops" / f"{i}_mask.png"), 0)
        for v in VARIANTS:
            b = box(e, v); im, m = cut(frame, b), cut(mask, b)
            if v == "mirrored": im, m = im[:, ::-1], m[:, ::-1]
            p, q = HERE / "work" / f"{i}__{v}.jpg", HERE / "work" / f"{i}__{v}_mask.png"
            cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 92]); cv2.imwrite(str(q), m)
            jobs[f"{i}__{v}"] = (p, q)
    return jobs


def paid():
    f = HERE / "cost.log"
    return sum(1 for l in f.read_text().splitlines() if l.strip()) if f.exists() else 0


def no_urls(v):
    """drop links to result files (the pictures there show footage); keep the numbers"""
    if isinstance(v, dict): return {k: ("<removed>" if k == "url" or (k in ("model_glb", "visualization") and isinstance(x, str)) else no_urls(x)) for k, x in v.items()}
    if isinstance(v, list): return [no_urls(x) for x in v]
    return "<removed>" if isinstance(v, str) and v.startswith("data:") else v


def ask(method, url, body=None):
    st, _, raw = client.request(method, url, {"Accept": "application/json", "Content-Type": "application/json"}, body, 120)
    try: return st, json.loads(raw or b"{}")
    except ValueError: return st, {"error_text": raw.decode("utf8", "replace")[:2000]}


def save(path, rec):
    path.write_text(json.dumps(rec, indent=1))


def fail(jid, path, rec, why):
    STOP.set()
    rec.update(ok=False, error=why)
    save(path, rec)
    print(f"{jid}: STOPPING. {why}", flush=True)


def run_one(jid, files):
    path = HERE / "answers" / f"{jid}.json"
    rec = J(path) if path.exists() else {"id": jid}
    if rec.get("ok") or STOP.is_set(): return
    try:
        if "status_url" not in rec.get("submit", {}):        # not yet accepted: pay for one call
            jpg, mask = files
            uri = lambda p, t: f"data:{t};base64," + base64.b64encode(p.read_bytes()).decode()
            body = json.dumps({"image_url": uri(jpg, "image/jpeg"), "mask_url": uri(mask, "image/png"), "export_meshes": True,
                               "include_3d_keypoints": True, "include_mhr_params": False}).encode()
            with LOCK:
                n = paid()
                if n >= HARD_LIMIT:
                    STOP.set(); print(f"hard limit of {HARD_LIMIT} calls reached", flush=True); return
                with open(HERE / "cost.log", "a") as f:
                    f.write(json.dumps({"n": n + 1, "id": jid, "cost": PRICE, "t": round(time.time())}) + "\n")
            st, sub = ask("POST", URL, body)
            rec.update(submit_status=st, submit=sub)
            if st >= 300 or "status_url" not in sub:
                return fail(jid, path, rec, f"submit refused, HTTP {st}: {json.dumps(sub)[:500]}")
            save(path, rec)
        t0 = time.time()
        while True:
            time.sleep(4)
            st, status = ask("GET", rec["submit"]["status_url"])
            if st >= 300: return fail(jid, path, rec, f"status HTTP {st}: {json.dumps(status)[:500]}")
            if status.get("status") == "COMPLETED": break
            if time.time() - t0 > 600: return fail(jid, path, rec, "timeout waiting for the answer")
        st, res = ask("GET", rec["submit"]["response_url"])
        if st >= 300 or "metadata" not in res: return fail(jid, path, rec, f"result HTTP {st}: {json.dumps(res)[:500]}")
        rec.pop("error", None)
        rec.update(ok=True, result=no_urls(res))
        save(path, rec)
        print(f"{jid}: ok ({paid()} calls logged)", flush=True)
    except client.KeyHelperError as ex:
        fail(jid, path, rec, str(ex)[:500])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); args = ap.parse_args()
    if not client.available("fal"): raise SystemExit("no key helper with a fal key; set KICK3D_KEYHELPER")
    (HERE / "answers").mkdir(exist_ok=True)
    jobs = make_inputs()
    todo = [(k, v) for k, v in jobs.items() if not ((HERE / "answers" / f"{k}.json").exists() and J(HERE / "answers" / f"{k}.json").get("ok"))]
    print(f"{len(PICS)} pictures, {len(jobs)} jobs, {len(todo)} to do, {paid()} calls already logged", flush=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda kv: run_one(*kv), todo[:args.limit]))
    n = paid()
    print(f"{sum(1 for k in jobs if (HERE / 'answers' / f'{k}.json').exists() and J(HERE / 'answers' / f'{k}.json').get('ok'))}/{len(jobs)} answered; {n} calls, ${n * PRICE:.2f}")
    return 1 if STOP.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
