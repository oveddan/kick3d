"""Hosted Roboflow keypoint calls through the key helper. Every call is counted in work/calls.jsonl (cap 600) and every good answer is cached.
    uv run python experiments/camera/autocam_rf/rf.py probe        # which versions answer
    uv run python experiments/camera/autocam_rf/rf.py run MODEL VERSION [dev]   # all 70 frames, or only the 28 of the development shots"""
import base64, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; W = HERE / "work"; W.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "tools/keyhelper"))
import client  # noqa: E402
DEV = {("pulisic", "side"), ("ronaldo", "live"), ("pulisic", "front"), ("ronaldo", "side_slow")}
MODELS = ("soccer-field-localization", "football-field-detection-f07vi"); CAP = 600; LOG = W / "calls.jsonl"; L = Lock()


def calls(): return len(LOG.read_text().splitlines()) if LOG.exists() else 0


def call(model, version, jpg, what):
    if not client.available("roboflow"): raise RuntimeError("start the key helper and set KICK3D_KEYHELPER")
    with L:
        if calls() >= CAP: raise RuntimeError("call cap reached")
        with LOG.open("a") as f: f.write(json.dumps(dict(t=time.time(), model=model, version=version, what=what)) + "\n")
    try: s, _, b = client.request("POST", f"https://serverless.roboflow.com/{model}/{version}?confidence=1", {"Content-Type": "application/x-www-form-urlencoded"}, base64.b64encode(jpg), 120)
    except client.KeyHelperError as e:
        if e.refused: raise          # nothing was sent: stop instead of counting calls that never happened
        return 0, str(e)
    try: return s, json.loads(b)
    except ValueError: return s, b[:400].decode("utf8", "replace")


def jpg(clip, frame):
    import cv2
    ok, b = cv2.imencode(".jpg", cv2.imread(str(ROOT / f"pipeline/autocam/work/frames/{clip}_{frame}.png")), [cv2.IMWRITE_JPEG_QUALITY, 95]); assert ok; return b.tobytes()


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        im = jpg("ronaldo", 431); out = {}
        for m in MODELS:
            for v in range(20, 0, -1):
                s, a = call(m, v, im, "probe"); out[f"{m}/{v}"] = dict(status=s, answer=a)
                print(m, v, s, a if s != 200 else ("OK", [(p.get("class"), round(p["confidence"], 3), len(p.get("keypoints", []))) for p in a.get("predictions", [])]), flush=True)
        (W / "probe.json").write_text(json.dumps(out))
    else:
        m, v = sys.argv[2], sys.argv[3]; F = json.loads((ROOT / "pipeline/autocam/work/frames.json").read_text()); P = W / f"{m}_{v}.json"; out = json.loads(P.read_text()) if P.exists() else {}
        if sys.argv[4:] == ["dev"]: F = [e for e in F if (e["clip"], e["shot"]) in DEV]
        seen = W / "devcontact.json"        # answers already paid for while looking at every version
        for k, a in (json.loads(seen.read_text()).get(f"{m}/{v}", {}) if seen.exists() else {}).items():
            if a: out.setdefault(k, a)
        def one(e):
            k = f"{e['clip']}_{e['frame']}"
            if k in out: return
            for _ in range(3):
                s, a = call(m, v, jpg(e["clip"], e["frame"]), k)
                if s == 200: out[k] = a; return
                print(k, s, str(a)[:200], flush=True); time.sleep(2)
        try:
            with ThreadPoolExecutor(4) as p: list(p.map(one, F))
        finally: P.write_text(json.dumps(out))      # keep the answers already paid for, also when a call fails
        print(m, v, len(out), "frames; calls so far", calls())
