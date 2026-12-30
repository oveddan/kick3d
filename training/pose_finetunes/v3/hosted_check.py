"""Ask the uploaded model about the 5 training pictures of work/local_check.json and compare with the same model on this laptop -> work/hosted_check.json.
Pass (set before asking): his detection found in all 5 by both, median joint difference at most 2 % of his height."""
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(ROOT / "training/exp_unlabelled")]
import numpy as np                                                   # noqa: E402
from evaluate import box, iou                                        # noqa: E402
from shared import dump, load, sdk                                   # noqa: E402
MODEL = (sys.argv + ["", ""])[2] or "3d-sports/kick-pose-v3-start"
if __name__ == "__main__":
    _, rfapi, key = sdk(); import requests; from roboflow.config import SERVERLESS_URL
    out, D = [], []; end = time.time() + 60 * float((sys.argv + ['10'])[1])
    for p in load(HERE / "work" / (sys.argv[3] if sys.argv[3:] else "local_check.json")):
        while True:
            r = requests.post("%s/%s" % (SERVERLESS_URL, MODEL), params=dict(api_key=key, confidence=5, keypoint_confidence=0), files={"file": ("a.jpg", (ROOT / "training/pose_finetunes/v2/work/data/train" / p["name"]).read_bytes(), "image/jpeg")}, timeout=300)
            if r.status_code == 200 or "keyhelper" in r.text or time.time() > end: break
            print(time.strftime("%H:%M:%S"), r.status_code, r.text[:300], flush=True); time.sleep(60)
        if r.status_code != 200: raise SystemExit("STOP %d %s" % (r.status_code, r.text[:600]))
        a = {"hosted": r.json(), "local": p["answer"]}; q = {k: max([x for x in v["predictions"] if iou(box(x), p["box"]) >= .3], key=lambda x: x["confidence"], default=None) for k, v in a.items()}
        row = dict(name=p["name"], hosted=q["hosted"], local=q["local"]); out.append(row)
        if not all(q.values()): print(p["name"], "missed by", [k for k in q if not q[k]], "hosted predictions", len(a["hosted"]["predictions"])); continue
        K = {k: [(x["class"], x["x"], x["y"]) for x in q[k]["keypoints"]] for k in q}; h, l = ({n: np.array(v) for n, *v in K[k]} for k in ("hosted", "local"))
        by = "name" if set(h) == set(l) else "index"
        d = [float(np.linalg.norm(h[n] - l[n])) for n in l] if by == "name" else [float(np.linalg.norm(np.array(x[1:]) - np.array(y[1:]))) for x, y in zip(K["hosted"], K["local"])]
        d = [100 * x / p["H"] for x in d]; D += d; row["diff_pct"] = d
        print(p["name"], "by", by, len(K["hosted"]), "joints; score hosted %.3f local %.3f" % (q["hosted"]["confidence"], q["local"]["confidence"]), "median %.2f max %.2f" % (np.median(d), max(d)), [n for n, *_ in K["hosted"]][:20] if len(out) == 1 else "")
    ok = len(D) and all("diff_pct" in r for r in out) and np.median(D) <= 2; dump(HERE / ("work/hosted_check%s.json" % ("_v4" if sys.argv[3:] else "")), out)
    print("ALL n=%d median %.2f p90 %.2f max %.2f" % (len(D), np.median(D), np.percentile(D, 90), max(D)) if D else "nothing to compare", "MATCH" if ok else "NO MATCH")
