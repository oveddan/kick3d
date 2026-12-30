"""Ask the models and score measures A, B, C and the bunching number of plan.md. Rules, crops and statistics are v1's final ones (training/pose_finetunes/v1/evaluate.py, box rule).

    export KICK3D_KEYHELPER=http://127.0.0.1:8798 ; PY="training/exp_unlabelled/.venv/bin/python -B"
    $PY training/pose_finetunes/v3/evaluate.py ask       hosted inference with v3 on the held-out pictures; answers kept in work/answers, never asked twice
    $PY training/pose_finetunes/v3/evaluate.py score     no network -> results.json, fresh_clip.jpg
    ... ask NAME | score NAME               the same for app, pose_repeat, pose_api, coco17 or pose_coco17 -> results_NAME.json, fresh_clip_NAME.jpg

The stock, v1 and v2 answers are the stored ones (training/pose_finetunes/v1/work, training/pose_finetunes/v2/work), on the same files. The rules are v2's, unchanged.
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; W = HERE / "work"; V1 = ROOT / "training/pose_finetunes/v1/work"; NEW = (sys.argv + ["", ""])[2] or "v3"; E2 = ROOT / "training/pose_finetunes/local/work/answers/e2_last"; ANS = {"v3": W / "answers/new", "app": W / "answers/app", "pose_repeat": W / "answers/pose_repeat", "pose_api": W / "answers/pose_api", "coco17": ROOT / "training/pose_finetunes/v4/work/answers", "pose_coco17": W / "answers/pose_coco17", "laptop": E2, "v2": ROOT / "training/pose_finetunes/v2/work/answers/new", "v1": V1 / "answers/new", "stock": V1 / "answers/stock"}
sys.path.insert(0, str(ROOT / "training/exp_unlabelled"))
import cv2, numpy as np                                      # noqa: E402
from shared import EDGES, NAMES, SPLITS, dump, load, sdk     # noqa: E402  (NAMES, EDGES: v1's 16 joints, which are what is scored)
STOCK = "microsoft/coco-pose-detection-17-rfdetr-keypoint-preview-t1"
EPOCHS = {"v3": "epochs_v3.json", "app": "epochs_app.json", "pose_repeat": "epochs_pose_repeat.json", "pose_api": "epochs_pose_api.json", "coco17": "../v4/epochs.json", "pose_coco17": "epochs_pose_coco17.json"}; TAG = "" if NEW == "v3" else "_" + NEW
HEAD = {"app": "nose", "pose_repeat": "nose", "pose_api": "nose", "coco17": "nose", "pose_coco17": "nose", "laptop": "nose", "v3": "nose", "v2": "nose", "v1": "head", "stock": "nose"}         # what each model calls the point scored against the head centre. v2's and v3's nose slot was TRAINED on the head centre; stock's is a real nose.
slot = lambda m, n: HEAD[m] if n == "head" else n
CALLS = W / "calls.json"

def asker():
    roboflow, rfapi, key = sdk(); import requests; from roboflow.config import SERVERLESS_URL
    def ask(model, jpg, out):
        if out.exists(): return 0
        r = requests.post("%s/%s" % (SERVERLESS_URL, model), params=dict(api_key=key, confidence=5, keypoint_confidence=0), files={"file": ("a.jpg", jpg, "image/jpeg")}, timeout=300)
        if r.status_code != 200: raise SystemExit("STOP: %s HTTP %d %s" % (model, r.status_code, r.text[:300]))
        dump(out, r.json()); return 1
    return ask
enc = lambda im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
box = lambda p: np.array([p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2])

def run(what, model, jobs):
    a = asker()
    with ThreadPoolExecutor(4) as pool: n = sum(pool.map(lambda j: a(model, *j), jobs))
    c = load(CALLS) if CALLS.exists() else {}; c[what] = c.get(what, 0) + n; dump(CALLS, c); print(what, model, n, "new calls,", len(jobs), "answers")

def ask():
    jobs = []
    for f in sorted((V1 / "data/front").glob("*.jpg")):
        jobs += [(f.read_bytes(), ANS[NEW] / "front" / (f.stem + ".json")), (enc(cv2.rotate(cv2.imread(str(f)), cv2.ROTATE_90_CLOCKWISE)), ANS[NEW] / "turned" / (f.stem + ".json"))]
    jobs += [(f.read_bytes(), ANS[NEW] / "fresh" / (f.stem + ".json")) for f in sorted((V1 / "fresh").glob("*.jpg"))]
    run(NEW + "_scoring", (lambda d: d.get("parent", d)["models"][0]["modelId"])(load(HERE / EPOCHS[NEW])), jobs)

def iou(a, b):
    i = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)

def pick(ans, bx, turned_h=None, scores=False):
    """v1's final rule: the highest score among detections whose own box has IoU >= 0.3 with his box -> (score, {joint: xy in crop pixels}[, {joint: score}]) or None."""
    got = []
    for p in ans["predictions"]:
        k = {q["class"]: np.array([q["x"], q["y"]], float) for q in p["keypoints"]}; b = box(p)
        if turned_h: k = {n: np.array([v[1], turned_h - v[0]]) for n, v in k.items()}; b = [b[1], turned_h - b[2], b[3], turned_h - b[0]]
        if k and iou(b, bx) >= .3: got.append((p["confidence"], k, {q["class"]: q["confidence"] for q in p["keypoints"]}) if scores else (p["confidence"], k))
    return max(got, key=lambda g: g[0], default=None)

def stats(e, big=10):
    e = [x for x in e if x is not None]; return dict(n=len(e), median=round(float(np.median(e)), 1), p90=round(float(np.percentile(e, 90)), 1), over10=int(sum(x > big for x in e))) if e else dict(n=0)

def paired(rows, a, b, seed=20261223):
    """a minus b on shared points: median, 90 % interval over whole pictures."""
    by = {}
    for r in rows:
        if r[a] is not None and r[b] is not None: by.setdefault(r["id"], []).append(r[a] - r[b])
    if not by: return None
    g = list(by.values()); rng = np.random.default_rng(seed); s = [np.median([x for k in rng.integers(len(g), size=len(g)) for x in g[k]]) for _ in range(4000)]; ci = np.percentile(s, [5, 95])
    return dict(points=sum(map(len, g)), pictures=len(g), median=round(float(np.median(sum(g, []))), 1), ci90=ci.round(1).tolist(), verdict="better" if ci[1] < 0 else "worse" if ci[0] > 0 else "cannot tell")

def measure(M):
    d = load(V1 / "data/front/_annotations.coco.json"); P = load(ROOT / "handmarks/score/predictions.json")["pictures"]; A, B, N = [], [], []; missed, swaps, conf = {}, {m: [] for m in M}, {m: [] for m in M}
    pairs = [(a, b) for a, b in dict.fromkeys(((NEW, "stock"), (NEW, "v2"), (NEW, "v1"), (NEW, "app"), (NEW, "laptop"), (NEW, "v3"), ("v2", "stock"), ("v1", "stock"))) if a in M and b in M and a != b]
    block = lambda r: dict({m: stats([x[m] for x in r]) for m in M}, **{f"{a}_minus_{b}": paired(r, a, b) for a, b in pairs})
    for im, an in zip(d["images"], d["annotations"]):
        s = Path(im["file_name"]).stem; o = s.split("_")[-1]; hid = "front_" + o.replace("p", "+").replace("m", "-"); x, y, w, h = an["bbox"]; bx = [x, y, x + w, y + h]; H = im["player_height_px"]; c = np.array(im["crop_box"][:2]); R = {}
        for m in M:
            up = pick(load(ANS[m] / "front" / (s + ".json")), bx); tu = pick(load(ANS[m] / "turned" / (s + ".json")), bx, im["height"])
            R[m, "upright"], R[m, "best"] = up, max([q for q in (up, tu) if q], key=lambda q: q[0], default=None); conf[m].append(up and up[0])
            for v in ("upright", "best"): missed.setdefault(m + "/" + v, []).extend([] if R[m, v] else [hid])
        k = dict(zip(NAMES, np.array(an["keypoints"], float).reshape(-1, 3)))
        for n in NAMES:
            if k[n][2]: B.append(dict(id=hid, joint=n, **{m: None if R[m, "upright"] is None or slot(m, n) not in R[m, "upright"][1] else float(np.linalg.norm(R[m, "upright"][1][slot(m, n)] - k[n][:2]) / H * 100) for m in M}))
        if k["left_hip"][2] and k["right_hip"][2]:           # bunching: each model's points from ITS OWN hip centre, over the labelled points from the labelled hip centre
            hc = (k["left_hip"][:2] + k["right_hip"][:2]) / 2
            for n in ("left_wrist", "right_wrist", "left_ankle", "right_ankle"):
                if k[n][2]: N.append(dict(id=hid, joint=n, labelled=float(np.linalg.norm(k[n][:2] - hc) / H * 100), **{m: None if R[m, "upright"] is None else float(np.linalg.norm(R[m, "upright"][1][n] - (R[m, "upright"][1]["left_hip"] + R[m, "upright"][1]["right_hip"]) / 2) / np.linalg.norm(k[n][:2] - hc)) for m in M}))
        if hid not in P: continue
        K = load(ROOT / "handmarks/marks" / (hid + ".json"))["blind"]["marks"]; assert K and abs(P[hid]["H_px"] - H) < 2
        for v in ("upright", "best"):
            for n, q in K.items():
                if q["status"] == "placed": A.append(dict(id=hid, offset=P[hid]["offset"], joint=n, view=v, **{m: None if R[m, v] is None or n not in R[m, v][1] else float(np.linalg.norm(R[m, v][1][n] + c - .5 - np.array([q["x"], q["y"]])) / P[hid]["H_px"] * 100) for m in M}))
        for m in M:                                          # would exchanging left and right ankle fit much better? (reported, never applied)
            if R[m, "upright"] and all(K[f"{s_}_ankle"]["status"] == "placed" for s_ in ("left", "right")):
                g = lambda a, b: np.linalg.norm(R[m, "upright"][1][f"{a}_ankle"] + c - .5 - [K[f"{b}_ankle"]["x"], K[f"{b}_ankle"]["y"]])
                if g("left", "right") + g("right", "left") < .7 * (g("left", "left") + g("right", "right")): swaps[m].append(hid)
    out = dict(units="% of his height (head centre to ankles); bunching: fraction of the labelled distance from the hip centre, 1 = right", rule="detection picked by its own box, IoU >= 0.3 with his box, highest score", A={}, B={}, bunching={}, missed=missed, ankles_better_if_exchanged=swaps,
               picked_score_upright={m: dict(median=round(float(np.median([x or 0 for x in v])), 2), over_05=sum((x or 0) > .5 for x in v), n=len(v)) for m, v in conf.items()})
    for v in ("upright", "best"):
        for j in ("ankle", "toe"):
            for nm, f in (("all", lambda r: True), ("near", lambda r: abs(r["offset"]) <= 6), ("rest", lambda r: abs(r["offset"]) > 6)): out["A"][f"{v}/{j}/{nm}"] = block([r for r in A if r["view"] == v and r["joint"].endswith(j) and f(r)])
    for g, js in dict(head=["head"], neck=["neck"], arms=["shoulder", "elbow", "wrist"], hips=["hip"], knees=["knee"], ankles=["ankle"], toes=["toe"]).items(): out["B"][g] = block([r for r in B if r["joint"].split("_")[-1] in js])
    out["B"]["shoulders_to_ankles"] = block([r for r in B if r["joint"] not in ("head", "neck", "left_toe", "right_toe")])
    for g, js in dict(wrists_and_ankles=("wrist", "ankle"), wrists=("wrist",), ankles=("ankle",)).items():
        r = [r for r in N if r["joint"].split("_")[1] in js]; out["bunching"][g] = {m: dict(n=len(e), median=round(float(np.median(e)), 2), p10=round(float(np.percentile(e, 10)), 2), p90=round(float(np.percentile(e, 90)), 2)) for m in M for e in [[x[m] for x in r if x[m] is not None]]}
        out["bunching"][g]["pictures"] = len({x["id"] for x in r})
    dump(W / ("points%s.json" % TAG), dict(A=A, B=B, bunching=N)); return out

def show(o):
    print({k: len(v) for k, v in o["missed"].items()}, o["picked_score_upright"], o["ankles_better_if_exchanged"])
    for g in ("A", "B", "bunching"):
        for k, v in o[g].items(): print(g, k, *("\n     %s %s" % q for q in v.items()))

def fresh(M):
    F = load(V1 / "fresh.json"); C = {m: dict(any_person_over_05=0, kicker_over_05=0, kicker_found_over_005=0) for m in M}; per, rows, S = {}, [], 330
    SE = [("nose", "left_shoulder"), ("nose", "right_shoulder"), ("left_shoulder", "right_shoulder")] + [e for e in EDGES if not {"neck", "head", "left_toe", "right_toe"} & set(e)]; NE = [tuple("nose" if n == "head" else n for n in e) for e in EDGES]
    for f in F:
        im = cv2.imread(str(V1 / "fresh" / f["name"])); z = S / max(im.shape[:2]); im = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC); t = np.zeros((S + 44, S, 3), np.uint8); txt = []; sides = []
        for m in M:
            a = load(ANS[m] / "fresh" / (f["name"][:-4] + ".json")); q = pick(a, f["box"]); top = max([p["confidence"] for p in a["predictions"]], default=0)
            C[m]["any_person_over_05"] += top > .5; C[m]["kicker_over_05"] += bool(q and q[0] > .5); C[m]["kicker_found_over_005"] += bool(q); per.setdefault(f["name"], {})[m] = dict(top=round(top, 3), kicker=q and round(q[0], 3))
            if m not in ("stock", NEW): continue
            col, E = ((255, 200, 0), SE) if m == "stock" else ((60, 60, 255), NE); p = im.copy()
            for u, v in E if q else []:
                if u in q[1] and v in q[1]: cv2.line(p, tuple(int(i * z) for i in q[1][u]), tuple(int(i * z) for i in q[1][v]), col, 2, cv2.LINE_AA)
            w = im.shape[1]; t = np.zeros((S + 40, max(w, 170), 3), np.uint8); t[40:40 + p.shape[0], :w] = p[:S]; cv2.putText(t, f"{m} {q[0]:.2f}" if q else f"{m} not found", (4, 34), 0, .5, col, 1, cv2.LINE_AA)
            if m == M[0] or not sides: cv2.putText(t, f"{f['contact']}{f['offset']:+d}", (4, 15), 0, .42, (255, 255, 255), 1, cv2.LINE_AA)
            sides.append(t)
        rows.append(np.hstack([*sides, np.zeros((S + 40, 14, 3), np.uint8)]))
    lines = [rows[i:i + 3] for i in range(0, len(rows), 3)]; wide = [max(l[c].shape[1] for l in lines) for c in range(3)]
    grid = np.vstack([np.hstack([np.pad(q, ((0, 0), (0, wide[c] - q.shape[1]), (0, 0))) for c, q in enumerate(l)]) for l in lines]); top = np.zeros((60, grid.shape[1], 3), np.uint8)
    for i, (s, col) in enumerate((("Lamine Yamal clip: no labels, so nothing here is scored. Number = the model's confidence in the kicker.", (255, 255, 255)), ("STOCK RF-DETR (cyan) beside " + NEW.upper() + " (red). Columns: contact -10, contact, contact +10 frames", (255, 200, 0)))): cv2.putText(top, s, (8, 24 + 26 * i), 0, .55, col, 1, cv2.LINE_AA)
    cv2.imwrite(str(HERE / ("fresh_clip%s.jpg" % TAG)), np.vstack([top, grid]), [cv2.IMWRITE_JPEG_QUALITY, 88]); return dict(crops=len(F), counts=C, per_crop=per)

def score():
    M = ("stock", NEW, *(["v3"] if NEW not in ("v3", "app") else []), "laptop", *(["app"] if NEW != "app" else []), "v2", "v1"); out = measure(M); out["C"] = fresh([m for m in M if m != "laptop"]); dump(HERE / ("results%s.json" % TAG), out); show(out); print(out["C"]["counts"])

if __name__ == "__main__": dict(ask=ask, score=score)[sys.argv[1]]()
