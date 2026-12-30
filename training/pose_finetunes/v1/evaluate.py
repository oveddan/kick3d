"""Ask both models and score measures A, B, C of plan.md.

    export KICK3D_KEYHELPER=http://127.0.0.1:8798 ; PY=training/exp_unlabelled/.venv/bin/python
    $PY training/pose_finetunes/v1/evaluate.py boxes            stock model finds the kicker in the fresh clip -> work/fresh crops
    $PY training/pose_finetunes/v1/evaluate.py ask stock|new    hosted inference; answers kept in work/answers, never asked twice
    $PY training/pose_finetunes/v1/evaluate.py score            no network -> results.json, fresh_clip.jpg
"""
import json, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; W = HERE / "work"; ANS = W / "answers"; FRESH = W / "fresh"
sys.path.insert(0, str(ROOT / "training/exp_unlabelled"))
import cv2, numpy as np
from shared import EDGES, NAMES, dump, load, sdk
STOCK = "microsoft/coco-pose-detection-17-rfdetr-keypoint-preview-t1"
CLIP = ROOT / "video/7fq5-PfVlCg/source.f299.mp4"
# contact frame: (window centre x, y, half width), then his body centre at -10, 0, +10 in 429.3ths of the window. Read by eye from a contact sheet, 2026-12-23.
SEEDS = {734: ((850, 440, 220), (227, 212), (218, 215), (215, 212)), 1832: ((1080, 580, 1573), (207, 213), (215, 215), (220, 213)), 2323: ((604, 440, 209), (222, 213), (219, 214), (206, 211)),
         2473: ((820, 560, 132), (210, 211), (218, 211), (215, 211)), 3067: ((1184, 610, 275), (207, 206), (211, 211), (246, 206)), 3252: ((1330, 580, 1518), (207, 216), (213, 218), (233, 216)),
         3737: ((1010, 690, 242), (250, 215), (213, 222), (209, 225)), 4000: ((754, 414, 130), (187, 215), (218, 213), (221, 207)), 4276: ((370, 460, 1320), (218, 211), (216, 216), (203, 219)),
         4739: ((1590, 580, 1661), (192, 211), (213, 211), (246, 221))}

def asker():
    roboflow, rfapi, key = sdk(); import requests; from roboflow.config import SERVERLESS_URL
    def ask(model, jpg, out):
        if out.exists(): return load(out)
        r = requests.post("%s/%s" % (SERVERLESS_URL, model), params=dict(api_key=key, confidence=5, keypoint_confidence=0), files={"file": ("a.jpg", jpg, "image/jpeg")}, timeout=300)
        if r.status_code != 200: raise SystemExit("STOP: %s HTTP %d %s" % (model, r.status_code, r.text[:300]))
        dump(out, r.json()); return r.json()
    return ask
enc = lambda im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
box = lambda p: np.array([p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2])

def boxes():
    ask = asker(); cap = cv2.VideoCapture(str(CLIP)); shots = {s["contact_frame"]: s for s in load(ROOT / "experiments/fresh/7fq5/truth/7fq5-PfVlCg.json")["shots"] if s["shows_kick"]}; assert set(shots) == set(SEEDS)
    FRESH.mkdir(parents=True, exist_ok=True); out = []
    for c, (win, *pts) in SEEDS.items():
        h = shots[c]["kicker_height_px"]
        for d, q in zip((-10, 0, 10), pts):
            cap.set(cv2.CAP_PROP_POS_FRAMES, c + d); ok, im = cap.read(); assert ok
            s = np.array([win[0] - win[2] + q[0] / 429.3 * 2 * win[2], win[1] - win[2] + q[1] / 429.3 * 2 * win[2]])
            a, b = np.maximum(s - 2 * h, 0).astype(int), np.minimum(s + 2 * h, [1920, 1080]).astype(int)
            r = ask(STOCK, enc(im[a[1]:b[1], a[0]:b[0]]), ANS / "boxes" / f"{c}_{d:+d}.json")
            near = sorted(((float(np.linalg.norm((box(p)[:2] + box(p)[2:]) / 2 + a - s) / h), i) for i, p in enumerate(r["predictions"]) if .5 * h < max(p["height"], p["width"]) < 1.7 * h))
            found = bool(near) and near[0][0] < .4
            bx = box(r["predictions"][near[0][1]]) + [*a, *a] if found else np.array([s[0] - .3 * h, s[1] - .5 * h, s[0] + .3 * h, s[1] + .5 * h])
            rr = random.Random(f"20261222/yamal/{c}{d:+d}"); lo, hi = bx[:2], bx[2:]; wh = (hi - lo) * 1.5; m = (lo + hi) / 2 + [rr.uniform(-.08, .08) * wh[0], rr.uniform(-.08, .08) * wh[1]]; wh = wh * rr.uniform(.9, 1.2)     # as crop_of() in the experiment
            c0, c1 = np.maximum(np.floor(m - wh / 2), 0).astype(int), np.minimum(np.ceil(m + wh / 2), [1920, 1080]).astype(int); name = f"yamal_{c}_{d:+d}.jpg"
            (FRESH / name).write_bytes(enc(im[c0[1]:c1[1], c0[0]:c1[0]])); out.append(dict(name=name, contact=c, offset=d, angle=shots[c]["angle"], height=h, box_from="stock detection" if found else "by eye", score=r["predictions"][near[0][1]]["confidence"] if found else None, box=(bx - [*c0, *c0]).round(1).tolist()))
            print(name, out[-1]["box_from"], out[-1]["score"], [round(n[0], 2) for n in near[:3]], c1 - c0)
    dump(W / "fresh.json", out)

def ask(which):
    a = asker(); model = STOCK if which == "stock" else load(HERE / "run.json")["model_id"]; jobs = []
    for f in sorted((W / "data/front").glob("*.jpg")):
        im = cv2.imread(str(f)); jobs += [(f.read_bytes(), ANS / which / "front" / (f.stem + ".json")), (enc(cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)), ANS / which / "turned" / (f.stem + ".json"))]
    jobs += [(f.read_bytes(), ANS / which / "fresh" / (f.stem + ".json")) for f in sorted(FRESH.glob("*.jpg"))]
    with ThreadPoolExecutor(4) as pool: n = len(list(pool.map(lambda j: a(model, *j), jobs)))
    print(which, model, n, "answers")

def iou(a, b):
    i = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)

RULE = "box"                     # "joints" = the rule first planned, see the end of plan.md

def pick(ans, bx, turned_h=None):
    """Highest score among detections whose own box (RULE "box") or joints' extent (RULE "joints") has IoU >= 0.3 with his box -> (score, {joint: xy in crop pixels}) or None."""
    got = []
    for p in ans["predictions"]:
        k = {q["class"]: np.array([q["x"], q["y"]], float) for q in p["keypoints"]}
        if turned_h: k = {n: np.array([v[1], turned_h - v[0]]) for n, v in k.items()}
        if not k: continue
        v = np.array(list(k.values())); b = box(p)
        if RULE == "joints": b = [*v.min(0), *v.max(0)]
        elif turned_h: b = [b[1], turned_h - b[2], b[3], turned_h - b[0]]
        if iou(b, bx) >= .3: got.append((p["confidence"], k))
    return max(got, key=lambda g: g[0], default=None)

def stats(e):
    e = [x for x in e if x is not None]; return dict(n=len(e), median=round(float(np.median(e)), 1), p90=round(float(np.percentile(e, 90)), 1), over10=int(sum(x > 10 for x in e))) if e else dict(n=0)

def paired(rows, seed=20261223):
    """new minus stock on shared points: median, 90 % interval over whole pictures."""
    by = {}
    for r in rows:
        if r["new"] is not None and r["stock"] is not None: by.setdefault(r["id"], []).append(r["new"] - r["stock"])
    if not by: return None
    g = list(by.values()); rng = np.random.default_rng(seed); b = [np.median([x for k in rng.integers(len(g), size=len(g)) for x in g[k]]) for _ in range(4000)]; ci = np.percentile(b, [5, 95])
    return dict(points=sum(map(len, g)), pictures=len(g), median=round(float(np.median(sum(g, []))), 1), ci90=ci.round(1).tolist(), verdict="better" if ci[1] < 0 else "worse" if ci[0] > 0 else "cannot tell")

def score():
    global RULE; RULE = "joints"; planned = measure(); RULE = "box"; out = measure(); out["planned_rule"] = planned
    dump(HERE / "results.json", out)
    for r, o in (("BOX RULE", out), ("PLANNED RULE", planned)):
        print("\n" + r, {k: len(v) for k, v in o["missed"].items()}, o["picked_score_upright"], o["ankles_better_if_exchanged"], o["C"]["counts"])
        for g in "AB":
            for k, v in o[g].items(): print(g, k, "| new", v["new"], "| stock", v["stock"], "|", v["new_minus_stock"])

def measure():
    d = load(W / "data/front/_annotations.coco.json"); P = load(ROOT / "handmarks/score/predictions.json")["pictures"]; best = {}; A, B = [], []; missed = {}; swaps = {"new": [], "stock": []}; conf = {"new": [], "stock": []}
    for im, an in zip(d["images"], d["annotations"]):
        s = Path(im["file_name"]).stem; o = s.split("_")[-1]; hid = "front_" + o.replace("p", "+").replace("m", "-"); x, y, w, h = an["bbox"]; bx = [x, y, x + w, y + h]; H = im["player_height_px"]; c = np.array(im["crop_box"][:2]); R = {}
        for m in ("stock", "new"):
            up = pick(load(ANS / m / "front" / (s + ".json")), bx); tu = pick(load(ANS / m / "turned" / (s + ".json")), bx, im["height"])
            R[m, "upright"], R[m, "best"] = up, max([q for q in (up, tu) if q], key=lambda q: q[0], default=None)
            conf[m].append(up and up[0])
            for v in ("upright", "best"): missed.setdefault(m + "/" + v, []).extend([] if R[m, v] else [hid])
        k = np.array(an["keypoints"], float).reshape(-1, 3)
        for j, n in enumerate(NAMES):
            if not k[j, 2]: continue
            e = {m: None if R[m, "upright"] is None or (n if m == "new" or n != "head" else "nose") not in R[m, "upright"][1] else float(np.linalg.norm(R[m, "upright"][1][n if m == "new" or n != "head" else "nose"] - k[j, :2]) / H * 100) for m in ("new", "stock")}
            B.append(dict(id=hid, joint=n, **e))
        if hid not in P: continue
        M = load(ROOT / "handmarks/marks" / (hid + ".json"))["blind"]["marks"]; assert M and abs(P[hid]["H_px"] - H) < 2, (hid, P[hid]["H_px"], H)
        for v in ("upright", "best"):
            for n, q in M.items():
                if q["status"] != "placed": continue
                xy = np.array([q["x"], q["y"]]); e = {m: None if R[m, v] is None or n not in R[m, v][1] else float(np.linalg.norm(R[m, v][1][n] + c - .5 - xy) / P[hid]["H_px"] * 100) for m in ("new", "stock")}
                A.append(dict(id=hid, offset=P[hid]["offset"], joint=n, view=v, **e))
        for m in ("new", "stock"):       # would exchanging left and right ankle fit much better? (reported, never applied)
            if R[m, "upright"] and all(M[f"{s_}_ankle"]["status"] == "placed" for s_ in ("left", "right")):
                g = lambda a, b: np.linalg.norm(R[m, "upright"][1][f"{a}_ankle"] + c - .5 - [M[f"{b}_ankle"]["x"], M[f"{b}_ankle"]["y"]])
                if g("left", "right") + g("right", "left") < .7 * (g("left", "left") + g("right", "right")): swaps[m].append(hid)
    out = dict(units="% of his height (head centre to ankles)", A={}, B={}, C={}, missed=missed, ankles_better_if_exchanged=swaps, picked_score_upright={m: dict(median=round(float(np.median([x or 0 for x in v])), 2), over_05=sum((x or 0) > .5 for x in v), n=len(v)) for m, v in conf.items()})
    for v in ("upright", "best"):
        for j in ("ankle", "toe"):
            for nm, f in (("all", lambda r: True), ("near", lambda r: abs(r["offset"]) <= 6), ("rest", lambda r: abs(r["offset"]) > 6)):
                r = [r for r in A if r["view"] == v and r["joint"].endswith(j) and f(r)]; out["A"][f"{v}/{j}/{nm}"] = dict(new=stats([x["new"] for x in r]), stock=stats([x["stock"] for x in r]), new_minus_stock=paired(r))
    Q = json.loads((ROOT / "handmarks/score/results.json").read_text())["main"]
    out["A_for_reference_same_marks"] = {k: {q: Q[k]["front"][q] for q in ("n", "pct_median", "pct_p90", "gross")} for k in ("fit/ankle", "fit_pushed/toe", "rf_upright/ankle", "rf_best/ankle")}
    for g, js in dict(head=["head"], neck=["neck"], arms=["shoulder", "elbow", "wrist"], hips=["hip"], knees=["knee"], ankles=["ankle"], toes=["toe"]).items():
        r = [r for r in B if r["joint"].split("_")[-1] in js]; out["B"][g] = dict(new=stats([x["new"] for x in r]), stock=stats([x["stock"] for x in r]), new_minus_stock=paired(r))
    out["B"]["shoulders_to_ankles"] = (lambda r: dict(new=stats([x["new"] for x in r]), stock=stats([x["stock"] for x in r]), new_minus_stock=paired(r)))([r for r in B if r["joint"] not in ("head", "neck", "left_toe", "right_toe")])
    F = load(W / "fresh.json"); rows = []; C = {m: dict(any_person_over_05=0, kicker_over_05=0, kicker_found_over_005=0) for m in ("stock", "new")}; per = {}
    SE = [("nose", "left_shoulder"), ("nose", "right_shoulder"), ("left_shoulder", "right_shoulder")] + [e for e in EDGES if not {"neck", "head", "left_toe", "right_toe"} & set(e)]; S = 330
    for f in F:
        im = cv2.imread(str(FRESH / f["name"])); z = S / max(im.shape[:2]); im = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC); t = np.zeros((S + 44, S, 3), np.uint8); txt = []
        pair = []
        for m, col, E in (("stock", (255, 200, 0), SE), ("new", (60, 60, 255), EDGES)):
            a = load(ANS / m / "fresh" / (f["name"][:-4] + ".json")); q = pick(a, f["box"]); top = max([p["confidence"] for p in a["predictions"]], default=0)
            C[m]["any_person_over_05"] += top > .5; C[m]["kicker_over_05"] += bool(q and q[0] > .5); C[m]["kicker_found_over_005"] += bool(q); per.setdefault(f["name"], {})[m] = dict(top=round(top, 3), kicker=q and round(q[0], 3)); txt.append((f"{m} {q[0]:.2f}" if q else f"{m} not found", col)); pair.append(q and q[1])
            if q:
                for u, v in E:
                    if u in q[1] and v in q[1]: cv2.line(im, tuple(int(i * z) for i in q[1][u]), tuple(int(i * z) for i in q[1][v]), col, 2, cv2.LINE_AA)
        t[44:44 + im.shape[0], :im.shape[1]] = im[:S, :S]; cv2.putText(t, f"frame {f['contact']}{f['offset']:+d}  {f['height']} px tall", (4, 16), 0, .45, (255, 255, 255), 1, cv2.LINE_AA)
        for i, (s, col) in enumerate(txt): cv2.putText(t, s, (4 + 165 * i, 36), 0, .5, col, 1, cv2.LINE_AA)
        if f["offset"] == -10: lab = np.zeros((S + 44, 150, 3), np.uint8); [cv2.putText(lab, w_, (6, 60 + 22 * i), 0, .5, (255, 255, 255), 1, cv2.LINE_AA) for i, w_ in enumerate(f["angle"].replace(",", " ").split())]; rows.append([lab])
        rows[-1].append(t)
    grid = np.vstack([np.hstack(r) for r in rows]); top = np.zeros((60, grid.shape[1], 3), np.uint8)
    for i, (s, col) in enumerate((("Lamine Yamal clip: no labels, so nothing here is scored. Number = the model's confidence in the kicker.", (255, 255, 255)), ("STOCK RF-DETR (cyan)      KICK-POSE-V1 (red)      columns: contact -10, contact, contact +10 frames", (255, 200, 0)))): cv2.putText(top, s, (8, 24 + 26 * i), 0, .55, col, 1, cv2.LINE_AA)
    cv2.imwrite(str(HERE / "fresh_clip.jpg"), np.vstack([top, grid]), [cv2.IMWRITE_JPEG_QUALITY, 88]); out["C"] = dict(crops=len(F), counts=C, per_crop=per, box_from={k: sum(f["box_from"] == k for f in F) for k in ("stock detection", "by eye")})
    dump(W / f"points_{RULE}.json", dict(A=A, B=B)); return out

if __name__ == "__main__": dict(boxes=boxes, ask=lambda: ask(sys.argv[2]), score=score)[sys.argv[1]]()
