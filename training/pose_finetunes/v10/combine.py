#!/usr/bin/env python3
"""Legs from RM, upper body from c, put together from stored answers. Asks nobody at Roboflow. In use it would cost two hosted calls a picture instead of one.
    K1: c + RM1, K2: c2 + RM2, hips, knees and ankles from RM.   H1, H2: the same with the hips from c.

    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v10/combine.py build        the single pictures -> work/K1 ... H2, work/checked/K1 ... ; then r2_score.py score and rm_where.py read them as models
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v10/combine.py facing       how often the two pick other people, and name his hips the opposite way -> combine_facing.json
    pipeline/workflow/.venv/bin/python -B training/pose_finetunes/v10/combine.py motion [NAME ...]           the Lamine Yamal motion -> combine_motion.json (needs pipeline/live/vitpose_server.py)

The same person: the pair of boxes that overlap most, IoU >= 0.5. A person of c without a partner keeps all of c's joints; a person only RM found is left out. Box and score are c's."""
import copy, json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; LEGS = ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
PAIRS = dict(K1=("c", "RM1", LEGS), K2=("c2", "RM2", LEGS), H1=("c", "RM1", LEGS[2:]), H2=("c2", "RM2", LEGS[2:])); SAME = .5; SETS = {"front": "%s/answers/front", "turned": "%s/answers/turned", "fresh": "%s/answers/fresh", "yamal": "%s/yamal", "checked": "checked/%s", "hand": "checked/%s/hand"}
load = lambda f: json.loads(Path(f).read_text())


def iou(a, b):
    i = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0); return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-9)


box = lambda p: [p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2]


def merge(a, b, legs):
    """The answer `a` with the joints `legs` of the same people in `b`."""
    out = copy.deepcopy(a); free = list(b["predictions"]); todo = sorted(((iou(box(p), box(q)), i, j) for i, p in enumerate(a["predictions"]) for j, q in enumerate(free)), reverse=True); took, used = {}, set()
    for o, i, j in todo:
        if o >= SAME and i not in took and j not in used: took[i] = j; used.add(j)
    for i, p in enumerate(out["predictions"]):
        p["legs_from_other"] = i in took
        if i in took: q = {k["class"]: k for k in free[took[i]]["keypoints"]}; p["keypoints"] = [q.get(k["class"], k) if k["class"] in legs else k for k in p["keypoints"]]
    return out


def build():
    for m, (u, l, legs) in PAIRS.items():
        n = 0
        for d in SETS.values():
            for f in sorted((HERE / "work" / (d % u)).glob("*.json")):
                g = HERE / "work" / (d % m) / f.name; g.parent.mkdir(parents=True, exist_ok=True); g.write_text(json.dumps(merge(load(f), load(HERE / "work" / (d % l) / f.name), legs))); n += 1
        print(m, n, "pictures")


def opposite(a, b, i, j, tall):
    """Do a and b name the pair (i, j) the opposite way? -> (yes or no, and is it plain: in both the two joints lie more than 4% of his height apart)"""
    e = lambda x, y: float(np.linalg.norm(np.subtract(x, y))); return e(a[i], b[j]) + e(a[j], b[i]) < e(a[i], b[i]) + e(a[j], b[j]), min(e(a[i], a[j]), e(b[i], b[j])) > .04 * tall


def facing():
    import contextlib, io
    sys.path.insert(0, str(HERE)); sys.argv = ["r2_score.py", "none"]; import r2_score as R
    ev = R.module("evaluate.py", ["score"]); E = ev["E"]; ch = R.module("checked.py", ["score", "his", "d"]); ROOT = HERE.parents[2]; jobs = []; P = ev["P"]
    d = load(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json")
    for im, an in zip(d["images"], d["annotations"]): x, y, w, h = an["bbox"]; jobs.append(("Pulisic front", "front", Path(im["file_name"]).stem, [x, y, x + w, y + h]))
    for i, p in P.items():
        if (HERE / "work/c/yamal" / (i + ".json")).exists(): jobs.append(("44 Yamal", "yamal", i, ((np.array(p["box"]).reshape(2, 2) - p["crop"][:2]) * p["scale"]).ravel()))
    for i in ch["DONE"]: jobs.append(("25 Yamal, his labels" if ch["P"][i]["clip"] == "yamal" else "16 other checked", "checked", i, ch["box"](i)))
    seen = []; real = ch["E"].pick       # the boxes of the 36 hand-marked pictures: as the scoring uses them
    def spy(a, b, *z): seen.append((a.get("inference_id"), [float(v) for v in b])); return real(a, b, *z)
    ch["E"].pick = spy; ch["MODELS"][:] = ["c"]; ch["E"].dump = lambda *a: None
    with contextlib.redirect_stdout(io.StringIO()):
        try: ch["score"]()
        except (KeyError, IndexError): pass
    boxes = dict(seen)
    for f in sorted((HERE / "work/checked/c/hand").glob("*.json")): jobs.append(("36 hand-marked", "hand", f.stem, boxes[load(f)["inference_id"]]))
    out = {}
    for m, (u, l, _) in list(PAIRS.items())[:2]:
        for name, s, i, b in jobs:
            a, c, k = [E.pick(load(HERE / "work" / (SETS[s] % x) / (i + ".json")), b) for x in (u, l, m)]; r = out.setdefault(m, {}).setdefault(name, dict(pictures=0, missing=[], other_person=[], legs_stay_c=[], hips_opposite=[], hips_opposite_plain=[], shoulders_opposite=[], ankles_opposite=[], hips_only_opposite=[])); r["pictures"] += 1
            if not (a and c): r["missing"].append(i); continue
            A, C, K = a[1], c[1], k[1]; ext = lambda q: [*np.min(list(q.values()), 0), *np.max(list(q.values()), 0)]; tall = b[3] - b[1]
            if iou(ext(A), ext(C)) < SAME: r["other_person"].append(i)
            if all(np.array_equal(K[n], A[n]) for n in LEGS) and not all(np.array_equal(C[n], A[n]) for n in LEGS): r["legs_stay_c"].append(i)
            h, plain = opposite(A, C, "left_hip", "right_hip", tall); sh = opposite(A, C, "left_shoulder", "right_shoulder", tall)[0]; an = opposite(A, C, "left_ankle", "right_ankle", tall)[0]
            for q, yes in dict(hips_opposite=h, hips_opposite_plain=h and plain, shoulders_opposite=sh, ankles_opposite=an, hips_only_opposite=h and not sh).items():
                if yes: r[q].append(i)
        for name, r in out[m].items(): print(m, name, {k: v if isinstance(v, int) else len(v) for k, v in r.items()}, r["hips_opposite"], "plain", r["hips_opposite_plain"])
    (HERE / "combine_facing.json").write_text(json.dumps(out, indent=1))


def motion(names):
    sys.path.insert(0, str(HERE)); import motion_names as N
    from concurrent.futures import ProcessPoolExecutor
    S, Q = N.S, N.S.sequence; ID = {m: load(HERE / ("epochs_%s.json" % m))["parent"]["models"][0]["modelId"] for m in ("c", "c2", "RM1", "RM2")}; both = HERE / "work/combo_answers"; both.mkdir(parents=True, exist_ok=True); src = S.OUT / "answers"
    for d in ("ours-c-1", "c2-1", "RM1-1", "RM2-1"):
        for f in (src / d).glob("*.json"):
            if not (both / f.name).exists(): (both / f.name).write_bytes(f.read_bytes())
    Shot = next(c for c in vars(Q).values() if isinstance(c, type) and "outwards" in vars(c)); real = Shot.outwards; now = {}; log = []; runs = S.runs(); NAMES = S.joints.NAMES
    class One:
        """One model going through a shot on its own answers, as when it was recorded."""
        def __init__(self, shot, id_): self.shot_, self.joints, self.stops, self.turns, self.hosted = shot, {}, {}, {}, Q.Hosted(id_)
        def __getattr__(self, n): return getattr(self.shot_, n)
        def __getitem__(self, k): return self.shot_[k]
        def people(self, order): return Shot.people(self, order)
    def outwards(self, order):
        if not hasattr(self, "two"): self.two = [One(self, ID[m]) for m in now["pair"][:2]]
        for o in self.two: real(o, order)
        a, b = self.two; idx = [NAMES.index(n) for n in now["pair"][2]]; self.turns.update(a.turns); self.stops.update({k: v for k, v in a.stops.items() if k not in self.stops})
        for k, (xy, conf) in a.joints.items():
            xy, conf = np.array(xy, float), np.array(conf, float); g = b.joints.get(k); same = g is not None and iou([*xy.min(0), *xy.max(0)], [*np.min(g[0], 0), *np.max(g[0], 0)]) >= SAME
            if same: tall = np.ptp(xy[5:], 0).max(); D = dict(zip(NAMES, xy)); G = dict(zip(NAMES, g[0])); h = opposite(D, G, "left_hip", "right_hip", tall); xy, conf = xy.copy(), conf.copy(); xy[idx], conf[idx] = np.array(g[0])[idx], np.array(g[1])[idx]
            log.append((self.shot, int(k), "missing" if g is None else "other person" if not same else "hips opposite, plain" if h[0] and h[1] else "hips opposite" if h[0] else "ok")); self.joints[k] = (xy, conf)
        now["failed"] = now.get("failed", 0) + sum(o.hosted.n["from_vitpose"] for o in self.two)
    Shot.outwards = outwards; f = HERE / "combine_motion.json"; out = load(f) if f.exists() else {}
    trial = {**PAIRS, "test_c": ("c", "c", LEGS), "test_RM1": ("RM1", "RM1", LEGS)}
    (both / "model.txt").write_text(ID["c"]); S.runs = lambda: [*runs, *((m, "1", both) for m in trial)]
    with ProcessPoolExecutor(4, initializer=S.M.solve.warm) as pool:
        list(pool.map(abs, range(8))); by = load(S.M.OUT / "yamal-from-vitpose-vitpose.seq.json")
        for m in names or trial:
            now.clear(); log.clear(); now["pair"] = trial[m]; A, B = N.motion("yamal", m, pool); used = set(A); row = {}
            for part in N.PARTS:
                q = {s: [N.other(A[s][k], B[s][k], part, 0) for k in A[s] if np.isfinite(B[s][k][0][list(N.PARTS[part])]).all()] for s in A}; row[part] = [sum(x is True for v in q.values() for x in v), sum(map(len, q.values())), {s: sum(x is True for x in v) for s, v in q.items()}]
            state = {(s, k): w for s, k, w in log if s in used and k in A[s]}; row["pairs"] = {w: sum(x == w for x in state.values()) for w in sorted(set(state.values()))}; row["not_c_or_RM"] = now.get("failed", 0); row["where"] = {"%d %+d" % k: w for k, w in state.items() if w != "ok"}
            for how in ("view", "window"):
                S.joints.ask, Q.HOSTED_WAIT = S.kept, 600.0; S.at.update(folder=both, may_ask=False); now["failed"] = 0; body, views, film = S.start("yamal"); r = Q.build(S.M.finish.stored_video(film), views, body, pool, motion=ID["c"], sides=how); x = S.M.exchanged(r, by); row[how] = dict(verdict=r["verdict"], instants=len(r["times"]), exchanged=x.count("X"), signs=x, foot=r.get("kicking_foot"), why=[w[:140] for w in r["why"]], from_vitpose=now["failed"], apart=S.M.between(by, r)["ankles_as_named"] if r["joints"] else None)
            out["yamal " + m] = row; f.write_text(json.dumps(out, indent=1)); print(m, {k: v for k, v in row.items() if k != "where"}, flush=True)


if __name__ == "__main__": dict(build=build, facing=facing)[sys.argv[1]]() if sys.argv[1] != "motion" else motion(sys.argv[2:])
