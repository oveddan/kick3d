"""c's training set beside run C's and a/b's: pictures in and out, joints renamed (he took the other side's place), moved, re-marked. No network -> sets_c.json"""
import json, math
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; load = lambda p: json.loads(Path(p).read_text()); other = lambda n: n.replace("left", "X").replace("right", "left").replace("X", "right"); Q = {q["id"]: q for q in load(ROOT / "training/labels/proposals.json")["pictures"]}; P = {p["id"]: p for p in load(ROOT / "training/labels/pictures.json")["pictures"]}


def read(folder):
    out = {}
    for s in ("train", "valid"):
        d = load(folder / s / "_annotations.coco.json"); ims = {i["id"]: i["file_name"][:-4] for i in d["images"]}; N = d["categories"][0]["keypoints"]
        for a in d["annotations"]: out[ims[a["image_id"]]] = s, {n: a["keypoints"][3 * t:3 * t + 3] for t, n in enumerate(N)}
    return out


c, out = read(HERE / "work/c/data"), {}
for name, folder in (("run_C", ROOT / "training/pose_finetunes/v7/work/data"), ("a_and_b", HERE / "work/data")):
    o = read(folder); r = dict(pictures={s: [sum(v[0] == s for v in x.values()) for x in (o, c)] for s in ("train", "valid")}, only_in_c=sorted(set(c) - set(o)), not_in_c=sorted(set(o) - set(c)), joints_in_both=17 * len(set(c) & set(o)), renamed={}, moved={}, re_marked={})
    for i in sorted(set(c) & set(o)):
        H = Q[i]["tall"] * P[i]["scale"]; far = lambda u, v: math.dist(u[:2], v[:2]) / H * 100
        for n, new in c[i][1].items():
            was = o[i][1][n]
            if new[2] and was[2] and far(new, was) > .2:
                q = o[i][1].get(other(n)) if n != "nose" else None; k = "renamed" if q and q[2] and far(new, q) < far(new, was) and far(c[i][1][other(n)], was) < far(c[i][1][other(n)], q) else "moved"; r[k].setdefault(i, []).append(n)      # both sides are now nearer the other one's old place; a nudge after the swap still counts
            if new[2] != was[2]: r["re_marked"].setdefault(i, []).append([n, "%s -> %s" % tuple({2: "seen", 1: "hidden", 0: "not labelled"}[v] for v in (was[2], new[2]))])
    r["counts"] = {k: [sum(map(len, r[k].values())), len(r[k])] for k in ("renamed", "moved", "re_marked")}; r["joints_differing"] = len({(i, n if isinstance(n, str) else n[0]) for k in ("renamed", "moved", "re_marked") for i, v in r[k].items() for n in v}); out["c_against_" + name] = r
(HERE / "sets_c.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
