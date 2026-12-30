"""(a) Is the covariance honest? STOCK model, local; upright crops only, as in training/pose_finetunes/v10/checked.py.
    pipeline/workflow/.venv/bin/python -B pipeline/live/covariance/honest.py"""
import json
import sys

import cv2
import numpy as np
from scipy.stats import spearmanr

import units as U

ROOT, HERE = U.ROOT, U.HERE
load = lambda p: json.loads(p.read_text())     # noqa: E731
other = lambda n: n.replace("left", "X").replace("right", "left").replace("X", "right")     # noqa: E731


def rows_of(i, clip, im, box, truth, H, extra):
    a = U.ask(im, jpg=True)
    p = U.his(a, box)
    if p is None:
        return []
    f = p["width"] * p["height"] / (a["size"][0] * a["size"][1])
    k = {q["class"]: q for q in p["keypoints"]}
    out = []
    for n, (t, state, moved) in truth.items():
        if n not in k:
            continue
        q = k[n]
        d, S = np.array([q["x"], q["y"]]) - t, np.array(q["cov_raw"]) * f
        o = truth.get(other(n))
        out.append(dict(id=i, clip=clip, joint=n, state=state, moved=moved, miss=100 * float(np.linalg.norm(d)) / H, spread=100 * float(np.sqrt(np.trace(S) / 2)) / H, conf=q["confidence"],
                        m2=float(d @ np.linalg.solve(S, d)), wrong_leg=bool(o is not None and np.linalg.norm(np.array([q["x"], q["y"]]) - o[0]) < np.linalg.norm(d)), **extra(n)))
    return out


def summary(R, seed=0):
    if len(R) < 8:
        return dict(joints=len(R))
    by, rng = {}, np.random.default_rng(seed)
    for r in R:
        by.setdefault(r["id"], []).append(r)
    g = list(by.values())
    rho = lambda R, f: float(spearmanr([f(r) for r in R], [r["miss"] for r in R])[0])     # noqa: E731
    boot = []
    for _ in range(1000):
        s = [r for k in rng.integers(len(g), size=len(g)) for r in g[k]]
        boot.append((rho(s, lambda r: r["spread"]), rho(s, lambda r: -r["conf"])))
    lo, hi = np.nanpercentile(boot, [5, 95], axis=0)
    c = lambda f: "%d of %d" % (sum(map(f, R)), len(R))     # noqa: E731
    med = lambda k: round(float(np.median([r[k] for r in R])), 1)     # noqa: E731
    return dict(joints=len(R), pictures=len(g), miss_median=med("miss"), spread_median=med("spread"), rank_spread=[round(x, 2) for x in (rho(R, lambda r: r["spread"]), lo[0], hi[0])],
                rank_confidence=[round(x, 2) for x in (rho(R, lambda r: -r["conf"]), lo[1], hi[1])], inside_1_sigma=c(lambda r: r["m2"] < 1), inside_2_sigma=c(lambda r: r["m2"] < 4),
                sigma_needs_times=round(float(np.sqrt(np.median([r["m2"] for r in R]) / 1.386)), 1))


def rows():
    """-> one row a joint: the hand-marked ankles, and the person-checked joints"""
    F = {f["id"]: f for f in load(ROOT.parent / "handmarks/frames.json")["frames"]}
    tall = {i: p["H_px"] for i, p in load(ROOT.parent / "handmarks/score/predictions.json")["pictures"].items()}
    hand = []
    for i, f in F.items():
        K = load(ROOT.parent / "handmarks/marks" / (i + ".json"))["blind"]["marks"]
        t = {n: (np.array([q["x"], q["y"]]) - f["crop"][:2] + .5, "marked", True) for n, q in K.items() if q["status"] == "placed" and n.endswith("ankle")}
        hand += rows_of(i, "pulisic", cv2.imread(str(ROOT.parent / "handmarks/crops" / (i + ".png"))), np.subtract(f["box"], f["crop"][:2] * 2), t, tall[i], lambda n: dict(near=abs(f["offset"]) <= 6, kicking=n == "right_ankle"))
    P = {p["id"]: p for p in load(ROOT.parent / "training/labels/pictures.json")["pictures"]}
    Q = {q["id"]: q for q in load(ROOT.parent / "training/labels/proposals.json")["pictures"]}
    checked = []
    for f in sorted((ROOT.parent / "training/labels/corrections").glob("*.json")):
        c = load(f)
        if c["status"] != "done" or c["id"] not in Q:
            continue
        p, was = P[c["id"]], Q[c["id"]]
        at = lambda v: (np.array(v) - p["crop"][:2] + .5) * p["scale"]     # noqa: E731
        t = {n: (at(j["xy"]), j["state"], j["by"] == "moved") for n, j in c["joints"].items() if n in U.BODY and j["state"] in ("seen", "hidden")}
        checked += rows_of(c["id"], p["clip"], cv2.imread(str(ROOT.parent / "training/labels/crops" / (c["id"] + ".png"))), ((np.array(p["box"]).reshape(2, 2) - p["crop"][:2]) * p["scale"]).ravel(), t, was["tall"] * p["scale"], lambda n: {})
    return hand, checked


def main():
    hand, checked = rows()
    ok = lambda R: [r for r in R if not r["wrong_leg"]]     # noqa: E731
    wrong = lambda R: dict(wrong_leg=sum(r["wrong_leg"] for r in R), of=len(R), spread_wrong=round(float(np.median([r["spread"] for r in R if r["wrong_leg"]] or [np.nan])), 1),     # noqa: E731
                           spread_right=round(float(np.median([r["spread"] for r in ok(R)] or [np.nan])), 1), most_unsure_quarter_holds=sum(r["wrong_leg"] for r in sorted(R, key=lambda r: -r["spread"])[:len(R) // 4]))
    out = dict(model="STOCK RF-DETR keypoint preview, not our fine-tune", hand_marked_ankles=dict(all=summary(hand), right_leg_only=summary(ok(hand)), wrong=wrong(hand),
               kicking_within_6=summary([r for r in hand if r["near"] and r["kicking"]]), planted_within_6=summary([r for r in hand if r["near"] and not r["kicking"]])),
               checked={"note": "began as ViTPose's proposals; joints a person moved are the fairer part"})
    names = dict(yamal="yamal", pulisic="pulisic", ronaldo="ronaldo", seriea="seriea", yfb="bellingham", rnvd="debruyne", pfof="vinicius")
    for clip in dict.fromkeys([*names, *(r["clip"] for r in checked)]):
        R = [r for r in checked if r["clip"].split("_")[0] == clip]
        legs = [r for r in R if r["joint"].split("_")[1] in ("knee", "ankle")]
        out["checked"][names.get(clip, clip)] = dict(seen=summary([r for r in R if r["state"] == "seen"]), hidden=summary([r for r in R if r["state"] == "hidden"]), moved_by_person=summary([r for r in R if r["moved"]]), legs=wrong(legs) if legs else None)
    out["checked"]["all clips"] = dict(seen=summary([r for r in checked if r["state"] == "seen"]), seen_right_side=summary(ok([r for r in checked if r["state"] == "seen"])), hidden=summary([r for r in checked if r["state"] == "hidden"]), moved_by_person=summary([r for r in checked if r["moved"]]))
    (HERE / "honest_stock.json").write_text(json.dumps(out, indent=1))
    show = lambda k, v: print("%-34s" % k, json.dumps(v))     # noqa: E731
    for k, v in out["hand_marked_ankles"].items():
        show(k, v)
    for c, v in out["checked"].items():
        for k, x in v.items() if isinstance(v, dict) else ():
            show(c + " " + k, x)


if __name__ == "__main__":
    main()
