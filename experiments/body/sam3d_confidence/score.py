"""Does the disagreement between SAM 3D Body's answers predict its error? Offline, stored answers only. From the project folder:

    pipeline/workflow/.venv/bin/python -B experiments/body/sam3d_confidence/score.py      # writes results.json and spread.jpg

Primary scoring is experiments/body/heels/measure.py's: same height, same left/right handling, same two suspect marks exchanged.
"""
import itertools, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments/body/heels"))
import measure as M  # noqa: E402
from measure import C, K, HN  # noqa: E402

J = lambda p: json.loads((ROOT / p).read_text())
MISS, KEEP, DRAWS, SEED = 10.0, 0.70, 4000, 20261223
VARIANTS = ["up_left", "down_right", "larger", "mirrored"]
NAMEOF = {"ankle": "ankle", "toe": "big_toe_tip", "knee": "knee", "wrist": "wrist"}
COCO = {"ankle": 15, "knee": 13, "wrist": 9}
LEGKINDS = ("ankle", "toe", "knee")
other = lambda s: "right" if s == "left" else "left"
swapname = lambda n: n.replace("left", "@").replace("right", "left").replace("@", "right")
norm = lambda a: float(np.linalg.norm(a))


def points(raw, e, b, ref_frame, mirrored=False):
    """one answer -> {joint name: xy in the video frame}; b is the crop that was sent"""
    w = b[2] - b[0]
    ref = ref_frame - b[:2]
    if mirrored: ref = np.array([w - 1 - ref[0], ref[1]])
    m, why = K.read_person(raw, ref, 0)
    assert m, (e["id"], why)
    k = m["kp2"].copy()
    if mirrored: k[:, 0] = w - 1 - k[:, 0]
    names = [C.norm_name(n) for n in m["names"]]
    if mirrored: names = [swapname(n) for n in names]
    return {n: k[i] + b[:2] for i, n in enumerate(names)}


def box(e, variant):
    """the crop sent for one variant, as run.py cuts it"""
    x0, y0, x1, _ = e["crop"]; s = x1 - x0; d = round(.08 * s)
    if variant == "up_left": x0, y0 = x0 - d, y0 - d
    elif variant == "down_right": x0, y0 = x0 + d, y0 + d
    elif variant == "larger":
        g = round(1.15 * s); x0, y0, s = x0 - (g - s) // 2, y0 - (g - s) // 2, g
    return np.array([x0, y0, x0 + s, y0 + s])


# ------------------------------------------------------------------ reading
clip = M.pulisic()
rows_cross = M.agreement(clip); M.blur_labels(clip, rows_cross)
TRUTH = {(t["id"], t["kind"], "right" if t["foot"] == "kicking" else "left"): t for t in M.truth(clip, rows_cross)}
ENT = {e["id"]: e for e in J("experiments/body/baseline/sam3d/out_kick/index.json")["entries"]}
PRED = J("handmarks/score/predictions.json")["pictures"]
VIT = J("pipeline/vitpose/predictions.json")["models"]["huge"]["pictures"]
H = {p["e"]["id"]: p["H"] for p in clip["pics"].values()}
EXCH = {p["e"]["id"]: p["exchanged"] for p in clip["pics"].values()}


def marks_of(i, fix):
    d = J(f"handmarks/marks/{i}.json")
    m = {n: q for n, q in d["marks"].items() if q["stage"] == 2 and n.split("_")[-1] in ("knee", "wrist")}
    m.update({n: q for n, q in d["blind"]["marks"].items() if n.split("_")[-1] in ("ankle", "toe")})
    out = {}
    for n, q in m.items():
        if q["status"] != "placed": continue
        s, kind = n.split("_")
        if fix and i in HN.EXCHANGED and kind in ("ankle", "toe"): s = other(s)
        out[s, kind] = np.array([q["x"], q["y"]], float)
    return out


ANS = {}   # picture -> (original points, {variant: points}), raw model names
for i in PRED:
    e = ENT[i]; b0 = np.array(e["crop"])
    raw0 = J(f"experiments/body/baseline/sam3d/out_kick/raw/{i}.json")
    orig = points(raw0, e, b0, np.array(e["person_box"]).reshape(2, 2).mean(0))
    ref = np.mean(list(orig.values()), axis=0)
    ANS[i] = orig, {v: points(J(f"experiments/body/sam3d_confidence/answers/{i}__{v}.json"), e, box(e, v), ref, v == "mirrored") for v in VARIANTS}


def joint_rows(primary):
    """one row per marked joint. primary = heels conventions; else SAM's own left/right names and the marks as made."""
    out = []
    for i, (orig, var) in ANS.items():
        for (side, kind), xy in marks_of(i, primary).items():
            ex = primary and EXCH[i] and kind in LEGKINDS
            name = lambda s: f"{other(s) if ex else s}_{NAMEOF[kind]}"
            n, h = name(side), H[i]
            o = orig[n]
            P = np.array([var[v][n] for v in VARIANTS])
            med4, med3 = np.median(P, 0), np.median(P[:3], 0)
            med5 = np.median(np.vstack([P, o]), 0)
            err = lambda p: 100 * norm(p - xy) / h
            r = dict(id=i, joint=f"{side}_{kind}", kind=kind, offset=ENT[i]["offset"], err=err(o), err_median4=err(med4), err_median5=err(med5),
                     err_variant={v: err(var[v][n]) for v in VARIANTS},
                     spread4=100 * float(np.median(np.linalg.norm(P - med4, axis=1))) / h,
                     spread3=100 * float(np.median(np.linalg.norm(P[:3] - med3, axis=1))) / h,
                     flip=float(norm(var["mirrored"][n] - orig[name(other(side))]) < norm(var["mirrored"][n] - o)),
                     mirror_dist=100 * norm(var["mirrored"][n] - o) / h,     # added after seeing the results: needs one extra call, not four
                     cross=None, vit_dist=None, vit_doubt=None)
            t = TRUTH.get((i, kind, side))
            if primary and kind in ("ankle", "toe"):
                assert t and abs(t["hand"] - r["err"]) < 1e-6, (i, side, kind, t and t["hand"], r["err"])
                r["cross"] = t["cross"]
            if kind in COCO:
                k = COCO[kind] + (side == "right")
                p = VIT[i]["upright"]
                r["vit_dist"] = 100 * norm(o - np.array(p["xy"][k])) / h
                r["vit_doubt"] = -p["conf"][k]
            out.append(r)
    return out


# ------------------------------------------------------------------ statistics
rho = lambda x, y: float(spearmanr(x, y)[0]) if len(set(x)) > 1 and len(set(y)) > 1 else np.nan
errs = lambda R, key="err": dict(n=len(R), median=round(float(np.median([r[key] for r in R])), 2), p90=round(float(np.percentile([r[key] for r in R], 90)), 2),
                                 misses=int(sum(r[key] > MISS for r in R))) if R else dict(n=0)


def boot(R, stat):
    """90% interval, resampling whole pictures"""
    by = {}
    for r in R: by.setdefault(r["id"], []).append(r)
    g = list(by.values()); rng = np.random.default_rng(SEED); out = []
    for _ in range(DRAWS):
        s = stat([r for k in rng.integers(0, len(g), len(g)) for r in g[k]])
        if np.isfinite(s): out.append(s)
    return [round(float(x), 2) for x in np.percentile(out, [5, 95])] if out else None


def thirds(R, key):
    S = sorted(R, key=lambda r: (r[key], r["id"], r["joint"])); n = len(S) // 3
    return S[-n:], S[:n]


rate = lambda R: float(np.mean([r["err"] > MISS for r in R]))


def score(R, key):
    R = [r for r in R if r[key] is not None]
    if len(R) < 5: return dict(n=len(R))
    out = dict(n=len(R), pictures=len({r["id"] for r in R}), misses=int(sum(r["err"] > MISS for r in R)), all=errs(R))
    c = rho([r[key] for r in R], [r["err"] for r in R])
    out["rank_correlation"] = round(c, 2) if np.isfinite(c) else None
    out["rank_correlation_90"] = boot(R, lambda S: rho([r[key] for r in S], [r["err"] for r in S]))
    if key == "flip":
        a, b = [r for r in R if r[key]], [r for r in R if not r[key]]
        out.update(flagged=errs(a), not_flagged=errs(b))
        return out
    top, bot = thirds(R, key)
    out.update(third_n=len(top), miss_rate_top_third=round(rate(top), 3), miss_rate_bottom_third=round(rate(bot), 3))
    out["miss_rate_difference_90"] = boot(R, lambda S: rate(thirds(S, key)[0]) - rate(thirds(S, key)[1]))
    S = sorted(R, key=lambda r: (r[key], r["id"], r["joint"])); k = int(round(KEEP * len(S)))
    out["keep_70"] = dict(errs(S[:k]), dropped=len(S) - k, dropped_misses=errs(S[k:])["misses"], threshold=round(float(S[k - 1][key]), 3))
    out["keep_70_p90_90"] = boot(R, lambda T: float(np.percentile([r["err"] for r in sorted(T, key=lambda r: r[key])[:int(round(KEEP * len(T)))]], 90)))
    return out


BASE = ["spread4", "spread3", "mirror_dist", "flip", "cross", "vit_dist", "vit_doubt"]


def add_pairs(R):
    """the mean of two predictors' ranks, for every pair that all these joints have"""
    have = [k for k in BASE if R and all(r[k] is not None for r in R)]
    ranks = {k: rankdata([r[k] for r in R]) / len(R) for k in have}
    pairs = []
    for a, b in itertools.combinations(have, 2):
        if {a, b} <= {"spread4", "spread3", "mirror_dist"}: continue
        for r, x in zip(R, (ranks[a] + ranks[b]) / 2): r[f"{a}+{b}"] = float(x)
        pairs.append(f"{a}+{b}")
    return have, pairs


def table(rows):
    out = {}
    groups = {"ankle": ("ankle",), "toe": ("toe",), "ankle_and_toe": ("ankle", "toe"), "knee": ("knee",), "wrist": ("wrist",), "all_joints": ("ankle", "toe", "knee", "wrist")}
    for g, kinds in groups.items():
        R = [dict(r) for r in rows if r["kind"] in kinds]
        have, pairs = add_pairs(R)
        d = dict(n=len(R), single_answer=errs(R), predictors={k: score(R, k) for k in BASE + pairs})
        if pairs:   # picked on the same data it is scored on, so it flatters
            d["best_pair"] = max(pairs, key=lambda k: rho([r[k] for r in R], [r["err"] for r in R]))
        if "vit_dist" in have:
            diff = lambda S: rho([r["spread4"] for r in S], [r["err"] for r in S]) - rho([r["vit_dist"] for r in S], [r["err"] for r in S])
            d["correlation_spread4_minus_vit_dist"] = dict(value=round(diff(R), 2), ci90=boot(R, diff))
        d["median_of_variants"] = {}
        for key, name in (("err_median4", "four_variants"), ("err_median5", "four_variants_and_original")):
            paired = lambda S, key=key: float(np.median([r[key] - r["err"] for r in S]))
            share = lambda S, key=key: float(np.mean([r[key] > MISS for r in S]) - rate(S))
            d["median_of_variants"][name] = dict(errs(R, key), closer_than_single=int(sum(r[key] < r["err"] for r in R)),
                                                 median_difference=round(paired(R), 2), median_difference_90=boot(R, paired),
                                                 p90_difference_90=boot(R, lambda S: float(np.percentile([r[key] for r in S], 90) - np.percentile([r["err"] for r in S], 90))),
                                                 miss_share_difference_90=boot(R, share))
        d["each_variant"] = {v: dict(median=round(float(np.median([r["err_variant"][v] for r in R])), 2), misses=int(sum(r["err_variant"][v] > MISS for r in R))) for v in VARIANTS} if R else {}
        d["by_time"] = {}
        for t, keep in (("within_6_frames_of_contact", lambda r: abs(r["offset"]) <= 6), ("rest", lambda r: abs(r["offset"]) > 6)):
            S = [r for r in R if keep(r)]
            if len(S) > 4:
                c = rho([r["spread4"] for r in S], [r["err"] for r in S])
                d["by_time"][t] = dict(errs(S), spread4_rank_correlation=round(c, 2), ci90=boot(S, lambda T: rho([r["spread4"] for r in T], [r["err"] for r in T])))
        d["flips"] = int(sum(r["flip"] for r in R))
        out[g] = d
    return out


def noise():
    out = {}
    for i in ("live_+000", "side_-002", "front_+000"):
        a = J(f"experiments/body/sam3d_confidence/answers/{i}__repeat.json")["result"]["metadata"]["people"][0]["keypoints_2d"]
        b = J(f"experiments/body/baseline/sam3d/out_kick/raw/{i}.json")["result"]["metadata"]["people"][0]["keypoints_2d"]
        d = np.linalg.norm(np.array(a) - np.array(b), axis=1)
        out[i] = dict(joints=len(d), median_px=round(float(np.median(d)), 3), max_px=round(float(d.max()), 3), max_pct_height=round(100 * float(d.max()) / H[i], 3))
    return out


def figure(rows):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    for a, kind, title in zip(ax, ("ankle", "toe"), ("Ankles", "Big toes")):
        R = [r for r in rows if r["kind"] == kind]
        for miss, col, mk, lab in ((False, "#3b6fb6", "o", "close enough"), (True, "#c8372d", "X", "miss (off by more than 10% of his height)")):
            S = [r for r in R if (r["err"] > MISS) == miss]
            a.scatter([max(r["spread4"], .1) for r in S], [max(r["err"], .1) for r in S], c=col, marker=mk, s=70 if miss else 40, label=lab, edgecolors="white", linewidths=.5)
        s = sorted(r["spread4"] for r in R); cut = s[int(round(KEEP * len(s))) - 1]
        a.axvline(cut, color="#555", ls="--", lw=1); a.axhline(MISS, color="#c8372d", ls=":", lw=1)
        a.text(cut * 1.07, .14, "30% of labels are\nright of this line", fontsize=9, color="#555")
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(.09, 80); a.set_ylim(.1, 120)
        for axis in (a.xaxis, a.yaxis):
            axis.set_major_formatter(ScalarFormatter()); axis.set_minor_formatter(NullFormatter())
        a.set_xticks([.1, .3, 1, 3, 10, 30], ["0.1\nor less", "0.3", "1", "3", "10", "30"]); a.set_yticks([.1, .3, 1, 3, 10, 30, 100])
        lost = sum(r["err"] > MISS for r in R); found = sum(r["err"] > MISS and r["spread4"] > cut for r in R)
        a.set_title(f"{title}: {len(R)} marked, {lost} misses, {found} of them right of the line", fontsize=11)
        a.set_xlabel("How much the 4 changed pictures disagree\n(% of his height)")
        a.grid(alpha=.2)
    ax[0].set_ylabel("How far the original answer is from the hand mark\n(% of his height)")
    ax[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Does disagreement warn of a wrong joint?  (one kick, one player)", fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "spread.jpg", dpi=130, pil_kwargs=dict(quality=92))


def main():
    prim, raw = joint_rows(True), joint_rows(False)
    log = [json.loads(l) for l in (HERE / "cost.log").read_text().splitlines()]
    mirror = [ANS[i][1]["mirrored"][n][0] - p[0] for i, (o, _) in ANS.items() for n, p in o.items() if n.split("_")[-1] in ("knee", "hip", "shoulder", "elbow")]
    moved = {v: round(float(np.median([norm(var[v][n] - o[n]) for o, var in ANS.values() for n in o])), 2) for v in VARIANTS}
    res = dict(median_px_each_variant_moves_a_joint=moved, height_px_median=round(float(np.median([H[i] for i in ANS])), 1), clip="Pulisic", units="% of his height, as experiments/body/heels/measure.py; miss = over 10%; intervals are 90%, resampling whole pictures",
               pictures=len(ANS), calls=len(log), dollars=round(sum(l["cost"] for l in log), 2), run_to_run_on_identical_input=noise(),
               mirrored_minus_original_x_px_median_trunk_and_limbs=round(float(np.median(mirror)), 2),
               primary=table(prim), raw_model_names_and_marks_as_made=table(raw),
               rows=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "err_variant"} for r in prim])
    (HERE / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    figure(prim)
    f = lambda d: json.dumps(d)
    print(res["pictures"], res["calls"], res["dollars"], f(res["run_to_run_on_identical_input"]), res["mirrored_minus_original_x_px_median_trunk_and_limbs"])
    for name in ("primary", "raw_model_names_and_marks_as_made"):
        for g, d in res[name].items():
            if name != "primary" and g not in ("ankle", "toe"): continue
            print(f"== {name} {g} n={d['n']} single={f(d['single_answer'])} flips={d['flips']} best_pair={d.get('best_pair')} sp-vit={f(d.get('correlation_spread4_minus_vit_dist'))}")
            for k, s in d["predictors"].items():
                if "+" in k and k != d.get("best_pair"): continue
                s = {a: b for a, b in s.items() if a != "all"}
                print(" ", k, f(s))
            for k, s in d["median_of_variants"].items(): print("  MED", k, f(s))
            print("  variants", f(d["each_variant"]))


if __name__ == "__main__":
    main()
