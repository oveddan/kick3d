"""Three checks on kick-pose-v1 and v2. No training. Run from the project folder:

    KICK3D_KEYHELPER=http://127.0.0.1:8798 training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/diag/diag.py

Asks v1 and v2 about 40 of their own training pictures (answers kept in work/answers, never asked twice; at most 100 calls).
Everything else is read from kept files. Writes results.json and reach.jpg.
"""
import collections, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; W = HERE / "work"
V1 = ROOT / "training/pose_finetunes/v1"; V2 = ROOT / "training/pose_finetunes/v2"
sys.path[:0] = [str(ROOT / "training/exp_unlabelled")]
import cv2, numpy as np                                  # noqa: E402
import matplotlib; matplotlib.use("Agg")                 # noqa: E402
import matplotlib.pyplot as plt                          # noqa: E402
from scipy.stats import spearmanr                        # noqa: E402
from shared import EDGES, NAMES, dump, load              # noqa: E402

MODELS = ("stock", "v1", "v2")
GROUPS = ("shoulder", "elbow", "wrist", "knee", "ankle", "toe")
LIMB = [n for n in NAMES if n.split("_")[-1] in GROUPS]
ENDS = [n for n in NAMES if n.split("_")[-1] in ("wrist", "ankle")]
rd = lambda x, n=2: None if x is None else round(float(x), n)
med = lambda v, n=2: rd(np.median(v), n) if len(v) else None
box = lambda p: np.array([p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2])


def iou(a, b):
    i = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def pick(ans, bx):
    """The scoring rule of v1: best-scoring detection whose box overlaps his by 0.3 -> ({joint: xy}, box) or None."""
    got = [(p["confidence"], {q["class"]: np.array([q["x"], q["y"]], float) for q in p["keypoints"]}, box(p)) for p in ans["predictions"] if p["keypoints"] and iou(box(p), bx) >= .3]
    return max(got, key=lambda g: g[0])[1:] if got else None


def pictures(split):
    d = load(V1 / "work/data" / split / "_annotations.coco.json")
    for im, an in zip(d["images"], d["annotations"]):
        assert im["id"] == an["image_id"]
        k = {n: np.array(q[:2]) for n, q in zip(NAMES, np.array(an["keypoints"], float).reshape(-1, 3)) if q[2]}
        x, y, w, h = an["bbox"]
        yield dict(im, stem=Path(im["file_name"]).stem, k=k, box=np.array([x, y, x + w, y + h]), H=im["player_height_px"], split=split)


def sample(n=40):
    """An even, fixed sample of the training pictures: the same number from every clip and angle, spread over time."""
    by = collections.defaultdict(list)
    for p in pictures("train"): by[p["clip"], p["shot"]].append(p)
    keys = sorted(by); take = {k: n // len(keys) for k in keys}
    for k in keys[: n % len(keys)]: take[k] += 1
    out = []
    for k in keys:
        L = sorted(by[k], key=lambda p: p["video_frame"]); assert len(L) >= take[k]
        out += [L[int(i)] for i in (np.arange(take[k]) + .5) * len(L) / take[k]]
    return out


def answer_file(m, p):
    """Where the kept answer for this picture is (v1 and stock answers may already exist), or where a new one goes."""
    s = p["stem"] + ".json"
    if p["split"] == "front": return {"stock": V1 / "work/answers/stock", "v1": V1 / "work/answers/new", "v2": V2 / "work/answers/new"}[m] / "front" / s
    if m == "stock": return V2 / "work/answers/faces" / p["split"] / s
    old = V1 / "work/answers/new" / p["split"] / s
    return old if m == "v1" and old.exists() else W / "answers" / m / s


def ask(S):
    """-> record of the calls. Exactly v1's evaluate.asker(): through the key helper, confidence 5, keypoint_confidence 0."""
    rec = W / "calls.json"; out = load(rec) if rec.exists() else dict(new_calls=0, refused=None)
    jobs = [(m, p) for m in ("v1", "v2") for p in S if not answer_file(m, p).exists()]
    out["reused_v1_answers"] = sum(answer_file("v1", p).parent.parts[-2] == "new" for p in S)
    if jobs:
        assert out["new_calls"] + len(jobs) <= 100
        sys.path.insert(0, str(V1)); import evaluate as V
        model = {m: load(d / "run.json")["model_id"] for m, d in (("v1", V1), ("v2", V2))}
        try:
            a = V.asker()
            for m, p in jobs:
                data = ({"v1": V1, "v2": V2}[m] / "work/data/train" / p["file_name"]).read_bytes()
                out["new_calls"] += 1; a(model[m], data, answer_file(m, p)); dump(rec, out)
            out["refused"] = None
        except (SystemExit, Exception) as e:
            out["refused"] = str(e)[:200]
        dump(rec, out)
    return out


def predict(P):
    """-> {model: {stem: (joints with 'head' under its usual name, box)}}"""
    R = {m: {} for m in MODELS}
    for m in MODELS:
        for p in P:
            f = answer_file(m, p)
            if not f.exists(): continue
            q = pick(load(f), p["box"])
            if q:
                k = dict(q[0])
                if m != "v1" and "nose" in k: k["head"] = k.pop("nose")
                R[m][p["stem"]] = (k, q[1])
    return R


hips = lambda k: (k["left_hip"] + k["right_hip"]) / 2 if "left_hip" in k and "right_hip" in k else None
other = lambda n: n.replace("left_", "~").replace("right_", "left_").replace("~", "right_")


def rows(P, R, m, swap=False):
    """One row per labelled limb joint: true and predicted displacement from the own hip centre, in heights."""
    out, swapped = [], 0
    for p in P:
        if p["stem"] not in R[m] or hips(p["k"]) is None: continue
        k = R[m][p["stem"]][0]; hc, ph = hips(p["k"]), hips(k)
        names = [n for n in LIMB if n in p["k"] and n in k]
        src = {n: n for n in names}
        if swap:        # exchange the model's left and right in this picture if that fits the labels better
            alt = {n: other(n) if other(n) in k else n for n in names}
            cost = lambda s: sum(np.linalg.norm((k[s[n]] - ph) - (p["k"][n] - hc)) for n in names)
            if cost(alt) < cost(src): src = alt; swapped += 1
        out += [dict(pic=p["stem"], g=n.split("_")[-1], n=n, t=(p["k"][n] - hc) / p["H"], q=(k[src[n]] - ph) / p["H"]) for n in names]
    return (out, swapped) if swap else out


def ci_reach(r, seed=1):
    by = collections.defaultdict(list)
    for x in r: by[x["pic"]].append(np.linalg.norm(x["q"]) / np.linalg.norm(x["t"]))
    g = list(by.values()); rng = np.random.default_rng(seed)
    b = [np.median(np.concatenate([g[i] for i in rng.integers(len(g), size=len(g))])) for _ in range(2000)]
    return [rd(v) for v in np.percentile(b, [5, 95])]


def fit(r):
    """pred = a * true, x and y separately, through the hip centre."""
    if len(r) < 3: return dict(n=len(r))
    T = np.array([x["t"] for x in r]); Q = np.array([x["q"] for x in r]); a = (T * Q).sum(0) / (T * T).sum(0)
    res = Q - a * T
    return dict(n=len(r), pictures=len({x["pic"] for x in r}), ax=rd(a[0]), ay=rd(a[1]),
                corr_x=rd(np.corrcoef(T[:, 0], Q[:, 0])[0, 1]), corr_y=rd(np.corrcoef(T[:, 1], Q[:, 1])[0, 1]),
                scatter_x_pct_height=rd(100 * np.sqrt((res[:, 0] ** 2).mean()), 1), scatter_y_pct_height=rd(100 * np.sqrt((res[:, 1] ** 2).mean()), 1),
                reach=med(np.linalg.norm(Q, axis=1) / np.linalg.norm(T, axis=1)),
                median_error_pct_height=med(100 * np.linalg.norm(Q - T, axis=1), 1),
                median_error_if_rescaled=med(100 * np.linalg.norm(Q / a - T, axis=1), 1) if (a > .05).all() else None)


def analyse(P, R, m):
    r = rows(P, R, m); s, nsw = rows(P, R, m, swap=True)
    out = dict(pictures=len({x["pic"] for x in r}), missed=len(P) - len(R[m]), all=fit(r), joints={g: fit([x for x in r if x["g"] == g]) for g in GROUPS},
               after_exchanging_left_right=dict(pictures_exchanged=nsw, all=fit(s)))
    for nm, js in (("wrists_and_ankles", ("wrist", "ankle")), ("wrists", ("wrist",)), ("ankles", ("ankle",))):
        e = [x for x in r if x["g"] in js]
        out["reach_" + nm] = dict(n=len(e), median=med([np.linalg.norm(x["q"]) / np.linalg.norm(x["t"]) for x in e]), ci90=ci_reach(e) if e else None)
    err = collections.defaultdict(list); hip, bw, bh, bc, off = [], [], [], [], []
    for p in P:
        if p["stem"] not in R[m]: continue
        k, b = R[m][p["stem"]]
        for n, t in p["k"].items():
            if n in k: err[n.split("_")[-1]].append(100 * np.linalg.norm(k[n] - t) / p["H"])
        if hips(p["k"]) is not None:
            d = 100 * (hips(k) - hips(p["k"])) / p["H"]; hip.append(np.linalg.norm(d)); off.append(d)
        L = p["box"]; bw.append((b[2] - b[0]) / (L[2] - L[0])); bh.append((b[3] - b[1]) / (L[3] - L[1]))
        bc.append(100 * np.linalg.norm((b[:2] + b[2:]) / 2 - (L[:2] + L[2:]) / 2) / p["H"])
    out["joint_error_pct_height"] = {g: dict(n=len(v), median=med(v, 1)) for g, v in err.items()}
    out["hip_centre"] = dict(n=len(hip), median_error_pct_height=med(hip, 1), median_offset_x=med([d[0] for d in off], 1), median_offset_y=med([d[1] for d in off], 1))
    out["box_against_label_box"] = dict(n=len(bw), width_ratio=med(bw), height_ratio=med(bh), median_centre_error_pct_height=med(bc, 1))
    # does the contraction depend on the picture?
    by = collections.defaultdict(list)
    for x in r:
        if x["g"] != "toe": by[x["pic"]].append(np.linalg.norm(x["q"]) / np.linalg.norm(x["t"]))
    Q = [p for p in P if p["stem"] in by]; y = [np.median(by[p["stem"]]) for p in Q]
    dep = {}
    for nm, v in (("player_height_px", [p["H"] for p in Q]), ("picture_longer_side_px", [max(p["width"], p["height"]) for p in Q]),
                  ("picture_width_over_height", [p["width"] / p["height"] for p in Q]), ("label_box_width_over_height", [(p["box"][2] - p["box"][0]) / (p["box"][3] - p["box"][1]) for p in Q])):
        c = spearmanr(v, y); dep[nm] = dict(rank_corr=rd(c.statistic), p=rd(c.pvalue, 3), range=[rd(min(v)), rd(max(v))])
    out["reach_depends_on"] = dict(n=len(Q), **dep)
    return out


def labels_check():
    """D1: the fit labels against the hand marks."""
    L = {}
    for split in ("train", "valid", "test", "front"):
        for p in pictures(split):
            if p["clip"] == "pulisic":
                o = p["stem"].split("_")[-1]; L[p["shot"] + "_" + o.replace("p", "+").replace("m", "-")] = {n: v + p["crop_box"][:2] for n, v in p["k"].items()}
    H = {k: v["H_px"] for k, v in load(ROOT / "handmarks/score/predictions.json")["pictures"].items()}
    prop = load(ROOT / "handmarks/proposals.json"); E, A, B, moved, n_pics = [], [], [], [], 0
    for f in sorted((ROOT / "handmarks/marks").glob("*.json")):
        d = load(f); pid = d["picture"]
        if pid not in L: continue
        n_pics += 1; fitk = L[pid]
        M = {n: v for n, v in d["marks"].items() if v["status"] == "placed"}
        M.update({n: v for n, v in d["blind"]["marks"].items() if v["status"] == "placed"})       # feet: the first, unprompted marks
        hand = {n: np.array([v["x"], v["y"]], float) for n, v in M.items()}
        how = lambda n: "blind" if n.endswith(("ankle", "toe")) else "accepted" if M[n]["origin"] == "accepted" else "moved"
        for n, q in hand.items():
            if n in fitk:
                E.append(dict(pic=pid, n=n, how=how(n), e=100 * np.linalg.norm(fitk[n] - q) / H[pid]))
                if how(n) == "moved": moved.append(n)
        for n, q in hand.items():
            if n not in fitk or n.split("_")[-1] not in GROUPS: continue
            for hc_h, hc_f, to in ((hips(hand), hips(fitk), A), (hips(fitk), hips(fitk), B)):
                if hc_h is not None and hc_f is not None:
                    to.append(dict(pic=pid, g=n.split("_")[-1], n=n, how=how(n), t=(q - hc_h) / H[pid], q=(fitk[n] - hc_f) / H[pid]))

    def reach(r):
        out = {}
        for nm, js in (("wrists", ("wrist",)), ("ankles", ("ankle",)), ("wrists_and_ankles", ("wrist", "ankle")), ("elbows", ("elbow",)), ("shoulders", ("shoulder",)), ("knees", ("knee",)), ("toes", ("toe",))):
            e = [x for x in r if x["g"] in js]
            out[nm] = dict(n=len(e), pictures=len({x["pic"] for x in e}), median=med([np.linalg.norm(x["q"]) / np.linalg.norm(x["t"]) for x in e]), ci90=ci_reach(e) if e else None,
                           marks_accepted_unchanged=sum(x["how"] == "accepted" for x in e))
        out["per_joint"] = {n: dict(n=len(e), median=med([np.linalg.norm(x["q"]) / np.linalg.norm(x["t"]) for x in e])) for n in LIMB for e in [[x for x in r if x["n"] == n]] if e}
        return out

    plain = lambda e: dict(n=len(e), median=med([x["e"] for x in e], 1), p90=rd(np.percentile([x["e"] for x in e], 90), 1) if e else None)
    same = []
    for pid, v in prop.get("pictures", {}).items() if isinstance(prop.get("pictures"), dict) else []:
        for n, q in v.items():
            if pid in L and n in L[pid] and isinstance(q, (list, dict)):
                xy = np.array(q if isinstance(q, list) else [q.get("x"), q.get("y")], float); same.append(float(np.linalg.norm(xy - L[pid][n])))
    return dict(hand_marked_pictures_with_labels=n_pics,
                reach_with_hand_marked_hips=reach(A), reach_with_the_labels_own_hips=reach(B),
                error_pct_height={g: {h: plain([x for x in E if x["n"].split("_")[-1] == g and x["how"] == h]) for h in ("blind", "moved", "accepted") if any(x["n"].split("_")[-1] == g and x["how"] == h for x in E)} for g in ("head", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "toe")},
                proposals_shown_to_the_marker_against_labels_px=dict(n=len(same), median=med(same, 2)) if same else "not compared")


def widths(front, Rf, S, Rs):
    """Sideways (x) distance from right to left shoulder and hip, in heights: how wide the labels and each model draw him."""
    w = lambda pairs, j: med([abs(k["left_" + j][0] - k["right_" + j][0]) / H for k, H in pairs if "left_" + j in k and "right_" + j in k], 3)
    out = {}
    for nm, P, R in (("unseen_angle", front, Rf), ("training_sample", S, Rs)):
        out[nm] = {j: dict(label=w([(p["k"], p["H"]) for p in P], j), **{m: w([(R[m][p["stem"]][0], p["H"]) for p in P if p["stem"] in R[m]], j) for m in MODELS}) for j in ("shoulder", "hip")}
    T = list(pictures("train")); out["all_training_labels"] = {j: w([(p["k"], p["H"]) for p in T], j) for j in ("shoulder", "hip")}
    return out


def picture(front, Rf, S, Rs, path):
    fig = plt.figure(figsize=(15, 10.5), dpi=110); g = fig.add_gridspec(2, 3, height_ratios=[1.05, 1])
    title = dict(stock="Stock model", v1="Fine-tune v1", v2="Fine-tune v2")
    for i, m in enumerate(MODELS):
        ax = fig.add_subplot(g[0, i])
        for P, R, col, lab in ((front, Rf, "#d55e00", "unseen angle (31)"), (S, Rs, "#0072b2", "training pictures (40)")):
            r = [x for x in rows(P, R, m) if x["g"] in ("wrist", "ankle")]
            t = np.array([np.linalg.norm(x["t"]) for x in r]) * 100; q = np.array([np.linalg.norm(x["q"]) for x in r]) * 100
            ax.scatter(t, q, s=16, color=col, alpha=.7, label=f"{lab}: median {np.median(q / t):.2f}")
        ax.plot([0, 90], [0, 90], "k--", lw=1); ax.set_xlim(0, 90); ax.set_ylim(0, 90); ax.set_aspect("equal")
        ax.set_title(title[m], fontsize=14); ax.legend(loc="upper left", fontsize=9, frameon=False)
        ax.set_xlabel("label: wrist/ankle to hips (% of height)")
        if not i: ax.set_ylabel("model: same distance (% of height)")
    for i, p in enumerate([x for x in (S[2], S[len(S) // 2 - 4], S[-3]) if x["stem"] in Rs["v2"]]):
        ax = fig.add_subplot(g[1, i]); im = cv2.cvtColor(cv2.imread(str(V2 / "work/data/train" / p["file_name"])), cv2.COLOR_BGR2RGB); ax.imshow(im)
        for k, col in ((p["k"], "#00e000"), (Rs["v2"][p["stem"]][0], "#ff2020")):
            for a, b in EDGES:
                if a in k and b in k: ax.plot(*zip(k[a], k[b]), color=col, lw=1.8)
        ax.set_title(f"training picture {p['stem']}\ngreen = label, red = v2", fontsize=10); ax.axis("off")
    fig.suptitle("Dashed line = model matches the label. Below the line = limbs pulled in toward the hips.", fontsize=15)
    fig.tight_layout(); fig.savefig(path, pil_kwargs=dict(quality=90)); plt.close(fig)


def main():
    front = list(pictures("front")); S = sample(); assert len(front) == 31 and len(S) == 40
    calls = ask(S); Rf, Rs = predict(front), predict(S)
    held = list(pictures("valid")) + list(pictures("test")); Rh = predict(held); assert len(held) == len(Rh["v1"]) + sum(answer_file("v1", p).exists() and p["stem"] not in Rh["v1"] for p in held)
    raw = {}
    for m in MODELS:
        a = load(answer_file(m, front[0]))
        raw[m] = dict(top_fields=sorted(a), image=a["image"], prediction_fields=sorted(a["predictions"][0]), keypoint_fields=sorted(a["predictions"][0]["keypoints"][0]), joints=len(a["predictions"][0]["keypoints"]),
                      package_id=a["resolved_model"]["model_package_id"], box=[a["predictions"][0][k] for k in ("x", "y", "width", "height")])
    out = dict(units="reach = predicted over true distance from the own hip centre, 1 = right; errors in % of player height",
               D1_labels=labels_check(),
               D2_unseen_angle={m: analyse(front, Rf, m) for m in MODELS},
               sideways_width_in_heights=widths(front, Rf, S, Rs),
               v1_on_held_out_moments_at_trained_angles=analyse(held, Rh, "v1"),
               raw_response_same_picture=dict(picture=front[0]["stem"], sent_size=[front[0]["width"], front[0]["height"]], models=raw),
               D3_training_pictures=dict(sample=dict(collections.Counter(f"{p['clip']} {p['shot']}" for p in S)), calls=calls, **{m: analyse(S, Rs, m) for m in MODELS}))
    dump(HERE / "results.json", out); picture(front, Rf, S, Rs, HERE / "reach.jpg")
    print(json.dumps(out))


if __name__ == "__main__": main()
