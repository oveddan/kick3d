"""Does RF-DETR's covariance help? Scores confidence and covariance against the hand marks, in 2D and after triangulation (Pulisic). Rules: plan.md.
    pipeline/workflow/.venv/bin/python experiments/body/uncertainty/analyse.py        # reads detections.json, writes results.json, cases.json and the three pictures here"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "experiments/body/bodyfit/harness"), str(ROOT / "experiments/body/baseline/sam3d")]
import common as C  # noqa: E402
import harness as HN  # noqa: E402

VIEWS, OURS = HN.VIEWS, C.OURS
BODY = list(range(2, 14))                      # shoulders to ankles in OURS = COCO 5..16, same order
ANK = [C.IDX["left_ankle"], C.IDX["right_ankle"]]
BAD, SEED, DRAWS, SHUFFLES = 10.0, 20261223, 2000, 200
PHASES = {"all": lambda o: True, "near contact": lambda o: abs(o) <= 6, "run-up": lambda o: o < -6, "after": lambda o: o > 6}


# ------------------------------------------------------------------ input
def load(clip, which="best", names="resolved"):
    """-> xy (T,3,16,2), conf (T,3,16), cov (T,3,16,2,2) in full-frame pixels, raw = the covariance without the box-area factor"""
    D = json.loads((HERE / "detections.json").read_text())
    T = len(clip["offsets"])
    xy, conf = np.full((T, 3, 16, 2), np.nan), np.full((T, 3, 16), np.nan)
    cov, area = np.full((T, 3, 16, 2, 2), np.nan), np.full((T, 3), np.nan)
    for d in D.values():
        t, v = list(clip["offsets"]).index(d["offset"]), VIEWS.index(d["view"])
        p = d[d["picked"] if which == "best" else which]["pick"] if (d["picked"] if which == "best" else True) else None
        if p:
            xy[t, v, BODY], conf[t, v, BODY], cov[t, v, BODY] = np.array(p["xy"])[5:], np.array(p["confidence"])[5:], np.array(p["covariance"])[5:]
            area[t, v] = p["box_area_fraction"]
    changed = 0
    if names != "raw":
        ex = HN.name_sides(xy, clip["cams"])[0] if names == "resolved" else names_from_body(xy, clip)
        swap = [OURS.index(n.replace("left", "#").replace("right", "left").replace("#", "right")) for n in OURS]
        for t, v, c in np.argwhere(ex):
            js = [j for j in BODY if (OURS[j].split("_")[1] in ("hip", "knee", "ankle")) == (c == 0)]
            for a in (xy, conf, cov):
                a[t, v, js] = a[t, v, [swap[j] for j in js]]
        assert np.allclose(np.nan_to_num(xy), np.nan_to_num(HN._exchange(np.where(np.isfinite(xy), load(clip, which, "raw")["xy"], np.nan), ex)))
        changed = int(ex[..., 0].sum())
    return dict(xy=xy, conf=conf, cov=cov, raw=cov / area[:, :, None, None, None], legs_renamed=changed)


def names_from_body(xy, clip):
    """After the fact (plan.md, addition 2): the naming nearer to the v1 body, per picture and chain. Reads no hand mark."""
    ref = C.load_reference()
    ex = np.zeros(xy.shape[:2] + (2,), bool)
    for t, v in itertools.product(range(len(xy)), range(3)):
        B = np.array([C.project(clip["cams"][t][v], ref[int(clip["offsets"][t])][n]) for n in OURS])
        for c, js in enumerate(([8, 9, 10, 11, 12, 13], [2, 3, 4, 5, 6, 7])):
            ex[t, v, c] = np.linalg.norm(xy[t, v, [j ^ 1 for j in js]] - B[js], axis=1).sum() < np.linalg.norm(xy[t, v, js] - B[js], axis=1).sum()
    return ex


def ankle_marks(clip, exchanged):
    out = []
    for m in clip["marks"]:
        if m["joint"].endswith("ankle"):
            j = OURS.index(m["joint"])
            if exchanged and m["id"] in HN.EXCHANGED:
                j = ANK[1 - ANK.index(j)]
            out.append(dict(id=m["id"], t=m["t"], v=m["v"], j=j, xy=np.array(m["xy"], float), o=int(clip["offsets"][m["t"]]), H=clip["H"][m["t"], m["v"]]))
    return out


# ------------------------------------------------------------------ statistics
def auc(score, bad):
    n1, n0 = bad.sum(), (~bad).sum()
    return float((rankdata(score)[bad].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def boot(moment, f):
    """95% interval of f(rows) with whole moments redrawn."""
    rng = np.random.default_rng(SEED)
    u = np.unique(moment)
    where = [np.flatnonzero(moment == m) for m in u]
    x = np.array([f(np.concatenate([where[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(DRAWS)], float)
    return [float(q) for q in np.nanpercentile(x, [2.5, 97.5])]


def maha(e, S):
    return float(e @ np.linalg.solve(S, e))


# ------------------------------------------------------------------ A and B
def rows_2d(D, marks):
    R = []
    for m in marks:
        x, S = D["xy"][m["t"], m["v"], m["j"]], D["cov"][m["t"], m["v"], m["j"]]
        if np.isfinite(x).all():
            e = m["xy"] - x
            R.append(dict(id=m["id"], o=m["o"], joint=OURS[m["j"]], err=100 * float(np.linalg.norm(e)) / m["H"], conf=float(D["conf"][m["t"], m["v"], m["j"]]),
                          spread=100 * float(np.sqrt(np.linalg.eigvalsh(S)[-1])) / m["H"], d2=maha(e, S), d2_noise=maha(e, S + (0.02 * m["H"]) ** 2 * np.eye(2)),
                          d2_raw=maha(e, D["raw"][m["t"], m["v"], m["j"]])))
    return R


def test_a(R):
    out = {}
    for name, keep in PHASES.items():
        S = [r for r in R if keep(r["o"])]
        g = lambda k: np.array([r[k] for r in S])
        err, conf, spread, mom = g("err"), g("conf"), g("spread"), g("o")
        bad = err > BAD
        k = int(np.ceil(len(S) / 4))
        rec = dict(n=len(S), bad=int(bad.sum()), error_median=float(np.median(err)), error_p90=float(np.percentile(err, 90)),
                   confidence_median=float(np.median(conf)), spread_median=float(np.median(spread)))
        for key, s in (("confidence", -conf), ("spread", spread)):
            worst = np.argsort(-s, kind="stable")[:k]
            rec[key] = dict(spearman=float(spearmanr(s, err)[0]), auc=auc(s, bad), auc_ci=boot(mom, lambda i: auc(s[i], bad[i])),
                            dropped=k, bad_removed=int(bad[worst].sum()), good_lost=int((~bad[worst]).sum()))
        rec["auc_gain"] = rec["spread"]["auc"] - rec["confidence"]["auc"]
        rec["auc_gain_ci"] = boot(mom, lambda i: auc(spread[i], bad[i]) - auc(-conf[i], bad[i]))
        out[name] = rec
    err, spread = np.array([r["err"] for r in R]), np.array([r["spread"] for r in R])
    rng = np.random.default_rng(SEED)
    sh = [auc(rng.permutation(spread), err > BAD) for _ in range(DRAWS)]
    out["shuffled_auc"] = dict(mean=float(np.mean(sh)), range95=[float(q) for q in np.percentile(sh, [2.5, 97.5])])
    a = out["all"]
    out["verdict"] = "helps" if a["auc_gain_ci"][0] > 0 and a["spread"]["auc"] >= .7 else "does not help" if a["auc_gain_ci"][1] < .05 else "cannot tell"
    return out


def test_b(R):
    out = {}
    for name, keep in PHASES.items():
        S = [r for r in R if keep(r["o"])]
        rec = dict(n=len(S))
        for key, tag in (("d2", ""), ("d2_noise", "_with_2pct_mark_noise"), ("d2_raw", "_without_box_area_factor")):
            d = np.array([r[key] for r in S])
            f = lambda i: np.sqrt(np.median(d[i]) / (2 * np.log(2)))
            rec["inside_1_sigma" + tag] = float((d <= 1).mean())
            rec["inside_2_sigma" + tag] = float((d <= 4).mean())
            rec["sigma_factor" + tag] = float(f(np.arange(len(d))))
            if not tag:
                rec["sigma_factor_ci"] = boot(np.array([r["o"] for r in S]), f)
        out[name] = rec
    f = out["all"]["sigma_factor"]
    out["verdict"] = "honest" if .8 <= f <= 1.25 else "over-confident" if f > 1.25 else "under-confident"
    return out


# ------------------------------------------------------------------ C and D
def triangulate(cams, uv, S):
    """Least squares on whitened pixel error. Started from the rays (weighted and not); the lower cost wins."""
    L = [np.linalg.inv(np.linalg.cholesky(s)) for s in S]
    f = lambda X: np.concatenate([l @ (C.project(c, X) - u) for l, c, u in zip(L, cams, uv)])
    best = None
    for w in (np.ones(len(S)), np.array([1 / np.trace(s) for s in S])):
        A, b = np.zeros((3, 3)), np.zeros(3)
        for c, u, q in zip(cams, uv, w / w.sum()):
            d = C.unproject_dir(c, u)
            M = q * (np.eye(3) - np.outer(d, d))
            A += M
            b += M @ np.array(c["position"], float)
        r = least_squares(f, np.linalg.solve(A, b), method="lm", xtol=1e-10, ftol=1e-10)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def fit_noise(D, marks):
    """variance = a x covariance + b (in heights squared), Student-t with 3 degrees of freedom."""
    E, S = [], []
    for m in marks:
        x = D["xy"][m["t"], m["v"], m["j"]]
        if np.isfinite(x).all():
            E.append((m["xy"] - x) / m["H"])
            S.append(D["cov"][m["t"], m["v"], m["j"]] / m["H"] ** 2)
    E, S = np.array(E), np.array(S)

    def nll(p):
        M = np.exp(p[0]) * S + np.exp(p[1]) * np.eye(2)
        d = np.einsum("ni,nij,nj->n", E, np.linalg.inv(M), E)
        return float((.5 * np.log(np.linalg.det(M)) + 2.5 * np.log1p(d / 3)).sum())
    r = minimize(nll, [0.0, np.log(.02 ** 2)], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-7, maxiter=4000))
    return [float(np.exp(p)) for p in r.x]


def variances(D, H, method, noise=None):
    """-> (T,3,16,2,2) the variance each method believes in, px^2"""
    if method == "equal":
        return np.broadcast_to(np.eye(2), D["cov"].shape)
    if method == "confidence":
        return np.eye(2) / np.clip(D["conf"], 1e-3, None)[..., None, None]
    if method == "confidence odds":
        return np.eye(2) * (np.clip(1 - D["conf"], 1e-4, None) / np.clip(D["conf"], 1e-3, None))[..., None, None]
    if method == "covariance, size only":
        return np.eye(2) * (np.trace(D["cov"], axis1=-2, axis2=-1) / 2)[..., None, None]
    if method == "covariance":
        return D["cov"]
    if method == "fitted":          # noise: one (a, b) per moment, fitted without that moment
        return np.array([a * D["cov"][t] + b * (H[t] ** 2)[:, None, None, None] * np.eye(2) for t, (a, b) in enumerate(noise)])


def solve(D, clip, V, joints, keep=None, need=None):
    """-> X (T,16,3): each joint and moment from every angle that has it (and is kept)"""
    X = np.full((len(clip["offsets"]), 16, 3), np.nan)
    for t in range(len(X)):
        for j in joints:
            vs = [v for v in range(3) if np.isfinite(D["xy"][t, v, j]).all() and (keep is None or keep[t, v, j])]
            if len(vs) >= 2 and (need is None or (t, j) in need):
                X[t, j] = triangulate([clip["cams"][t][v] for v in vs], [D["xy"][t, v, j] for v in vs], [V[t, v, j] for v in vs])
    return X


def miss(clip, X, marks):
    out = []
    for m in marks:
        x = X[m["t"], m["j"]]
        out.append(100 * float(np.linalg.norm(C.project(clip["cams"][m["t"]][m["v"]], x) - m["xy"])) / m["H"] if np.isfinite(x).all() else np.nan)
    return np.array(out)


def held_out(D, clip, V, marks):
    e = np.full(len(marks), np.nan)
    for i, m in enumerate(marks):
        if np.isfinite(D["xy"][m["t"], :, m["j"]]).all():
            keep = np.ones(D["conf"].shape, bool)
            keep[m["t"], m["v"]] = False
            e[i] = miss(clip, solve(D, clip, V, [m["j"]], keep, {(m["t"], m["j"])}), [m])[0]
    return e


def filter_keep(D, H, by, moments=None):
    """Drop the ankles whose spread (or confidence) is in the worst quarter of all ankle detections, but keep the two best angles."""
    s = 100 * np.sqrt(np.linalg.eigvalsh(np.nan_to_num(D["cov"]))[..., -1]) / H[:, :, None] if by == "spread" else -D["conf"]
    s = np.where(np.isfinite(D["conf"]), s, np.nan)
    limit = np.nanpercentile(s[:, :, ANK], 75)
    keep = ~(s > limit)
    for t, j in itertools.product(range(len(s)), ANK):
        keep[t, np.argsort(np.nan_to_num(s[t, :, j], nan=np.inf), kind="stable")[:2], j] = True
    return keep, float(limit if by == "spread" else -limit), int((~keep[:, :, ANK]).sum())


def table(E, o):
    return {name: {k: dict(n=int(np.isfinite(e[s]).sum()), median=float(np.nanmedian(e[s])), p90=float(np.nanpercentile(e[s], 90)), over_10=int((e[s] > BAD).sum()))
                   for k, e in E.items()} for name, keep in PHASES.items() for s in [np.array([keep(x) for x in o])] if s.any()}


def compare(E, o, a, b):
    """a minus b, % of height: negative = a misses by less."""
    ok = np.isfinite(E[a]) & np.isfinite(E[b])
    x, y, mom = E[a][ok], E[b][ok], np.asarray(o)[ok]
    out = dict(n=int(ok.sum()), moments=len(set(mom)))
    for k, q in (("median", 50), ("p90", 90)):
        f = lambda i: np.percentile(x[i], q) - np.percentile(y[i], q)
        out[k] = float(f(np.arange(len(x))))
        out[k + "_ci"] = boot(mom, f)
    return out


def verdict(pairs):
    """plan.md, C"""
    good = [any(p[k + "_ci"][1] < 0 and p[k] <= -1 for k in ("median", "p90")) for p in pairs]
    worse = any(p[k + "_ci"][0] > 0 for p in pairs for k in ("median", "p90"))
    if all(good) and not worse:
        return "helps"
    return "does not help" if all(p[k + "_ci"][0] > -1 for p in pairs for k in ("median", "p90")) else "cannot tell"


def test_cd(D, clip, marks, extras=True):
    H, o = clip["H"], [m["o"] for m in marks]
    need = {(m["t"], m["j"]) for m in marks}
    noise = [fit_noise(D, [m for m in marks if m["t"] != t]) if any(m["t"] == t for m in marks) else (1.0, 1e-4) for t in range(len(H))]
    V = {k: variances(D, H, k, noise) for k in ("equal", "confidence", "covariance", "fitted")}
    E = {k: miss(clip, solve(D, clip, V[k], ANK, None, need), marks) for k in V}
    info = {}
    for by in ("spread", "confidence"):
        keep, limit, dropped = filter_keep(D, H, by)
        E[f"drop by {by}"] = miss(clip, solve(D, clip, V["equal"], ANK, keep, need), marks)
        info[by] = dict(limit=limit, dropped=dropped, of=int(np.isfinite(D["conf"][:, :, ANK]).sum()), used_in_scored_joints=int(sum((~keep[t, :, j]).sum() for t, j in need)))
    out = dict(n=len(marks), joints_solved=len(need), joints_with_three_angles=int(sum(np.isfinite(D["xy"][t, :, j]).all() for t, j in need)),
               fitted_noise=dict(a_sigma_factor=[float(np.sqrt(f([n[0] for n in noise if n != (1.0, 1e-4)]))) for f in (min, np.median, max)],
                                 b_pct_of_height=[float(100 * np.sqrt(f([n[1] for n in noise if n != (1.0, 1e-4)]))) for f in (min, np.median, max)]), filter=info)
    if extras:      # the room there is, and the baseline without information
        subsets = [c for r in (2, 3) for c in itertools.combinations(range(3), r)]
        allE = []
        for c in subsets:
            keep = np.zeros(D["conf"].shape, bool)
            keep[:, list(c)] = True
            allE.append(miss(clip, solve(D, clip, V["equal"], ANK, keep, need), marks))
        E["best angles, answer known"] = np.nanmin(np.array(allE), 0)
        E["single 2D detection"] = np.array([100 * float(np.linalg.norm(D["xy"][m["t"], m["v"], m["j"]] - m["xy"])) / m["H"] for m in marks])
        rng = np.random.default_rng(SEED)
        unit = D["cov"][:, :, ANK] / (H ** 2)[:, :, None, None, None]
        ok = np.isfinite(unit).all((-1, -2))
        sh = []
        for _ in range(SHUFFLES):
            u = unit.copy()
            u[ok] = unit[ok][rng.permutation(ok.sum())]
            W = D["cov"].copy()
            W[:, :, ANK] = u * (H ** 2)[:, :, None, None, None]
            e = miss(clip, solve(D, clip, W, ANK, None, need), marks)
            sh.append([np.nanmedian(e), np.nanpercentile(e, 90)])
        sh = np.array(sh)
        real = [np.nanmedian(E["covariance"]), np.nanpercentile(E["covariance"], 90)]
        out["shuffled"] = {k: dict(mean=float(sh[:, i].mean()), range95=[float(q) for q in np.percentile(sh[:, i], [2.5, 97.5])],
                                   share_of_shuffles_at_least_as_good=float((sh[:, i] <= real[i]).mean())) for i, k in enumerate(("median", "p90"))}
    out["table"] = table(E, o)
    pairs = [("covariance", "equal"), ("covariance", "confidence"), ("fitted", "equal"), ("fitted", "confidence"), ("fitted", "covariance"),
             ("drop by spread", "equal"), ("drop by spread", "drop by confidence")]
    P = {f"{a} minus {b}": compare(E, o, a, b) for a, b in pairs}
    out["differences"] = P
    out["verdict_C"] = verdict([P["covariance minus equal"], P["covariance minus confidence"]])
    out["verdict_C_fitted"] = verdict([P["fitted minus equal"], P["fitted minus confidence"]])
    out["verdict_D"] = verdict([P["drop by spread minus equal"], P["drop by spread minus drop by confidence"]])
    if extras:
        HO = {k: held_out(D, clip, V[k], marks) for k in V}
        out["held_out"] = dict(table=table(HO, o), differences={f"{a} minus {b}": compare(HO, o, a, b) for a, b in pairs[:4]})
    return out, E


# ------------------------------------------------------------------ side lines
def stand_in(D, clip):
    """The v1 body, projected, in place of the hand marks: a model, not truth."""
    ref = C.load_reference()
    M = [dict(id=f"{VIEWS[v]}_{o:+04d}", t=t, v=v, j=j, xy=C.project(clip["cams"][t][v], ref[o][OURS[j]]), o=o, H=clip["H"][t, v])
         for t, o in enumerate(int(x) for x in clip["offsets"]) for v in range(3) for j in BODY]
    out = {}
    for name, js in (("12 joints", BODY), ("ankles", ANK)):
        S = [m for m in M if m["j"] in js]
        R = rows_2d(D, S)
        E = {k: miss(clip, solve(D, clip, variances(D, clip["H"], k), js), S) for k in ("equal", "confidence", "covariance")}
        o = [m["o"] for m in S]
        out[name] = dict(A=test_a(R), B=test_b(R), C=table(E, o), differences={f"covariance minus {b}": compare(E, o, "covariance", b) for b in ("equal", "confidence")})
    return out


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return round(float(x), 4) if isinstance(x, (float, np.floating)) else x


def main():
    clip = HN.load_clip()
    D = load(clip)
    S = D["cov"][np.isfinite(D["conf"])]
    ref = C.load_reference()
    torso = [C.IDX[f"{s}_{p}"] for s in ("left", "right") for p in ("shoulder", "hip")]
    off = np.array([[100 * np.linalg.norm(D["xy"][t, v, torso].mean(0) - np.mean([C.project(clip["cams"][t][v], ref[int(o)][OURS[j]]) for j in torso], 0)) / clip["H"][t, v]
                     for v in range(3)] for t, o in enumerate(clip["offsets"])])
    marked = np.zeros(off.shape, bool)
    marked[tuple(np.array(clip["pictures"]).T)] = True
    res = dict(checks=dict(pictures=int(np.isfinite(D["conf"][:, :, 13]).sum()), joints=len(S), covariance_largest_asymmetry=float(np.abs(S[:, 0, 1] - S[:, 1, 0]).max()),
                           covariance_smallest_eigenvalue_px2=float(np.linalg.eigvalsh(S).min()), confidence_range=[float(np.nanmin(D["conf"])), float(np.nanmax(D["conf"]))],
                           torso_centre_to_v1_body_pct=dict(median=float(np.median(off)), largest=float(off.max()), largest_in_marked_pictures=float(off[marked].max())),
                           legs_renamed_pictures=D["legs_renamed"]))
    for name, ex in (("as_placed", False), ("names_exchanged", True)):
        marks = ankle_marks(clip, ex)
        R = rows_2d(D, marks)
        cd, E = test_cd(D, clip, marks)
        res[name] = dict(A=test_a(R), B=test_b(R), C=cd)
        if not ex:
            (HERE / "cases.json").write_text(json.dumps([rounded(dict(r, **{k: float(E[k][i]) for k in E})) for i, r in enumerate(R)], indent=0))
            keep = R
    fixed = load(clip, names="body")
    res["after_the_fact_names_from_v1_body"] = dict(legs_renamed_pictures=fixed["legs_renamed"])
    for name, ex in (("as_placed", False), ("names_exchanged", True)):
        marks = ankle_marks(clip, ex)
        R = rows_2d(fixed, marks)
        res["after_the_fact_names_from_v1_body"][name] = dict(A=test_a(R), B=test_b(R), C=test_cd(fixed, clip, marks)[0])
    res["after_review"] = {}
    for tag, d in (("project names", D), ("names from v1 body", fixed)):
        for name, ex in (("as_placed", False), ("names_exchanged", True)):
            m = ankle_marks(clip, ex)
            o = [x["o"] for x in m]
            E = {k: miss(clip, solve(d, clip, variances(d, clip["H"], k), ANK, None, {(x["t"], x["j"]) for x in m}), m)
                 for k in ("equal", "confidence", "confidence odds", "covariance", "covariance, size only")}
            blocks = [(x + 30) // 12 for x in o]
            res["after_review"][f"{tag}, {name}"] = dict(table=table(E, o)["all"], differences={
                "covariance minus confidence odds": compare(E, o, "covariance", "confidence odds"), "confidence odds minus equal": compare(E, o, "confidence odds", "equal"),
                "covariance minus equal, 12-frame blocks": compare(E, blocks, "covariance", "equal"),
                "covariance minus confidence odds, 12-frame blocks": compare(E, blocks, "covariance", "confidence odds")})
    # how many bad ankles are simply the other foot: within 10% of the other ankle's mark (as placed)
    M = {(m["id"], m["j"]): m for m in ankle_marks(clip, False)}
    big = [(i, j, m) for (i, j), m in M.items() if 100 * np.linalg.norm(D["xy"][m["t"], m["v"], j] - m["xy"]) / m["H"] > BAD and (i, j ^ 1) in M]
    other = [m for i, j, m in big if 100 * np.linalg.norm(D["xy"][m["t"], m["v"], j] - M[i, j ^ 1]["xy"]) / m["H"] <= BAD]
    res["bad_ankles_on_the_other_foot"] = dict(bad_with_both_ankles_marked=len(big), on_the_other_foot=len(other), near_contact=[sum(abs(m["o"]) <= 6 for m in x) for x in (other, [b[2] for b in big])],
                                               median_confidence=float(np.median([D["conf"][m["t"], m["v"], m["j"]] for m in other])),
                                               median_spread_pct=float(np.median([100 * np.sqrt(np.linalg.eigvalsh(D["cov"][m["t"], m["v"], m["j"]])[-1]) / m["H"] for m in other])))
    side = {}
    for name, kw in (("upright picture only", dict(which="upright")), ("raw left/right names", dict(names="raw"))):
        d2 = load(clip, **kw)
        for tag, ex in (("as_placed", False), ("names_exchanged", True)):
            m = ankle_marks(clip, ex)
            a, (c, _) = test_a(rows_2d(d2, m)), test_cd(d2, clip, m, extras=False)
            side[f"{name}, {tag}"] = dict(A=dict(a["all"], verdict=a["verdict"]), C=c["table"]["all"], differences=c["differences"], verdict_C=c["verdict_C"])
    obs = HN.observations(clip, np.zeros((31, 3), bool))
    sam = dict(xy=obs["xy"], conf=np.where(obs["shown"], 1.0, np.nan), cov=np.broadcast_to(np.eye(2), obs["xy"].shape + (2,)))
    for tag, ex in (("as_placed", False), ("names_exchanged", True)):
        m = ankle_marks(clip, ex)
        e = {"SAM 3D Body 2D, equal": miss(clip, solve(sam, clip, sam["cov"], ANK), m)}
        side[f"SAM 3D Body, {tag}"] = table(e, [x["o"] for x in m])
    res["side_lines"] = side
    res["stand_in_v1_body_NOT_TRUTH"] = stand_in(D, clip)
    (HERE / "results.json").write_text(json.dumps(rounded(res), indent=1))
    return clip, D, keep


if __name__ == "__main__":
    import pictures
    pictures.draw(*main())
