"""The current body fitter and the control, run through the hidden-foot harness (Pulisic).

    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/control/control.py        # writes results.json, fits.npz, runtime.json, hidden_feet.jpg here
    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/control/control.py --soft   # the sensitivity check only: writes sensitivity_soft.json

current   experiments/body/baseline/sam3d/fit_kick.py itself (its Fit class and fit() are imported, not copied). Only its STARTING POINT is rebuilt, in every fold, from the
          shown joints alone, because the stored one (tri_kick/body.json) was made with all the feet.
control   the same fit, then learned noise scales:
            1. run `current` to the end (its robust Cauchy error, its rejection of outliers);
            2. for every angle and joint (3 x 16) estimate a noise scale s, as a fraction of his pixel height, from that angle-and-joint's own shown residuals:
                 s^2 = (N0 * 0.03^2 + sum_t w_t |r_t|^2 / H_t^2) / (N0 + sum_t (2 - leverage_t))
               w_t = (c^2 + 2) / (c^2 + e_t^2), e_t = |r_t| / (s H_t), c = 3: the usual robust (Student t) weight, so one wild point cannot blow the scale up;
               leverage_t = how much of the residual the fit absorbed by bending to that very point (0 for a rejected point);
               N0 = 20 pulls the scale toward the current fitter's hand-set 3% with the strength of 10 observations;
               s is kept between 1% (floor: no joint can become infinitely trusted) and 15% of his height;
            3. refit with the new scales, redo the rejection with them, and repeat until no scale moves by 2% and no rejection changes (at most 15 rounds).
          The robust error and rejection were already in the current fitter; the learned scales are the new part.
          Hidden joints arrive as NaN with shown = False, are set to zero before any arithmetic, get no term and no residual, so they cannot enter a scale. An angle-and-joint with nothing shown keeps 3%.
control_soft   a sensitivity check, NOT the control: no hard rejection, a stiffer robust error instead (c = 2), same learned scales.

No hinges, joint limits, ground, time shifts or per-angle offsets. All constants were fixed before any hidden-foot score was seen."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/body/bodyfit/harness"))
import harness as HN  # noqa: E402  (first: it fixes the arithmetic threads and the path to experiments/body/baseline/sam3d)
import numpy as np  # noqa: E402
import common as C  # noqa: E402
import fit_kick as F  # noqa: E402
import triangulate_n as T  # noqa: E402

S0, S_MIN, S_MAX, N0 = F.SIG_FRAC, 0.01, 0.15, 20.0
CAUCHY, CAUCHY_SOFT = 3.0, 2.0
ROUNDS, TOL = 15, 0.02
I = C.IDX
BA = np.array([I[b[0]] for b in F.BONES])
BB = np.array([I[b[1]] for b in F.BONES])
BS = np.array([b[2] for b in F.BONES])


# ---------------------------------------------------------------- starting point from the shown joints only
_MEMO = {}   # results of pure calculations keyed by ALL their inputs, so a value made with a hidden joint can never be returned for a fold that hides it


def _tri(cams, us):
    k = (tuple((c["focal"], c.get("k1", 0), c.get("k2", 0), *c["position"], *np.ravel(c["rotation"])) for c in cams), np.asarray(us).tobytes())
    if k not in _MEMO:
        _MEMO[k] = T.tri_point(cams, us)
    return _MEMO[k]


def start(obs, cams):
    """triangulate_n.py's recipe (soft-L1 triangulation, at most one angle dropped per joint) on the shown joints; joints seen by fewer than two angles are
    filled by a straight line in time (held constant at the ends)."""
    nt = len(obs["offsets"])
    U, on = obs["xy"], obs["shown"]
    X = np.full((nt, 16, 3), np.nan)
    res = np.zeros((nt, 3, 16))
    dropped = np.zeros((nt, 16), bool)
    for t in range(nt):
        for j in range(16):
            vs = [v for v in range(3) if on[t, v, j]]
            if len(vs) >= 2:
                X[t, j], r = _tri([cams[t][v] for v in vs], [U[t, v, j] for v in vs])
                res[t, vs, j] = r

    def fill(X, ok):
        Y = X.copy()
        for j in range(16):
            g = ok[:, j] if ok[:, j].any() else np.isfinite(X[:, j, 0])
            for k in range(3):
                Y[:, j, k] = np.interp(np.arange(nt), np.where(g)[0], X[g, j, k])
        return Y

    def height(X, ok):
        early = [t for t, o in enumerate(obs["offsets"]) if o <= -20]
        good = [t for t in early if ok[t, [I["head"], I["left_ankle"], I["right_ankle"]]].all()] or early
        tall = float(np.median([F.K.height_of(X[t]) for t in good]))
        return np.array([[c["focal"] * tall / C.cam_z(c, C.hip_mid(dict(zip(C.OURS, X[t])))) for c in cams[t]] for t in range(nt)])
    have = np.isfinite(X[..., 0])
    H = height(fill(X, have), have)
    for t in range(nt):
        for j in range(16):
            if not on[t, :, j].all():
                continue
            cand = []
            for v in range(3):
                w = [k for k in range(3) if k != v]
                cw, uw = [cams[t][k] for k in w], [U[t, k, j] for k in w]
                xo, ro = _tri(cw, uw)
                p = C.project(cams[t][v], xo)
                held = np.inf if p is None else float(np.linalg.norm(p - U[t, v, j]))
                cand.append((float(np.mean(ro)), v, held, T.pred_sigma_px(cw, uw, xo, cams[t][v], T.SIGMA_PX), xo, ro, w))
            _, v, held, sg, xo, ro, w = min(cand, key=lambda q: q[0])
            if held / sg > T.DROP_Z and held > T.DROP_ABS_FRAC * H[t, v]:
                dropped[t, j] = True
                X[t, j] = xo
                res[t, w, j] = ro
                res[t, v, j] = held
    X0 = fill(X, have)
    H = height(X0, have)
    clean = have & ~dropped & ((res / H[:, :, None]).max(1) < .06)
    return X0, H, clean


def data(obs, cams):
    X0, H, clean = start(obs, cams)
    nt = len(obs["offsets"])
    clean = np.where(clean.any(0), clean, True)    # a joint with no clean moment at all: use the filled path
    return dict(offs=[int(o) for o in obs["offsets"]], X0=X0, U=np.where(obs["shown"][..., None], obs["xy"], 0.0), H=H, cams={(t, v): cams[t][v] for t in range(nt) for v in range(3)}, clean=clean)


def finite(what, *arrays):
    for a in arrays:
        assert np.isfinite(a).all(), f"{what}: not finite"


# ---------------------------------------------------------------- current
def current(obs, cams):
    D = data(obs, cams)
    R = F.fit(D, use=obs["shown"])
    finite("current fit", R["X"], R["L"], R["cost"], R["Z"][obs["shown"]])
    return R["X"], dict(rejected=int((obs["shown"] & ~R["on"]).sum()))


# ---------------------------------------------------------------- control
class ScaledFit(F.Fit):
    """fit_kick.Fit with one noise scale per moment, angle and joint (nt,3,16) in place of one per moment and angle. With equal scales it is the same function."""

    def __init__(s, D, smooth=1.0, use=None, order=2, sig_frac=S0):
        super().__init__(D, smooth, use, order, sig_frac)
        s.avail = s.on.copy()                          # what may be used at all; everything else is zeroed before any arithmetic
        s.U = np.where(s.avail[..., None], s.U, 0.0)
        finite("observations", s.U, D["H"], D["X0"])

    def set_scale(s, frac):
        finite("noise scales", frac)
        assert (frac > 0).all()
        s.frac = frac.copy()
        s.sj = s.D["H"][:, :, None] * frac[None]

    def system(s, X, L, c, jac=True):
        uv, J = s.proj(X)
        r = np.where(s.avail[..., None], uv - s.U, 0.0)
        finite("residuals", r)
        e2 = (r ** 2).sum(-1) / s.sj ** 2
        cost = float((c ** 2 * np.log1p(e2 / c ** 2) * s.on).sum())
        w = s.on / (1 + e2 / c ** 2)
        d = X[:, BA] - X[:, BB]
        ln = np.linalg.norm(d, axis=-1)
        rb = ln - L
        cost += float((rb ** 2 / BS ** 2).sum())
        acc = np.einsum("it,tjk->ijk", s.Ds, X)
        cost += float((acc ** 2 / s.sd[:, None] ** 2).sum())
        cost += sum((L[p] - L[q]) ** 2 for p, q in F.SYM) / F.SIG_SYM ** 2
        finite("cost", cost)
        if not jac:
            return cost
        A = np.zeros((s.N, s.N))
        A[:s.n, :s.n] = s.As
        G = np.zeros(s.N)
        G[:s.n] = s.As @ X.ravel()
        W = w / s.sj ** 2
        o = np.arange(s.n).reshape(s.nt, 16, 3)
        G[:s.n] += np.einsum("tvj,tvjab,tvja->tjb", W, J, r).ravel()
        np.add.at(A, (o[..., :, None], o[..., None, :]), np.einsum("tvj,tvjab,tvjac->tjbc", W, J, J))
        u = d / ln[..., None]
        g = np.concatenate([u, -u, -np.ones(ln.shape + (1,))], -1)                              # (nt, nb, 7)
        ii = np.concatenate([o[:, BA], o[:, BB], np.broadcast_to((s.n + np.arange(s.nb))[None, :, None], ln.shape + (1,))], -1)
        np.add.at(A, (ii[..., :, None], ii[..., None, :]), g[..., :, None] * g[..., None, :] / BS[:, None, None] ** 2)
        np.add.at(G, ii, g * (rb / BS ** 2)[..., None])
        for p, q in F.SYM:
            k = [s.n + p, s.n + q]
            A[np.ix_(k, k)] += np.array([[1, -1], [-1, 1]]) / F.SIG_SYM ** 2
            G[k] += np.array([1, -1]) * (L[p] - L[q]) / F.SIG_SYM ** 2
        finite("normal equations", A, G)
        return cost, A, G, r, J, w

    def innovations(s, X, L, c):
        """As fit_kick.Fit.innovations, with the per-joint scale. Also keeps the residuals and leverages for learn()."""
        _, A, _, r, J, w = s.system(X, L, c)
        P = np.linalg.inv(A)
        s.Pcov = P
        Z = np.zeros(s.on.shape)
        o = np.arange(s.n).reshape(s.nt, 16, 3)
        s.lev = np.zeros(s.on.shape)
        s.r2 = (r ** 2).sum(-1)

        def dist(t, v, js):
            m = 2 * len(js)
            Jm = np.zeros((m, 3 * len(js)))
            for k, j in enumerate(js):
                Jm[2 * k:2 * k + 2, 3 * k:3 * k + 3] = J[t, v, j]
            ii = o[t, js].ravel()
            Hm = Jm @ P[np.ix_(ii, ii)] @ Jm.T
            var = np.repeat(s.sj[t, v, js] ** 2, 2)
            wt = np.repeat(w[t, v, js], 2) / var
            if len(js) == 1:
                s.lev[t, v, js[0]] = np.trace(Hm * wt)
            M = np.linalg.inv(np.eye(m) - Hm * wt)
            rl = M @ r[t, v, js].ravel()
            S = np.diag(var) + M @ Hm
            return float(np.sqrt(max(0, rl @ np.linalg.solve(S, rl)) / len(js)))
        for t, v, j in np.argwhere(s.allowed):
            Z[t, v, j] = dist(t, v, [j])
        Zp = Z.copy()
        for t in range(s.nt):
            for v in range(3):
                for p in F.PAIRS:
                    if s.allowed[t, v, list(p)].all() and min(Z[t, v, list(p)]) > 2.5:
                        Zp[t, v, list(p)] = np.maximum(Z[t, v, list(p)], dist(t, v, list(p)))
        finite("rejection distances and leverages", Zp, s.lev, s.r2)
        return Zp

    def learn(s, c):
        """New scale per angle and joint from the shown residuals (see the top of this file)."""
        a = s.allowed
        e2 = s.r2 / s.sj ** 2
        w = (c ** 2 + 2) / (c ** 2 + e2)
        num = (w * s.r2 / s.D["H"][:, :, None] ** 2 * a).sum(0)
        den = ((2 - np.clip(s.lev, 0, 2)) * a).sum(0)
        new = np.clip(np.sqrt((N0 * S0 ** 2 + num) / (N0 + den)), S_MIN, S_MAX)
        finite("learned scales", num, den, new)
        return new


def _learned(obs, cams, reject, c):
    D = data(obs, cams)
    shown = obs["shown"]
    R = F.fit(D, use=shown)
    X, L = R["X"], R["L"]
    s = ScaledFit(D, use=shown)
    s.allowed = shown.copy()
    s.on = R["on"].copy() if reject else shown.copy()
    s.set_scale(np.full((3, 16), S0))
    if not reject:
        X, L, _ = s.solve(X, L, c)
    Z = s.innovations(X, L, c)
    for rnd in range(ROUNDS):
        new = s.learn(c)
        moved = float(np.abs(new / s.frac - 1).max())
        s.set_scale(new)
        X, L, _ = s.solve(X, L, c)
        Z = s.innovations(X, L, c)
        changed = 0
        if reject:
            on = shown & np.where(s.on, Z <= F.REJECT, Z <= F.READMIT)
            if rnd > ROUNDS // 2:
                on &= s.on                           # late rounds only remove, as in fit_kick
            changed = int((on != s.on).sum())
            if changed:
                s.on = on
                X, L, _ = s.solve(X, L, c)
                Z = s.innovations(X, L, c)
        if moved < TOL and not changed:
            break
    seen = shown.any(0)
    finite("control fit", X, L)
    return X, dict(rejected=int((shown & ~s.on).sum()), rounds=rnd + 1, last_move=round(moved, 4),
                   scale_pct=[[round(100 * float(s.frac[v, j]), 3) if seen[v, j] else None for j in range(16)] for v in range(3)])


def control(obs, cams):
    return _learned(obs, cams, True, CAUCHY)


def control_soft(obs, cams):
    return _learned(obs, cams, False, CAUCHY_SOFT)


# ---------------------------------------------------------------- checks
def checks(clip):
    obs = HN.observations(clip, np.zeros((len(clip["offsets"]), 3), bool))
    X, _ = current(obs, clip["cams"])
    b = json.loads((ROOT / "experiments/body/baseline/sam3d/fit_kick/body.json").read_text())["moments"]
    ref = np.array([[b[str(o)]["joints"][n] for n in C.OURS] for o in clip["offsets"]])
    d = np.linalg.norm(X - ref, axis=-1) * 1000
    Y, _ = F.fit(F.load())["X"], 0
    out = dict(full_data_vs_stored_fit_mm=dict(largest=round(float(d.max()), 3), median=round(float(np.median(d)), 3), tolerance_mm=1.0, passed=bool(d.max() < 1.0)),
               original_code_rerun_vs_stored_fit_mm=round(float(np.linalg.norm(Y - ref, axis=-1).max() * 1000), 3))
    # with equal scales the generalised fit must be the original fit
    D = data(obs, clip["cams"])
    a, g = F.Fit(D, use=obs["shown"]), ScaledFit(D, use=obs["shown"])
    g.allowed = obs["shown"].copy()
    g.set_scale(np.full((3, 16), S0))
    L = F.lengths(X)
    p, q = a.system(X, L, 3.0), g.system(X, L, 3.0)
    out["scaled_fit_equals_original_when_scales_equal"] = bool(np.isclose(p[0], q[0], rtol=1e-10) and np.allclose(p[1], q[1], rtol=1e-9, atol=1e-6) and np.allclose(p[2], q[2], rtol=1e-8, atol=1e-5)
                                                               and np.allclose(a.innovations(X, L, 3.0), g.innovations(X, L, 3.0), rtol=1e-7, atol=1e-8))
    # made-up body, 2 px noise: does each fitter find the known path? and are scales learned where one angle-and-joint is made noisier?
    syn, true = HN.synthetic(2.0, 3.0)
    rng = np.random.default_rng(HN.SEED + 1)
    syn["xy"][:, 1, I["left_ankle"]] += rng.normal(0, 8, (len(true), 2))
    o2 = HN.observations(syn, np.zeros((len(true), 3), bool))
    out["made_up_body_2px_noise_side_left_ankle_8px_more"] = {}
    for fn in (current, control, control_soft):
        X2, info = fn(o2, syn["cams"])
        e = np.linalg.norm(X2 - true, axis=-1) * 100
        out["made_up_body_2px_noise_side_left_ankle_8px_more"][fn.__name__] = dict(
            median_cm=round(float(np.median(e)), 2), left_ankle_median_cm=round(float(np.median(e[:, I["left_ankle"]])), 2),
            scale_pct_left_ankle_live_side_front=[info["scale_pct"][v][I["left_ankle"]] for v in range(3)] if "scale_pct" in info else None)
    # a hidden joint must have no influence: put nonsense in the clip where it is hidden
    fold = next(f for f in HN.make_folds(clip) if f["name"] == "window 12 frames from -10")
    bad = dict(clip, xy=clip["xy"].copy())
    for t, v in np.argwhere(fold["hide"]):
        bad["xy"][t, v, HN.FJ] = 7.0
    o3, o4 = HN.observations(clip, fold["hide"]), HN.observations(bad, fold["hide"])
    out["nonsense_in_hidden_joints_changes_nothing"] = {fn.__name__: bool((fn(o3, clip["cams"])[0] == fn(o4, clip["cams"])[0]).all()) for fn in (current, control)}
    # left/right names are decided inside every test from the shown joints; with nothing hidden they must be the pipeline's
    folds = HN.make_folds(clip)
    out["names_with_nothing_hidden_equal_the_pipeline"] = bool((HN.name_sides(clip["xy"], clip["cams"])[0] == clip["old_exchanged"]).all())
    out["names_from_shown_joints_only"] = HN.naming_report(clip, folds)
    return out


# ---------------------------------------------------------------- results
def weights_summary(info, folds):
    full = info[0]["scale_pct"]
    W = {v: {n: full[k][j] for j, n in enumerate(C.OURS)} for k, v in enumerate(HN.VIEWS)}
    A = np.array([[[np.nan if x is None else x for x in q] for q in f["scale_pct"]] for f in info], float)
    lo, hi = np.nanmin(A, 0), np.nanmax(A, 0)
    return dict(note="noise scale, % of his height; the current fitter uses 3.0 everywhere; larger = trusted less; pull on the fit goes as (3/scale)^2",
                nothing_hidden=W, range_over_folds={v: {n: [round(float(lo[k, j]), 2), round(float(hi[k, j]), 2)] for j, n in enumerate(C.OURS)} for k, v in enumerate(HN.VIEWS)},
                rounds=[int(min(f["rounds"] for f in info)), int(max(f["rounds"] for f in info))], folds_stopped_at_the_round_limit=int(sum(f["rounds"] == ROUNDS for f in info)))


def chart(common, bar):
    """Primary truth only: hand marks with the two suspect pictures' names exchanged, and automatic joints. 90th percentiles, pooled and by scheme."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"no_body": "#9a9a94", "current": "#2a78d6", "control": "#eb6834"}
    lab = {"no_body": "no body", "current": "current", "control": "control"}
    groups = {"pooled": "all tests pooled\n(mostly windows)", "angle": "one angle\nhidden", "window": "all angles,\n4 to 12 frames", "marked": "one marked\nmoment"}
    T = common["table"]
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.8), sharey=True)
    for row, (truth, title) in zip(ax, (("hand exchanged", "hand marks"), ("auto", "automatic joints (self-consistency)"))):
        for a, kind in zip(row, ("ankle", "toe")):
            k = f"{truth}/{kind}"
            for g, s in enumerate(groups):
                for i, m in enumerate(col):
                    y = T[m][k][s]["p90_pct"]
                    a.bar(g * 3.7 + i, y, .9, color=col[m], label=lab[m] if g == 0 else None)
                    a.text(g * 3.7 + i, y + .5, f"{y:.1f}", ha="center", va="bottom", fontsize=8.5, color="#222")
            b = bar[k]["hidden_p90_at_most"]
            a.plot([-.5, 2.5], [b, b], color="#222", lw=1.6, ls="--", label="to beat")
            a.text(-.6, b, f"{b:.1f}", ha="right", va="center", fontsize=9, color="#222")
            a.set_xticks([g * 3.7 + 1 for g in range(4)], [f"{t}\n{T['control'][k][s]['n']} cases" for s, t in groups.items()], fontsize=8.5)
            a.set_title(f"{title}, {kind}s", loc="left", fontsize=11)
            a.spines[["top", "right"]].set_visible(False)
            a.tick_params(length=0)
            a.set_xlim(-1.9, 13.8)
        row[0].set_ylabel("90th percentile error,\n% of his height")
    ax[0, 0].legend(frameon=False, loc="upper right", ncols=4, fontsize=9)
    fig.suptitle("Pulisic: hidden feet, 90th percentile error, same cases for every method", x=.07, ha="left", fontsize=13)
    fig.text(.07, .012, "Hand marks: left/right names exchanged in live -12 and side -14. The same mark counts once for every test that hides it.", fontsize=8.5, color="#555")
    fig.subplots_adjust(left=.07, right=.99, top=.9, bottom=.12, wspace=.03, hspace=.42)
    fig.savefig(HERE / "hidden_feet.jpg", dpi=140)


def bars(rows):
    """The numbers the jointed body must meet, from unrounded statistics of the control on every hidden case (it answers all of them).
    Primary hand truth: left/right names exchanged in the two suspect pictures. Marks as placed: sensitivity only."""
    out = {}
    for name, (truth, key) in HN.TRUTHS.items():
        for kind in ("ankle", "toe"):
            R = [r for r in rows if r["truth"] == truth and r["kind"] == kind]
            H, S = [r for r in R if r["hidden"]], [r for r in R if not r["hidden"] and r["scheme"] != "none"]
            q = lambda Q: HN.stats(Q, key)
            out[f"{name}/{kind}"] = dict(primary=name != "hand as placed", hidden_p90_at_most=.75 * q(H)["p90_pct"], shown_median_at_most=1.05 * q(S)["median_pct"],
                                         contact_hidden_p90_at_most=q([r for r in H if r["phase"] == "contact"])["p90_pct"],
                                         by_scheme_75_percent={s: .75 * q([r for r in H if r["scheme"] == s])["p90_pct"] for s in HN.SCHEMES})
    return out


def ratio(rows, a, b, truth, kind, key="pct", B=2000):
    """90th percentile of a over that of b on hidden feet, with a 90% interval from resampling moments (offsets).
    EXPLORATORY: moments are resampled singly, but windows overlap and neighbouring moments are alike, so the interval is too narrow."""
    get = lambda m: np.array([(r["offset"], r[key]) for r in rows[m] if r["hidden"] and r["truth"] == truth and r["kind"] == kind])
    A, Q = get(a), get(b)
    by = [np.where(A[:, 0] == o)[0] for o in np.unique(A[:, 0])]
    rng = np.random.default_rng(HN.SEED)
    f = lambda i: np.percentile(A[i, 1], 90) / np.percentile(Q[i, 1], 90)
    boot = [f(np.concatenate([by[k] for k in rng.integers(len(by), size=len(by))])) for _ in range(B)]
    return dict(ratio=round(float(f(np.arange(len(A)))), 3), interval_90=[round(float(x), 3) for x in np.percentile(boot, [5, 95])], moments=len(by))


def soft():
    R = HN.run({"control_soft": control_soft}, HN.load_clip())
    (HERE / "sensitivity_soft.json").write_text(json.dumps(dict(note="sensitivity check, not the control: no hard rejection, stiffer robust error (c = 2), same learned scales", summary=HN.summarise(R["rows"]["control_soft"]),
                                                                learned_scales=weights_summary(R["info"]["control_soft"], R["folds"])), indent=1))


def main():
    if "--soft" in sys.argv:
        return soft()
    t0 = time.perf_counter()
    clip = HN.load_clip()
    chk = checks(clip)
    print(json.dumps(chk, indent=1), flush=True)
    assert chk["full_data_vs_stored_fit_mm"]["passed"] and chk["names_with_nothing_hidden_equal_the_pipeline"] and all(chk["nonsense_in_hidden_joints_changes_nothing"].values())
    fitters = {"no_body": HN.no_body, "current": current, "control": control}
    R = HN.run(fitters, clip)
    S = {m: HN.summarise(r) for m, r in R["rows"].items()}
    common = HN.summarise_common(R["rows"])
    bar = bars(R["rows"]["control"])
    res = dict(clip="Pulisic", unit="percent of his height in the picture; px = pixels", truth=dict(hand="the person's blind marks: real truth, few", auto="the hidden automatic joint: self-consistency, not accuracy"),
               folds=[dict(scheme=f["scheme"], name=f["name"], hidden_pictures=int(f["hide"].sum())) for f in R["folds"]], checks=chk, headline_same_cases=common, pooled_means=HN.POOLED, summary=S,
               ratio_note="exploratory (moments resampled singly; windows overlap)",
               control_over_current_hidden_p90={**{f"{t}/{k}": ratio(R["rows"], "control", "current", t, k) for t in ("hand", "auto") for k in ("ankle", "toe")},
                                                **{f"hand/{k}, two pictures exchanged": ratio(R["rows"], "control", "current", "hand", k, "pct_exchanged") for k in ("ankle", "toe")}},
               numbers_to_beat=bar, learned_scales={m: weights_summary(R["info"][m], R["folds"]) for m in ("control",)},
               fit_info={m: R["info"][m] for m in ("current", "control")},
               hand_cases={m: [{k: (round(x, 3) if isinstance(x, float) and np.isfinite(x) else None if isinstance(x, float) else x) for k, x in r.items() if k not in ("truth", "phase", "kind")}
                               for r in rows if r["truth"] == "hand" and (r["hidden"] or r["scheme"] == "none")] for m, rows in R["rows"].items()})
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(HERE / "fits.npz", offsets=clip["offsets"], joints=np.array(C.OURS), folds=np.array([f["name"] for f in R["folds"]]), hide=np.array([f["hide"] for f in R["folds"]]),
                        **{f"X_{m}": x.astype(np.float32) for m, x in R["X"].items()})
    (HERE / "runtime.json").write_text(json.dumps(dict(note="kept out of results.json, which is identical on every run", whole_run_seconds=round(time.perf_counter() - t0),
                                                       seconds_per_fit={m: dict(median=round(float(np.median(s)), 1), max=round(max(s), 1)) for m, s in R["seconds"].items()}), indent=1))
    chart(common, bar)
    HN.print_common(common)
    for k in ("hand/ankle", "hand/toe", "auto/ankle", "auto/toe"):
        for m in fitters:
            d = S[m][k]
            f = lambda q: (f"{q['median_pct']:.2f}/{q['p90_pct']:.2f}" if q["n"] else "-") + f" n{q['n']}" + (f" undef{q['undefined']}" if q["undefined"] else "")
            print(f"{k:11s}{m:13s} hidden {f(d['hidden'])} | shown {f(d['shown'])} | none {f(d['nothing_hidden'])} | " + ", ".join(f"{s} {f(q)}" for s, q in d["hidden_by_scheme"].items()))
            print(" " * 24, ", ".join(f"{s} {f(q)}" for s, q in d["hidden_by_phase"].items()), "|", ", ".join(f"{s} {f(q)}" for s, q in d["hidden_by_angle_hidden"].items()))
            if k.startswith("hand"):
                print(" " * 24, "exchanged", f(d["two_pictures_exchanged"]["hidden"]), "shown", f(d["two_pictures_exchanged"]["shown"]), "| toe raw", f(d["toe_not_pushed"]["hidden"]))
    print(json.dumps(bar, indent=1), json.dumps(res["learned_scales"]["control"]["nothing_hidden"]), (HERE / "runtime.json").read_text())


if __name__ == "__main__":
    main()
