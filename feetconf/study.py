"""Does any feature predict the model's 2D foot error? Rank correlations, tiny sigma models, both cross-clip directions and leave-one-shot-out. Writes cache/study.json and two figures."""
import itertools, json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from errors import table, extend, stamp, CA, HERE
EXT = .15                                    # boot tip beyond the model's big-toe point, in foot lengths (one value for both clips; see summary)
NU = 4.                                      # Student-t tails: like the fit's Cauchy loss, a few wild misses must not set the scale
LOGF = {"speed", "jerk", "swing_speed", "streak", "limb_odd", "feet_apart", "edge_dist", "zigzag"}; EPS = dict(speed=.01, jerk=.005, swing_speed=.01, streak=.005, limb_odd=.05, feet_apart=.05, edge_dist=.01, zigzag=.05)


def val(r, k):
    if k == "is_toe": return float(r["joint"] == "toe")
    if k == "jerk_step": x = r["f"]["jerk"]; return np.nan if x is None else float(np.log(x * (2 if r["clip"] == "pulisic" else 1) + .005))      # not divided by the video frames between two sampled pictures
    x = r["f"][k]
    if x is None: return np.nan
    if k == "outside_own": return float(np.clip(x, 0, .3))
    return float(np.log(x + EPS[k])) if k in LOGF else float(x)


def X(rows, ks): return np.array([[val(r, k) for k in ks] for r in rows], float).reshape(len(rows), len(ks))


def marked(R):
    M = [r for r in R if "d" in r]; e = extend(M, EXT)
    for r, z in zip(M, e): r["e"] = z / r["H"]; r["s_mark"] = r["sm"] / r["H"]; r["e_raw"] = float(np.linalg.norm(r["d"])) / r["H"]
    return M


class Sigma:
    """log sigma (per axis, fraction of his height) = b0 + b . z(features); 2D Student-t likelihood with the marks' own sd added; ridge on b. Missing features count as the training mean.
    Inputs are clipped to the training range: outside it the model does not extrapolate."""
    def __init__(s, ks, ridge=2., clip=True): s.ks, s.ridge, s.clip = list(ks), ridge, clip
    def z(s, rows):
        A = X(rows, s.ks); A = np.where(np.isfinite(A), A, s.m)
        if s.clip: A = np.clip(A, s.lo, s.hi)
        return (A - s.m) / s.sd
    def fit(s, rows):
        A = X(rows, s.ks); s.m = np.nanmean(A, 0); s.sd = np.nanstd(A, 0) + 1e-6; s.lo, s.hi = np.nanmin(A, 0), np.nanmax(A, 0); Z = s.z(rows); e = np.array([r["e"] for r in rows]); sm = np.array([r["s_mark"] for r in rows])
        f = lambda b: -loglik(e, sm, np.exp(b[0] + Z @ b[1:])).sum() + s.ridge * (b[1:] ** 2).sum(); s.b = min((minimize(f, np.r_[c, np.zeros(len(s.ks))], method="BFGS") for c in (-3.5, -4.5)), key=lambda q: q.fun).x; return s   # noqa: E731
    def __call__(s, rows): return np.exp(s.b[0] + s.z(rows) @ s.b[1:])


def loglik(e, sm, s):
    v = s ** 2 + sm ** 2; return -np.log(v) - (NU + 2) / 2 * np.log1p(e ** 2 / v / NU)


def judge(rows, s):
    e = np.array([r["e"] for r in rows]); sm = np.array([r["s_mark"] for r in rows]); t = np.hypot(s, sm); return dict(loglik=round(float(loglik(e, sm, s).mean()), 3), spearman=round(float(spearmanr(s, e)[0]), 2) if np.ptp(s) > 1e-9 else None, within1=round(float((e < t).mean()), 2), within2=round(float((e < 2 * t).mean()), 2), n=len(rows), sigma_pct=[round(float(z) * 100, 1) for z in np.percentile(s, (10, 50, 90))])


SETS = {"one constant": None, "constant": [], "speed": ["speed"], "swing_speed": ["swing_speed"], "jerk": ["jerk"], "streak": ["streak"], "sharp": ["sharp"], "outside_own": ["outside_own"], "limb_odd": ["limb_odd"], "foot_foreshort": ["foot_foreshort"], "shank_foreshort": ["shank_foreshort"], "log_H": ["log_H"], "feet_apart": ["feet_apart"], "seg_conf": ["seg_conf"],
        "jerk_step": ["jerk_step"], "jerk+outside_own": ["jerk", "outside_own"], "speed+jerk": ["speed", "jerk"], "jerk+limb_odd": ["jerk", "limb_odd"], "jerk+shank_foreshort": ["jerk", "shank_foreshort"], "jerk+streak": ["jerk", "streak"], "speed+jerk+limb_odd": ["speed", "jerk", "limb_odd"], "jerk+shank_foreshort+log_H": ["jerk", "shank_foreshort", "log_H"], "speed+jerk+outside_own+limb_odd": ["speed", "jerk", "outside_own", "limb_odd"]}


def cols(n): return [] if SETS[n] is None else ["is_toe"] + SETS[n]                            # 'constant' = one level for ankles and one for toes; 'one constant' = a single level


def loso(v, ks):
    """Each shot of one clip predicted by a model learned on its other shots."""
    L = []
    for h in sorted({q["shot"] for q in v}): te = [q for q in v if q["shot"] == h]; L.append((te, Sigma(ks).fit([q for q in v if q["shot"] != h])(te)))
    return judge(sum([q[0] for q in L], []), np.concatenate([q[1] for q in L]))


def pick_score(a): return a[1], loso(*a)["loglik"]


def pick(cl, c, ex, most=2):
    """Features chosen by clip c's own marks alone: every set of up to two features, scored by leave-one-shot-out inside c. Only features that exist in both clips and vary in c are offered (that needs no marks)."""
    ok = [k for k in cl[c][0]["f"] if k not in ("player_px", "model_2d_3d_px", "speed_px") and all(any(r["f"][k] is not None for r in v) for v in cl.values()) and len({r["f"][k] for r in cl[c]} - {None}) > 1]
    S = sorted(ex.map(pick_score, [(cl[c], ["is_toe", *q]) for n in range(most + 1) for q in itertools.combinations(ok, n)], chunksize=8), key=lambda q: -q[1]); return dict(picked=S[0][0][1:], loglik=S[0][1], sets_tried=len(S), next_best=[[q[0][1:], q[1]] for q in S[1:6]], jerk_alone=next([i + 1, q[1]] for i, q in enumerate(S) if q[0] == ["is_toe", "jerk"]), rank_note="jerk_alone = its place among the sets, its score")


def boot(a, b, g, n=400):
    """90 % interval of Spearman's rho, resampling runs of neighbouring marked pictures (g = block label), not single marks."""
    rng = np.random.default_rng(0); u = np.unique(g); ix = {q: np.nonzero(g == q)[0] for q in u}; r = []
    for _ in range(n): i = np.concatenate([ix[q] for q in rng.choice(u, len(u))]); r.append(spearmanr(a[i], b[i])[0])
    return [round(float(z), 2) for z in np.nanpercentile(r, (5, 95))]


def main():
    R = table(); M = marked(R); cl = {c: [r for r in M if r["clip"] == c] for c in ("ronaldo", "pulisic")}; out = dict(stamp=stamp("errors", "study"), extension=EXT, n={c: len(v) for c, v in cl.items()}, no_jerk_first_or_last_picture={c: sum(r["f"]["jerk"] is None for r in v) for c, v in cl.items()}, rank={}, sets={})
    for k in M[0]["f"]:
        if k in ("player_px", "model_2d_3d_px", "speed_px"): continue
        o = {}
        for c, v in cl.items():
            for j in ("ankle", "toe"):
                q = [r for r in v if r["joint"] == j and r["f"][k] is not None]
                if len(q) < 10 or np.ptp([r["f"][k] for r in q]) == 0: continue
                a, e = np.array([r["f"][k] for r in q], float), np.array([r["e"] for r in q]); g = np.array([f"{r['shot']}{int(np.floor(r['t'] / .06))}" for r in q]); ws = [(spearmanr(a[m], e[m])[0], m.sum()) for s in {r["shot"] for r in q} for m in [np.array([r["shot"] == s for r in q])] if np.ptp(a[m]) > 0]
                o[f"{c} {j}"] = dict(rho=round(float(spearmanr(a, e)[0]), 2), ci90=boot(a, e, g), within_shot=round(float(np.average([w[0] for w in ws], weights=[w[1] for w in ws])), 2), n=len(q))
        out["rank"][k] = o
    print(f"{'feature':20s}" + "".join(f"{c:>34s}" for c in ("ronaldo ankle", "ronaldo toe", "pulisic ankle", "pulisic toe")))
    for k, o in sorted(out["rank"].items(), key=lambda z: -np.mean([abs(q["rho"]) for q in z[1].values()])): print(f"{k:20s}" + "".join(f"{(str(o[c]['rho']) + ' ' + str(o[c]['ci90']) + ' w' + str(o[c]['within_shot'])) if c in o else '-':>34s}" for c in ("ronaldo ankle", "ronaldo toe", "pulisic ankle", "pulisic toe")))
    print(f"\n{'model':32s} {'R->P':>40s} {'P->R':>40s} {'LOSO R':>7s} {'LOSO P':>7s}")
    for n in SETS:
        ks = cols(n); r = {}
        for a, b in (("ronaldo", "pulisic"), ("pulisic", "ronaldo")): s = Sigma(ks).fit(cl[a]); r[f"{a}->{b}"] = judge(cl[b], s(cl[b])); r[f"{a}->{b}"]["b"] = dict(zip(["b0"] + ks, s.b.round(2).tolist()))
        for c, v in cl.items(): r[f"loso {c}"] = loso(v, ks)
        out["sets"][n] = r; sh = lambda q: f"{q['loglik']:.3f} rho {q['spearman']} in1/2 {q['within1']}/{q['within2']} s{q['sigma_pct'][1]}"   # noqa: E731
        print(f"{n:32s} {sh(r['ronaldo->pulisic']):>42s} {sh(r['pulisic->ronaldo']):>42s} {r['loso ronaldo']['loglik']:7.3f} {r['loso pulisic']['loglik']:7.3f}")
    with ProcessPoolExecutor(8, mp_context=mp.get_context("spawn")) as ex: out["picked_on_one_clip"] = {c: pick(cl, c, ex) for c in cl}
    for a, b in (("ronaldo", "pulisic"), ("pulisic", "ronaldo")): q = out["picked_on_one_clip"][a]; q["on the other clip"] = judge(cl[b], Sigma(["is_toe", *q["picked"]]).fit(cl[a])(cl[b])); print("picked on", a, q)
    (CA / "study.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
