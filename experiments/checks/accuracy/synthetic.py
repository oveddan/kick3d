"""3. Synthetic end to end. The adopted body is declared true, filmed by the real cameras at the real picture times, spoiled like the real 2D joints, and put through the same start + fit.
Spoiling, per trial:
  2D     the real fit's own residuals of that shot (all 16 joints of a picture together, gross outliers included), as a share of his height, shot-constant part removed, divided by sqrt(1 - leverage) to undo the fit's
         own absorption; slid by a few pictures (sd 3) and turned by one random in-plane rotation or mirror per shot. So tails, joint-to-joint and picture-to-picture correlation and the share of outliers are the real ones.
  swaps  a picture's legs or arms get swapped labels as often as the fit had to swap them in that shot
  camera constant pan, tilt (px, normal) and zoom (px at 500 px from the centre) per shot, sd = median held-out paint error of that shot, plus independent jitter per picture at 0.3 of it
  clock  uniform within +-0.5 frame of each shot (the ball fit claims 0.03-0.06 frame, so this is generous)
What it cannot contain: errors shared by several shots, and any motion the spline model cannot express (tested separately with a looser, faster 'truth')."""
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mpc
from scipy.interpolate import CubicSpline
from acc import *

PAINT_P = None; TG = np.arange(-.46, .4601, .02); TV = np.arange(-.1, .1001, .005); RAD = 500.; FEET = [I[n] for n in ("left_ankle", "right_ankle", "left_toe", "right_toe")]
G = {}
# each shot's median held-out paint error, px, from the camera file of the fit (v2 pitch_level: per picture, the median over markings each left out in turn)
HELD = [round(float(np.median([e["heldout_rms_px"] for e in TF.L.load(TF.L.CAMS)["views"][s]["frames"].values() if e.get("heldout_rms_px") is not None])), 2) for s in SHOTS]
PULISIC = not KEEP_PULISIC


def leverage(F):
    _, A, _, r, J, w, B = F.system(F.W, F.Ln, F.dt, 3.0); Pc = np.linalg.inv(A)[:F.n, :F.n].reshape(F.nk, 16, 3, F.nk, 16, 3); h = np.zeros(F.on.shape)
    for j in range(16): S = np.einsum("pk,kalb,pl->pab", B, Pc[:, j, :, :, j, :], B); h[:, j] = np.einsum("pab,pbc,pac->p", J[:, j], S, J[:, j]) * w[:, j] / F.sig ** 2 / 2
    return np.clip(h, 0, .8)


def init():
    P, use = ronaldo(); at, Xa = TF.start(P, use); F = TF.Fit(P, use).run(at, Xa); F3 = TF.Fit(P, use, smooth=3).run(at, Xa); uv, _ = F.cam.proj(F.at(F.t0)); r = (F.U - uv) / F.H[:, None, None]; bank = []
    h = leverage(F)
    for s in range(5): i = np.nonzero(F.S == s)[0]; i = i[np.argsort(F.t0[i])]; q = r[i] - np.median(r[i], axis=(0, 1)); bank.append(q / np.sqrt(1 - h[i])[..., None])
    G["r"] = dict(P=P, use=use, F=F, F3=F3, bank=bank, flip=[F.flip[F.S == s].mean(0) for s in range(5)], order=[np.nonzero(F.S == s)[0][np.argsort(F.t0[F.S == s])] for s in range(5)], lev=float(np.median(h)))
    if not PULISIC: return
    D = FK.load(); Q = FK.fit(D); s = Q["fit"]; uv, _ = s.proj(Q["X"]); r = (D["U"] - uv) / D["H"][..., None, None]; views = C.load_views(); on = Q["on"]
    Jm = s.system(Q["X"], Q["L"], 3.0); J, w = Jm[4], Jm[5]; h = np.zeros(on.shape); o = np.arange(s.n).reshape(s.nt, 16, 3)
    for t in range(s.nt):
        for j in range(16): S = Q["P"][np.ix_(o[t, j], o[t, j])]; h[t, :, j] = np.einsum("vab,bc,vac->v", J[t, :, j], S, J[t, :, j]) * w[t, :, j] / s.sig[t] ** 2 / 2
    r = (r - np.median(r, axis=(0, 2), keepdims=True)) / np.sqrt(1 - np.clip(h, 0, .8))[..., None]
    G["p"] = dict(D=D, Q=Q, bank=r, paint=[float(np.median([views[v][str(o)]["paint_rms_px"] for o in D["offs"]])) for v in T.VIEWS])


def spoil(r, q, n):
    """One shot's noise: slid in time, turned."""
    k = np.clip(np.arange(n) + int(round(r.normal() * 3)), 0, n - 1); a = r.uniform(0, 2 * np.pi); M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([1, r.choice([-1, 1])]); return q[k] @ M.T


def foot_uv(cams, body, t, T_, mode, r):
    """Where the 2D joint lands if the picture is exposed for T_ seconds around t. mean = centre of the streak; random = any point of it (one per picture); late = its end"""
    if mode == "mean": return np.mean([cams.proj(body(t + u * T_))[0] for u in np.linspace(-.5, .5, 9)], axis=0)
    return cams.proj(body(t + (r.uniform(-.5, .5, len(t)) if mode == "random" else .5) * T_))[0]


def trial(job):
    name, seed, o = job; g = G["r"]; r = np.random.default_rng(seed); P, use, F = g["P"], g["use"], g[o.get("truth", "F")]; ref = g["F"]; body = lambda t: F.at(np.clip(t, -.4999, .4999)); new = dict()   # noqa: E731
    for s in range(5):
        i = g["order"][s]; ps = [ref.P[k] for k in i]; n = len(i); t = np.array([p["t"] for p in ps]); c = HELD[s] * o.get("cam", 1); fr = TF.RATE[SHOTS[s]] / 25; z = r.normal(size=3) * c + r.normal(size=(n, 3)) * .3 * c
        cams = TF.Cams([{**p, "cam": bend(p["cam"], a, b, e / RAD)} for p, (a, b, e) in zip(ps, z)]); d = r.uniform(-.5, .5) * fr * o.get("clock", 1); U = cams.proj(body(t + d))[0]
        if "blur" in o: T_ = min(o["blur"], 1 / 75 if s >= 3 else 1); U[:, FEET] = foot_uv(cams, body, t + d, T_, o["mode"], r)[:, FEET]      # a 75-a-second camera cannot expose longer than 1/75 s
        H = np.array([p["H"] for p in ps]); U = U + spoil(r, g["bank"][s], n) * H[:, None, None] * o.get("noise", 1)
        for c_, ch in enumerate(TF.CH):
            m = r.random(n) < g["flip"][s][c_] * min(1, o.get("noise", 1)); U[np.ix_(m, ch)] = U[np.ix_(m, TF.MIR[ch])]
        for k, u in zip(i, U): new[ref.use[k]] = u
    Q = [dict(p, K=new[i]) if i in new else p for i, p in enumerate(P)]; sets = o.get("sets", [tuple(range(5))]); B = []
    for ss in sets:
        u = [i for i in use if P[i]["s"] in ss]
        try: at, Xa = TF.start(Q, u); B.append(TF.Fit(Q, u).run(at, Xa))
        except Exception: return name, None
    E = B[0]; pk = lambda f, j: float(np.linalg.norm(f.at(TV, 1)[:, j], axis=-1).max())           # noqa: E731
    out = dict(D=np.linalg.norm(E.at(TG) - F.at(TG), axis=-1) * 100, sg=(E.at(TG) - F.at(TG)) * 100, near=np.linalg.norm(E.at(TV) - F.at(TV), axis=-1)[:, [RA, RT]] * 100, pk=[pk(E, RA), pk(E, RT)], true=[pk(F, RA), pk(F, RT)], at0=[float(np.linalg.norm(q.at(0., 1)[0, j])) for q in (E, F) for j in (RA, RT)],
               resid=[mp(TF.own(E)[E.S == s] * 100) for s in range(5)] if len(sets) == 1 else None, kept=[float(E.on[E.S == s].mean()) for s in range(5)] if len(sets) == 1 else None)
    if len(sets) == 2: out["dis"] = np.linalg.norm(B[0].at(WIN) - B[1].at(WIN), axis=-1) * 100
    return name, out


def trial_p(job):
    seed, o = job; g = G["p"]; r = np.random.default_rng(seed); D0, X = g["D"], g["Q"]["X"]; t = np.array(D0["offs"]) / 60.; sp = CubicSpline(t, X, axis=0); D = dict(D0); s0 = g["Q"]["fit"]; U = np.zeros_like(D0["U"])
    for v in range(3):
        c = g["paint"][v]; z = r.normal(size=3) * c + r.normal(size=(len(t), 3)) * .3 * c; cams = TF.Cams([{"cam": bend(D0["cams"][i, v], a, b, e / RAD)} for i, (a, b, e) in enumerate(z)])
        U[:, v] = cams.proj(sp(np.clip(t + r.uniform(-.5, .5) / 60., t[0], t[-1])))[0] + spoil(r, g["bank"][:, v], len(t)) * D0["H"][:, v][:, None, None] * o.get("noise", 1)
    D["U"] = U; tr = tracks_pulisic(D, np.ones(D0["U"].shape[:3], bool)); X0 = tr.tri(t)[0]; pairs = [tr.tri(t, drop=(v,))[0] for v in range(3)]; clean = np.ones((len(t), 16), bool)
    uv = lambda Y: s0.proj(Y)[0]; held = np.stack([np.linalg.norm(uv(pairs[v])[:, v] - U[:, v], axis=-1) / D0["H"][:, [v]] for v in range(3)], 1); agree = np.stack([sum(np.linalg.norm(uv(pairs[v])[:, w] - U[:, w], axis=-1) for w in range(3) if w != v) for v in range(3)], 1)   # noqa: E731
    b = agree.argmin(1)                                                                      # same idea as triangulate_n: if one view must go, it is the one whose removal leaves the other two agreeing best
    for i in range(len(t)):
        for j in range(16):
            if held[i, b[i, j], j] > .15: X0[i, j] = pairs[b[i, j]][i, j]; clean[i, j] = False
    D["X0"], D["clean"] = X0, clean; Q = FK.fit(D); Y = Q["X"]; e = np.linalg.norm(Y - X, axis=-1) * 100; near = abs(np.array(D["offs"])) <= 6; m = abs(np.array(D["offs"][:-1]) + 1) <= 6; pk = lambda Z, j: float(FK.speed(Z, j)[m].max())    # noqa: E731
    B = []                                                                                    # the same fit from each two of the three cameras, to be compared with the real clip's pair-against-pair distances
    for v in range(3): u = np.isfinite(U).all(-1); u[:, v] = False; B.append(FK.fit(D, use=u)["X"])
    return dict(pairs=np.concatenate([np.linalg.norm(B[a] - B[b], axis=-1) * 100 for a, b in ((0, 1), (0, 2), (1, 2))]), D=e, near=e[near][:, [RA, RT]], pk=[pk(Y, RA), pk(Y, RT)], true=[pk(X, RA), pk(X, RT)], kept=float(Q["on"].mean()))


def summ(q):
    pk, tr = np.array([a["pk"] for a in q]), np.array([a["true"] for a in q]); d = pk - tr; per = np.array([np.median(a["D"]) for a in q])
    return dict(n=len(q), groups=by_group(np.concatenate([a["D"] for a in q])), kick_foot_near={"ankle": mp(np.concatenate([a["near"][:, 0] for a in q])), "toe": mp(np.concatenate([a["near"][:, 1] for a in q]))}, trial_medians=[round(float(z), 2) for z in np.percentile(per, [5, 50, 95])],
                peak={n: dict(true=round(float(tr[:, k].mean()), 2), mean=round(float(pk[:, k].mean()), 2), bias=round(float(d[:, k].mean()), 2), sd=round(float(d[:, k].std()), 2), worst=[round(float(d[:, k].min()), 2), round(float(d[:, k].max()), 2)]) for k, n in enumerate(("ankle", "toe"))})


def pulisic_part(PU):
    return {**summ(PU), "pairs": by_group(np.concatenate([q["pairs"] for q in PU])), "camera_px": G["p"]["paint"], "kept": round(float(np.mean([q["kept"] for q in PU])), 3), "real_kept": round(float(G["p"]["Q"]["on"].mean()), 3)}


def main():
    init(); import itertools
    if PULISIC and "only" in sys.argv:                                                                 # redo only the second clip
        with ProcessPoolExecutor(14, mp_context=mpc.get_context("fork")) as ex: PU = list(ex.map(trial_p, [(500 + i, {}) for i in range(40)]))
        out = read("synthetic"); out["pulisic"] = pulisic_part(PU); save("synthetic", out); print(out["pulisic"]); return
    if "splits" in sys.argv:                                                                 # which ingredient makes disjoint camera sets disagree? one ingredient at a time, after the main run
        full = tuple(range(5)); J = [(n, 9500 + i, dict(o, sets=[a, tuple(s for s in full if s not in a)])) for n, o in (("cameras only", dict(noise=0, clock=0)), ("2D noise only", dict(cam=0, clock=0))) for a in itertools.combinations(full, 2) for i in range(3)]
        with ProcessPoolExecutor(14, mp_context=mpc.get_context("fork")) as ex: R = list(ex.map(trial, J)); bad = sum(q is None for _, q in R); R = [z for z in R if z[1]]
        out = read("synthetic"); out["synthetic_disjoint_parts"] = {n: by_group(np.concatenate([q["dis"] for k, q in R if k == n])) for n in ("cameras only", "2D noise only")}; out["synthetic_disjoint_parts_n"] = {"done": len(R), "failed": bad}; save("synthetic", out); print(out["synthetic_disjoint_parts"]); return
    V = {"everything": (60, {}), "2D noise only": (24, dict(cam=0, clock=0)), "cameras only": (24, dict(noise=0, clock=0)), "clocks only": (24, dict(noise=0, cam=0)), "everything, no clock error": (24, dict(clock=0)), "nothing wrong": (1, dict(noise=0, cam=0, clock=0)),
         "everything, faster truth": (30, dict(truth="F3")), "nothing wrong, faster truth": (1, dict(truth="F3", noise=0, cam=0, clock=0)), "everything + blur 1/50 (mean)": (24, dict(blur=.02, mode="mean"))}
    for m, n in (("mean", 1), ("random", 12), ("late", 1)):
        for e in (50, 100): V[f"blur alone 1/{e} ({m})"] = (n, dict(noise=0, cam=0, clock=0, blur=1 / e, mode=m))
    full = tuple(range(5)); J = [(k, 7000 + i, o) for k, (n, o) in V.items() for i in range(n)] + [("split_" + "".join(map(str, a)), 9000 + i, dict(sets=[a, tuple(s for s in full if s not in a)])) for a in itertools.combinations(full, 2) for i in range(6)]
    with ProcessPoolExecutor(14, mp_context=mpc.get_context("fork")) as ex: R = list(ex.map(trial, J)); PU = list(ex.map(trial_p, [(500 + i, {}) for i in range(40)])) if PULISIC else None
    g = G["r"]; own = TF.own(g["F"]); out = {"ronaldo": {k: summ([q for n, q in R if n == k and q]) for k in V}, "failed_fits": sum(q is None for _, q in R), "failed_by_scenario": {k: sum(q is None for n, q in R if n == k) for k in sorted({n for n, q in R if q is None})}, "attempted": len(R)}
    base = [q for n, q in R if n == "everything" and q]; out["check_residuals"] = {SHOTS[s]: dict(real=mp(own[g["F"].S == s] * 100), synthetic=np.median([q["resid"][s] for q in base], axis=0).round(2).tolist(), real_kept=round(float(g["F"].on[g["F"].S == s].mean()), 3), synthetic_kept=round(float(np.mean([q["kept"][s] for q in base])), 3)) for s in range(5)}
    out["leverage_median"] = g["lev"]; sp = [q for n, q in R if n.startswith("split_") and q]; out["synthetic_disjoint"] = by_group(np.concatenate([q["dis"] for q in sp])); out["synthetic_disjoint_n"] = len(sp)
    out["bias_cm"] = {n: np.mean([q["sg"][:, [I[j] for j in v]].mean((0, 1)) for q in base], axis=0).round(2).tolist() for n, v in GROUPS.items()}
    out["pulisic"] = pulisic_part(PU) if PULISIC else read("synthetic")["pulisic"]; out["heldout_px"] = dict(zip(SHOTS, HELD))
    out["trials"] = dict(peak_ankle=[q["pk"][0] for q in base], peak_toe=[q["pk"][1] for q in base], true=base[0]["true"], fast_true=[q["true"] for n, q in R if n == "everything, faster truth"][0], fast_ankle=[q["pk"][0] for n, q in R if n == "everything, faster truth" and q], fast_toe=[q["pk"][1] for n, q in R if n == "everything, faster truth" and q])
    save("synthetic", out)
    for k, q in out["ronaldo"].items(): print(k, "|", q["n"], q["groups"]["all"], {a: q["groups"][a] for a in GI}, "| near", q["kick_foot_near"], "|", q["peak"])
    for k in ("failed_fits", "check_residuals", "leverage_median", "synthetic_disjoint", "synthetic_disjoint_n", "bias_cm", "pulisic"): print(k, out[k])


if __name__ == "__main__": main()
