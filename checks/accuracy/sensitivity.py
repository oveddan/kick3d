"""2. What one pixel of camera error, or half a frame of clock error, does to the 3D body. Both clips.
Two answers each: 'moment' = per-moment triangulation with fixed correspondences; 'fit' = the full smooth fit re-solved from the adopted body with the same kept 2D joints (full Newton solve; which joints are kept is frozen).
A few are also refitted from nothing. Errors are CONSTANT over a shot (that is how a wrong camera position, zoom or lens behaves); a per-picture version of the Monte Carlo is there for contrast."""
import copy
from concurrent.futures import ProcessPoolExecutor
from acc import *

N = 100; ZFLOOR = 100.; RAD = 500.
CLIPS = ("ronaldo",) if KEEP_PULISIC else ("ronaldo", "pulisic")
G = {}


def init():
    P, use = ronaldo(); at, Xa = TF.start(P, use); F = TF.Fit(P, use).run(at, Xa); tg = np.arange(-.46, .4601, .02)
    rad = [np.median([radius(p["cam"], F.at(p["t"])[0, [8, 9]].mean(0)) for p in F.P if p["s"] == s]) for s in range(5)]
    G["ronaldo"] = dict(F=F, P=P, use=use, X=F.at(tg), tg=tg, tr=tracks_ronaldo(F), names=SHOTS, rad=rad, frame=[TF.RATE[s] / 25 for s in SHOTS], cen=[np.mean([p["cam"]["position"] for p in F.P if p["s"] == s], axis=0) for s in range(5)])
    if "pulisic" not in CLIPS: finish(); return
    D = FK.load(); Q = FK.fit(D); nt = len(D["offs"]); tg = np.array(D["offs"]) / 60.
    G["pulisic"] = dict(D=D, Q=Q, X=Q["X"], tg=tg, tr=tracks_pulisic(D, Q["on"]), names=T.VIEWS, rad=[np.median([radius(D["cams"][i, v], Q["X"][i, [8, 9]].mean(0)) for i in range(nt)]) for v in range(3)], frame=[1 / 60.] * 3, cen=[np.array(D["cams"][15, v]["position"]) for v in range(3)])
    finish()


def finish():
    for g in G.values(): g["X0m"], g["n"], _ = g["tr"].tri(g["tg"])


def refit(clip, bends, clocks):
    """bends {v: (pan, tilt, zoom)} arrays per picture or scalars -> body at tg"""
    g = G[clip]
    if clip == "ronaldo":
        F = copy.copy(g["F"]); F.dt = np.zeros(5); cnt = [0] * 5; ps = []
        order = {v: {int(k): r for r, k in enumerate(np.nonzero(F.S == v)[0][np.argsort(F.t0[F.S == v])])} for v in range(5)}
        for i, p in enumerate(F.P):
            v = p["s"]; z = bends.get(v)
            ps.append(p if z is None else {**p, "cam": bend(p["cam"], *(float(np.broadcast_to(q, (len(order[v]),))[order[v][i]]) for q in z))})
        F.cam = TF.Cams(ps)
        for v, d in clocks.items(): F.dt[v] = d
        F.W, F.Ln, _ = F.solve(g["F"].W.copy(), g["F"].Ln.copy(), 3.0, 25); return F.at(g["tg"])
    D = dict(g["D"]); D["cams"] = dict(D["cams"]); nt = len(D["offs"])
    for v, z in bends.items():
        for i in range(nt): D["cams"][i, v] = bend(D["cams"][i, v], *(float(np.broadcast_to(q, (nt,))[i]) for q in z))
    if clocks:                                                                             # clock d: a picture filed under time s belongs at s + d, so what now stands at grid time t was filmed at t - d (Tracks.tri: the same sign): move its 2D by the body's own motion
        D["U"] = D["U"].copy(); s0 = g["Q"]["fit"]; uv0, _ = s0.proj(g["X"]); vel = np.gradient(g["X"], g["tg"], axis=0)
        for v, d in clocks.items(): uv1, _ = s0.proj(g["X"] - d * vel); D["U"][:, v] += (uv1 - uv0)[:, v]
    s = FK.Fit(D, use=g["Q"]["on"]); X, _, _ = s.solve(g["X"].copy(), g["Q"]["L"].copy(), 3.0, 25); return X


def single(job):
    clip, v, kind, amt = job; g = G[clip]; bends, clocks = {}, {}
    if kind == "clock": clocks[v] = amt * g["frame"][v]
    else: k = ("pan", "tilt", "zoom").index(kind); z = [0., 0., 0.]; z[k] = amt / max(g["rad"][v], ZFLOOR) if kind == "zoom" else amt; bends[v] = tuple(z)
    Xm = g["tr"].tri(g["tg"], bends, clocks)[0]; return job, Xm - g["X0m"], refit(clip, bends, clocks) - g["X"]


def mc(job):
    clip, px, mode, seed = job; g = G[clip]; r = np.random.default_rng(1000 + seed); bends = {}
    for v in range(len(g["names"])):
        n = len(g["tr"].shots[v]["t"]) if mode == "picture" else 1; z = r.normal(size=(3, n)) * px; bends[v] = (z[0] if n > 1 else z[0, 0], z[1] if n > 1 else z[1, 0], (z[2] if n > 1 else z[2, 0]) / RAD)
    return job, g["tr"].tri(g["tg"], bends)[0] - g["X0m"], refit(clip, bends, {}) - g["X"]


def scratch(job):
    """Ronaldo, everything from nothing: start, left/right, rejection."""
    v, kind, amt = job; g = G["ronaldo"]; P = []
    for p in g["P"]:
        if p["s"] == v: p = dict(p, t=p["t"] + amt * g["frame"][v]) if kind == "clock" else dict(p, cam=bend(p["cam"], **{kind: amt / max(g["rad"][v], ZFLOOR) if kind == "zoom" else amt}))
        P.append(p)
    at, Xa = TF.start(P, g["use"]); return job, TF.Fit(P, g["use"]).run(at, Xa).at(g["tg"]) - g["X"]


def comps(d, g):
    """d (...,m,16,3) cm. Median size along the pitch axes, and along / across each camera's line of sight."""
    out = {}
    for name, ii in {**GI, "all": list(range(16))}.items():
        e = d[..., ii, :]; q = {a: round(float(np.nanmedian(abs(e[..., k]))), 2) for k, a in enumerate("xyz")}; out[name] = {"size": mp(np.linalg.norm(e, axis=-1)), **q}
    return out


def sds(E, g):
    """E (N,m,16,3) cm -> per joint sd over the trials: 3D (rms length), x, y, z, along each camera's line of sight; averaged (rms) over the moments."""
    c = E - E.mean(0); S = np.einsum("nmja,nmjb->mjab", c, c) / (len(E) - 1); rms = lambda v, ii: round(float(np.sqrt(np.nanmean(v[:, ii]))), 2)      # noqa: E731
    mid = np.nanmean(g["X"][:, [8, 9]], axis=(0, 1)); los = {}
    for v, c in enumerate(g["cen"]): u = mid - c; los[g["names"][v]] = u / np.linalg.norm(u)
    f = lambda ii: {"sd3d": rms(np.trace(S, axis1=2, axis2=3), ii), **{a: rms(S[..., k, k], ii) for k, a in enumerate("xyz")}, **{f"along {n}": rms(np.einsum("a,mjab,b->mj", u, S, u), ii) for n, u in los.items()},   # noqa: E731
                    "err_med_p90": mp(np.linalg.norm(E[:, :, ii], axis=-1))}
    com = E - np.nanmean(E[:, :, [2, 3, 8, 9]], axis=2, keepdims=True)
    return {**{k: f(ii) for k, ii in GI.items()}, "all": f(list(range(16))), "per_joint": {n: f([j]) for n, j in I.items()}, "pose_only_err (trunk centre removed)": by_group(np.linalg.norm(com, axis=-1))}


def main():
    init(); out = {}
    J = [(c, v, k, s * a) for c in G for v in range(len(G[c]["names"])) for k, A in (("pan", (1, 3)), ("tilt", (1, 3)), ("zoom", (1, 3)), ("clock", (.5, 1))) for a in A for s in (1, -1)]
    M = [(c, px, m, i) for c in G for px in (1, 3) for m in ("shot", "picture") for i in range(N)]
    SC = [(v, k, a) for v in range(5) for k, a in (("pan", 3), ("tilt", 3), ("clock", 1), ("clock", -1))]
    import multiprocessing as mpc
    with ProcessPoolExecutor(12, mp_context=mpc.get_context("fork")) as ex: S1 = list(ex.map(single, J, chunksize=4)); S2 = list(ex.map(mc, M, chunksize=5)); S3 = list(ex.map(scratch, SC))
    for c, g in G.items():
        rows = []
        for v, nm in enumerate(g["names"]):
            for k, A in (("pan", (1, 3)), ("tilt", (1, 3)), ("zoom", (1, 3)), ("clock", (.5, 1))):
                for a in A:
                    q = [r for r in S1 if r[0][:3] == (c, v, k) and abs(r[0][3]) == a]; rows.append(dict(shot=nm, kind=k, amount=a, moment=comps(np.array([r[1] for r in q]) * 100, g), fit=comps(np.array([r[2] for r in q]) * 100, g)))
        mcr = {f"{px}px_{m}": {w: sds(np.array([r[k] for r in S2 if r[0][:3] == (c, px, m)]) * 100, g) for k, w in ((1, "moment"), (2, "fit"))} for px in (1, 3) for m in ("shot", "picture")}
        nr = abs(g["tg"]) <= .1; near = {f"{px}px": mp(np.linalg.norm(np.array([r[2] for r in S2 if r[0][:3] == (c, px, "shot")])[:, nr][:, :, [RA, RT]] * 100, axis=-1)) for px in (1, 3)}
        out[c] = dict(radius_px=dict(zip(g["names"], map(float, g["rad"]))), single=rows, monte_carlo=mcr, N=N, moment_coverage=float((g["n"] >= 2).mean()), kick_foot_near_contact=near, moment_vs_fit=by_group(np.linalg.norm(g["X0m"] - g["X"], axis=-1) * 100))
    if "pulisic" not in G: out["pulisic"] = read("sensitivity")["pulisic"]
    out["ronaldo"]["from_scratch"] = [dict(shot=SHOTS[j[0]], kind=j[1], amount=j[2], groups=by_group(np.linalg.norm(d, axis=-1) * 100)) for j, d in S3]
    save("sensitivity", out)
    for c in G:
        print("\n==", c, out[c]["radius_px"], "coverage", out[c]["moment_coverage"], "moment vs fit", out[c]["moment_vs_fit"]["all"])
        for r in out[c]["single"]: print(r["shot"], r["kind"], r["amount"], "| moment", r["moment"]["all"], "| fit", r["fit"]["all"], "toes", r["fit"]["toes"]["size"])
        for k, m in out[c]["monte_carlo"].items():
            for w in m: print(k, w, {a: b for a, b in m[w]["all"].items()}, "| groups", {q: m[w][q]["sd3d"] for q in GI}, "pose", m[w]["pose_only_err (trunk centre removed)"]["all"])
        print("near", out[c]["kick_foot_near_contact"])
    for r in out["ronaldo"]["from_scratch"]: print("scratch", r["shot"], r["kind"], r["amount"], r["groups"]["all"], r["groups"]["toes"])


if __name__ == "__main__": main()
