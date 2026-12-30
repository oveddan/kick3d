"""Pitch-level shot, final. Snap again with the lens-offset camera, then compare four models by leaving one marking out at a time:
    fixed / lever  x  flat turf / turf with small height differences (Relief)
Shared numbers come from every 5th frame of 3111-3211, then every frame gets its own rotation + zoom.   -> work/pitch_final.json"""
import json
from multiprocessing import Pool
from solve2 import *  # noqa: F401,F403
from flow2 import Pngs, ROOT
import mark_pitch as MP
RICH, ALL = list(range(3111, 3212, 5)), list(range(3111, 3212)); G = Relief(NODES); MODELS = {"fixed": (0.0, None), "lever": (None, None), "fixed+relief": (0.0, G), "lever+relief": (None, G)}


def fit_all(F, S, model, drop=(), frames=ALL):
    lev, rel = MODELS[model]; r = solve({k: F[k] for k in RICH}, {k: S[k] for k in RICH}, drop=drop, lever=lev, relief=rel, nfev=25 if rel else 100); C = {}
    for k in frames:
        c = S[k]; st = mk(np.log(c.focal), rvec(c.rotation), r["pivot"], r["kd"], r["lever"])
        if len([n for n in F[k] if n not in drop]) >= 2: C[k] = solve({k: F[k]}, {k: st}, drop=drop, pivot=r["pivot"], kd=r["kd"], lever=r["lever"], relief=rel, h=r["h"] if rel else None)["cams"][k]
    return dict(pivot=r["pivot"], kd=r["kd"], lever=r["lever"], h=r["h"], relief=rel, cost=r["cost"], cams=C)


def job(a):
    F, S, model, n = a; r = fit_all(F, S, model, (n,) if n else ()); names = [n] if n else None
    e = {k: {m: rms(c, m, F[k][m], 0, r["relief"], r["h"]) for m in (names or F[k]) if m in F[k]} for k, c in r["cams"].items()}
    return model, n, r["pivot"].tolist(), r["kd"], r["lever"], r["h"].tolist(), r["cost"], {k: J(c) for k, c in r["cams"].items()}, e


if __name__ == "__main__":
    V = Pngs(); M = json.loads((HERE / "work/marks_pitch.json").read_text())["frames"]; S = {k: UJ(M[str(k)]["camera"]) for k in ALL}; F = {k: {n: np.array(p) for n, p in M[str(k)]["features"].items() if n != "penalty_spot"} for k in ALL}
    for it in range(2):
        r = fit_all(F, S, "lever"); S = r["cams"]; F = {}
        for k in ALL: f = MP.collect(V.get(k), S[k], 6); F[k] = {n: p for n, p in f.items() if n == "penalty_spot" or rms(S[k], n, p) < 6}
        print(it, r["pivot"].round(3), round(r["kd"], 4), round(r["lever"], 3), round(r["cost"], 1), {n: sum(n in f for f in F.values()) for n in MP.USE}, flush=True)
    jobs = [(F, S, m, n) for m in MODELS for n in (None, *[n for n in MP.USE if sum(n in F[k] for k in RICH) > 2])]
    with Pool(8) as P: R = P.map(job, jobs, chunksize=1)
    (HERE / "work/pitch_final.json").write_text(json.dumps(dict(runs=[dict(model=a, left_out=b, pivot=c, kd=d, lever=e, h=f, cost=g, cams={str(k): v for k, v in h.items()}, err={str(k): v for k, v in i.items()}) for a, b, c, d, e, f, g, h, i in R],
        features={str(k): {n: np.round(p, 2).tolist() for n, p in f.items()} for k, f in F.items()})))
