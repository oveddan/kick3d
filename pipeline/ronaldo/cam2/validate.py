"""Two harder tests than the left-out columns of final_pitch.py / final_tight.py. There, a marking that is left out of the solve had still been FOUND with a camera
fitted to all markings, so its own pixels were chosen near a prediction it had influenced.
  clean     one marking is removed before anything is fitted or searched: fit, search the other markings again, fit again (twice). Only then is the removed marking
            looked for, up to REACH px from where that camera puts it (pitch-level arc: 6 px, because the box front runs only 11-13 px from it and is brighter). Reported: error, and in how many of its frames it was found at all.
  by eye    distance of the cameras from the pixels read off enlarged pictures by eye (mark_pitch.EYE, eye_tight.EYE). No camera was involved in reading them.
    validate.py pitch | tight      -> validation.json (tracked) and a table"""
import json, sys
from multiprocessing import Pool
from solve2 import *  # noqa: F401,F403
from flow2 import Pngs, links
import paint
SHOT = sys.argv[1] if __name__ == "__main__" else None; OUT = HERE / "validation.json"
def eye_err(c, n, p):
    """Marks read near the end of the arc can lie just past it, on the box front that it joins: each arc mark counts to the nearer of the two."""
    p = np.array(p, float); return rms(c, n, p) if n != "arc" else float(np.sqrt(np.mean([min(rms(c, "arc", q[None]), rms(c, "box_front", q[None])) ** 2 for q in p])))


mp = lambda v: [round(float(np.median(v)), 2), round(float(np.percentile(v, 90)), 2)] if len(v) else None   # noqa: E731
quiet = lambda F, C, lim: {k: {n: p for n, p in f.items() if n == "penalty_spot" or rms(C[k], n, p) < lim} for k, f in F.items() if k in C}   # noqa: E731


def pitch(a):
    import final_pitch as FP, mark_pitch as MP
    REACH = 20; model, n = a; V = Pngs(); M = json.loads((HERE / "work/marks_pitch.json").read_text())["frames"]; ks = FP.ALL; S = {k: UJ(M[str(k)]["camera"]) for k in ks}
    F = {k: {m: np.array(p) for m, p in M[str(k)]["features"].items() if m not in ("penalty_spot", n)} for k in ks}; drop = (n,) if n else ()
    for _ in range(2):
        S = {**S, **FP.fit_all(F, S, model, drop)["cams"]}; F = quiet({k: {m: p for m, p in MP.collect(V.get(k), S[k], 6).items() if m != n} for k in ks}, S, 6)
    C = FP.fit_all(F, S, model, drop)["cams"]; e = {}
    if n:
        for k, c in C.items(): p = paint.snap(V.get(k), c, n, reach=6 if n == "arc" else REACH); e[k] = None if p is None else rms(c, n, p)
    eye = {k: {m: eye_err(C[k], m, p) for m, p in f.items() if not n or m == n} for k, f in MP.EYE.items() if k in C}
    return model, n, e, eye


def tight(n):
    import final_tight as FT, eye_tight
    REACH = 40; V = Pngs(); D = json.loads((HERE / "work/tight_final.json").read_text())["frames"]; ks = [int(k) for k in D]; C = {k: UJ(D[str(k)]["camera"]) for k in ks}; F = {k: {m: np.array(p) for m, p in D[str(k)]["features"].items() if m != n} for k in ks}
    L = links("tight", "all"); r = FT.solve({k: F[k] for k in FT.RICH}, {k: C[k] for k in FT.RICH}); LK = [FT.flow_links(L, *g, r["kd"], []) for g in FT.GROUPS]
    for it in range(3):
        C = FT.per_group(F, {k: mk(np.log(c.focal), rvec(c.rotation), r["pivot"], r["kd"], 0) for k, c in C.items()}, r["pivot"], r["kd"], LK)
        if it == 2: break
        F = {k: {m: p for m, p in FT.gather(V.get(k), k, C[k], 5).items() if m != n and rms(C[k], m, p) < (40 if m == "penalty_spot" and k in FT.SPOT else 8)} for k in ks}; r = FT.solve({k: F[k] for k in FT.RICH}, {k: C[k] for k in FT.RICH})
    e = {}
    for k in ks:
        if n is None: break
        paint.BLUR[0] = 25 if k in FT.BLURRED and n in ("box_front", "arc") else 5; p = paint.snap(V.get(k), C[k], n, reach=REACH); e[k] = None if p is None else rms(C[k], n, p); paint.BLUR[0] = 5
    return "fixed", n, e, {k: {m: eye_err(C[k], m, p) for m, p in f.items() if not n or m == n} for k, f in eye_tight.EYE.items() if k in C}


if __name__ == "__main__":
    final = json.loads((HERE / f"work/{SHOT}_final.json").read_text())
    if SHOT == "pitch":
        import mark_pitch as MP
        seen = {int(k): set(f) for k, f in final["features"].items()}; names = [n for n in MP.USE if any(n in f for f in seen.values())]; jobs = [(m, n) for m in ("fixed", "lever") for n in (None, *names)]; f = pitch; groups = {"body frames 3123-3195": range(3123, 3196), "all": range(3111, 3212)}
    else: seen = {int(k): set(f["features"]) for k, f in final["frames"].items()}; names = sorted({n for f in seen.values() for n in f}); jobs = [None, *names]; f = tight; groups = {f"{a}-{b}": range(a, b + 1) for a, b in ((1579, 1588), (1655, 1691), (1717, 1733), (1734, 1739), (1740, 1750), (1751, 1759))} | {"all": range(1579, 1760)}
    with Pool(8) as P: R = P.map(f, jobs, chunksize=1)
    out = {}
    for model in sorted({r[0] for r in R}):
        o = out[model] = {"clean": {}, "by_eye": {}}
        for g, fr in groups.items():
            q = {n: [(k, e.get(k)) for k in fr if k in seen and n in seen[k]] for m, n, e, _ in R if m == model and n}      # only where the marking had been seen before: those are the frames the old test covers
            o["clean"][g] = {**{n: dict(px=mp([x for _, x in v if x is not None]), found=sum(x is not None for _, x in v), of=len(v)) for n, v in q.items() if v}, "together": dict(px=mp([x for v in q.values() for _, x in v if x is not None]), found=sum(x is not None for v in q.values() for _, x in v), of=sum(map(len, q.values())))}
        allm = next(r[3] for r in R if r[0] == model and r[1] is None); lo = {(k, n): v for m, n, _, y in R if m == model and n for k, f in y.items() for v in f.values()}
        o["by_eye"] = dict(all_markings_fitted=mp([v for f in allm.values() for v in f.values()]), that_marking_left_out=mp(list(lo.values())), n=len(lo), per_mark={f"{k} {n}": [round(allm[k][n], 1), round(v, 1)] for (k, n), v in sorted(lo.items())})
    old = json.loads(OUT.read_text()) if OUT.exists() else {}; old[SHOT] = out; OUT.write_text(json.dumps(old, indent=1))
    for m, o in out.items():
        for g, q in o["clean"].items(): print(m, g, {n: (v["px"], f"{v['found']}/{v['of']}") for n, v in q.items()})
        print(m, "by eye", o["by_eye"])
