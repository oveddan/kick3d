"""What the recipe costs or changes besides the marks: 3D shift, formal sd, how far each slow shot holds the feet alone, marks of a shot that was left out, 2-against-2 disjoint cameras. Writes cache/costs.json."""
import itertools, json, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import feetlib as Q, fit_feet
T = np.arange(-.44, .3001, .02); TOE, ANK = [Q.TF.RT, Q.TF.LT], [Q.TF.RA, Q.TF.LA]; BODY = Q.GRP["head+neck"] + Q.GRP["shoulders"] + Q.GRP["hips"]


def one(a):
    cfg, kind, arg = a; o = fit_feet.options() if cfg == "recipe" else {}
    if kind == "nofeet": o = dict(o, drop=[arg])
    F = Q.fit(o, without=[arg] if kind == "without" else [], only=arg if kind == "pair" else None)
    return a, F.at(T), F.sd(T), np.array([F.t0[F.S == s].min() for s in sorted(set(F.S))]).max(), np.array([F.t0[F.S == s].max() for s in sorted(set(F.S))]).min(), Q.vs_marks(F, arg) if kind == "without" and arg in ("side_slow", "pitch_level") else None, Q.TF.ball_gap(F), Q.physics(F) if kind == "full" else None


def mp_(d): d = np.asarray(d).ravel(); return [round(float(np.median(d)), 1), round(float(np.percentile(d, 90)), 1)]


if __name__ == "__main__":
    pairs = list(itertools.combinations(Q.SHOTS, 2)); jobs = [(c, *k) for c in ("baseline", "recipe") for k in [("full", None)] + [(q, s) for q in ("without", "nofeet") for s in ("side_slow", "pitch_level")] + [("pair", p) for p in pairs]]
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex: R = {r[0]: r[1:] for r in ex.map(one, jobs)}
    out = {}; X0, X1 = R["baseline", "full", None][0], R["recipe", "full", None][0]; dv = (X1 - X0) * 100; d = np.linalg.norm(dv, axis=-1); cam = next(p["cam"]["position"] for p in Q.loaded() if Q.SHOTS[p["s"]] == "side_slow" and p["e"]["frame"] == 2696)
    u = X0 - np.array(cam); u /= np.linalg.norm(u, axis=-1, keepdims=True); al = abs((dv * u).sum(-1)); ac = np.sqrt(np.maximum(d ** 2 - al ** 2, 0)); w = (T > -.16) & (T < -.08)
    out["shift_cm"] = {n: dict(all=mp_(d[:, j]), along_side_view=mp_(al[:, j]), across_side_view=mp_(ac[:, j]), t_160_80ms_before=mp_(d[w][:, j])) for n, j in dict(toes=TOE, ankles=ANK, knees=Q.GRP["knees"], trunk_head=BODY).items()}
    for c in ("baseline", "recipe"):
        X, sd = R[c, "full", None][:2]; o = out[c] = dict(formal_sd_cm=dict(toes=mp_(sd[:, TOE] * 100), ankles=mp_(sd[:, ANK] * 100)), physics=R[c, "full", None][6])
        for s in ("side_slow", "pitch_level"):
            o[f"feet of {s} ignored: toes / ankles move cm"] = [mp_(np.linalg.norm(R[c, "nofeet", s][0] - X, axis=-1)[:, j] * 100) for j in (TOE, ANK)]
            E = R[c, "without", s][4]; o[f"fitted without {s}: px to its marks, median (mean), toe / ankle"] = [[round(float(f([q["err"] for q in E if k in q["joint"]])), 1) for f in (np.median, np.mean)] for k in ("toe", "ankle")]
        D = {"with side_slow": [], "without side_slow": []}
        for a, b in itertools.combinations(pairs, 2):
            if set(a) & set(b): continue
            A, B = R[c, "pair", a], R[c, "pair", b]; m = (T >= max(A[2], B[2]) - .011) & (T <= min(A[3], B[3]) + .011); D["with side_slow" if "side_slow" in a + b else "without side_slow"].append(np.linalg.norm(A[0] - B[0], axis=-1)[m] * 100)
        sp = [x for (a, b), x in zip([p for p in itertools.combinations(pairs, 2) if not set(p[0]) & set(p[1])], range(99)) if {"side_slow", "pitch_level"} <= set(a + b) and not {"side_slow", "pitch_level"} <= set(a) and not {"side_slow", "pitch_level"} <= set(b)]
        allD = [q for q in itertools.combinations(pairs, 2) if not set(q[0]) & set(q[1])]; Z = []
        for a, b in [allD[i] for i in sp]: A, B = R[c, "pair", a], R[c, "pair", b]; m = (T >= max(A[2], B[2]) - .011) & (T <= min(A[3], B[3]) + .011); Z.append(np.linalg.norm(A[0] - B[0], axis=-1)[m] * 100)
        D["a slow shot on each side"] = Z; o["2 against 2 disjoint shots, cm"] = {k: dict(n_splits=len(v), toes=mp_(np.concatenate(v)[:, TOE]), ankles=mp_(np.concatenate(v)[:, ANK]), trunk_head=mp_(np.concatenate(v)[:, BODY])) for k, v in D.items()}
    (Q.HERE / "cache/costs.json").write_text(json.dumps(dict(out, stamp=Q.stamp(Q.HERE / "costs.py")), indent=1)); print(json.dumps(out, indent=1))
