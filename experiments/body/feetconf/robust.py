"""Four checks. (1) The jerk confidence re-learned from resampled marks (runs of neighbouring pictures) of the other clip, 18 times, and refitted: how stable are the gains? (2) Pulisic at -4 / -2 with only the side camera's foot kept:
how well is the foot's place known then, and do two starts (toe mirrored in depth) agree? (3) paired gains on the held-out Ronaldo marks, resampling 120 ms runs. (4) with 3 % for every foot the patched fits must reproduce the unpatched ones. -> cache/robust.json"""
import json, pickle, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from fits import *
N = 18


def boot(a):
    clip, sg = a
    if clip == "ronaldo": F = rfit(dict(sigma=sg)); s = Q.score(F); return clip, [s["held_out toe"][3], s["held_out ankle"][3], round(TF.ball_gap(F) * 100, 1)]
    D, F = pfit(sg); ref = C.load_reference(); return clip, [[float(np.linalg.norm(F["X"][D["offs"].index(o), j] - ref[o][C.OURS[j]])) * 100 for j in (RA, RT)] for o in (-6, -4, -2)]


def side_only(name, S):
    D, F0 = pfit(S[name]["pulisic"] if name in S else None); ref = C.load_reference(); out = {}
    for o in (-4, -2):
        i = D["offs"].index(o); s = F0["fit"]; s.on = F0["on"].copy(); s.on[np.ix_([i], [0, 2], [RA, RT])] = False; s.on[i, 1, [RA, RT]] = True; u = F0["X"][i, RA] - np.array(D["cams"][i, 1]["position"]); u /= np.linalg.norm(u); L = []
        for sg in (0, 1, -1):                                                                # start as fitted; toe pointing away from / towards the side camera
            X = F0["X"].copy(); d = X[i, RT] - X[i, RA]; p = d - (d @ u) * u; X[i, RT] = X[i, RA] + p + (d @ u if sg == 0 else sg * np.sqrt(max(.21 ** 2 - p @ p, .0025))) * u
            X, Ln, c = s.solve(X, F0["L"].copy(), 3.); s.innovations(X, Ln, 3.); e = {}
            for j, n in ((RA, "ankle"), (RT, "toe")): k = i * 48 + 3 * j; w, V = np.linalg.eigh(s.Pcov[k:k + 3, k:k + 3]); e[n] = dict(miss_cm=round(float(np.linalg.norm(X[i, j] - ref[o][C.OURS[j]])) * 100), sd_cm=(np.sqrt(w[::-1]) * 100).round(1).tolist(), long_axis_to_side_ray_deg=round(float(np.degrees(np.arccos(min(1, abs(V[:, -1] @ u)))))))
            L.append(dict(start=sg, cost=round(float(c), 1), **e))
        out[f"{o:+d}"] = L
    return name, out


if __name__ == "__main__":
    R = table(); M = marked(R); rng = np.random.default_rng(1); J = []; Z = saved()
    for _ in range(N):
        for c in OTHER:
            tr = [r for r in M if r["clip"] == OTHER[c]]; g = np.array([f"{r['shot']}{int(np.floor(r['t'] / .06))}" for r in tr]); u = np.unique(g); tr = [tr[i] for q in rng.choice(u, len(u)) for i in np.nonzero(g == q)[0]]; rows = [r for r in R if r["clip"] == c]; s = Sigma(["is_toe", "jerk"]).fit(tr)(rows); d = {}
            for r, z in zip(rows, s): d.setdefault(r["id"], np.empty(4))[SJ.index((r["side" if c == "ronaldo" else "fed"], r["joint"]))] = np.clip(z, FLOOR, CEIL)
            J.append((c, d))
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex: B = list(ex.map(boot, J)); SO = dict(ex.map(side_only, ("default", "c: jerk"), [Z["S"]] * 2))
    r = np.array([b[1] for b in B if b[0] == "ronaldo"]); p = np.array([b[1] for b in B if b[0] == "pulisic"]); out = dict(n=N, ronaldo={k: np.percentile(r[:, i], (0, 50, 100)).round(1).tolist() for i, k in enumerate(("toe held-out px", "ankle held-out px", "ball cm"))}, pulisic={f"{o} {j}": np.percentile(p[:, a, b], (0, 50, 100)).round(0).tolist() for a, o in enumerate((-6, -4, -2)) for b, j in enumerate(("ankle", "toe"))}, ankle_m2_under_10cm=int((p[:, 2, 0] < 10).sum()), side_only=SO, gains={})
    P = Q.loaded(); F = TF.Fit(P, [i for i, q in enumerate(P) if q["usable"]]).run(*TF.start(P, [i for i, q in enumerate(P) if q["usable"]])); D = FK.load(); out["patched_minus_original_cm"] = dict(ronaldo=float(abs(F.at(TG) - Z["R"]["ronaldo", "default", "full", None]["X"]).max() * 100), pulisic=float(abs(FK.fit(D)["X"] - Z["R"]["pulisic", "default", "full", None]["X"]).max() * 100),
        pulisic_flat3=float(abs(pfit({e["id"]: np.full(4, .03) for e in D["ents"].values()})[1]["X"] - FK.fit(D)["X"]).max() * 100))
    tm = {q["frame"]: q["t"] for q in Z["R"]["ronaldo", "default", "full", None]["marks"]["side_slow"]}
    E = {n: {(q["frame"], q["joint"]): q["err"] for q in Z["R"]["ronaldo", n, "full", None]["marks"]["side_slow"] if q["half"] == "held_out"} for n in ("default", "recipe #32", "flat 1", "flat 1.5", "c: constant", "c: jerk, one per shot", PICK, "c: jerk")}
    for n in E:
        for j in ("toe", "ankle"):
            k = [q for q in E[n] if j in q[1]]; f = np.array([int(np.floor(tm[q[0]] / .12)) for q in k]); d = np.array([E[n][q] - E["c: jerk"][q] for q in k]); uf = np.unique(f); b = [np.concatenate([d[f == x] for x in rng.choice(uf, len(uf))]).mean() for _ in range(2000)]; out["gains"][f"{n} minus jerk, {j}"] = [round(float(d.mean()), 1), *np.percentile(b, (2.5, 97.5)).round(1).tolist(), len(d), len(uf)]
    (CA / "robust.json").write_text(json.dumps(dict(out, stamp=stamp("errors", "study", "fits", "robust")), indent=1)); print(json.dumps(out))
