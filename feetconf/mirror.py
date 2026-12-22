"""Pulisic -6, -4, -2: is the toe's depth decided by the pictures? Every combination of the three toes is mirrored through the ankle along the side camera's line of sight and refitted; the costs are compared.
Also: predicted sigma in Ronaldo's three real-time shots, which have no marks, against feet projected from the slow shots' body (approximate), with the legs named three ways: whichever fits that body better (flatters the numbers), as the default fit of all five shots decided, and as the model named them. -> cache/mirror.json"""
import itertools, json
import numpy as np
from scipy.stats import spearmanr
from fits import FK, C, I, PFit, RA, RT, CA, Q, TF, TG, table, _D, saved, stamp
Z = saved(); ref = C.load_reference(); out = {}
_D.append(FK.load())
for n in ("default", "c: jerk", "c: jerk+outside_own", "oracle"):
    D = dict(_D[0])
    if n in Z["S"]: D["fsig"] = np.array([[Z["S"][n]["pulisic"][D["ents"][v, o]["id"]] for v in FK.VIEWS] for o in D["offs"]])
    r = Z["R"]["pulisic", n, "full", None]; F = PFit(D); F.on = r["on"].copy(); oi = [D["offs"].index(o) for o in (-6, -4, -2)]; Xo = np.array([ref[o][n_] for o in (-6, -4, -2) for n_ in ("right_ankle", "right_toe")]).reshape(3, 2, 3); L = []
    for m in itertools.product((0, 1), repeat=3):
        X = r["X"].copy()
        for i, f in zip(oi, m):
            if f: u = X[i, RA] - np.array(D["cams"][i, 1]["position"]); u /= np.linalg.norm(u); d = X[i, RT] - X[i, RA]; X[i, RT] = X[i, RA] + d - 2 * (d @ u) * u
        X, Ln, c = F.solve(X, r["L"].copy(), 3.); d = np.linalg.norm(X[oi][:, [RA, RT]] - Xo, axis=-1) * 100; L.append(dict(mirrored=m, cost=round(float(c), 1), ankle_cm=d[:, 0].round().tolist(), toe_cm=d[:, 1].round().tolist()))
    L.sort(key=lambda q: q["cost"]); out[n] = L; print(n); [print("   ", q) for q in L]
R = [r for r in table() if r["clip"] == "ronaldo" and r["shot"] in ("live", "high_wide", "behind") and r["usable"]]; X = Z["R"]["ronaldo", "recipe #32", "pair", ("side_slow", "pitch_level")]["X"]; P = {p["e"]["id"]: p for p in Q.loaded()}; O = {"left": "right", "right": "left"}; res = {}
from scipy.interpolate import CubicSpline; cs = CubicSpline(TG, X); by = {}                    # noqa: E702
for r in R:
    if -.42 < r["t"] < .28: uv = TF.Cams([P[r["id"]]]).proj(cs(r["t"])[None])[0][0]; by.setdefault((r["id"]), []).append((r, uv))
r = Z["R"]["ronaldo", "default", "full", None]; FL = dict(zip(r["on"], r["flips"])); NM = ("c: jerk", "c: jerk+outside_own", "c: speed")
for rule in ("legs as fits better", "legs as the default fit decided", "legs as the model named them"):
    s, E = {n: [] for n in NM}, []
    for i, q in by.items():
        err = {w: [np.linalg.norm(np.array(r["xy"]) - uv[I[f"{(r['side'] if w == 0 else O[r['side']])}_{r['joint']}"]]) / r["H"] for r, uv in q] for w in (0, 1)}; w = int(sum(err[1]) < sum(err[0])) if "better" in rule else FL[i] if "decided" in rule else 0
        for (r, uv), z in zip(q, err[w]): E.append((r["shot"], z)); [s[n].append(Z["S"][n]["ronaldo"][i][["left", "right"].index(r["side"]) * 2 + (r["joint"] == "toe")]) for n in s]
    e = np.array([z[1] for z in E]); sh = np.array([z[0] for z in E]); res[rule] = dict(n=len(e), median_error_pct={k: round(float(np.median(e[sh == k])) * 100, 1) for k in dict.fromkeys(sh)}, spearman={n: round(float(spearmanr(v, e)[0]), 2) for n, v in s.items()}, median_sigma_pct={n: {k: round(float(np.median(np.array(v)[sh == k])) * 100, 1) for k in dict.fromkeys(sh)} for n, v in s.items()},
        error_over_sigma_median={n: round(float(np.median(e / np.array(v))), 2) for n, v in s.items()}); print(rule, res[rule])
(CA / "mirror.json").write_text(json.dumps(dict(stamp=stamp("errors", "study", "fits", "mirror"), mirror=out, real_time_shots=res), indent=1))
