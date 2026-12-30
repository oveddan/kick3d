"""Measures of every fit in cache/fits.pkl -> results.json (with cache/study.json), and printed tables."""
import itertools, json
import numpy as np
from errors import pulisic_marks, HERE, CA; from study import EXT
from features import Q, C, FK, ROOT, stamp
I = Q.I; RA, RT, LA, LT = I["right_ankle"], I["right_toe"], I["left_ankle"], I["left_toe"]; TG = np.arange(-.44, .3001, .02); REST = Q.REST
q2 = lambda d: [round(float(np.median(d)), 1), round(float(np.percentile(d, 90)), 1)]        # noqa: E731
mean = lambda d: round(float(np.mean(d)), 1)                                                  # noqa: E731


def ronaldo(R):
    out = {}; names = [k[1] for k in R if k[0] == "ronaldo" and k[2] == "full"]; X0 = R["ronaldo", "default", "full", None]["X"]; pairs = list(itertools.combinations(Q.SHOTS, 2))
    for n in names:
        r = R["ronaldo", n, "full", None]; s, p, X = r["score"], r["physics"], r["X"]; mv = np.linalg.norm(R["ronaldo", n, "drop", "side_slow"]["X"] - X, axis=-1) * 100
        o = out[n] = {f"{j} {h}": s[f"{h} {j}"][3] for h in ("tuning", "held_out", "second_view") for j in ("toe", "ankle")}
        o.update({"toe 2692-2697 held_out": s["held_out toe 2692-2697"], "frame 2693 right/left toe": [round(next(q["err"] for q in r["marks"]["side_slow"] if q["frame"] == 2693 and q["joint"] == j), 1) for j in ("right_toe", "left_toe")], "ball_cm": p["ball_boot_cm"], "standing_toe_cm": p["standing_toe_cm"], "peak ankle/toe m/s": [p["peak_ankle"], p["peak_toe"]],
                  "reliance: toes move cm without side_slow feet": q2(mv[:, [RT, LT]]), "rest of body moved cm": q2(np.linalg.norm(X - X0, axis=-1)[:, REST] * 100), "knees moved cm": q2(np.linalg.norm(X - X0, axis=-1)[:, Q.GRP["knees"]] * 100), "kept feet": p["kept_feet"], "sd toe cm": p["sd_toe_cm"], "shank/foot cm": [p["bones_cm"][k] for k in ("right_knee-right_ankle", "right_ankle-right_toe")]})
        if ("ronaldo", n, "without", "live") in R:
            L = np.concatenate([R["ronaldo", n, "without", v]["loso"] for v in Q.SHOTS]); o["left-out error without feet % (med, p90)"] = [round(float(f), 2) for f in (np.nanmedian(L[:, REST]), np.nanpercentile(L[:, REST], 90))]; o["left-out error feet %"] = [round(float(f), 2) for f in (np.nanmedian(L[:, Q.FOOT]), np.nanpercentile(L[:, Q.FOOT], 90))]
            for v in ("side_slow", "pitch_level"): o[f"fitted without {v}: its marks, toe / ankle px"] = [mean([m["err"] for m in R["ronaldo", n, "without", v]["marks"] if k in m["joint"]]) for k in ("toe", "ankle")]
            D = {"all": [], "slow each side": []}
            for a, b in itertools.combinations(pairs, 2):
                if set(a) & set(b): continue
                A, B = R["ronaldo", n, "pair", a], R["ronaldo", n, "pair", b]; m = (TG >= max(A["lo"], B["lo"]) - .011) & (TG <= min(A["hi"], B["hi"]) + .011); d = np.linalg.norm(A["X"] - B["X"], axis=-1)[m] * 100; D["all"].append(d)
                if ("side_slow" in a) != ("pitch_level" in a) and ("side_slow" in b) != ("pitch_level" in b) : D["slow each side"].append(d)
            o["2v2 toes cm"] = {k: [*q2(np.concatenate(v)[:, [RT, LT]]), len(v)] for k, v in D.items()}
    return out


def pulisic(R):
    ref = C.load_reference(); mk = pulisic_marks(); ball = np.array(next(f["xyz"] for f in json.loads((ROOT / "experiments/ball/ball_track/ball.json").read_text())["frames"] if f["offset"] == 0)); out = {}; keys = [k for k in R if k[0] == "pulisic" and k[2] in ("full", "protect")]; X0 = R["pulisic", "default", "full", None]["X"]; J = {"ankle": 0, "toe": 1}
    offs = R[keys[0]]["offs"]; oi = {o: i for i, o in enumerate(offs)}; Xo = np.array([[ref[o][n] for n in C.OURS] for o in offs])

    def meas(X, uv, U=False):
        E = {k: float(np.linalg.norm(uv[oi[k[1]], FK.VIEWS.index(k[0]), I[f"{k[2]}_{k[3]}"]] - m[0])) for k, m in mk.items()}; o = {}
        for w, os in (("-6..-2", (-6, -4, -2)), ("controls -8,0,+2", (-8, 0, 2)), ("all marks", offs)):
            for j in J: e = [z for k, z in E.items() if k[1] in os and k[3] == j and (w == "all marks" or k[2] == "right")]; o[f"{j} {w} px mean"] = mean(e); o[f"{j} {w} n"] = len(e)
        o["per camera px ankle/toe"] = {f"{x:+d}": {v: [round(E.get((v, x, "right", j), np.nan)) if (v, x, "right", j) in E else None for j in J] for v in FK.VIEWS} for x in (-8, -6, -4, -2, 0, 2)}; return o
    r0 = R["pulisic", "default", "full", None]; out["model's 2D"] = meas(None, r0["U"]); s0 = PF(r0); out["hand-marked body"] = meas(Xo, s0.proj(Xo)[0]); out["hand-marked body"].update(phys(Xo, offs, oi, ball))
    for k in keys:
        r = R[k]; X = r["X"]; n = k[1] + (" + protected" if k[2] == "protect" else ""); d = np.linalg.norm(X - Xo, axis=-1) * 100; o = out[n] = meas(X, r["uv"]); o.update(phys(X, offs, oi, ball))
        o["cm vs hand-marked ankle/toe"] = {f"{x:+d}": [round(float(d[oi[x], j])) for j in (RA, RT)] for x in (-8, -6, -4, -2, 0, 2)}; o["both feet, all moments, cm vs hand-marked"] = q2(d[:, Q.FOOT]); o["rest vs hand-marked cm"] = q2(d[:, REST]); o["rest of body moved cm"] = q2(np.linalg.norm(X - X0, axis=-1)[:, REST] * 100)
        if k[2] == "full": w = [oi[x] for x in range(-10, 8, 2)]; o["reliance: kicking toe/ankle move cm without side feet, -10..+6"] = q2(np.linalg.norm(R["pulisic", k[1], "drop", "side"]["X"] - X, axis=-1)[w][:, [RA, RT]] * 100)
        o["kept -6,-4,-2 ankle|toe"] = {f"{x:+d}": ["+".join(v for q, v in enumerate(FK.VIEWS) if r["on"][oi[x], q, j]) or "none" for j in (RA, RT)] for x in (-6, -4, -2)}; o["sigma % ankle|toe live,side,front"] = {f"{x:+d}": [(r["sj"][oi[x], :, j] / r["H"][oi[x]] * 100).round(1).tolist() for j in (RA, RT)] for x in (-6, -4, -2)}
        o["ellipsoid"] = {}
        for x in (-8, -6, -4, -2, 0):
            i = oi[x]; e = {}
            for j, nm in ((RA, "ankle"), (RT, "toe")):
                w, V = np.linalg.eigh(r["cov"][i, j]); ray = {v: (lambda z: z / np.linalg.norm(z))(X[i, j] - np.array(r["cams"][i, q]["position"])) for q, v in enumerate(FK.VIEWS)}; dl = X[i, j] - Xo[i, j]
                e[nm] = dict(sd_cm=(np.sqrt(w[::-1]) * 100).round(1).tolist(), long_axis_angle_to_rays_deg={v: round(float(np.degrees(np.arccos(min(1, abs(V[:, -1] @ u)))))) for v, u in ray.items()}, miss_vs_hand_cm=round(float(np.linalg.norm(dl)) * 100), miss_mahalanobis_sd=round(float(np.sqrt(dl @ np.linalg.solve(r["cov"][i, j], dl))), 1), miss_along_side_ray_cm=round(float(dl @ ray["side"]) * 100))
            o["ellipsoid"][f"{x:+d}"] = e
    return out


def PF(r):
    from fits import PFit; return PFit(FK.load())


def phys(X, offs, oi, ball):
    a, t = X[oi[0], RA], X[oi[0], RT]; d = t - a; g = float(np.linalg.norm(ball - a - np.clip((ball - a) @ d / (d @ d), 0, 1) * d)); sp = lambda j: round(float(np.linalg.norm(np.diff(X[oi[-8]:oi[8] + 1, j], axis=0), axis=1).max() / FK.DT), 1); w = [oi[o] for o in range(-14, -7, 2)]   # noqa: E731
    return {"ball_cm": round(g * 100, 1), "peak ankle/toe m/s": [sp(RA), sp(RT)], "lower toe height -30..-24 cm": round(float(X[[oi[o] for o in (-30, -28, -26, -24)]][:, [LT, RT], 2].min(1).mean()) * 100, 1), "kicking toe height -14..-8 cm": round(float(X[w, RT, 2].mean()) * 100, 1)}


def main():
    from fits import saved, study
    R = saved()["R"]; A, B = ronaldo(R), pulisic(R); S = study(); X = {n: json.loads((CA / f"{n}.json").read_text()) for n in ("mirror", "robust")}
    for n in X: assert X[n].pop("stamp", None) == stamp("errors", "study", "fits", n), f"{n}.py must be run again"
    (HERE / "results.json").write_text(json.dumps(dict(study=S, ronaldo_fits=A, pulisic_fits=B, **X, notes=dict(floor="sigma clipped to 1..40 % of his height in the fits", extension=EXT)), indent=1, default=float))
    for t, T in (("RONALDO", A), ("PULISIC", B)):
        print("=====", t)
        for n, o in T.items(): print("--", n); [print("    ", k, ":", v) for k, v in o.items() if k != "ellipsoid"]
    for n in ("default", "c: jerk", "c: jerk+outside_own", "oracle"): print(n); [print("   ", x, e) for x, e in B[n]["ellipsoid"].items()]


if __name__ == "__main__": main()
