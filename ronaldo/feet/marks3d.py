"""Feet in 3D from the by-eye marks alone: a pitch_level mark, and the side_slow line of sight interpolated to its time between the two neighbouring side_slow marks (camera position and direction, linear in time), triangulated;
then the distance of each fitted body from that point, for all marks and without those that rest on a 'soft' (blurred) mark. -> cache/marks3d.json"""
import json
import numpy as np
import feetlib as Q, fit_feet
from experiments import V, resolve, C as CA, SLOW
P = Q.loaded(); mk = Q.marks(); by = {(Q.SHOTS[p["s"]], p["e"]["frame"]): p for p in P}; T = Q.stored(CA / "tables.pkl")
FT = {"baseline": Q.fit(), "recipe": Q.fit(fit_feet.options()), "c: feet from slow shots only": Q.fit(resolve(V["c: feet from slow shots only"], T)), "c+h: slow shots only, 1 %": Q.fit(resolve(V["c+h: slow shots only, 1 %"], T))}
side = sorted((by["side_slow", int(f)]["t"], int(f)) for f in mk["side_slow"]); rows = []
for f, m in mk["pitch_level"].items():
    p = by["pitch_level", int(f)]
    for j, u in m["marks"].items():
        s = [(t, k) for t, k in side if j in mk["side_slow"][str(k)]["marks"]]; a = [q for q in s if q[0] <= p["t"]][-1:]; b = [q for q in s if q[0] > p["t"]][:1]
        if not a or not b or b[0][0] - a[0][0] > .045: continue
        w = (p["t"] - a[0][0]) / (b[0][0] - a[0][0]); ends = []
        for k in (a[0][1], b[0][1]): q = by["side_slow", k]["cam"]; ends.append((np.array(q["position"], float), np.array(Q.TF.C.unproject_dir(q, np.array(mk["side_slow"][str(k)]["marks"][j])))))
        ds = (1 - w) * ends[0][1] + w * ends[1][1]; ray = [(np.array(p["cam"]["position"], float), np.array(Q.TF.C.unproject_dir(p["cam"], np.array(u)))), ((1 - w) * ends[0][0] + w * ends[1][0], ds / np.linalg.norm(ds))]
        M = [np.eye(3) - np.outer(d, d) for _, d in ray]; X = np.linalg.solve(sum(M), sum(m_ @ c for m_, (c, _) in zip(M, ray))); n_ = np.cross(ray[0][1], ray[1][1]); gap = abs((ray[0][0] - ray[1][0]) @ n_) / np.linalg.norm(n_) * 100
        soft = j in m["soft"] or any(j in mk["side_slow"][str(k[0][1])]["soft"] for k in (a, b)); Y = {n: F.at(p["t"])[0][Q.I[j]] for n, F in FT.items()}; dep = ray[1][1]
        rows.append(dict(frame=int(f), t=round(p["t"], 3), joint=j, soft=soft, rays_apart_cm=round(float(gap), 1), angle_deg=round(float(np.degrees(np.arccos(abs(ray[0][1] @ ray[1][1])))), 0), dist_cm={n: round(float(np.linalg.norm(y - X)) * 100, 1) for n, y in Y.items()}, along_side_view_cm={n: round(float((y - X) @ dep) * 100, 1) for n, y in Y.items()}))
for r in rows: print(r)
mm = lambda q: {n: [round(float(f([r["dist_cm"][n] for r in q])), 1) for f in (np.median, np.mean, np.max)] for n in FT} | dict(n=len(q), pictures=len({r["frame"] for r in q}))      # noqa: E731
out = {f"{k}, {w}": mm([r for r in rows if k in r["joint"] and (w == "all" or not r["soft"])]) for k in ("toe", "ankle") for w in ("all", "without soft marks")}; out["window -200..-20 ms, toe+ankle"] = mm([r for r in rows if -.2 < r["t"] < -.02])
out["rays apart, cm (median, p90)"] = [round(float(np.percentile([r["rays_apart_cm"] for r in rows], q)), 1) for q in (50, 90)]; print(json.dumps(out, indent=1))
kept = {}
for n in ("baseline", "recipe"):
    G = FT[n]; m = (G.t0 > -.19) & (G.t0 < -.07); kept[n] = {Q.SHOTS[s]: {j: [int(G.on[m & (G.S == s), Q.I[j]].sum()), int((m & (G.S == s)).sum())] for j in Q.JN} for s in range(5)}; print(n, kept[n])
(CA / "marks3d.json").write_text(json.dumps(dict(stamp=Q.stamp(Q.HERE / "marks3d.py"), summary_median_mean_max_cm=out, kept_of_pictures_190_to_70_ms_before=kept, rows=rows), indent=1))
