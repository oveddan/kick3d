"""Diagnosis, written AFTER Test 1's scores were seen; it changes no result. Is it the search or the evidence? -> probe.json
Form B begun at the paint camera: (free) all unknowns free from there; (held) direction and distance held at the paint camera's, the rest free."""
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np

import fit as F
from collect import stored
from hold import BODIES, accepted, arrays, balls, carried, compare, looked

H = json.loads(Path(__file__).with_name("hold.json").read_text())


def job(a):
    clip, n, true, ball = a
    r = pickle.loads((BODIES / ("%s_without_%d.pkl" % (clip, n))).read_bytes())
    X, body = arrays(r["body"], r["seq"])
    if body is None:
        return clip, n, None
    v, long, old = looked(clip, n), looked(clip, n, "_long"), H[clip][str(n)]["B"]
    clock, xy, w, _ = carried(v)
    fps = v["fps"]
    if old["speed"] < 0.7 and long:          # the same pictures as the scored fit used, as near as its final speed says
        c2, xy2, w2, _ = carried(long)
        ok = (c2 * old["speed"] / fps >= body.t[0] - 0.02) & (c2 * old["speed"] / fps <= body.t[-1] + 0.02)
        if ok.sum() >= 8:
            clock, xy, w = c2[ok], xy2[ok], w2[ok]
    C = np.nanmean(body.at(np.zeros(1))[0, 5:17], 0)
    out = np.array(true["position"]) - C
    d = np.linalg.norm(out)
    R = np.array(true["rotation"])
    u = F.project(np.array(true["position"]), R, true["focal"], C[None])[0]
    x0 = np.r_[np.arctan2(out[1], out[0]), np.arcsin(out[2] / d), np.log(d), u, 0, np.log(true["focal"] / d)]
    use = (w >= .2) & ~np.isnan(xy[..., 0])
    use[:, 1:5] = False
    size, res_all = np.exp(old_lm(old, C)), {}
    for way in ("free", "held", "scored"):
        best = None
        for name, k in F.ORDER.items():
            q, c = xy[:, k], np.where(use[:, k], w[:, k], 0)

            def res(x):
                X = body.at((clock - x[8]) * np.exp(x[7]) / fps)
                good = ~np.isnan(X[..., 0])
                pos, R, f = F.camera(x, C)
                e = (F.project(pos, R, f, np.where(good[..., None], X, 0)) - np.nan_to_num(q)) / size / F.SCALE * np.sqrt(np.where(good, c, 0))[..., None]
                return np.r_[e.ravel(), x[5] / F.ROLL * np.sqrt(len(clock) / 4)]
            speeds = (old["speed"],) if way == "scored" else (1.0, 0.33, 0.12, old["speed"])
            for s in speeds:
                s0 = np.r_[x0, np.log(s), 0.0]
                lo, hi = np.r_[F.LO, np.log(F.S0), F.O0], np.r_[F.HI, np.log(F.S1), F.O1]
                if way == "held":
                    lo[:3], hi[:3] = x0[:3] - 2e-6, x0[:3] + 2e-6
                if way == "scored":             # the scored answer's own cost on the same rows and weights
                    p = np.array(old["camera"]["position"]) - C
                    e = np.linalg.norm(p)
                    m = F.project(C + p, np.array(old["camera"]["rotation"]), old["camera"]["focal"], C[None])[0]
                    s0 = np.r_[np.arctan2(p[1], p[0]), np.arcsin(p[2] / e), np.log(e), m, 0, np.log(old["camera"]["focal"] / e), np.log(s), old["shift"]]
                g = F.solve(res, s0, lo, hi, F.XS + [.1, .5])
                if best is None or g.cost < best[0].cost:
                    best = g, name
        g, name = best
        cam = F.plain(g.x, C)
        z = compare(dict(camera=cam), true, C, ball)
        res_all[way] = dict(cost=float(g.cost), naming=name, speed=float(np.exp(g.x[7])), distance_ratio=z["distance_ratio"], apart_rel=z["apart_rel"], direction_deg=z["direction_deg"], focal_pct=z["focal_pct"], markings_line=z["markings_line"], ball=z["ball"])
    return clip, n, res_all


def old_lm(old, C):
    p = np.linalg.norm(np.array(old["camera"]["position"]) - C)
    return np.log(old["camera"]["focal"] / p)


if __name__ == "__main__":
    B, jobs = balls(), []
    for c in H:
        S = stored(c)
        jobs += [(c, int(n), S["cams"][int(n)]["camera"], B[c]) for n, r in H[c].items() if r.get("B")]
    out = {}
    with ProcessPoolExecutor(12) as run:
        for c, n, r in run.map(job, jobs):
            out.setdefault(c, {})[str(n)] = r
            if r:
                print("%-10s %2d cost: scored-refined %7.1f, from truth %7.1f, held at truth %7.1f | from truth: dist x%.2f dir %.1f %s | held: focal %+.0f%% lines %s ball %s speed %.2f %s" % (c, n, r["scored"]["cost"], r["free"]["cost"], r["held"]["cost"], r["free"]["distance_ratio"], r["free"]["direction_deg"], r["free"]["naming"], r["held"]["focal_pct"], r["held"]["markings_line"], r["held"]["ball"], r["held"]["speed"], r["held"]["naming"]), flush=True)
    Path(__file__).with_name("probe.json").write_text(json.dumps(out, indent=1) + "\n")
