"""Does the solver find a camera it should find? Made-up joints: a stored motion seen by a known camera, with and without noise. No footage.
    pipeline/workflow/.venv/bin/python -B pipeline/live/cam_from_body/check_solver.py"""
import json, sys
import numpy as np
from fit import *
E = [json.loads(x) for x in open(HERE.parents[1] / "live/out/cam-check-yamal/events.jsonl")]
s = [e for e in E if e["step"] == "body3d_seq"][-1]
nan = lambda p: [np.nan] * 3 if p is None else p
J = np.array([[nan(p) for p in q] + [nan(a), nan(b)] for q, a, b in zip(s["joints"], s["left_toe"], s["right_toe"])], float)
body, fps = Body(s["times"], J), s["fps"]
z = int(np.argmin(np.abs(s["times"])))
C = np.nanmean(J[z, 5:17], 0)
rng = np.random.default_rng(0)
for az, up, d, tall in ((-100, 9, 65, 300), (40, 12, 90, 250), (-60, 2, 18, 500)):
    x = [np.radians(az), np.radians(up), np.log(d), 900, 560, np.radians(.5), np.log(tall / 1.8)]
    pos, R, f = camera(x, C)
    k = np.arange(-24, 14, 1.0)
    for noise in (0, 1, 2.5):
        q = project(pos, R, f, body.at(k / fps)) + rng.normal(0, noise / 100 * tall / 2 ** .5, (len(k), 19, 2))
        w = np.where(np.isnan(q[..., 0]), 0, 0.9)
        i = int(np.argmin(np.abs(k)))
        a = one(J[z], q[i], w[i])
        b = shot(body, k, q, w, fps, first=a)
        c = free(body, k, q, w, fps, b)
        print("camera %d m away, he is %d px, noise %.1f%% |" % (d, tall, noise), " | ".join("%s: %.1f m off (%.0f%%), says sd %.0f%%, focal %+.0f%%, %s, x%.2f" % (n, np.linalg.norm(np.array(r["camera"]["position"]) - pos), 100 * np.linalg.norm(np.array(r["camera"]["position"]) - pos) / d, 100 * r["sd_rel"], 100 * (r["camera"]["focal"] / f - 1), r["naming"], r.get("speed", 1)) for n, r in (("A", a), ("B", b), ("C", c))), flush=True)
