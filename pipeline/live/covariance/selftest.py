"""The algebra of the weighted step on made-up cameras with known errors. No model, no footage.
    pipeline/workflow/.venv/bin/python -B pipeline/live/covariance/selftest.py"""
import json

import numpy as np

import cov
from cov import body3d


def camera(a, dist):
    pos = np.array([dist * np.cos(a), dist * np.sin(a), 4.0])
    z = np.array([0, 0, 1.0]) - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return dict(position=pos, rotation=np.array([x, np.cross(z, x), z]), focal=100.0 * dist, k1=0.0)


rng, err = np.random.default_rng(1), {k: [] for k in ("plain", "flat", "cov", "wrong way round")}
cov.now["arm"] = "cov"
V = [body3d.View(dict(shot=i, people=[], camera=camera(a, 40), score=1.0)) for i, a in enumerate((0, 1.0, 2.2, 3.5))]
for v in V:
    v.ppm = 100.0
for _ in range(600):
    X, obs = rng.normal(size=3) * 0.3 + [0, 0, 1], []
    for v in V:
        s, t = np.sort(rng.uniform(0.5, 9, 2)), rng.uniform(0, np.pi)          # sigmas in px (= cm here), long axis anywhere
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        S = R @ np.diag(s ** 2) @ R.T
        obs.append((v, v.px(X) + rng.multivariate_normal([0, 0], S + 9 * np.eye(2) * 0), S))
    plain = body3d.joint([(v, q, v.ray(q), 1.0) for v, q, _ in obs])[0]
    if plain is None:
        continue
    err["plain"].append(np.linalg.norm(plain - X))
    for k, change in (("flat", lambda S: 0 * S), ("cov", lambda S: S), ("wrong way round", lambda S: np.trace(S) * np.eye(2) - S)):
        Y = plain
        for _ in range(5):
            Y = cov.nearer(Y, [(v, q, change(S), 1.0) for v, q, S in obs], 0.5)
        err[k].append(np.linalg.norm(Y - X))
out = {k: round(100 * float(np.median(v)), 2) for k, v in err.items()}
print("made-up errors, 4 views, median 3D miss in cm:", out)
assert out["cov"] < 0.9 * out["flat"] and out["wrong way round"] > out["flat"] and abs(out["plain"] - out["flat"]) < 0.3
(cov.HERE / "selftest.json").write_text(json.dumps(out))
