"""Independent check of cameras (and replay clocks) on the player: by-eye marks against the 3D joints of scene/kick.json,
interpolated to the frame's real time and projected through that frame's camera.

Marks: experiments/first_kick/marks/bicycle/*_dense.json (live, side, front, low; joints named as in kick.json) and experiments/first_kick/marks/bicycle/camcheck_dense.json
(goal and low; head, hip_a/hip_b, ank_a/ank_b with left/right not asserted: the better pairing is taken).
Error per mark in px and as % of his projected height (head-neck + neck-hips + mean leg length, at the hips' depth).
"""
import json, glob
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CENTRE = np.array([960.0, 540.0])


def project(cam, X):
    R = np.array(cam["rotation"]); c = (np.atleast_2d(X) - np.array(cam["position"])) @ R.T
    xy = c[:, :2] / np.where(c[:, 2:] > 0.05, c[:, 2:], np.nan)
    r2 = (xy ** 2).sum(1, keepdims=True)
    return cam["focal"] * xy * (1 + cam.get("k1", 0) * r2 + cam.get("k2", 0) * r2 ** 2) + CENTRE


def depth(cam, X):
    return float((np.array(cam["rotation"]) @ (np.asarray(X, float) - np.array(cam["position"])))[2])


def load_body():
    return {f["offset"]: {n: np.array(j["xyz"]) for n, j in f["joints"].items() if j} for f in json.load(open(ROOT / "scene/kick.json"))["frames"]}


def body_at(B, r):
    lo = int(np.floor(r)); w = r - lo
    a, b = B.get(lo), B.get(lo + 1)
    if a is None or b is None:
        a = b = a or b; w = 0
    if a is None:
        return None
    return {n: (1 - w) * a[n] + w * b.get(n, a[n]) for n in a}


def height_px(cam, X):
    hm = (X["kick_hip"] + X["trail_hip"]) / 2
    leg = np.mean([np.linalg.norm(X[f"{s}_knee"] - X[f"{s}_hip"]) + np.linalg.norm(X[f"{s}_ank"] - X[f"{s}_knee"]) for s in ("kick", "trail")])
    h3 = np.linalg.norm(X["head"] - X["neck"]) + np.linalg.norm(X["neck"] - hm) + leg
    return cam["focal"] / depth(cam, hm) * h3


def load_marks(views=None):
    """[(view, k, joint, xy)] from all by-eye mark files."""
    out = []
    for f in sorted(glob.glob(str(ROOT / "experiments/first_kick/marks/bicycle/*_dense.json"))):
        if "before" in f:
            continue
        for m in json.load(open(f))["marks"]:
            if views and m["view"] not in views:
                continue
            out.append((m["view"], int(m["offset"] if "offset" in m else m["k"]), m["joint"], np.array(m["xy"], float)))
    return out


PAIRS = {"hip": ("kick_hip", "trail_hip"), "ank": ("kick_ank", "trail_ank")}


def errors(cams, marks, real=None, B=None):
    """cams: {view: {k: camera dict}}, real: {view: {k: real_offset}} -> {view: [(k, joint, err_px, err_pct)]}."""
    B = B or load_body()
    by = {}
    for v, k, j, xy in marks:
        by.setdefault((v, k), []).append((j, xy))
    out = {}
    for (v, k), ms in sorted(by.items()):
        cam = cams.get(v, {}).get(k)
        r = (real or {}).get(v, {}).get(k, k)
        if cam is None or r is None:
            continue
        X = body_at(B, r)
        if X is None:
            continue
        h = height_px(cam, X)
        res = []
        sym = {}
        for j, xy in ms:
            if j in X:
                res.append((j, float(np.linalg.norm(project(cam, X[j])[0] - xy))))
            elif j[:-2] in PAIRS:
                sym.setdefault(j[:-2], {})[j[-1]] = xy
        for part, d in sym.items():
            P = project(cam, np.array([X[n] for n in PAIRS[part]]))
            if len(d) == 2:
                e1 = np.linalg.norm(P[0] - d["a"]) + np.linalg.norm(P[1] - d["b"])
                e2 = np.linalg.norm(P[1] - d["a"]) + np.linalg.norm(P[0] - d["b"])
                pa, pb = (P[0], P[1]) if e1 <= e2 else (P[1], P[0])
                res += [(part + "_a", float(np.linalg.norm(pa - d["a"]))), (part + "_b", float(np.linalg.norm(pb - d["b"])))]
            else:
                (s, xy), = d.items()
                res.append((part + "_" + s, float(np.min(np.linalg.norm(P - xy, axis=1)))))
        out.setdefault(v, []).extend((k, j, e, 100 * e / h) for j, e in res)
    return out


def summary(errs):
    s = {}
    for v, rows in errs.items():
        e = np.array([r[2] for r in rows]); p = np.array([r[3] for r in rows])
        s[v] = dict(n=len(rows), median_px=round(float(np.median(e)), 1), worst_px=round(float(e.max()), 1),
                    median_pct=round(float(np.median(p)), 1), worst_pct=round(float(p.max()), 1))
    return s


def bias(errs_vec):
    return errs_vec


def cams_from(path):
    d = json.load(open(path))["views"]
    cams = {v: {int(k): r["camera"] for k, r in rows.items() if r.get("camera")} for v, rows in d.items()}
    real = {v: {int(k): r.get("real_offset") for k, r in rows.items()} for v, rows in d.items()}
    return cams, real


if __name__ == "__main__":
    import sys
    cams, real = cams_from(sys.argv[1] if len(sys.argv) > 1 else ROOT / "experiments/ball/ball_track/cameras.json")
    e = errors(cams, load_marks(), real)
    print(json.dumps(summary(e), indent=1))
