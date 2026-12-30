"""Shared by the scripts of experiments/checks/accuracy. Imports pipeline/ronaldo/auto/tri_fit.py and experiments/body/baseline/sam3d/fit_kick.py; changes neither. No network."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(k, "1")
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; CACHE = HERE / "cache"; CACHE.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "pipeline/ronaldo/auto"))
import tri_fit as TF  # noqa: E402
TF.configure("v2", TF.FIVE, "fit")                      # the adopted run: re-marked cameras (lens offset), five shots
C, FK, T, SHOTS, I = TF.C, TF.FK, TF.T, TF.SHOTS, TF.I
GROUPS = {"head/shoulders/hips": ["head", "neck", "left_shoulder", "right_shoulder", "left_hip", "right_hip"], "elbows/wrists": ["left_elbow", "right_elbow", "left_wrist", "right_wrist"],
          "knees": ["left_knee", "right_knee"], "ankles": ["left_ankle", "right_ankle"], "toes": ["left_toe", "right_toe"]}
GI = {g: [I[n] for n in v] for g, v in GROUPS.items()}
RA, RT = I["right_ankle"], I["right_toe"]
HIP_R = np.array([11.3, -2.2, 1.2])
WIN = np.arange(-.46, .3201, .02)                       # every shot has pictures here: all comparisons between subsets of the shots, real and synthetic, use exactly these moments
KEEP_PULISIC = "keep-pulisic" in sys.argv               # reuse the second clip's numbers already in cache/ (stops if there are none); without this word both clips are computed


def mp(e): e = np.asarray(e).ravel(); e = e[np.isfinite(e)]; return [round(float(np.median(e)), 2), round(float(np.percentile(e, 90)), 2)] if len(e) else [None, None]
def by_group(d): return {**{g: mp(d[..., ii]) for g, ii in GI.items()}, "all": mp(d)}            # d (...,16)
def cell(q): return "-" if q[0] is None else f"{q[0]:.1f} ({q[1]:.1f})"
def save(name, d): (HERE / "cache" / f"{name}.json").write_text(json.dumps(d))
def read(name): return json.loads((HERE / "cache" / f"{name}.json").read_text())


def ronaldo():
    """A camera with a lens offset (v2 pitch_level) carries it as cam['lens_offset'], so that turning the camera also moves its lens."""
    P, _ = TF.load(); off = {s: o for s, (o, _) in TF.check_offset().items()}
    P = [{**p, "cam": {**p["cam"], "lens_offset": off[SHOTS[p["s"]]]}} if SHOTS[p["s"]] in off else p for p in P]
    return P, [i for i, p in enumerate(P) if p["usable"]]


def rot(axis, a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if axis == "x" else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def bend(cam, pan=0., tilt=0., zoom=0.):
    """pan, tilt in px at the picture centre; zoom = relative change of focal length."""
    f = cam["focal"]; R0 = np.array(cam["rotation"]); R = rot("x", tilt / f) @ rot("y", pan / f) @ R0; out = {**cam, "rotation": R.tolist(), "focal": f * (1 + zoom)}
    if cam.get("lens_offset"): out["position"] = (np.array(cam["position"]) + cam["lens_offset"] * (R[2] - R0[2])).tolist()
    return out


def radius(cam, X):
    """Distance of point X from the picture centre, px: a relative focal error e moves it by e * radius."""
    return float(np.linalg.norm(C.project(cam, X) - [960., 540.]))


# ------------------------------------------------------------------------------------------------ per-moment triangulation from the kept 2D joints, no body model, no smoothing
class Tracks:
    """Per shot: times, cameras, 2D joints (left/right as the fit decided), which were kept, assumed 2D sd. Between two pictures of a shot the RAY is interpolated."""
    def __init__(s, shots, names):
        s.shots, s.names = shots, names                          # list of dicts t, cams, U (n,16,2), on (n,16), sig (n,), dt (picture spacing)
        for q in shots:
            q["R"] = np.array([c["rotation"] for c in q["cams"]]); q["c"] = np.array([c["position"] for c in q["cams"]]); q["f"] = np.array([c["focal"] for c in q["cams"]])
            q["k1"] = np.array([c.get("k1", 0) for c in q["cams"]]); q["k2"] = np.array([c.get("k2", 0) for c in q["cams"]])
            q["off"] = np.array([c.get("lens_offset", 0.) for c in q["cams"]])

    def rays(s, v, pan=0., tilt=0., zoom=0.):
        """pan, tilt (px at the centre), zoom: scalars or one value per picture."""
        q = s.shots[v]; n = len(q["t"]); pan, tilt, zoom = (np.broadcast_to(np.asarray(z, float), (n,)) for z in (pan, tilt, zoom)); f = q["f"] * (1 + zoom)
        d = (q["U"] - [960., 540.]) / f[:, None, None]; xy = d.copy()
        for _ in range(30): r2 = (xy ** 2).sum(-1, keepdims=True); xy = d / (1 + q["k1"][:, None, None] * r2 + q["k2"][:, None, None] * r2 ** 2)
        R = np.array([rot("x", b / g) @ rot("y", a / g) @ M for a, b, g, M in zip(pan, tilt, q["f"], q["R"])]); w = np.einsum("nba,njb->nja", R, np.concatenate([xy, np.ones(xy.shape[:2] + (1,))], -1))
        return w / np.linalg.norm(w, axis=-1, keepdims=True), q["c"] + q["off"][:, None] * (R[:, 2] - q["R"][:, 2])    # rays, lens positions

    def at(s, v, d, cen, times):
        """Rays of shot v at `times` (m,), interpolated between kept neighbours at most 2.2 pictures apart. -> dir (m,16,3), centre (m,3), weight (m,16) with 0 = nothing there"""
        q = s.shots[v]; m = len(times); D = np.zeros((m, 16, 3)); W = np.zeros((m, 16)); cen = np.array([np.interp(times, q["t"], cen[:, k]) for k in range(3)]).T; fs = np.interp(times, q["t"], q["f"] / q["sig"])
        for j in range(16):
            i = np.nonzero(q["on"][:, j])[0]
            if len(i) < 2: continue
            t = q["t"][i]; b = np.clip(np.searchsorted(t, times), 1, len(t) - 1); a = b - 1; ok = (times >= t[0] - .5 * q["dt"]) & (times <= t[-1] + .5 * q["dt"]) & ((t[b] - t[a] <= 2.2 * q["dt"]) | (abs(times - t[a]) < 1e-6) | (abs(times - t[b]) < 1e-6))
            u = ((times - t[a]) / (t[b] - t[a]))[:, None]; z = (1 - u) * d[i[a], j] + u * d[i[b], j]; D[:, j] = z / np.linalg.norm(z, axis=-1, keepdims=True); W[ok, j] = 1
        return D, cen, W * fs[:, None]

    def tri(s, times, bend=None, clock=None, drop=()):
        """-> X (m,16,3) nan where fewer than two shots, number of shots, formal covariance per unit 2D sd. bend {v: (pan, tilt, zoom)}; clock {v: seconds added to that shot's times}"""
        bend, clock = bend or {}, clock or {}; m = len(times); L = []
        for v in range(len(s.shots)):
            if v not in drop: L.append(s.at(v, *s.rays(v, *bend.get(v, (0., 0., 0.))), times - clock.get(v, 0.)))
        X = np.tile(HIP_R if s.names == SHOTS else [7.5, -7., 1.], (m, 16, 1)).astype(float); n = sum((W > 0).astype(int) for _, _, W in L)
        for _ in range(4):
            A = np.zeros((m, 16, 3, 3)); b = np.zeros((m, 16, 3))
            for D, c, W in L:
                w = (W / np.linalg.norm(X - c[:, None], axis=-1)) ** 2; M = (np.eye(3) - D[..., :, None] * D[..., None, :]) * w[..., None, None]; A += M; b += np.einsum("mjab,mb->mja", M, c)
            A[n < 2] = np.eye(3); X = np.linalg.solve(A, b[..., None])[..., 0]
        X[n < 2] = np.nan; V = np.linalg.inv(A); V[n < 2] = np.nan; return X, n, V


def tracks_ronaldo(F, on=None):
    on = F.on if on is None else on; q = []
    for v in range(5):
        i = np.nonzero(F.S == v)[0]; i = i[np.argsort(F.t0[i])]; q.append(dict(t=F.t0[i], cams=[F.P[k]["cam"] for k in i], U=F.U[i], on=on[i], sig=F.sig[i], H=F.H[i], dt=TF.RATE[SHOTS[v]] / 25))
    return Tracks(q, SHOTS)


def tracks_pulisic(D, on):
    return Tracks([dict(t=np.array(D["offs"]) / 60., cams=[D["cams"][i, v] for i in range(len(D["offs"]))], U=np.nan_to_num(D["U"][:, v]), on=on[:, v], sig=D["H"][:, v] * FK.SIG_FRAC, H=D["H"][:, v], dt=2 / 60.) for v in range(3)], T.VIEWS)
