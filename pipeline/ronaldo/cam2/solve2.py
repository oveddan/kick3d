"""Joint camera solve: one pivot, one lens bend (kd), optional lens offset d (metres ahead of the pan/tilt axis) and, as a test only,
an optional rise of the ground away from the goal line; per frame rotation + focal. Every feature counts once per frame, soft-L1.

camera centre = pivot + d * R[2]      (R[2] = viewing direction in the world, so R^T (0,0,d))
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); from paint import SIZE, T, points3, goal_frame, LEAN_X  # noqa: E402,E401
from pitchcam.camera import Camera, line_distances  # noqa: E402
rod = lambda w: cv2.Rodrigues(np.asarray(w, float))[0]           # noqa: E731
rvec = lambda R: cv2.Rodrigues(np.asarray(R, float))[0].ravel()  # noqa: E731


def kd_of(c): return c.k1 * 1e6 / c.focal ** 2


def mk(logf, w, pivot, kd, d):
    R = rod(w); f = np.exp(logf); return Camera(float(f), R, np.asarray(pivot, float) + d * R[2], SIZE, kd * f * f / 1e6)


class Relief:
    """Small height differences of the turf (a pitch-level camera 1.1 m up sees 1 cm at 15 m as 1.5 px): heights at NODES, joined by a
    Gaussian-process interpolation (3 cm sd, 2.5 m correlation length). h = 0 is the flat pitch."""
    def __init__(s, nodes, sd=.03, ell=2.5):
        s.N = np.asarray(nodes, float); s.sd, s.ell = sd, ell; K = s.k(s.N, s.N) + 1e-3 * np.eye(len(s.N)); s.Ki = np.linalg.inv(K); s.W = np.linalg.cholesky(s.Ki).T / sd; s.B = {}

    def k(s, A, B): return np.exp(-((A[:, None, :2] - B[None, :, :2]) ** 2).sum(2) / 2 / s.ell ** 2)

    def path(s, name):
        if name not in s.B:
            X = points3(name, 700); X = X[(X[:, 1] > -20) & (X[:, 1] < 8)]; X = X[np.linspace(0, len(X) - 1, min(len(X), 90)).round().astype(int)]; s.B[name] = (X, s.k(X, s.N) @ s.Ki)
        return s.B[name]

    def raised(s, name, h):
        X, B = s.path(name); X = X.copy(); X[:, 2] = B @ h; return X


NODES = [(0, y) for y in (-15, -13, -11, -9, -7, -5)] + [(5.44, y) for y in (-9, -7, -5, -3, -1, 1)] + [(1.8, -9.1), (3.6, -9.1)] + [(16.44, y) for y in (-9, -7, -5, -3, -1)] + [(18.3, -5.3), (19.4, -3)] + [(11, 0)]


def raise_ground(X, slope):
    return X if not slope else X + np.column_stack([0 * X[:, 0], 0 * X[:, 0], np.where(X[:, 2] < .01, slope * X[:, 0], 0)])


def residual(cam, name, p, slope=0.0, relief=None, h=None):
    """Signed distance in px of paint pixels from the projected marking (spot: x and y)."""
    p = np.asarray(p, float)
    if name in ("post_right", "post_left", "crossbar"): return line_distances(cam, p, goal_frame(name))
    if relief is not None and name in ("goal_line", "six_front", "six_right", "box_front", "arc", "penalty_spot"):
        X = relief.raised(name, h)
        if name == "penalty_spot": return cam.project(X)[0] - p[0]
        return poly(cam, X, p)
    if name == "penalty_spot": return (cam.project(raise_ground(points3(name), slope))[0] - p[0])
    if name in T.lines: return line_distances(cam, p, raise_ground(np.array(T.lines[name], float), slope))
    return poly(cam, raise_ground(points3(name), slope), p)


def poly(cam, X, p):
    c = (X - cam.position) @ cam.rotation.T; X = X[c[:, 2] > .3]
    if len(X) < 3: return np.full(len(p), 1e2)
    q = cam.project(X); a, ab = q[:-1], np.diff(q, axis=0); L = (ab ** 2).sum(1) + 1e-9
    t = np.clip(((p[:, None] - a) * ab).sum(2) / L, 0, 1); e = p[:, None] - (a + t[..., None] * ab); d = np.linalg.norm(e, axis=2); i = d.argmin(1); j = np.arange(len(p))
    return d[j, i] * np.sign(ab[i, 0] * e[j, i, 1] - ab[i, 1] * e[j, i, 0])


def rms(cam, name, p, slope=0.0, relief=None, h=None):
    r = np.nan_to_num(residual(cam, name, p, slope, relief, h), nan=1e2); return float(np.linalg.norm(r)) if name == "penalty_spot" else float(np.sqrt(np.mean(r ** 2)))


def feats_res(cam, F, slope=0.0, sig=None, relief=None, h=None):
    out = []
    for n, p in F.items():
        r = np.clip(np.nan_to_num(residual(cam, n, p, slope, relief, h), nan=1e3), -1e3, 1e3); out.append(r / (1 if n == "penalty_spot" else np.sqrt(len(r))) / ((sig or {}).get(n, 1.0)))
    return np.concatenate(out) if out else np.zeros(0)


def thin(F, drop=(), m=24):
    out = {}
    for n, p in F.items():
        if n in drop: continue
        p = np.asarray(p, float); out[n] = p if len(p) <= m else p[np.linspace(0, len(p) - 1, m).round().astype(int)]
    return out


def solve(feats, starts, drop=(), lever=0.0, kd=None, slope=0.0, pivot=None, links=None, smooth=None, lever_max=1.5, kd_max=.06, sig=None, nfev=120, relief=None, h=None):
    """feats, starts: {frame: {...}}, {frame: Camera}. lever: number (held) or None (free). slope: number or None. pivot: None = free.
    links: [(a, b, px_a, px_b)] distant background points, tie rotation + zoom of a to b. -> dict"""
    ks = sorted(starts); FF = [thin(feats.get(k, {}), drop) for k in ks]; n = len(ks); C = [starts[k] for k in ks]; ix = {k: i for i, k in enumerate(ks)}
    L0 = .5 if lever is None else lever; piv0 = np.median([c.position - L0 * c.rotation[2] for c in C], 0) if pivot is None else np.asarray(pivot, float)
    x0 = np.r_[piv0, np.median([kd_of(c) for c in C]) if kd is None else kd, L0, 0 if slope is None else slope, np.concatenate([np.r_[np.log(c.focal), rvec(c.rotation)] for c in C]), np.zeros(0) if relief is None else (np.zeros(len(relief.N)) if h is None else h)]; nh = 0 if relief is None else len(relief.N); e = 6 + 4 * n
    x0[3] = np.clip(x0[3], -kd_max, kd_max)
    free = np.ones(len(x0), bool); free[:3] = pivot is None; free[3] = kd is None; free[4] = lever is None; free[5] = slope is None; free[e:] = h is None
    lo, hi = np.full(len(x0), -np.inf), np.full(len(x0), np.inf); lo[3], hi[3] = -kd_max - 1e-9, kd_max + 1e-9; lo[4], hi[4] = -1e-6, lever_max; lo[5], hi[5] = -.03, .03
    links = [(ix[a], ix[b], *_un(p, q)) for a, b, p, q in (links or []) if a in ix and b in ix]
    full = lambda z: _put(x0, free, z)                          # noqa: E731
    cam = lambda x, i: mk(x[6 + 4 * i], x[7 + 4 * i:10 + 4 * i], x[:3], x[3], x[4])   # noqa: E731

    def res(z):
        x = full(z); cs = [cam(x, i) for i in range(n)]; r = [feats_res(c, f, x[5], sig, relief, x[e:]) for c, f in zip(cs, FF)]
        for a, b, p, q in links:
            r.append(((transfer(cs[a], cs[b], p) - q) / np.sqrt(len(p))).ravel() * 1.0)
        if nh: r.append(relief.W @ x[e:])
        return np.concatenate(r)
    m = [len(feats_res(c, f)) for c, f in zip(C, FF)]; rows = sum(m) + sum(2 * len(l[2]) for l in links) + nh; sp = np.zeros((rows, len(x0)), bool); r = 0
    for i, j in enumerate(m): sp[r:r + j, :6] = 1; sp[r:r + j, e:] = 1; sp[r:r + j, 6 + 4 * i:10 + 4 * i] = 1; r += j
    for a, b, p, q in links:
        j = 2 * len(p); sp[r:r + j, 3] = 1
        for i in (a, b): sp[r:r + j, 6 + 4 * i:10 + 4 * i] = 1
        r += j
    if nh: sp[r:, e:] = 1
    f = least_squares(res, x0[free], bounds=(lo[free], hi[free]), x_scale="jac", loss="soft_l1", f_scale=1.0, jac_sparsity=sp[:, free], max_nfev=nfev); x = full(f.x)
    return dict(cams={k: cam(x, i) for i, k in enumerate(ks)}, pivot=x[:3].copy(), kd=float(x[3]), lever=float(x[4]), slope=float(x[5]), h=x[e:].copy(), relief=relief, cost=float(f.cost), fit=f, free=free)


def _put(x0, free, z): x = x0.copy(); x[free] = z; return x


def _un(p, q):
    if len(p) > 30: i = np.random.default_rng(0).choice(len(p), 30, replace=False); p, q = p[i], q[i]
    return p, q


def transfer(ca, cb, p):
    """Far-away points: pixels in a -> pixels in b."""
    d = np.column_stack([ca.normalise(p), np.ones(len(p))]) @ ca.rotation @ cb.rotation.T; xy = d[:, :2] / d[:, 2:]
    return cb.focal * xy * cb._bend((xy ** 2).sum(1, keepdims=True)) + cb.centre


def J(c): return dict(position=[round(float(v), 4) for v in c.position], rotation=np.round(c.rotation, 7).tolist(), focal=round(float(c.focal), 3), k1=round(float(c.k1), 6), size=list(c.size))


def UJ(d): return Camera(float(d["focal"]), np.array(d["rotation"], float), np.array(d["position"], float), tuple(d.get("size", SIZE)), float(d.get("k1", 0)))
