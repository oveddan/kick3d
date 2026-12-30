"""Batched version of pipeline/ronaldo/solver.py's residual, so one numpy call gives the residual for several cameras at once.
Same model, same units, same residuals as solver.feat_res(solver.make(x)). Used by assign.resolve for the value and the Jacobian."""
import numpy as np

C0 = np.array([960., 540.])
STEP = np.array([1e-6] * 4 + [1e-5] * 3 + [1e-7])


def rodrigues(r):
    th = np.linalg.norm(r, axis=1); a = r / np.maximum(th, 1e-12)[:, None]; c, s = np.cos(th), np.sin(th); v = 1 - c; x, y, z = a.T
    return np.stack([c + x * x * v, x * y * v - z * s, x * z * v + y * s, y * x * v + z * s, c + y * y * v, y * z * v - x * s,
                     z * x * v - y * s, z * y * v + x * s, c + z * z * v], 1).reshape(-1, 3, 3)


def curve_px(cam, X, p):
    """pipeline/ronaldo/common.curve_distances for many pixels: nearest vertex, then the two pieces that meet there."""
    q = cam.project(X); q = q[np.isfinite(q).all(1)].astype(np.float32); p = p.astype(np.float32)
    if len(q) < 2: return np.full(len(p), 1e3)
    k = ((p[:, None, 0] - q[:, 0]) ** 2 + (p[:, None, 1] - q[:, 1]) ** 2).argmin(1); v = q[k]; best = np.linalg.norm(p - v, axis=1)
    for o in (-1, 1):
        ab = q[np.clip(k + o, 0, len(q) - 1)] - v; t = np.clip(((p - v) * ab).sum(1) / ((ab ** 2).sum(1) + 1e-9), 0, 1); best = np.minimum(best, np.linalg.norm(p - v - t[:, None] * ab, axis=1))
    return best


class Residual:
    """feats: {name: (N,2) px}. Call with x (B,8) = [log f, rvec, position, kd] -> (B, number of residuals)."""

    def __init__(self, feats, T):
        self.L, self.E, self.K, self.S, idx, W, P, order, at = [], [], [], None, [], [], [], [], 0
        for n, p in feats.items():
            p = np.asarray(p, float).reshape(-1, 2)
            if n in T.lines: idx += [len(self.E)] * len(p); W += [1 / np.sqrt(len(p))] * len(p); self.E.append(T.lines[n]); P.append(p); order.append(("l", len(p)))
            elif n in T.curves: self.K.append((np.asarray(T.curves[n], float), p, 1 / np.sqrt(len(p)))); order.append(("c", len(p)))
            else: self.S = (np.array(T.landmarks[n], float), p[0]); order.append(("s", 2))
        self.order = order; self.idx, self.W = np.array(idx, int), np.array(W)
        if P: self.E = np.array(self.E, float); self.U = np.vstack(P) - C0; self.r2 = (self.U ** 2).sum(1)

    def undistort(self, kd):
        """Scale of each line pixel, by the same fixed-point steps as Camera.normalise (focal cancels out)."""
        s = np.ones((len(kd), len(self.r2)))
        if np.any(kd):
            k = kd[:, None] * self.r2 / 1e6
            for _ in range(20): s = 1 / (1 + k * s * s)
        return s

    def __call__(self, x):
        x = np.atleast_2d(x); f, R, C, kd = np.exp(x[:, 0]), rodrigues(x[:, 1:4]), x[:, 4:7], x[:, 7]; Rt = R.transpose(0, 2, 1); out = {}
        if len(self.idx):
            e = (self.E.reshape(1, -1, 3) - C[:, None]) @ Rt; e = e.reshape(len(x), -1, 2, 3); a, b = e[:, :, 0], e[:, :, 1]
            n = np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2], a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)
            n = (n / (np.hypot(n[..., 0], n[..., 1]) + 1e-12)[..., None])[:, self.idx]
            u, first = np.unique(kd, return_inverse=True); s = self.undistort(u)[first]
            out["l"] = np.nan_to_num(s * (n[..., 0] * self.U[:, 0] + n[..., 1] * self.U[:, 1]) + f[:, None] * n[..., 2], nan=1e3) * self.W
        out["c"] = [self.curve(X, p, w, f, Rt, C, kd) for X, p, w in self.K]
        if self.S is not None: out["s"] = np.nan_to_num(self.project(self.S[0][None], f, Rt, C, kd)[:, 0] - self.S[1], nan=1e3)
        parts, i, j = [], 0, 0
        for t, m in self.order:
            if t == "l": parts.append(out["l"][:, i:i + m]); i += m
            elif t == "c": parts.append(out["c"][j]); j += 1
            else: parts.append(out["s"])
        return np.concatenate(parts, 1) if parts else np.zeros((len(x), 1))

    @staticmethod
    def project(X, f, Rt, C, kd):
        c = (X[None] - C[:, None]) @ Rt; z = c[..., 2:]; xy = f[:, None, None] * c[..., :2] / np.where(z > .05, z, np.nan)
        return xy * (1 + kd[:, None, None] * (xy ** 2).sum(-1, keepdims=True) / 1e6) + C0

    def curve(self, X, p, w, f, Rt, C, kd):
        """Distance to the projected polyline: nearest vertex first, then only the two pieces that meet there."""
        q = self.project(X, f, Rt, C, kd); B = np.arange(len(f))[:, None]; bad = ~np.isfinite(q).all(-1); q = np.where(bad[..., None], 1e7, q)
        g = q.astype(np.float32); u = p.astype(np.float32); k = ((u[:, None, 0] - g[:, None, :, 0]) ** 2 + (u[:, None, 1] - g[:, None, :, 1]) ** 2).argmin(2); v = q[B, k]; best = np.linalg.norm(p[None] - v, axis=-1)
        for o in (-1, 1):
            m = np.clip(k + o, 0, len(X) - 1); ab = q[B, m] - v; L = (ab ** 2).sum(-1) + 1e-9; t = np.clip(((p[None] - v) * ab).sum(-1) / L, 0, 1)
            e = np.linalg.norm(p[None] - v - t[..., None] * ab, axis=-1); best = np.minimum(best, np.where(bad[B, m], 1e9, e))
        return np.where((~bad).sum(1)[:, None] < 2, 1e3, np.minimum(best, 1e6)) * w

    def fun(self, x): return self(x)[0]

    def jac(self, x):
        h = np.where(x[7] + STEP[7] > self.hi, -STEP, STEP) if hasattr(self, "hi") else STEP
        r = self(np.vstack([x, x + np.diag(h)])); return ((r[1:] - r[0]) / h[:, None]).T
