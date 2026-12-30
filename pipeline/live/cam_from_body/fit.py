"""A camera from a body: known 3D joints and where one picture (or one shot) shows them. Settings and why: settings.json.

    one(X, xy, w)                               A: one instant
    shot(body, looks, fps, H)                   B: the motion, joints carried back to the contact picture by the background's homographies H
    free(body, looks, fps, start)               C: the motion, pan, tilt and zoom free at each instant
A camera is held as: direction and distance from the body's middle, where that middle is in the picture, roll, and px per metre there. These hardly
trade against each other, except distance against nothing but the perspective inside the body: that is what is hard to know."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
CHAIN = HERE / "work/chain"        # the chain as committed (git archive a518e94): others were editing pipeline/live/ during this test
CHAIN = CHAIN if CHAIN.is_dir() else HERE.parents[1]
sys.path[:0] = [str(CHAIN / "live"), str(CHAIN / "live/cam")]
import body3d  # noqa: E402
S = json.loads((HERE / "settings.json").read_text())
C0, SCALE, ROLL = np.array([960., 540.]), 0.04, np.radians(1.5)
(D0, D1), (U0, U1) = S["bounds"]["distance_m"], np.radians(S["bounds"]["up_deg"])
(S0, S1), (O0, O1) = S["bounds"]["speed"], S["bounds"]["shift_pictures"]
NAMING = {"as given": (0, 0), "arms exchanged": (1, 0), "legs exchanged": (0, 1), "both exchanged": (1, 1)}
ORDER = {n: np.r_[body3d.order(*s), [18, 17] if s[1] else [17, 18]] for n, s in NAMING.items()}        # 17 joints and 2 toes


def camera(x, C):
    """x: az, up, log distance, u, v (px), roll, log px per metre -> position, R, focal"""
    az, up, ld, u, v, roll, lm = x[:7]
    d, out = np.exp(ld), np.array([np.cos(up) * np.cos(az), np.cos(up) * np.sin(az), np.sin(up)])
    f = np.exp(lm) * d
    z = -out
    right = np.array([-np.sin(az), np.cos(az), 0.0])        # level
    right = -right if np.cross(z, right)[2] > 0 else right  # y points down
    L = np.stack([right, np.cross(z, right), z])
    r = np.array([(u - C0[0]) / f, (v - C0[1]) / f, 1.0])
    a, b = np.arctan(r[0]), np.arctan2(r[1], np.hypot(r[0], 1))
    # the middle goes to pixel (u, v): turn about the picture's own axes, then roll about the line of sight
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
    k = r / np.linalg.norm(r)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = (np.eye(3) + np.sin(roll) * K + (1 - np.cos(roll)) * K @ K) @ Ry @ Rx @ L
    return C + d * out, R, f


def project(pos, R, f, X):
    p = (X - pos) @ R.T
    return f * p[..., :2] / np.maximum(p[..., 2:], 0.05) + C0


def plain(x, C):
    pos, R, f = camera(x, C)
    return dict(position=pos.tolist(), rotation=R.tolist(), focal=float(f), k1=0.0, size=[1920, 1080])


def begin(X, xy, w, C):
    """Middle of the joints in the picture and px per metre, for any direction: from the spread of both."""
    ok = w > 0
    u = (xy[ok] * w[ok, None]).sum(0) / w[ok].sum()
    Z = X[ok] - np.average(X[ok], 0, w[ok])

    def for_direction(az, up):
        right, down = np.array([-np.sin(az), np.cos(az), 0]), np.array([np.sin(up) * np.cos(az), np.sin(up) * np.sin(az), -np.cos(up)])
        spread = np.sqrt((w[ok] * ((Z @ right) ** 2 + (Z @ down) ** 2)).sum() / w[ok].sum())
        seen = np.sqrt((w[ok] * ((xy[ok] - u) ** 2).sum(1)).sum() / w[ok].sum())
        return np.log(max(seen, 1) / max(spread, 0.05))
    return u, for_direction


def solve(res, x0, lo, hi, scale):
    x0 = np.clip(x0, np.asarray(lo) + 1e-6, np.asarray(hi) - 1e-6)
    return least_squares(res, x0, bounds=(lo, hi), x_scale=scale, loss="soft_l1", f_scale=1.0, max_nfev=60)


LO = [-20, U0, np.log(D0), -4000, -4000, -np.radians(8), np.log(3)]
HI = [20, U1, np.log(D1), 6000, 5000, np.radians(8), np.log(5000)]
XS = [.1, .1, .3, 20, 20, .02, .1]


def starts(azs=12, ups=(4, 20), ds=(15, 60)):
    return [(a, np.radians(u), d) for a in np.arange(azs) * 2 * np.pi / azs - np.pi for u in ups for d in ds]


def summary(best, res, C, n_eff, d):
    """1 sd of the place, from the Jacobian; soft L1 weights the rows."""
    x = best.x
    J = best.jac
    dof = max(1, len(best.fun) - len(x))
    s2 = max(1e-9, 2 * best.cost / dof) * n_eff
    H = J.T @ J
    try:
        V = np.linalg.pinv(H / s2)
        eps, G = 1e-4, []
        for i in range(3):
            e = np.zeros(len(x))
            e[i] = eps
            G.append((camera(x + e, C)[0] - camera(x - e, C)[0]) / (2 * eps))
        G = np.array(G).T
        return float(np.sqrt(np.trace(G @ V[:3, :3] @ G.T)) / d)
    except np.linalg.LinAlgError:
        return float("inf")


def others(fits, best):
    """How much worse the best camera from another direction fits: cost ratio."""
    def away(a, b):
        f = lambda x: np.array([np.cos(x[1]) * np.cos(x[0]), np.cos(x[1]) * np.sin(x[0]), np.sin(x[1])])       # noqa: E731
        return np.degrees(np.arccos(np.clip(f(a) @ f(b), -1, 1)))
    far = [r.cost for r, *_ in fits if away(r.x, best.x) > S["accept"]["other_direction_deg"]]
    return float(min(far) / best.cost) if far else None


def one(X, xy, w):
    """X: 19 x 3 (nan where unknown), xy: 19 x 2, w: 19."""
    fits = []
    for n, k in ORDER.items():
        q, c = xy[k], w[k]
        ok = ~np.isnan(X[:, 0]) & (c >= 0.2) & ~np.isnan(q[:, 0])
        ok[1:5] = False                         # eyes and ears add nothing the nose does not
        if ok.sum() < 8:
            continue
        P, q, c = X[ok], q[ok], c[ok]
        C = np.average(P, 0, c)
        u, m = begin(P, q, c, C)
        for az, up, d in starts():
            lm = m(az, up)
            size = np.linalg.norm(np.ptp(q, 0)) / max(0.5, np.linalg.norm(np.ptp(P, 0))) * 1.2        # px per metre, for the weights only: the same for all starts

            def res(x):
                pos, R, f = camera(x, C)
                return np.r_[((project(pos, R, f, P) - q) / size / SCALE * np.sqrt(c)[:, None]).ravel(), x[5] / ROLL]
            fits.append((solve(res, [az, up, np.log(d), *u, 0, lm], LO, HI, XS), n, C, P, q, c))
    if not fits:
        return None
    r, n, C, P, q, c = min(fits, key=lambda f: f[0].cost)
    pos, R, f = camera(r.x, C)
    d = float(np.exp(r.x[2]))
    miss = np.linalg.norm(project(pos, R, f, P) - q, axis=1)
    return dict(camera=plain(r.x, C), naming=n, cost=float(r.cost), miss_px=float(np.median(miss)), miss_pct=float(100 * np.median(miss) / (1.8 * f / d)), distance=d, sd_rel=summary(r, None, C, 1.0, d),
                other=others(fits, r), by_name={k: float(min(z[0].cost for z in fits if z[1] == k)) for k in {z[1] for z in fits}}, n=int(len(q)), x=r.x.tolist(), C=C.tolist())


class Body:
    """The 3D joints and toes at any time: between two instants in proportion; before the first and after the last they stay."""

    def __init__(self, times, J):                 # J: instants x 19 x 3
        self.t, self.J = np.asarray(times, float), np.asarray(J, float)

    def at(self, t):
        t = np.clip(t, self.t[0], self.t[-1])
        hi = np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1)
        w = ((t - self.t[hi - 1]) / (self.t[hi] - self.t[hi - 1]))[:, None, None]
        return self.J[hi - 1] * (1 - w) + self.J[hi] * w


def shot(body, clock, xy, w, fps, speeds=(1.0, 0.6, 0.35, 0.2, 0.12), first=None):
    """clock: pictures since contact (N), xy: N x 19 x 2 in the CONTACT picture's pixels, w: N x 19. -> as `one`, and speed, shift"""
    clock = np.asarray(clock, float)
    C = np.nanmean(body.at(np.zeros(1))[0, 5:17], 0)
    fits, runs = [], []
    use0 = (w >= 0.2) & ~np.isnan(xy[..., 0])
    use0[:, 1:5] = False
    near = np.argmin(np.abs(clock))
    ext = np.linalg.norm(np.nanmax(np.where(use0[near][:, None], xy[near], np.nan), 0) - np.nanmin(np.where(use0[near][:, None], xy[near], np.nan), 0))
    P0 = body.at(np.zeros(1))[0]
    size = ext / max(0.5, np.linalg.norm(np.nanmax(P0, 0) - np.nanmin(P0, 0))) * 1.2

    def make(n):
        k = ORDER[n]
        q, c = xy[:, k], np.where(use0[:, k], w[:, k], 0)

        def res(x, s=None):
            s = np.exp(x[7]) if s is None else s
            X = body.at((clock - x[8 if len(x) > 8 else 7]) * s / fps)
            good = ~np.isnan(X[..., 0])
            pos, R, f = camera(x, C)
            e = (project(pos, R, f, np.where(good[..., None], X, 0)) - np.nan_to_num(q)) / size / SCALE * np.sqrt(np.where(good, c, 0))[..., None]
            return np.r_[e.ravel(), x[5] / ROLL * np.sqrt(len(clock) / 4)]
        return res, q, c
    lo, hi = LO + [np.log(S0), O0], HI + [np.log(S1), O1]
    scale = XS + [.1, .5]
    cheap = [(a, u, d) for a, u, d in starts(8, (8,), (25, 80))]
    if first:
        cheap = [(first["x"][0], first["x"][1], np.exp(first["x"][2]))] + cheap
    for n in NAMING:
        res, q, c = make(n)
        for s in speeds:
            for az, up, d in cheap:
                X = P0
                ok = (c[near] > 0) & ~np.isnan(X[:, 0])
                if ok.sum() < 6:
                    continue
                u, m = begin(X[ok], q[near][ok], c[near][ok], C)
                r = solve(res, [az, up, np.log(d), *u, 0, m(az, up), np.log(s), 0], lo, hi, scale)
                fits.append((r, n))
    if not fits:
        return None
    r, n = min(fits, key=lambda f: f[0].cost)
    res, q, c = make(n)
    full = solve(lambda x: res(x, 1.0), np.r_[r.x[:7], r.x[8]], LO + [O0], HI + [O1], XS + [.5])
    alt = min([full] + [solve(lambda x: res(x, 1.0), np.r_[g.x[:7], g.x[8]], LO + [O0], HI + [O1], XS + [.5]) for g, m in fits if m == n and abs(g.x[7]) < 0.25][:6], key=lambda g: g.cost)
    speed, best = float(np.exp(r.x[7])), r
    if alt.cost <= 1.05 * r.cost:
        speed, best = 1.0, alt
    shift = float(best.x[-1])
    pos, R, f = camera(best.x, C)
    d = float(np.exp(best.x[2]))
    X = body.at((clock - shift) * speed / fps)
    miss = np.linalg.norm(project(pos, R, f, X) - q, axis=2)[(c > 0) & ~np.isnan(X[..., 0])]
    return dict(camera=plain(best.x, C), naming=n, cost=float(best.cost), miss_px=float(np.median(miss)), miss_pct=float(100 * np.median(miss) / (1.8 * f / d)), distance=d,
                sd_rel=summary(best, None, C, max(1.0, len(clock) / 4), d), other=others(fits, best), by_name={k: float(min(z[0].cost for z in fits if z[1] == k)) for k in {z[1] for z in fits}},
                speed=speed, shift=shift, n=int(len(miss)), pictures=len(clock), x=best.x[:7].tolist(), C=C.tolist())


def free(body, clock, xy, w, fps, start, most=16):
    """C. start: the answer of `shot` or `one` (its naming, speed and shift are starting points; the naming is tried four ways). xy: each picture's own pixels."""
    clock = np.asarray(clock, float)
    keep = np.unique(np.round(np.linspace(0, len(clock) - 1, min(most, len(clock)))).astype(int))
    z = int(np.argmin(np.abs(clock)))
    keep = np.unique(np.r_[keep, z])
    clock, xy, w = clock[keep], xy[keep], w[keep]
    N, z = len(clock), int(np.argmin(np.abs(clock)))
    C, fits = np.array(start["C"]), []
    use0 = (w >= 0.2) & ~np.isnan(xy[..., 0])
    use0[:, 1:5] = False
    size = np.exp(start["x"][6])
    from scipy.sparse import lil_matrix
    for n in NAMING:
        k = ORDER[n]
        q, c = xy[:, k], np.where(use0[:, k], w[:, k], 0)
        for s in ([start["speed"]] if "speed" in start else [1.0, 0.5, 0.25, 0.12]):
            for turned in (0, np.pi):
                sh = start.get("shift", 0.0)

                def parts(x, q=q, c=c):
                    X = body.at((clock - x[5]) * np.exp(x[4]) / fps)
                    good = (c > 0) & ~np.isnan(X[..., 0])
                    e = np.zeros((N, 19, 2))
                    d = np.exp(x[2])
                    for i in range(N):
                        pos, R, f = camera(np.r_[x[0], x[1], x[2], x[6 + 3 * i], x[7 + 3 * i], x[3], x[8 + 3 * i]], C)
                        e[i] = np.where(good[i][:, None], project(pos, R, f, np.where(good[i][:, None], X[i], 0)) - np.nan_to_num(q[i]), 0)
                    return e, good

                def res(x):
                    e, _ = parts(x)
                    return np.r_[(e / size / SCALE * np.sqrt(c)[..., None]).ravel(), x[3] / ROLL * np.sqrt(N / 4)]
                x0 = [start["x"][0] + turned, start["x"][1], start["x"][2], start["x"][5], np.log(s), sh]
                X = body.at((clock - sh) * s / fps)
                for i in range(N):
                    ok = (c[i] > 0) & ~np.isnan(X[i][:, 0])
                    if ok.sum() >= 4:
                        _, m = begin(X[i][ok], q[i][ok], c[i][ok], C)
                        lm = m(x0[0], x0[1])
                        shown = project(*camera(np.r_[x0[0], x0[1], x0[2], C0, 0, lm], C), X[i][ok])
                        u = C0 + np.average(q[i][ok] - shown, 0, c[i][ok])
                    x0 += [*u, lm]
                M = lil_matrix((N * 38 + 1, len(x0)), dtype=int)
                M[:, :6] = 1
                for i in range(N):
                    M[i * 38:(i + 1) * 38, 6 + 3 * i:9 + 3 * i] = 1
                lo = [-20, U0, np.log(D0), -np.radians(8), np.log(S0), O0] + [-4000, -4000, np.log(3)] * N
                hi = [20, U1, np.log(D1), np.radians(8), np.log(S1), O1] + [6000, 5000, np.log(5000)] * N
                x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
                r = least_squares(res, x0, bounds=(lo, hi), x_scale=[.1, .1, .3, .02, .1, .5] + [20, 20, .1] * N, loss="soft_l1", jac_sparsity=M, max_nfev=40)
                fits.append((r, n, parts, c))
    r, n, parts, c = min(fits, key=lambda f: f[0].cost)
    e, good = parts(r.x)
    x = r.x
    at = np.r_[x[0], x[1], x[2], x[6 + 3 * z], x[7 + 3 * z], x[3], x[8 + 3 * z]]
    miss = np.linalg.norm(e, axis=2) / np.exp(x[8::3])[:, None]
    J = r.jac.toarray()
    s2 = max(1e-9, 2 * r.cost / max(1, good.sum() * 2 - len(x))) * max(1.0, N / 4)
    V = np.linalg.pinv(J.T @ J / s2)
    d = float(np.exp(x[2]))
    G = np.array([(camera(at + 1e-4 * np.eye(7)[i], C)[0] - camera(at - 1e-4 * np.eye(7)[i], C)[0]) / 2e-4 for i in range(3)]).T
    return dict(camera=plain(at, C), naming=n, cost=float(r.cost), miss_pct=float(100 * np.median(miss[good]) / 1.8), miss_px=float(np.median(np.linalg.norm(e, axis=2)[good])), distance=d, speed=float(np.exp(x[4])), shift=float(x[5]),
                sd_rel=float(np.sqrt(np.trace(G @ V[:3, :3] @ G.T)) / d), other=others([(f[0],) for f in fits], r), pictures=N, n=int(good.sum()), x=at.tolist(), C=C.tolist())
