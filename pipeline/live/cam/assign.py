"""Copy of pipeline/autocam/assign.py, made faster (see pipeline/live/README.md): batched residuals, two-stage scoring, one grass mask per picture.

Classical front end, second half: decide which template line each detected line is, by trying cameras.

1. Any two crossing detected lines are taken as (goal-line direction, touchline direction). With a level camera and an assumed focal length that
   gives the camera's rotation in closed form. Naming the crossing (12 possible corners) leaves only the distance, which a third detected line gives.
2. Every such camera is scored by laying the whole template on the detected paint: F = harmonic mean of (template paint found, detected paint explained).
3. The best few are refined by naming all detected lines and calling the existing solver (pipeline/ronaldo/solver.py), then by the existing
   paint search (pipeline/ronaldo/cam2/paint.py) and the solver again.
"""
import sys
from collections import Counter
import cv2, numpy as np
from scipy.optimize import least_squares
from shots import HERE, ROOT, Camera

from common import T, feature_residual   # noqa: E402
import solver as S                        # noqa: E402

import paint                              # noqa: E402  (the copy in this folder)
from fast import Residual, curve_px                 # noqa: E402
from lines import detect, uprights, grass_mask, ridges, thin  # noqa: E402
paint.LEAN_X = 0.0                        # the measured lean of one goal is hand knowledge: not used here
cv2.setNumThreads(1)
C0 = np.array([960., 540.])
XA = {"goal_line": .06, "six_front": 5.44, "box_front": 16.44, "halfway": 52.5}
YB = {"six_left": 9.10, "six_right": -9.10, "box_left": 20.10, "box_right": -20.10, "touch_left": 33.94, "touch_right": -33.94}
JUNC = [(x, y) for x, ys in ((.06, YB.values()), (5.44, (9.1, -9.1)), (16.44, (20.1, -20.1)), (52.5, (33.94, -33.94))) for y in ys]
FOCALS = np.geomspace(700, 22000, 30); ROLLS = np.radians([-3, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3])
GROUND = ["goal_line", "six_front", "six_left", "six_right", "box_front", "box_left", "box_right", "touch_left", "touch_right", "halfway", "arc", "centre_circle"]
MOST_GUESSES = 700000
GOAL = ["post_left", "post_right", "crossbar"]


def pts3(n, step):
    if n in T.curves:
        c = np.asarray(T.curves[n], float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; u = np.arange(0, L[-1], step); return np.column_stack([np.interp(u, L, c[:, i]) for i in range(3)])
    a, b = np.array(T.lines[n], float); k = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1); return a + np.linspace(0, 1, k)[:, None] * (b - a)


def segs3(names, step):
    A, B, I = [], [], []
    for i, n in enumerate(names):
        p = pts3(n, step); A.append(p[:-1]); B.append(p[1:]); I += [i] * (len(p) - 1)
    return np.vstack(A), np.vstack(B), np.array(I)


COARSE = segs3(GROUND, 1.5); FINE = segs3(GROUND, .5); FGOAL = segs3(GOAL, .25)


class Evidence:
    def __init__(self, im, ls=None, mask=None):
        self.im = im; self.lines, self.t = detect(im) if ls is None else (ls, mask)
        self.lines = [l for l in self.lines if l["cover"] / l["length"] > .3]
        long = [l for l in self.lines if l["cover"] >= 90]
        self.mask = np.zeros(im.shape[:2], np.uint8)
        for l in long: self.mask[l["px"][:, 1].astype(int), l["px"][:, 0].astype(int)] = 1
        self.total = float(sum(l["cover"] for l in long)); self.dt = self._dt(self.mask)
        self.grass = cv2.erode(cv2.morphologyEx(grass_mask(im), cv2.MORPH_CLOSE, np.ones((9, 9))), np.ones((5, 5)))
        self.up = self._dt(uprights(im).astype(np.uint8)); self.top = self.choose(sorted(long, key=lambda l: -l["cover"]))

    @staticmethod
    def choose(L, n=10, extra=4):
        """The longest lines, plus a few shorter ones that run in a direction the longer ones do not have (a short side of a box)."""
        ang = lambda l: np.degrees(np.arctan2(*(l["b"] - l["a"])[::-1])) % 180   # noqa: E731
        top = L[:n]
        for l in L[n:]:
            if extra and min(abs((ang(l) - ang(k) + 90) % 180 - 90) for k in top) > 10 and l["cover"] / l["length"] > .7: top = top + [l]; extra -= 1
        return top

    @staticmethod
    def _dt(m): return cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) if m.any() else np.full(m.shape, 1e3, np.float32)


def project_many(R, C, f, X):
    """R (n,3,3), C (n,3), f (n,) -> pixels (n, m, 2), depth"""
    c = X.astype(R.dtype) @ R.transpose(0, 2, 1) - (R @ C[..., None]).transpose(0, 2, 1); z = c[..., 2]
    return c[..., :2] / np.where(z > .3, z, np.nan)[..., None] * f[:, None, None].astype(R.dtype) + C0.astype(R.dtype), z


def score_many(ev, R, C, f, tol=12.0, chunk=20000, stride=1):
    A, B, _ = COARSE; A, B = A[::stride], B[::stride]; R, C, f = (a.astype(np.float32) for a in (R, C, f)); M = (A + B) / 2; out = np.zeros(len(f), np.float32)
    for s in range(0, len(f), chunk):
        k = slice(s, s + chunk); a, _ = project_many(R[k], C[k], f[k], A); b, _ = project_many(R[k], C[k], f[k], B); m, _ = project_many(R[k], C[k], f[k], M)
        with np.errstate(invalid="ignore"):
            L = np.linalg.norm(a - b, axis=2); ok = (m[..., 0] > 4) & (m[..., 0] < 1900) & (m[..., 1] > 4) & (m[..., 1] < 1076) & (L < 700)
        q = np.where(ok[..., None], m, 0).astype(int); d = ev.dt[q[..., 1], q[..., 0]]; g = ev.grass[q[..., 1], q[..., 0]] > 0; L = np.where(ok, L, 0)
        hit = np.where(d < tol, L, 0).sum(1); vis = np.where(g | (d < tol), L, 0).sum(1); P = hit / np.maximum(vis, 150); Rr = np.minimum(hit / max(ev.total, 1), 1)
        out[k] = 2 * P * Rr / np.maximum(P + Rr, 1e-6)
    return out


def goal_many(ev, R, C, f, tol=9.0):
    """Share of the visible goal frame that lies on a bright upright/bar; 0.5 where none of it is in the picture."""
    A, B, _ = segs3(GOAL, .4); a, _ = project_many(R, C, f, A); b, _ = project_many(R, C, f, B); m = (a + b) / 2
    with np.errstate(invalid="ignore"): L = np.linalg.norm(a - b, axis=2); ok = (m[..., 0] > 4) & (m[..., 0] < 1900) & (m[..., 1] > 4) & (m[..., 1] < 1076) & (L < 900)
    q = np.where(ok[..., None], m, 0).astype(int); L = np.where(ok, L, 0); v = L.sum(1)
    return np.where(v < 60, .5, np.where(ev.up[q[..., 1], q[..., 0]] < tol, L, 0).sum(1) / np.maximum(v, 1))


def hypotheses(ev, keep=400):
    L = ev.top; res = []
    E = [(np.r_[l["a"] - C0, 1], np.r_[l["b"] - C0, 1]) for l in L]
    J = np.array([(x, y, 0) for x, y in JUNC], float)
    TP = np.array([(x, 0, 0) for x in XA.values()] + [(0, y, 0) for y in YB.values()], float); TD = np.array([(0, 1., 0)] * len(XA) + [(1., 0, 0)] * len(YB))
    for roll in ROLLS:
        c, s = np.cos(roll), np.sin(roll); Z = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])        # undo the roll: level picture = Z @ picture
        e = [(Z @ a, Z @ b) for a, b in E]
        for i in range(len(L)):
            for j in range(len(L)):
                if i == j: continue
                li, lj = np.cross(*e[i]), np.cross(*e[j]); u = np.cross(li, lj)
                if abs(u[2]) < 1e-9 * np.linalg.norm(li) * np.linalg.norm(lj): continue
                u = u[:2] / u[2]
                if np.abs(u[0]) > 2500 or np.abs(u[1]) > 1500: continue
                m = []
                for a, b in (e[i], e[j]):
                    d = b - a; m.append(d[0] / (d[1] if abs(d[1]) > 1e-3 else 1e-3))
                if abs(np.arctan(1 / (m[0] or 1e-9)) - np.arctan(1 / (m[1] or 1e-9))) < np.radians(1.5): continue
                qa = m[0] * m[1] + 1; qb = u[0] * (m[0] + m[1]) + 2 * u[1]; qc = u @ u + FOCALS ** 2; D = qb * qb - 4 * qa * qc
                for sg in (-1, 1):
                    ok = D > 0
                    if not ok.any() or abs(qa) < 1e-9: continue
                    f = FOCALS[ok]; t = (-qb + sg * np.sqrt(D[ok])) / (2 * qa); g = t < -5; f, t = f[g], t[g]
                    if not len(f): continue
                    h = u[1] + t; va = np.column_stack([u[0] + t * m[0], h, f]); vb = np.column_stack([u[0] + t * m[1], h, f])
                    up = np.column_stack([0 * f, -f, h]); up /= np.linalg.norm(up, axis=1, keepdims=True)
                    y = va / np.linalg.norm(va, axis=1, keepdims=True); x = np.cross(y, up)                 # right-handed, x follows line j by construction
                    for sw in (1, -1):
                        R = np.stack([x * sw, y * sw, up], 2); ray = np.einsum("nij,ni->nj", R, np.column_stack([np.repeat(u[None], len(f), 0), f])); 
                        for k in range(len(L)):
                            if k in (i, j): continue
                            e1, e2 = (np.column_stack([np.repeat(q[None, :2], len(f), 0), f]) for q in e[k]); n = np.cross(e1, e2); nw = np.einsum("nij,ni->nj", R, n)
                            # d for every (focal, corner, template line)
                            num = -(np.einsum("nj,tj->nt", nw, TP)[:, None] - np.einsum("nj,cj->nc", nw, J)[..., None]); den = np.einsum("nj,nj->n", nw, ray)[:, None, None]
                            d = num / np.where(np.abs(den) < 1e-9, np.nan, den)                      # C = J - d*ray, d in units of the ray
                            hgt = -d * ray[:, 2][:, None, None]
                            with np.errstate(invalid="ignore"): good = (d > 0) & (hgt > .4) & (hgt < 45)
                            a, b_, c_ = np.nonzero(good)
                            if not len(a): continue
                            C = J[b_] - d[a, b_, c_][:, None] * ray[a]; w = (np.abs(C[:, 0] - 40) < 110) & (np.abs(C[:, 1]) < 110); a, c_, C = a[w], c_[w], C[w]
                            if not len(a): continue
                            # does the third line also have the right direction?
                            p = np.einsum("nij,nj->ni", R[a], TP[c_] - C); q = np.einsum("nij,nj->ni", R[a], TD[c_]); l3 = np.cross(p, q); l3 = l3 * np.column_stack([1 / f[a], 1 / f[a], np.ones(len(a))])
                            nn = np.linalg.norm(l3[:, :2], axis=1) + 1e-12; dd = np.maximum(np.abs(l3[:, :2] @ e[k][0][:2] + l3[:, 2]), np.abs(l3[:, :2] @ e[k][1][:2] + l3[:, 2])) / nn
                            w = dd < 10
                            if w.any(): res.append((np.einsum("ij,njk->nik", Z.T, R[a[w]]), C[w], f[a[w]]))
    if not res: return []
    R, C, f = (np.concatenate(x) for x in zip(*res))
    if len(f) > MOST_GUESSES: o = np.random.default_rng(0).choice(len(f), MOST_GUESSES, replace=False); R, C, f = R[o], C[o], f[o]
    s = np.zeros(len(f), np.float32); o = np.arange(len(f))
    if len(o) > 30000: o = np.argsort(-score_many(ev, R, C, f, stride=9))[:30000]       # a fifth of the template first, all of it for the best
    s[o] = score_many(ev, R[o], C[o], f[o]); o = np.argsort(-s)[:20000]; s[o] = .8 * s[o] + .2 * goal_many(ev, R[o], C[o], f[o]); o = o[np.argsort(-s[o])][:6000]
    # keep different ones: compare where four corners of the box and the goal land
    K = np.array([[.06, -9.1, 0], [.06, 9.1, 0], [16.44, -20.1, 0], [16.44, 20.1, 0], [5.44, 0, 0]]); q, z = project_many(R[o], C[o], f[o], K); q = np.nan_to_num(q, nan=1e4); out = []
    for i in range(len(o)):
        if all(np.median(np.linalg.norm(q[i] - q[k], axis=1)) > 40 for k in out): out.append(i)
        if len(out) >= keep: break
    return [(float(s[o[i]]), Camera(float(f[o[i]]), R[o[i]], C[o[i]], (1920, 1080), 0.0)) for i in out], len(f)


def safe(cam):
    if cam.k1 >= 0: return 9.0
    return .9 / np.sqrt(-3 * cam.k1)


def score(ev, cam, tol=5.0):
    """(F, detail) for one camera with its lens bend, ground paint and goal frame."""
    def part(S3, dt, need):
        A, B, I = S3; M = (A + B) / 2; c = (M - cam.position) @ cam.rotation.T; r = np.hypot(*(c[:, :2] / np.where(c[:, 2:] > .3, c[:, 2:], 1)).T)
        a, b, m = cam.project(A), cam.project(B), cam.project(M); ok = (c[:, 2] > .3) & (r < safe(cam)) & np.isfinite(a).all(1) & np.isfinite(b).all(1); m = np.where(ok[:, None], m, -1)
        ok &= (m[:, 0] > 4) & (m[:, 0] < 1900) & (m[:, 1] > 4) & (m[:, 1] < 1076); L = np.where(ok, np.linalg.norm(np.nan_to_num(a - b), axis=1), 0); ok &= L < 900; q = np.where(ok[:, None], m, 0).astype(int); d = dt[q[:, 1], q[:, 0]]
        g = ev.grass[q[:, 1], q[:, 0]] > 0 if need else np.ones(len(ok), bool); return np.where(ok & (d < tol), L, 0), np.where(ok & (g | (d < tol)), L, 0), I
    h, v, I = part(FINE, ev.dt, True); P = h.sum() / max(v.sum(), 150); R = min(1, h.sum() / max(ev.total, 1)); F = 2 * P * R / max(P + R, 1e-6)
    gh, gv, gi = part(FGOAL, ev.up, False); G = None if gv.sum() < 60 else float(gh.sum() / gv.sum())
    return dict(F=float(F), P=float(P), R=float(R), goal=G, S=float(.8 * F + .2 * (.5 if G is None else G)))


def name_lines(ev, cam, reach):
    """Give each detected line the template line it lies along, if one passes within `reach` px of all of it."""
    if not hasattr(ev, "pieces"):
        ev.pieces = [l["px"][:: max(1, len(l["px"]) // 40)] for l in ev.lines if l["cover"] >= 60][:120]
        ev.cuts = np.cumsum([0] + [len(p) for p in ev.pieces]); ev.all = np.vstack(ev.pieces) if ev.pieces else np.zeros((0, 2))
    F, best, g = {}, [None] * len(ev.pieces), None
    if not len(ev.all): return F
    for n in GROUND:
        r_all = curve_px(cam, T.curves[n], ev.all) if n in T.curves else np.abs(np.nan_to_num(feature_residual(cam, n, ev.all), nan=1e3))
        for i, p in enumerate(ev.pieces):
            r = r_all[ev.cuts[i]:ev.cuts[i + 1]]
            if (r > reach).mean() > .2 or np.percentile(r, 90) > reach: continue
            if n in T.lines:       # inside the length of the marking, with 1 m to spare
                if g is None: g = cam.on_ground(ev.all)
                a, b = np.array(T.lines[n], float); t = (g[ev.cuts[i]:ev.cuts[i + 1]] - a) @ (b - a) / np.linalg.norm(b - a)
                if not ((t > -1) & (t < np.linalg.norm(b - a) + 1)).mean() > .8: continue
            m = np.median(r)
            if best[i] is None or m < best[i][0]: best[i] = (m, n)
    for p, b in zip(ev.pieces, best):
        if b: F.setdefault(b[1], []).append(p)
    return {n: np.vstack(p) for n, p in F.items()}


ERRORS = Counter()         # exceptions that are survived (the step is dropped); run_all / run_sam copy them into the results


def note(where, x): ERRORS[f"{where}: {x!r}"[:200]] += 1


def resolve(feats, cam, kd, rough=False):
    """solver.solve_shot for one frame, with the same unknowns, residuals and loss, but a plain 8-column least squares (its sparse version is slow for one frame)."""
    x0 = np.r_[S.rot_x(cam), cam.position, np.clip(S.image_kd(cam), -kd, kd)]; lo, hi = np.full(8, -np.inf), np.full(8, np.inf); lo[7], hi[7] = -kd - 1e-9, kd + 1e-9
    f = Residual(feats, T); f.hi = hi[7]
    try: x = least_squares(f.fun, x0, jac=f.jac, bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=1.0, **(dict(max_nfev=40, ftol=1e-4, xtol=1e-5, gtol=1e-5) if rough else dict(max_nfev=120))).x
    except Exception as e: note("resolve", e); return None
    return S.make(x[:4], x[7], x[4:7])


def sane(c): return c is not None and .3 < c.position[2] < 60 and 400 < c.focal < 40000 and abs(c.position[0] - 40) < 160 and abs(c.position[1]) < 160 and abs(np.degrees(np.arcsin(np.clip(c.rotation[0, 2], -1, 1)))) < 8


def snap_refine(ev, cam, reaches=(24, 12, 7, 7), skip=(), detail=False):
    feats = {}
    for r in reaches:
        feats = {}
        for n in paint.NAMES:
            if n in skip or n == "corner_arc": continue
            try: p = paint.snap(ev.im, cam, n, reach=r)
            except Exception as e: note(f"snap {n}", e); p = None
            if p is not None and len(p): feats[n] = np.asarray(p)[:: max(1, len(p) // 60)]
        if len([n for n in feats if n != "penalty_spot"]) < 3: return None, feats
        new = resolve(feats, cam, .05 if len(feats) >= 6 else 0.0)
        if not sane(new): return None, feats
        cam = new
    return cam, feats


def by_names(ev, c, reaches):
    """Name the detected lines, solve, repeat. Returns every camera on the way."""
    out = []
    for reach in reaches:
        F = name_lines(ev, c, reach)
        if len(F) < 3: break
        n = resolve({k: p[:: 1 + len(p) // 60] for k, p in F.items()}, c, 0.03 if len(F) >= 6 else 0.0, rough=True)
        if not sane(n): break
        out.append(n); c = n
    return out


def polish(ev, starts, n_last=6):
    """starts: cameras. Paint search from each of the best different ones, from three search widths; the camera that explains the picture best wins."""
    A = sorted(((score(ev, c, 6.0)["S"], i, c) for i, c in enumerate(starts)), key=lambda a: -a[0]); B, used = [], []
    for s, _, c in A:
        if len(used) >= n_last: break
        if any(abs(s - s2) < 1e-3 for s2 in used): continue
        used.append(s); B.append((score(ev, c, 4.0), c, "lines", {}))
        for reaches in ((24, 12, 7, 7), (12, 7, 7), (7, 7)):
            r, F = snap_refine(ev, c, reaches)
            if r is not None: B.append((score(ev, r, 4.0), r, "snapped", F))
    if not B: return None
    top = max(b[0]["S"] for b in B); fine = [b for b in B if b[2] == "snapped" and b[0]["S"] > top - .03]      # sub-pixel paint beats Hough lines when both explain the picture
    q, cam, tag, F = max(fine or B, key=lambda b: b[0]["S"]); second = max([b[0]["S"] for b in B if np.linalg.norm(b[1].position - cam.position) > 5] or [0])
    one = lambda q, cam, tag, F: dict(cam=cam, stage=tag, check=q, second=float(second), feats=F, per=S.per_feature(cam, F) if F else {})   # noqa: E731
    r = one(q, cam, tag, F); r["others"] = [one(*b) for b in sorted((b for b in B if b[2] == "snapped" and b[1] is not cam), key=lambda b: -b[0]["S"])]; return r


def solve(ev, starts, n_first=60, n_last=6):
    """starts: [(score, Camera)] -> best camera after refinement, with its self-check."""
    A = []
    for s, c in starts[:n_first]:
        A += [c] + by_names(ev, c, (30, 12)) + by_names(ev, c, (12, 8))
    return polish(ev, A, n_last)


def classical(im, ev=None):
    ev = ev or Evidence(im); h = hypotheses(ev)
    if not h: return None, ev
    r = solve(ev, h[0]); 
    if r: r["n_hyp"] = h[1]
    return r, ev
