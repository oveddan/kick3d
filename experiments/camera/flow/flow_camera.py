"""Carry a broadcast camera through frames with too few pitch lines, using optical flow.

A camera on a fixed head only pans, tilts, rolls and zooms, so between two frames every static point moves by
    x2 ~ K2 R21 K1^-1 x1        (x in undistorted pixels, K = diag(f, f, 1), principal point at the picture centre)
whatever its depth. We track points, undistort them, reject movers with RANSAC, and fit R21 (3 numbers) and log(f2/f1).

The lens bend is held in image-plane units (kd per (1000 px)^2, as in pitchcam.ptz): k1 = kd * f^2 / 1e6. So a carried
camera has the anchor's position and lens, and only its rotation and focal change. That is what "same k1" means in
this project's solved cameras too: their k1 follows the zoom, kd is constant over a shot.

    Links(video, first, last, mode).get(a, b)   -> tracked static points a -> b (cached in experiments/camera/flow/cache/)
    relative(p, q, f1)                          -> rotation vector, log zoom ratio, covariance
    carry(links, cam, a, b, skips)              -> {frame: (camera, covariance)} from anchor a towards b
    blend(forward, backward, how)               -> {frame: camera}, 'distance' or 'covariance' weights
    blend_cov(forward, backward, a, b, how)     -> {frame: covariance of that blended camera}

mode: 'grass'  points are PICKED on green pixels only, away from painted lines, players and boards. The tracker's windows
               (31 px and wider at the coarse levels) and the coarse start in fast pans still see what is next to them, paint included
      'grass_blank'  the same, but every non-grass pixel is replaced by the nearby grass tone before anything is tracked
      'all'    every pixel but on-screen graphics: also stands, goal, paint (all obey the same rotation model)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "pipeline"))
from pitchcam.camera import Camera  # noqa: E402

SIZE = (1920, 1080)
C = np.array(SIZE, float) / 2
CACHE = HERE / "cache"
cv2.setRNGSeed(0)


def kd_of(cam):
    return cam.k1 * 1e6 / cam.focal ** 2


def make(cam, rotation, focal, position=None):
    """`cam` turned and zoomed: same position and lens (kd)."""
    return Camera(float(focal), np.asarray(rotation, float), cam.position if position is None else position, SIZE, kd_of(cam) * focal ** 2 / 1e6)


def undistort(px, kd):
    """Distorted pixels -> undistorted, centred on the principal point."""
    d = (np.asarray(px, float) - C) / 1000
    u = d.copy()
    for _ in range(20):
        u = d / (1 + kd * (u ** 2).sum(1, keepdims=True))
    return u * 1000


def rodrigues(w):
    return cv2.Rodrigues(np.asarray(w, float))[0]


def rotvec(R):
    return cv2.Rodrigues(np.asarray(R, float))[0].ravel()


# ------------------------------------------------------------------------------------------------ frames and masks
class Video:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path)); self.pos = 0; self.cache = {}

    def get(self, n):
        if n not in self.cache:
            if n != self.pos:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, im = self.cap.read(); self.pos = n + 1
            if not ok:
                raise IOError(f"no frame {n}")
            if len(self.cache) > 60:
                self.cache.pop(next(iter(self.cache)))
            self.cache[n] = im
        return self.cache[n]


def grass_mask(im):
    """Green grass away from anything else (players, balls, paint, boards)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2HSV)
    g = ((hsv[..., 0] >= 28) & (hsv[..., 0] <= 60) & (hsv[..., 1] > 90) & (hsv[..., 2] > 35)).astype(np.uint8)
    top = cv2.morphologyEx(im.min(axis=2), cv2.MORPH_TOPHAT, np.ones((25, 25), np.uint8))   # paint = thin bright ridge
    paint = cv2.morphologyEx((top > 22).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    g[cv2.dilate(paint, np.ones((9, 9), np.uint8)) > 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.erode(g, np.ones((11, 11), np.uint8)))
    keep = np.nonzero(st[:, 4] > 4000)[0]
    return (np.isin(lab, keep[keep > 0]) * 255).astype(np.uint8)


def only_grass(im, m):
    """The picture with every pixel outside mask m replaced by the local average of the grass (no paint, players, boards or stands)."""
    w = (m > 0).astype(np.float32); out = im.copy()
    if not w.any(): return np.zeros_like(im)
    small = lambda x: cv2.resize(x, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)      # blur at quarter size: only a smooth tone is needed
    ws, cs = small(w), small(im.astype(np.float32) * w[..., None]); fill = np.full(cs.shape, im[m > 0].mean(0), np.float32); todo = np.ones(ws.shape, bool)
    for s in (4, 15, 60):                                  # small neighbourhood first, wider where there is no grass near
        d = cv2.GaussianBlur(ws, (0, 0), s); a = cv2.GaussianBlur(cs, (0, 0), s) / np.maximum(d, 1e-6)[..., None]
        ok = todo & (d > .02); fill[ok] = a[ok]; todo &= ~ok
    out[m == 0] = cv2.resize(fill, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)[m == 0].round().clip(0, 255).astype(np.uint8)
    return out


def all_mask(im, graphics):
    m = np.full(im.shape[:2], 255, np.uint8)
    for x0, y0, x1, y1 in graphics:
        m[y0:y1, x0:x1] = 0
    return m


# ------------------------------------------------------------------------------------------------ tracked points
LK = dict(winSize=(31, 31), maxLevel=4, criteria=(3, 40, 0.005))


def spread_corners(grey, mask, per_cell=14, cells=(10, 6)):
    """Shi-Tomasi corners taken cell by cell, so weak grass texture is used everywhere and not only where it is strong."""
    out = []; w, h = SIZE[0] // cells[0], SIZE[1] // cells[1]
    for i in range(cells[0]):
        for j in range(cells[1]):
            s = np.s_[j * h:(j + 1) * h, i * w:(i + 1) * w]
            if (mask[s] > 0).sum() < 1500:
                continue
            p = cv2.goodFeaturesToTrack(grey[s], per_cell, 0.02, 12, mask=mask[s], blockSize=9)
            if p is not None:
                out.append(p.reshape(-1, 2) + [i * w, j * h])
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 2), np.float32)


def phase_shift(ga, gb):
    """Whole-picture shift by phase correlation on a small picture: survives the motion blur of a whip pan."""
    f = lambda g: cv2.resize(g, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
    a, b = f(ga), f(gb); hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 12)
    (dx, dy), _ = cv2.phaseCorrelate(hp(a), hp(b), cv2.createHanningWindow((480, 270), cv2.CV_32F))
    return np.array([[1, 0, dx * 4], [0, 1, dy * 4], [0, 0, 1.0]])


def track(ga, gb, ma, mb, H0=None, fb=0.5, win=31):
    """Points of a (inside mask a) found in b (inside mask b), forward-backward checked. With a start homography H0
    (a -> b, pixels) the picture a is first warped onto b, so long links and fast pans still start close."""
    p = spread_corners(ga, ma)
    if len(p) < 20:
        return np.zeros((0, 2)), np.zeros((0, 2))
    if H0 is None:
        src, start = ga, p
    else:
        src = cv2.warpPerspective(ga, H0, SIZE); start = cv2.perspectiveTransform(p[None], H0)[0].astype(np.float32)
        ok = ((start > 20) & (start < np.array(SIZE) - 20)).all(1); p, start = p[ok], start[ok]
        if len(p) < 20:
            return np.zeros((0, 2)), np.zeros((0, 2))
    lk = LK | dict(winSize=(win, win))
    q, s1, _ = cv2.calcOpticalFlowPyrLK(src, gb, start, None, **lk)
    r, s2, _ = cv2.calcOpticalFlowPyrLK(gb, src, q, None, **lk)
    qi = np.round(q).astype(int)
    ok = (s1.ravel() > 0) & (s2.ravel() > 0) & (np.linalg.norm(r - start, axis=1) < fb) & ((q > 5) & (q < np.array(SIZE) - 6)).all(1)
    ok[ok] &= mb[qi[ok, 1], qi[ok, 0]] > 0
    return p[ok].astype(float), q[ok].astype(float)


def global_shift(ga, gb, mask):
    """Coarse whole-picture homography from SIFT, for whip pans where LK alone loses the picture."""
    s = cv2.SIFT_create(2000); sm = lambda g: cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    ka, da = s.detectAndCompute(sm(ga), cv2.resize(mask, None, fx=.5, fy=.5, interpolation=cv2.INTER_NEAREST))
    kb, db = s.detectAndCompute(sm(gb), None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None
    g = [m[0] for m in cv2.BFMatcher().knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < .75 * m[1].distance]
    if len(g) < 10:
        return None
    H, i = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in g]) * 2, np.float32([kb[m.trainIdx].pt for m in g]) * 2, cv2.RANSAC, 4)
    return H if H is not None and i.sum() >= 10 else None


class Links:
    """Tracked, RANSAC-filtered static points between pairs of frames of one shot, kept on disk."""

    def __init__(self, name, video, mode, kd=0.0, graphics=()):
        self.v = video if isinstance(video, Video) else Video(video)
        self.mode, self.kd, self.graphics = mode, kd, graphics
        self.file = CACHE / f"{name}_{mode}.npz"; CACHE.mkdir(exist_ok=True)
        self.d = dict(np.load(self.file)) if self.file.exists() else {}
        self.pic = {}

    def save(self):
        np.savez_compressed(self.file, **self.d)

    def _pic(self, n):
        if n not in self.pic:
            im = self.v.get(n); m = all_mask(im, self.graphics)
            if self.mode != "all":
                m &= grass_mask(im)
            if self.mode == "grass_blank":
                im = only_grass(im, m)
            if len(self.pic) > 60:
                self.pic.pop(next(iter(self.pic)))
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            self.pic[n] = (g if self.mode == "all" else cv2.createCLAHE(3.0, (12, 8)).apply(g), m, g)
        return self.pic[n]

    def H(self, a, b):
        """Pixel homography a -> b chained from single steps (start value for long links)."""
        H = np.eye(3)
        for k in range(a, b):
            p, q = self.get(k, k + 1)
            if len(p) < 12:
                return None
            h = cv2.findHomography(p, q, 0)[0]
            if h is None:
                return None
            H = h @ H
        return H

    def get(self, a, b):
        """(N,2) pixels in a, (N,2) in b. a < b is tracked, a > b is the same link read backwards."""
        if a > b:
            q, p = self.get(b, a); return p, q
        key = f"{a}_{b}_kd{self.kd:.6f}"                       # the lens bend decides which points RANSAC keeps
        if key not in self.d:
            (ga, ma, ra), (gb, mb, rb) = self._pic(a), self._pic(b)
            H0 = self.H(a, b) if b - a > 1 else None
            p, q = track(ga, gb, ma, mb, H0)
            p, q = self._ransac(p, q)
            if b - a == 1 and len(p) < 60:                     # probably a fast pan: start from a coarse match
                for H0, fb, win in ((global_shift(ga, gb, ma), .5, 31), (phase_shift(ra, rb), 1.5, 61)):
                    if H0 is None or len(p) >= 60: continue
                    p2, q2 = self._ransac(*track(ga, gb, ma, mb, H0, fb, win))
                    if len(p2) > len(p): p, q = p2, q2
            self.d[key] = np.stack([p, q]).astype(np.float32) if len(p) else np.zeros((2, 0, 2), np.float32)
        return self.d[key][0].astype(float), self.d[key][1].astype(float)

    def _ransac(self, p, q):
        if len(p) < 12:
            return p[:0], q[:0]
        H, i = cv2.findHomography(undistort(p, self.kd), undistort(q, self.kd), cv2.RANSAC, 1.5, maxIters=5000, confidence=.9999)
        if H is None:
            return p[:0], q[:0]
        i = i.ravel() > 0
        return p[i], q[i]


# ------------------------------------------------------------------------------------------------ rotation + zoom fit
def relative(p, q, f1, kd, iters=12, inflate=True):
    """Rotation vector w (camera 1 -> 2 axes) and s = log(f2/f1) from static points p -> q (pixels), Huber weights.
    Returns x = (w, s), 4x4 covariance, rms px, n. The covariance treats points closer than ~200 px as one measurement
    (their errors go together), otherwise hundreds of neighbours would claim far too much."""
    u, v = undistort(p, kd), undistort(q, kd)
    h = np.column_stack([u / f1, np.ones(len(u))]); x = np.zeros(4)
    for _ in range(iters):
        R = rodrigues(x[:3]); f2 = f1 * np.exp(x[3]); c = h @ R.T
        xy = c[:, :2] / c[:, 2:]; r = (f2 * xy - v)
        e = np.linalg.norm(r, axis=1); s = max(1.4826 * np.median(e) / 1.18, 0.05)
        w = np.minimum(1, 1.5 * s / np.maximum(e, 1e-9))
        z = 1 / c[:, 2]; J = np.zeros((len(u), 2, 4))
        # left perturbation: dc = dw x c
        J[:, 0, 0] = -xy[:, 0] * xy[:, 1]; J[:, 0, 1] = 1 + xy[:, 0] ** 2; J[:, 0, 2] = -xy[:, 1]
        J[:, 1, 0] = -(1 + xy[:, 1] ** 2); J[:, 1, 1] = xy[:, 0] * xy[:, 1]; J[:, 1, 2] = xy[:, 0]
        J[:, :, :3] *= f2; J[:, :, 3] = f2 * xy
        A = np.einsum("nij,nik,n->jk", J, J, w); b = -np.einsum("nij,ni,n->j", J, r, w)
        dx = np.linalg.solve(A + 1e-9 * np.eye(4) * np.trace(A), b)
        x = np.concatenate([rotvec(rodrigues(dx[:3]) @ R), [x[3] + dx[3]]])
        if np.abs(dx).max() < 1e-10:
            break
    cells = len(np.unique((np.asarray(p) // 200).astype(int), axis=0))
    cov = np.linalg.inv(A + 1e-9 * np.eye(4) * np.trace(A)) * s ** 2 * max(1, len(p) / max(cells, 1))
    return x, cov, float(np.sqrt(np.mean((e * w) ** 2))), len(p)


def path(a, b, skips):
    """Frames visited from a to b using the longest links first, so few links (each adds error) are chained."""
    out, k, s = [a], a, 1 if b > a else -1
    while k != b:
        n = max(j for j in skips if j <= abs(b - k)); k += s * n; out.append(k)
    return out


class LostTrack(Exception):
    pass


def carry(links, cam, a, b, skips=(1,), min_points=20):
    """Camera at every frame from anchor a (excluded) to b (included), either direction. {frame: (Camera, 4x4 cov)};
    cov is in (camera-axes rotation, log focal). Frames after a link with too few points are left out.
    With skips beyond 1, long links (e.g. 25 frames) are tried first and a link that fails falls back to shorter ones."""
    out = {a: (cam, np.zeros((4, 4)))}; s = 1 if b > a else -1
    for k in range(a + s, b + s, s):
        n = abs(k - a); done = False
        for j in sorted((x for x in skips if x <= n), reverse=True):
            # step down to the grid: from the last frame that is a multiple of j away from the anchor
            if n % j and j != 1:
                g = k - s * (n % j)
                if g == a or n % j not in skips: continue
                frm = g
            else:
                frm = k - s * j
            if frm not in out: continue
            p, q = links.get(frm, k)
            if len(p) < min_points: continue
            c0, S0 = out[frm]
            x, S, rms, npt = relative(p, q, c0.focal, links.kd)
            R = rodrigues(x[:3]); G = np.eye(4); G[:3, :3] = R
            out[k] = (make(c0, R @ c0.rotation, c0.focal * np.exp(x[3])), G @ S0 @ G.T + S); done = True
            break
        if not done:
            break
    out.pop(a)
    return out


def delta(a, b):
    """(rotation vector, log focal) taking camera a to camera b, in a's axes."""
    return np.concatenate([rotvec(b.rotation @ a.rotation.T), [np.log(b.focal / a.focal)]])


def add(a, x, position=None):
    return make(a, rodrigues(x[:3]) @ a.rotation, a.focal * np.exp(x[3]), position)


def blend(fwd, bwd, a, b, how="distance"):
    """Join the camera carried forward from a with the one carried back from b. 'distance': weight = share of the gap
    (optimal when every link adds the same random error). 'covariance': each number weighted by accumulated uncertainty."""
    out = {}
    for k in range(a + 1, b):
        if k not in fwd or k not in bwd:
            if k in fwd or k in bwd: out[k] = (fwd.get(k) or bwd.get(k))[0]
            continue
        (cf, Sf), (cb, Sb) = fwd[k], bwd[k]; t = (k - a) / (b - a); x = delta(cf, cb)
        y = t * x if how == "distance" else Sf @ np.linalg.solve(Sf + Sb, x)
        out[k] = add(cf, y, (1 - t) * cf.position + t * cb.position)
    return out


def blend_cov(fwd, bwd, a, b, how="distance"):
    """Covariance of what blend() returns. Forward and backward share no links and hang on different anchors, so their errors are
    taken as independent: (1-t)^2 Sf + t^2 Sb for distance weights, (Sf^-1 + Sb^-1)^-1 for covariance weights. As in carry(), the
    anchors' own errors are not included."""
    out = {}
    for k in range(a + 1, b):
        if k in fwd and k in bwd:
            Sf, Sb = fwd[k][1], bwd[k][1]; t = (k - a) / (b - a)
            out[k] = (1 - t) ** 2 * Sf + t ** 2 * Sb if how == "distance" else Sf @ np.linalg.solve(Sf + Sb, Sb)
        elif k in fwd or k in bwd:
            out[k] = (fwd.get(k) or bwd.get(k))[1]
    return out


def carry_gap(links, cam_a, a, cam_b, b, skips=(1,), how="distance"):
    """Fill every frame strictly between two anchors. Returns forward, backward, blended {frame: Camera}."""
    f, g = carry(links, cam_a, a, b - 1, skips), carry(links, cam_b, b, a + 1, skips)
    return {k: v[0] for k, v in f.items()}, {k: v[0] for k, v in g.items()}, blend(f, g, a, b, how)


def reanchor(cam, cov, line_residual, floor_px=1.0):
    """Correct a carried camera with whatever lines are visible. `line_residual(cam)` gives distances in px, already
    divided by sqrt(points) per line, so each line counts once. The flow covariance is the prior, so directions the lines
    do not see stay where the flow put them. floor_px: least prior error, in px (the anchor is not perfect either)."""
    from scipy.optimize import least_squares
    f = cam.focal; F = np.diag([floor_px / f, floor_px / f, floor_px / 960, floor_px / 960]) ** 2
    W = np.linalg.cholesky(np.linalg.inv(cov + F)).T
    r = least_squares(lambda x: np.concatenate([np.nan_to_num(line_residual(add(cam, x * [1 / f, 1 / f, 1e-3, 1e-3])), nan=1e3), W @ (x * [1 / f, 1 / f, 1e-3, 1e-3])]),
                      np.zeros(4), loss="soft_l1", f_scale=1.0)
    return add(cam, r.x * [1 / f, 1 / f, 1e-3, 1e-3])


# ------------------------------------------------------------------------------------------------ head that is not a pure pivot
def lever_position(cam, lever, rotation):
    """Position after turning to `rotation` when the lens sits `lever` metres ahead of the pan / tilt axis."""
    return cam.position + lever * (np.asarray(rotation)[2] - cam.rotation[2])


def carry_lever(grass, scene, cam, a, b, lever, skips=(1,), min_grass=30):
    """As carry(), for a camera close enough to the pitch that its lens swings visibly when it pans: grass points are
    ground points (seen by the previous camera), background points above the grass are at infinity, and the position
    follows the rotation through one fixed lever. Still 4 numbers per frame. Returns {frame: Camera}."""
    from scipy.optimize import least_squares
    out = {a: cam}; s = 1 if b > a else -1; kd = grass.kd
    for k in range(a + s, b + s, s):
        n = abs(k - a)
        for j in sorted((x for x in skips if x <= n), reverse=True):
            frm = k - s * (n % j or j)
            if frm not in out or (n % j and n % j not in skips and j != 1): continue
            c0 = out[frm]; pg, qg = grass.get(frm, k); p, q = scene.get(frm, k)
            if len(pg) < min_grass: continue
            y = np.nonzero(grass_mask(grass.v.get(frm)))[0]; far = p[:, 1] < np.percentile(y, 0.5) - 15; p, q = p[far], q[far]
            X = c0.on_ground(pg); v = X - c0.position; ok = (np.linalg.norm(v, axis=1) < 90) & (v @ c0.rotation[2] > 0); X, qg2 = X[ok], qg[ok]
            if len(X) < 12: continue                       # too few points left on the ground in front of the camera
            x0 = relative(p, q, c0.focal, kd)[0] if len(p) >= 30 else relative(pg, qg, c0.focal, kd)[0]
            d = c0.rays(p) if len(p) >= 30 else np.zeros((0, 3))

            def res(z):
                R = rodrigues(z[:3]) @ c0.rotation; c = make(c0, R, c0.focal * np.exp(z[3]), lever_position(c0, lever, R))
                r = [(c.project(X) - qg2).ravel() * np.sqrt(100 / len(X))]
                if len(d): r.append((c.project(c.position + d) - q).ravel() * np.sqrt(100 / len(d)))
                return np.nan_to_num(np.concatenate(r), nan=1e3)
            z = least_squares(res, x0, x_scale=[1e-3] * 4, loss="soft_l1", f_scale=.7).x
            R = rodrigues(z[:3]) @ c0.rotation; out[k] = make(c0, R, c0.focal * np.exp(z[3]), lever_position(c0, lever, R))
            break
        else:
            break
    out.pop(a); return out
