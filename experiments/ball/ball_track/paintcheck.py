"""Per-frame paint check for a camera: project the pitch model (painted lines, box corners via the lines, penalty spot,
posts and bar), find the paint / posts near each projected line in the picture (pitchcam.marks.snap + keep_smooth, the
same detector as experiments/first_kick/sequence/cameras.py) and measure the distance in pixels.

    features(cam, grey, reach) -> {line name: (N, 2) pixels}, spot pixel or None
    paint_error(cam, lines, spot) -> dict(paint_rms_px, n_features, per_line)
    verdict(...) -> good / weak / fail / unchecked

Each line counts once (rms over lines of each line's rms); the penalty spot counts as one more feature.
"""
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline"))
from pitchcam.camera import line_distances
from pitchcam.marks import keep_smooth, snap
from pitchcam.template import soccer_penalty_area

T = soccer_penalty_area()
SIZE = (1920, 1080)
MIN_PIXELS = 25
GOOD_PX, FAIL_PX = 2.0, 3.5          # rms thresholds
SPOT = np.array(T.landmarks["penalty_spot"], float)


def r_valid(cam):
    """Largest undistorted normalised radius that is still shown: inside the picture (with a margin) and where the lens
    model is still monotonic (a wide-angle k1 < 0 folds far-off points back into the picture)."""
    r = np.linspace(0, 3, 3001)
    k = cam.k1 * r ** 2 + cam.k2 * r ** 4
    rd = r * (1 + k)
    mono = np.nonzero(np.diff(rd) <= 0)[0]
    rmax = r[mono[0]] * 0.95 if len(mono) else 3.0
    corner = np.hypot(*SIZE) / 2 / cam.focal * 1.1          # distorted radius of the picture corner
    inside = r[np.nonzero(rd > corner)[0][0]] if (rd > corner).any() else 3.0
    return min(rmax, inside)


def carry(cam, names=None, samples=200, margin=8, min_length=60):
    """Template lines as the camera sees them, cut to the picture and to the valid part of the lens model."""
    out = {}
    rv = r_valid(cam)
    for n in names or T.lines:
        a, b = (np.array(p, float) for p in T.lines[n])
        pts = a + np.linspace(0, 1, samples)[:, None] * (b - a)
        c = (pts - cam.position) @ cam.rotation.T
        ok = c[:, 2] > 0.05
        xy = c[:, :2] / np.where(ok, c[:, 2], 1)[:, None]
        ok &= np.hypot(*xy.T) < rv
        q = cam.project(pts)
        ok &= np.isfinite(q).all(1) & (q[:, 0] >= margin) & (q[:, 1] >= margin) & (q[:, 0] <= SIZE[0] - margin) & (q[:, 1] <= SIZE[1] - margin)
        q = q[ok]
        if len(q) >= 2 and np.linalg.norm(q[-1] - q[0]) >= min_length:
            out[n] = q
    return out


def lines_near(cam, grey, reach=12, names=None):
    tr = carry(cam, names)
    obs = {}
    for n, t in tr.items():
        t = np.asarray(t, float)
        if len(t) > 12:
            t = np.vstack([t[:: max(1, len(t) // 10)], t[-1:]])
        s = snap(grey, t, reach)
        if len(s) >= MIN_PIXELS:
            k = keep_smooth(s)
            if len(k) >= MIN_PIXELS:
                obs[n] = k
    return obs


def spot_near(cam, grey, reach=12):
    """Centre of the painted penalty spot near its projection: a small bright blob on the grass whose size and shape
    match the projected 22-cm disc (a long lens sees it as a flat dash), so a white boot or sock is not taken for it."""
    p = cam.project(SPOT[None])[0]
    if not np.isfinite(p).all():
        return None
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    disc = cam.project(SPOT + 0.11 * np.column_stack([np.cos(t), np.sin(t), 0 * t]))
    ew, eh = np.ptp(disc[:, 0]), np.ptp(disc[:, 1])
    r = int(reach + max(ew, eh) / 2 + 8)
    x0, y0 = int(round(p[0])) - r, int(round(p[1])) - r
    if x0 < 2 or y0 < 2 or x0 + 2 * r + 2 >= SIZE[0] or y0 + 2 * r + 2 >= SIZE[1]:
        return None
    win = grey[y0: y0 + 2 * r + 1, x0: x0 + 2 * r + 1]
    k = int(max(15, 2 * int(max(ew, eh)) + 1)) | 1
    top = win.astype(np.float32) - cv2.medianBlur(win, min(k, 2 * r - 1 if (2 * r - 1) % 2 else 2 * r - 3)).astype(np.float32)
    best = None
    m = top > 18
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    for i in range(1, n):
        w, h, area = st[i, 2], st[i, 3], st[i, 4]
        c = np.array([x0, y0]) + cen[i]
        if np.linalg.norm(c - p) > reach:
            continue
        if not (0.4 * ew <= w <= 2.0 * ew + 3 and 0.3 * eh <= h <= 2.0 * eh + 3):
            continue
        if best is None or area > best[0]:
            ys, xs = np.nonzero(lab == i); wt = top[ys, xs]
            best = (area, np.array([x0 + (xs * wt).sum() / wt.sum(), y0 + (ys * wt).sum() / wt.sum()]))
    return None if best is None else best[1]


def features(cam, grey, reach=12, names=None):
    """Lines snapped within `reach` px, and the penalty spot if found within `reach` px of its projection (players often
    stand on it: a boot or sock further away is not taken for the spot)."""
    s = spot_near(cam, grey, reach)
    if s is not None and np.linalg.norm(cam.project(SPOT[None])[0] - s) > min(reach, 8):
        s = None
    return lines_near(cam, grey, reach, names), s


def paint_error(cam, lines, spot=None):
    per = {n: float(np.sqrt(np.mean(line_distances(cam, p, T.lines[n]) ** 2))) for n, p in lines.items()}
    if spot is not None:
        per["penalty_spot"] = float(np.linalg.norm(cam.project(SPOT[None])[0] - spot))
    rms = float(np.sqrt(np.mean([v ** 2 for v in per.values()]))) if per else None
    return dict(paint_rms_px=None if rms is None else round(rms, 2), n_features=len(per), per_line={k: round(v, 2) for k, v in per.items()})


def verdict(rms, n, reg_ok=True):
    if n < 2 or rms is None:
        return "unchecked"
    if rms > FAIL_PX or not reg_ok:
        return "fail"
    if rms <= GOOD_PX and n >= 3:
        return "good"
    return "weak"


def thick_post(cam, image, name, reach=90, min_width=20):
    """Centre of a near post that is too thick for `snap` (the in-goal camera stands a metre from it): per picture row,
    the solid white band (net strings removed by a 9-px opening) nearest the projected post axis; its middle.
    `image` is BGR; white = bright and unsaturated. Returns (N, 2) pixels or None."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] > 165) & (hsv[..., 1] < 60)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
    t = carry(cam, [name]).get(name)
    if t is None:
        return None
    out = []
    for y in range(int(t[:, 1].min()) + 10, int(t[:, 1].max()) - 10, 6):
        i = np.argmin(np.abs(t[:, 1] - y)); x = t[i, 0]
        a, b = int(max(0, x - reach)), int(min(SIZE[0] - 1, x + reach))
        row = white[y, a:b + 1]
        runs, s = [], None
        for j, v in enumerate(np.append(row, 0)):
            if v and s is None: s = j
            if not v and s is not None:
                if j - s >= min_width and s > 0 and j < len(row): runs.append((s, j))
                s = None
        if runs:
            s, e = min(runs, key=lambda r: abs(a + (r[0] + r[1]) / 2 - x))
            out.append((a + (s + e - 1) / 2, y))
    if len(out) < 10:
        return None
    p = np.array(out, float)
    k = keep_smooth(p, tolerance=3.0, most_bow=0.03)
    return k if len(k) >= 10 else None


def dt_score(cam, image, cap=30.0):
    """Name-free score in the spirit of Rematas et al. (Soccer On Your Tabletop, calibration/core.py): distance transform of
    a paint map, sampled (bilinear) at the projected template (ground lines, posts, bar). Paint map = thin bright ridges
    (white top-hat > 20 grey levels, 15-px kernel) on grass-coloured surroundings; large white blobs (shirts) removed.
    Returns the median distance in px over projected samples inside the picture (capped at `cap`), and the sample count."""
    grey = image.min(axis=2) if image.ndim == 3 else image
    top = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    paint = (top > 20).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(paint)
    big = np.isin(lab, np.nonzero((st[:, 2] < 40) & (st[:, 3] < 40) & (st[:, 4] > 300))[0])   # compact blobs: kit, not lines
    paint[big] = 0
    dist = cv2.distanceTransform(1 - paint, cv2.DIST_L2, 3)
    pts = np.concatenate([t for t in carry(cam, samples=400).values()]) if carry(cam) else np.zeros((0, 2))
    if len(pts) < 20:
        return None, int(len(pts))
    v = cv2.remap(dist, pts[:, 0].astype(np.float32)[None], pts[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
    return round(float(np.median(np.minimum(v, cap))), 2), int(len(pts))
