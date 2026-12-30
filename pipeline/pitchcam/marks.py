"""Move a hand-traced line onto the centre of the white paint it follows.

Every few pixels along the trace, look a short way to each side for a bright ridge, take its
centre, then drop the samples that do not agree with one smooth, nearly straight line (players, shadows, netting).
"""

import cv2
import numpy as np

STEP = 4
MIN_CONTRAST = 14
"""Grey levels the paint must stand above both sides."""


def snap(grey: np.ndarray, trace: np.ndarray, reach: int = 8) -> np.ndarray:
    """(N, 2) paint-centre pixels along a polyline trace; unseen samples are left out."""
    found = []
    for a, b in zip(trace[:-1], trace[1:]):
        along = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-along[1], along[0]])
        offsets = np.arange(-reach - 6, reach + 6.5, 0.5)
        for s in np.arange(0, np.linalg.norm(b - a), STEP):
            p = a + s * along
            where = (p + offsets[:, None] * normal).astype(np.float32)
            v = cv2.remap(grey, where[None, :, 0], where[None, :, 1], cv2.INTER_LINEAR)[0].astype(float)
            inside = np.abs(offsets) <= reach
            peak = np.argmax(np.where(inside, v, -1))
            left, right = v[: peak + 1].min(), v[peak:].min()
            base = max(left, right)
            if v[peak] - base < MIN_CONTRAST:
                continue
            half = (v[peak] + base) / 2
            lo = hi = peak
            while lo > 0 and v[lo - 1] > half:
                lo -= 1
            while hi < len(v) - 1 and v[hi + 1] > half:
                hi += 1
            if lo == 0 or hi == len(v) - 1:
                continue
            w = v[lo : hi + 1] - half
            found.append(p + normal * (offsets[lo : hi + 1] @ w / w.sum()))
    return np.array(found).reshape(-1, 2)


def keep_smooth(points: np.ndarray, tolerance: float = 1.2, most_bow: float = 0.012) -> np.ndarray:
    """The largest set of points within `tolerance` pixels of one gently bowed line.

    Lens distortion bends long straight lines by several pixels, so a straight-line test would throw
    away exactly the pixels that reveal the distortion. The bow at the middle may be at most
    `most_bow` of the line's length.
    """
    centre = points.mean(0)
    axis = np.linalg.svd(points - centre)[2]
    u, v = (points - centre) @ axis[0], (points - centre) @ axis[1]
    half = np.abs(u).max()
    u = u / half
    best = np.zeros(len(points), bool)
    rng = np.random.default_rng(0)
    for _ in range(1500):
        pick = rng.choice(len(points), 3, replace=False)
        if np.ptp(u[pick]) < 0.5:
            continue
        bend = np.polyfit(u[pick], v[pick], 2)
        if abs(bend[0]) > most_bow * 2 * half:
            continue
        ok = np.abs(np.polyval(bend, u) - v) < tolerance
        best = ok if ok.sum() > best.sum() else best
    return points[best]


def snap_line(grey: np.ndarray, ends, reach: int = 8) -> np.ndarray:
    return keep_smooth(snap(grey, np.array(ends, dtype=float), reach))
