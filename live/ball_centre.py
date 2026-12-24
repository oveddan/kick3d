"""The centre of the whole ball from a mask that shows only part of it: a circle of about the size the ball must have there, laid on the outer edge of
the mask. Used by ball.py with --ball-centre circle; measured in ball_centre.md. The limits were set on made-up covers of clean balls
(ball_centre_check.py synthetic), before any real clip was scored."""
import cv2
import numpy as np

SIZES = (0.88, 0.94, 1.0, 1.06, 1.12)   # radii tried, in expected radii; the end result stays within them
EDGE = 0.10                     # of the radius: an edge point this near the circle lies on it
HOLD = 0.5                      # how hard the size is held at the expected one, against the edge points together
OUTSIDE = 4.0                   # what a point outside the circle costs, per radius
STREAK = 1.25                   # a mask longer than this many balls is blurred: the middle of the blur is what is wanted
FACING = np.cos(np.radians(60)) # edge that looks towards the foot, within this angle, counts neither for nor against
NEAR_FOOT = 1.4                 # balls from the mask's centre to the foot: further off, the foot covers nothing
SEEN = 0.35                     # least share of the whole circle that must lie on the mask's edge
TIGHT = 0.09                    # of the radius: the most the edge may stray (root mean square) from the circle
SPILL = 0.12                    # most of the mask that may lie outside the circle, the side of the foot left out
SMALLEST = 4.0                  # pixels of radius: below this one pixel of edge is a quarter of the ball


def even(ring, n=120):
    """The outline as n points at equal steps."""
    p = np.asarray(ring, float)
    p = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, p[:, k]) for k in (0, 1)], 1)


def nearest(c, feet):
    """The nearest point of the feet (each a line from ankle to toe, in pixels), or None."""
    best = None
    for a, b in feet:
        d = b - a
        p = a + d * np.clip((c - a) @ d / max(d @ d, 1e-9), 0, 1)
        if best is None or np.linalg.norm(p - c) < np.linalg.norm(best - c):
            best = p
    return best


def circle(ring, R, feet=()):
    """ring: outline in pixels; R: the ball's radius there, in pixels; feet: [(ankle, toe)] in pixels.
    -> dict(centre, r, seen, stray, spill, why: None if it is to be used, else why the centroid stays)"""
    P = even(ring)
    middle, sides = P.mean(0), cv2.minAreaRect(np.asarray(ring, np.float32))[1]
    out = dict(centre=None, r=None, seen=0.0, stray=None, spill=None)
    if R < SMALLEST:
        return dict(out, why="too small")
    if max(sides) > STREAK * 2 * R:
        return dict(out, why="blurred or too long")
    foot = nearest(middle, feet)
    if foot is not None and np.linalg.norm(foot - middle) > NEAR_FOOT * 2 * R:
        foot = None

    def facing(C):
        """For each centre and edge point: does that edge look towards the foot?"""
        w, to = P[None] - C[:, None], np.zeros((len(C), 2)) if foot is None else foot - C
        size = np.linalg.norm(w, axis=2)
        return size, (w * to[:, None]).sum(2) > FACING * size * np.linalg.norm(to, axis=1)[:, None] if foot is not None else np.zeros(size.shape, bool)

    def best(C, sizes):
        L, away = facing(C)
        S = []
        for g in sizes:
            q = (L - g * R) / (g * R)
            S.append((np.where(away, 0, np.exp(-(q / EDGE) ** 2) - OUTSIDE * np.clip(q - EDGE / 2, 0, 1))).mean(1) - 0.3 * abs(g - 1))
        i, j = np.unravel_index(int(np.argmax(S)), (len(sizes), len(C)))
        return C[j], sizes[i]
    grid = np.stack(np.meshgrid(*[np.arange(-0.9, 0.91, 0.1) * R] * 2), -1).reshape(-1, 2)
    c, g = best(middle + grid, SIZES)
    r = g * R
    for _ in range(6):                          # least squares on the points that lie on it; the size is held near the expected one
        L, away = (a[0] for a in facing(c[None]))
        on = ~away & (np.abs(L - r) < 1.5 * EDGE * r)
        if on.sum() < 10:
            return dict(out, why="no circle fits")
        u = (P[on] - c) / L[on, None]
        k = HOLD * np.sqrt(on.sum())
        A = np.vstack([np.hstack([u, np.ones((on.sum(), 1))]), [0, 0, k]])         # moving by dc brings a point u.dc nearer, growing by dr the edge dr
        step = np.linalg.lstsq(A, np.r_[L[on] - r, k * (R - r)], rcond=None)[0]
        c, r = c + step[:2], float(np.clip(r + step[2], SIZES[0] * R, SIZES[-1] * R))
    L, away = (a[0] for a in facing(c[None]))
    on = ~away & (np.abs(L - r) < 1.5 * EDGE * r)
    w = P[on] - c
    seen = len(set(((np.degrees(np.arctan2(w[:, 1], w[:, 0])) + 180) // 10).astype(int) % 36)) / 36
    stray = float(np.sqrt(np.mean(((L[on] - r) / r) ** 2))) if on.any() else 1.0
    spill = float(np.mean(~away & (L > (1 + 1.5 * EDGE) * r)))
    why = "too little edge" if seen < SEEN else "loose fit" if stray > TIGHT else "mask spills over the circle" if spill > SPILL else None
    return dict(centre=c, r=r, seen=round(seen, 2), stray=round(stray, 3), spill=round(spill, 3), why=why)
