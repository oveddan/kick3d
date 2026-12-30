"""Copy of pipeline/autocam/lines.py; only change: at most MOST_SEGMENTS pieces are joined (a goal net gives thousands and took a minute).

Find painted pitch lines in one frame, with no model: grass mask, thin bright ridges with grass on both sides, Hough segments, merged into long lines."""
import cv2, numpy as np

ANG = np.arange(0, 180, 15.0)
MOST_SEGMENTS = 600


def grass_mask(im):
    """Grass-coloured pixels. The hue is taken from the picture itself: the commonest hue among green-ish saturated pixels."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2HSV); h, s, v = cv2.split(hsv)
    ok = (h > 22) & (h < 90) & (s > 60) & (v > 25)
    if ok.sum() < 5000: return np.zeros(h.shape, np.uint8)
    peak = int(np.argmax(np.convolve(np.bincount(h[ok], minlength=180), np.ones(5), "same")))
    return ((np.abs(h.astype(int) - peak) <= 14) & (s > 55) & (v > 25)).astype(np.uint8)


def _shift(a, dx, dy):
    return cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), a.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def ridges(im, need_grass=True, scales=(4, 7, 12, 20), thr=7.0):
    """(strength, orientation in degrees of the ridge) : how much brighter a pixel is than both sides, at a few half-widths."""
    g = cv2.GaussianBlur(im.min(2).astype(np.float32), (0, 0), 1.0); gr = cv2.GaussianBlur(grass_mask(im).astype(np.float32), (0, 0), 2)
    best = np.zeros(g.shape, np.float32); ori = np.zeros(g.shape, np.float32)
    for a in ANG:
        n = np.array([-np.sin(np.radians(a)), np.cos(np.radians(a))])
        # smooth along the line direction so faint paint rises above the grass
        L = 15; k = np.zeros((L, L), np.float32); c = L // 2; d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * c
        cv2.line(k, tuple(np.round([c - d[0], c - d[1]]).astype(int).tolist()), tuple(np.round([c + d[0], c + d[1]]).astype(int).tolist()), 1); k /= k.sum()
        gs = cv2.filter2D(g, -1, k)
        for w in scales:
            A, B = _shift(gs, *(w * n)), _shift(gs, *(-w * n)); r = gs - np.maximum(A, B)
            if need_grass:
                r = np.where((_shift(gr, *((w + 2) * n)) > .6) & (_shift(gr, *(-(w + 2) * n)) > .6), r, 0)
            else: r = np.where(np.abs(A - B) < 60, r, 0)
            m = r > best; best[m] = r[m]; ori[m] = a
    best[best < thr] = 0
    return best, ori


def thin(best, ori):
    """Keep the pixels that are the strongest across their own ridge."""
    out = np.zeros(best.shape, bool); b = cv2.GaussianBlur(best, (0, 0), 1.2)
    for a in ANG:
        n = (-np.sin(np.radians(a)), np.cos(np.radians(a))); m = (ori == a) & (best > 0)
        ok = m.copy()
        for t in (1.5, 3): ok &= (b >= _shift(b, t * n[0], t * n[1])) & (b >= _shift(b, -t * n[0], -t * n[1]))
        out |= ok
    return out


def fit(p, w=None):
    c = p.mean(0); u = np.linalg.svd(p - c, full_matrices=False)[2][0]; t = (p - c) @ u
    return c + t.min() * u, c + t.max() * u


def merge(segs, mask, gap=260, tol=4.0):
    """Join segments that lie on one gently bowed line. Greedy, longest first; each result keeps the ridge pixels under it."""
    segs = sorted(segs, key=lambda s: -np.hypot(*(s[1] - s[0])))[:MOST_SEGMENTS]; used = [False] * len(segs); out = []
    ys, xs = np.nonzero(mask); P = np.column_stack([xs, ys]).astype(float)
    for i, s in enumerate(segs):
        if used[i]: continue
        used[i] = True; a, b = s; grew = True
        while grew:
            grew = False; L = np.hypot(*(b - a)); u = (b - a) / L; n = np.array([-u[1], u[0]])
            for j, (c, d) in enumerate(segs):
                if used[j]: continue
                Q = np.array([c, d]) - a; off = Q @ n; t = Q @ u; far = max(0, -t.max(), t.min() - L); lim = tol + .012 * max(0, -t.min(), t.max() - L)
                v = (d - c) / np.hypot(*(d - c)); turn = np.degrees(np.arcsin(min(1, abs(u[0] * v[1] - u[1] * v[0])))); seg = np.hypot(*(d - c))
                if np.abs(off).max() < lim and far < gap and turn < max(1.5, 120 / seg):
                    used[j] = True; a, b = fit(np.array([a, b, c, d])) if seg > 60 or far > 0 else (a, b); grew = True; break
        u = (b - a) / np.hypot(*(b - a)); n = np.array([-u[1], u[0]]); Q = P - a; t = Q @ u; ok = (np.abs(Q @ n) < 5) & (t > -5) & (t < np.hypot(*(b - a)) + 5)
        if ok.sum() < 25: continue
        p = P[ok]; a, b = fit(p); cover = len(np.unique((t[ok] // 4).astype(int))) * 4
        if cover < 45: continue
        out.append(dict(a=a, b=b, px=p, length=float(np.hypot(*(b - a))), cover=float(cover)))
    # near duplicates
    out.sort(key=lambda s: -s["cover"]); keep = []
    for s in out:
        dup = False
        for k in keep:
            u = (k["b"] - k["a"]) / k["length"]; n = np.array([-u[1], u[0]]); Q = np.array([s["a"], s["b"]]) - k["a"]; t = Q @ u
            if np.abs(Q @ n).max() < 7 and t.max() > -20 and t.min() < k["length"] + 20: dup = True
        if not dup: keep.append(s)
    return keep


def detect(im, extra_mask=None):
    b, o = ridges(im); t = thin(b, o)
    if extra_mask is not None: t = extra_mask
    t[:, 1905:] = False; m = t.astype(np.uint8) * 255; m = cv2.dilate(m, np.ones((2, 2), np.uint8))
    h = cv2.HoughLinesP(m, 1, np.pi / 720, 40, minLineLength=40, maxLineGap=14)
    segs = [] if h is None else [(x[:2].astype(float), x[2:].astype(float)) for x in h.reshape(-1, 4)]
    ls = merge(segs, t)
    return ls, t


def uprights(im):
    """Posts and bar: bright ridges with no need for grass beside them. Only used as a mask for scoring."""
    b, o = ridges(im, need_grass=False, scales=(4, 7, 12, 20), thr=25.0); white = im.min(2) > 120
    return thin(b, o) & (cv2.dilate(white.astype(np.uint8), np.ones((3, 3))) > 0)
