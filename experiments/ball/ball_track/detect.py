"""Ball detection in 2D: a yellow score map, and a tracker that follows it frame by frame per view.

Score: hue near the ball's yellow (OpenCV hue ~27), bright and saturated; the keeper (orange, hue ~10) and the
steward's vest (green-yellow, hue ~36, a* low) score low. Blurred streaks dilute colour, so the score is soft.
Centre: score-weighted centroid in a window of about the ball's size around the peak, which for a symmetric blur
streak is the mid-exposure position.
Tracking: the cameras turn and zoom but do not move, so the track is kept as world ray directions from the camera;
the next direction is extrapolated (constant angular velocity) and projected with the next frame's camera. The gate
grows with each missed frame."""
from common import *

def score_map(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[..., 1]
    hue = np.exp(-0.5 * ((h - 28) / 6) ** 2)
    sat = np.clip((s - 70) / 120, 0, 1); val = np.clip((v - 110) / 100, 0, 1)
    notgreen = np.clip((a - 100) / 18, 0, 1)                       # vest and grass have a* < 100
    return hue * sat * val * notgreen

def ball_px(cam, xyz):
    """Ball diameter in px at a world point (0.22 m)."""
    d = cam.depth(np.atleast_2d(xyz))[0]
    return 0.22 * cam.focal / d

def find(im, pred, gate, size, prev_score=None):
    """Best ball candidate within `gate` px of `pred`. Returns (centre, peak score, n candidates) or None."""
    H, W = im.shape[:2]
    x0, y0 = int(max(0, pred[0] - gate)), int(max(0, pred[1] - gate))
    x1, y1 = int(min(W, pred[0] + gate + 1)), int(min(H, pred[1] + gate + 1))
    if x1 - x0 < 4 or y1 - y0 < 4: return None
    sm = score_map(im[y0:y1, x0:x1])
    sig = max(1.0, size / 4)
    bl = cv2.GaussianBlur(sm, (0, 0), sig)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx - pred[0], yy - pred[1])
    w = bl * np.exp(-0.5 * (dist / gate) ** 2 * 1.0)
    i = np.unravel_index(np.argmax(w), w.shape)
    pk = bl[i]
    if pk < 0.06: return None
    # weighted centroid over a window of ~1.5 ball sizes (more for blur streaks), above half the local max
    r = int(max(3, size * 0.9 + 2))
    cy, cx = i
    a0, a1, b0, b1 = max(0, cy - 2 * r), min(sm.shape[0], cy + 2 * r + 1), max(0, cx - 2 * r), min(sm.shape[1], cx + 2 * r + 1)
    win = sm[a0:a1, b0:b1].copy()
    win[win < 0.35 * win.max()] = 0
    # keep the connected blob containing the peak
    n, lab = cv2.connectedComponents((win > 0).astype(np.uint8))
    l = lab[cy - a0, cx - b0]
    if l == 0:
        l = np.bincount(lab.ravel(), weights=win.ravel())[1:].argmax() + 1 if n > 1 else 0
    m = (lab == l) * win
    ys, xs = np.mgrid[a0:a1, b0:b1]
    c = np.array([(xs * m).sum() / m.sum() + x0, (ys * m).sum() / m.sum() + y0])
    area = float((lab == l).sum())
    return c, float(pk), area

CONTACT_XYZ = np.array([7.5, -7.0, 1.83])

def follow(vid, view, cams, seed_k, seed_px, step, stop, max_miss=6, overrides=None):
    """Track from a seed frame in direction `step` (+1/-1) until `stop` (inclusive). Returns {k: (px, score, area)}."""
    overrides = overrides or {}
    size0 = ball_px(cams[seed_k], CONTACT_XYZ)
    out = {}; hist = []           # (k, ray)
    c = cams[seed_k]; hist.append((seed_k, c.rays(np.atleast_2d(seed_px))[0]))
    r = find(vid.view(view, seed_k), seed_px, max(6, size0 * 1.5), size0)
    if r: out[seed_k] = r; hist[-1] = (seed_k, c.rays(np.atleast_2d(r[0]))[0])
    miss = 0; k = seed_k
    while k != stop:
        k += step
        if k not in cams: miss += 1; continue
        c = cams[k]
        (k1, d1) = hist[-1]
        if len(hist) >= 2:
            (k0, d0) = hist[-2]; d = d1 + (d1 - d0) / (k1 - k0) * (k - k1)
        else: d = d1
        pred = c.project(c.position + d)[0]
        if not np.all(np.isfinite(pred)): miss += 1; continue
        size = size0 if not out else float(np.clip(np.sqrt(out[max(out, key=lambda q: -abs(q - k))][2]) * 1.1, 0.5 * size0, 6 * size0))
        if k in overrides:
            o = overrides[k]
            if o is None: miss += 1; continue
            r = find(vid.view(view, k), np.array(o, float), max(3, size * 0.8), size)
        else:
            gate = max(6, size * 1.2) * (1 + 0.8 * miss) + (12 if len(hist) < 2 else 0)
            if not (-gate < pred[0] < SIZE[0] + gate and -gate < pred[1] < SIZE[1] + gate): miss += 1
            r = find(vid.view(view, k), pred, gate, size) if miss == 0 or (-gate < pred[0] < SIZE[0] + gate and -gate < pred[1] < SIZE[1] + gate) else None
        if r is None:
            miss += 1
            if miss > max_miss: break
            continue
        out[k] = r; hist.append((k, c.rays(np.atleast_2d(r[0]))[0])); miss = 0
    return out

def blob_diameter(im, c, half):
    """Ball diameter in px from the score blob around c: 4 x the minor-axis sd (uniform disc: sd = r/2); the minor axis
    is not stretched by motion blur."""
    x, y = int(round(c[0])), int(round(c[1]))
    x0, y0 = max(0, x - half), max(0, y - half)
    sm = score_map(im[y0:y + half + 1, x0:x + half + 1])
    m = sm * (sm > 0.35 * sm.max())
    n, lab = cv2.connectedComponents((m > 0).astype(np.uint8))
    l = lab[min(y - y0, lab.shape[0] - 1), min(x - x0, lab.shape[1] - 1)]
    if l == 0: return None
    m = m * (lab == l)
    ys, xs = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    w = m.sum(); mx, my = (xs * m).sum() / w, (ys * m).sum() / w
    cxx = ((xs - mx) ** 2 * m).sum() / w; cyy = ((ys - my) ** 2 * m).sum() / w; cxy = ((xs - mx) * (ys - my) * m).sum() / w
    ev = np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]]))
    return 4 * np.sqrt(max(ev[0], 1e-6))
