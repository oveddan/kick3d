"""Copy of pipeline/ronaldo/cam2/paint.py, made faster: one grass mask per picture, and the 400 random curve fits done in one go.

Find real paint near a projected marking, sub-pixel, and refuse anything that is not a white ridge with grass on both sides.

    snap(im, cam, name, reach, win) -> (N,2) pixels on the centre of the paint (or None)

The picture is resampled in a strip along the projected marking (columns = along, rows = across), averaged along the marking over
`win` px so that faint far lines rise above the grass, and in every column the ridge centre is taken at half height.
A column is kept if: contrast is enough, the ridge is about as wide as 12 cm of paint should be there, and (ground features only) both
sides are grass-coloured. Then the kept columns must lie on one smooth curve (offset from the prediction = quadratic within 1.2 px).
"""
import os
import sys
from pathlib import Path
import cv2
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]      # the project folder
sys.path.insert(0, str(ROOT / "ronaldo")); sys.path.insert(0, str(ROOT))
from common import SIZE, T  # noqa: E402

GROUND_LINES = ["goal_line", "six_front", "six_right", "six_left", "box_front", "box_right", "box_left", "touch_left", "touch_right"]
POSTS = ["post_right", "post_left", "crossbar"]
NAMES = GROUND_LINES + ["arc", "corner_arc"] + POSTS + ["penalty_spot"]
# Off unless run.py --cam-markings (or this variable, which the workers inherit) says so. Found with the same limits as the others; the circle in two halves, but it counts once.
MORE = {"midfield": ["halfway", "centre_circle"]}
MORE["all"] = MORE["midfield"] + ["corner_arc_left", "corner_arc_right", "far_goal_line", "far_box_front", "far_box_left", "far_box_right", "far_six_front"]
EXTRA = MORE.get(os.environ.get("KICK3D_CAM_MARKINGS", ""), [])
NAMES = NAMES + EXTRA
H = 0.06
BLUR = [5]      # px of motion blur allowed on top of the paint's own width
LEAN_X = -np.radians(1.1)      # the goal frame leans back by about 1.1 deg: measured in the live and high-wide shots (lean.py), not in the shot solved here
LIMIT = {"box_front": 99.0, "arc": None}      # set per shot (pitch level: parts of the box front and arc that can be seen at all)


def _corner_arc(sign):
    t = np.linspace(0, np.pi / 2, 40); r = 1 - H
    return np.column_stack([r * np.cos(t), sign * (34 - r * np.sin(t)), 0 * t])


if "corner_arc_left" in EXTRA: T.curves.update(corner_arc_left=_corner_arc(1.0), corner_arc_right=_corner_arc(-1.0))     # the solver looks markings up there


def goal_frame(name):
    """End points of a post or the crossbar, with the lean. The solver, the paint search and the drawings all use this one."""
    X = np.array(T.lines[name], float); X[:, 0] += X[:, 2] * np.tan(LEAN_X); return X


def points3(name, n=400):
    """Dense 3D points of a marking's centre line."""
    if name == "corner_arc": return _corner_arc(1.0)
    if name == "arc": return T.curves["arc"]
    if name in ("circle_left", "circle_right"): return T.curves["centre_circle"][:181] if name == "circle_left" else T.curves["centre_circle"][180:]
    if name in T.curves: return T.curves[name]
    if name == "penalty_spot": return np.array([T.landmarks["penalty_spot"]], float)
    a, b = goal_frame(name) if name in POSTS else (np.array(p, float) for p in T.lines[name])
    return a + np.linspace(0, 1, n)[:, None] * (b - a)


def visible_path(cam, name, margin=12, n=1500):
    X = points3(name, n)
    if name == "box_front": X = X[X[:, 1] < LIMIT["box_front"]]     # further along, the view is too grazing to see paint
    if name == "arc" and LIMIT["arc"] is not None: X = X[X[:, 1] < LIMIT["arc"]]
    c = (X - cam.position) @ cam.rotation.T; ok = c[:, 2] > 0.3
    if name == "goal_line": ok &= np.abs(X[:, 1]) > 3.75           # between the posts it is seen through the net, next to the net's rail; masked, not removed, so that the two sides stay two runs
    xy = c[:, :2] / np.where(ok, c[:, 2], 1)[:, None]; r2 = (xy ** 2).sum(1)
    if cam.k1 < 0: ok &= r2 < 0.8 / (-3 * cam.k1)
    q = cam.project(X); ok &= np.isfinite(q).all(1)
    ok[ok] &= (q[ok, 0] > margin) & (q[ok, 0] < 1905 - margin) & (q[ok, 1] > margin) & (q[ok, 1] < SIZE[1] - margin)
    ok[ok] &= ~((q[ok, 0] > 1640) & (q[ok, 1] < 150))              # UEFA logo
    if ok.sum() < 2: return None
    # longest run
    i = np.nonzero(ok)[0]; runs = np.split(i, np.nonzero(np.diff(i) > 1)[0] + 1); i = max(runs, key=lambda r: np.linalg.norm(q[r[-1]] - q[r[0]]))
    return q[i], c[i, 2]


_seen = {}


def grass(im):
    if _seen.get("im") is not im: _seen.update(im=im, g=_grass(im))
    return _seen["g"]


GREEN_HUES = (22, 90)           # OpenCV's 0 to 180: where the turf's own hue is looked for
MIDDLE_HUES = (38, 54)          # and the middle of what is taken for grass stays in here, so that 38 to 54 always is, and never anything outside 22 to 70:
                                # skin is below that, and a green board that fills the picture does not shut out the turf. The turf of the clips has 38 to 48
HUE_REACH = 16                  # either side of that; 90 % of the turf beside the lines of the fifteen clips looked at is within 10
PALE, DARK = 30, 30             # below this saturation or brightness no pixel is grass: paint, concrete, the net
PALE_SHARE = 20                 # percent: the saturation that this share of the turf is below stands for its paler parts, such as a shaded half
BESIDE_PAINT = 0.6              # next to a line the picture mixes paint and grass: this much of that saturation is still grass
MOST_ASKED = 80                 # and never more than this, the limit that was fixed before: it is only lowered, where the turf is pale
FEWEST_TURF = 0.02              # of the picture: with less green than this its turf cannot be measured
TURF_STEP = 4                   # every so many pixels are measured


def turf_look(hsv):
    """(middle hue, least saturation) of the grass in this picture, measured in it: the commonest green hue, kept within MIDDLE_HUES, and a limit under the pixels near that hue.
    A fixed limit does not do: the middle saturation of the turf is between 94 and 249 from clip to clip."""
    few = hsv[::TURF_STEP, ::TURF_STEP].reshape(-1, 3).astype(int); hue, saturation, brightness = few.T
    green = (hue >= GREEN_HUES[0]) & (hue <= GREEN_HUES[1]) & (saturation > PALE) & (brightness > DARK)
    if green.sum() < FEWEST_TURF * len(few): return None
    turf_hue = int(np.clip(np.argmax(np.convolve(np.bincount(hue[green], minlength=180), np.ones(5), "same")), *MIDDLE_HUES))
    turf = green & (np.abs(hue - turf_hue) <= HUE_REACH)
    if not turf.any(): return None
    return turf_hue, float(np.clip(BESIDE_PAINT * np.percentile(saturation[turf], PALE_SHARE), PALE, MOST_ASKED))


def _grass(im):
    hsv = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2HSV); look = turf_look(hsv)
    if look is None: return np.zeros(im.shape[:2], np.float32)
    turf_hue, least_saturation = look
    return ((np.abs(hsv[..., 0].astype(int) - turf_hue) <= HUE_REACH) & (hsv[..., 1] > least_saturation) & (hsv[..., 2] > DARK)).astype(np.float32)


def snap(im, cam, name, reach=8, win=None, min_contrast=5.0, step=6, detail=False):
    if name == "penalty_spot": return snap_spot(im, cam, reach)
    if name == "centre_circle":         # a circle that is a little off is not off by a smooth curve all the way round, and players hide parts of it: half by half
        two = [p for p in (snap(im, cam, h, reach, win, min_contrast, step) for h in ("circle_left", "circle_right")) if p is not None]
        return np.vstack(two) if two else None
    v = visible_path(cam, name)
    if v is None: return None
    q, z = v; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if s[-1] < 50: return None
    u = np.arange(0, s[-1], 1.0); p = np.column_stack([np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])]); dep = np.interp(u, s, z)
    g = np.gradient(cv2.GaussianBlur(p.astype(np.float64), (1, 1), 0), axis=0); g /= np.linalg.norm(g, axis=1, keepdims=True); nrm = np.column_stack([-g[:, 1], g[:, 0]])
    # expected thickness on the picture: 12 cm across the marking, seen from here
    X = points3(name, 1500)
    if name in POSTS: wid = cam.focal * 0.12 / dep
    else:
        G = cam.on_ground(p); d = np.gradient(G, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12; side = np.column_stack([-d[:, 1], d[:, 0], 0 * d[:, 0]])
        dq = cam.project(G + side * H) - cam.project(G - side * H); wid = np.abs((dq * nrm).sum(1))
    R = int(reach + 10 + 2 * (BLUR[0] - 5) + np.percentile(wid, 90)); off = np.arange(-R, R + .01, .5)
    P = (p[None] + off[:, None, None] * nrm[None]).astype(np.float32)
    strip = cv2.remap(im, P[..., 0], P[..., 1], cv2.INTER_CUBIC).astype(np.float32).min(2)
    gr = cv2.remap(grass(im), P[..., 0], P[..., 1], cv2.INTER_LINEAR)
    out_of = (P[..., 0] < 1) | (P[..., 0] > 1908) | (P[..., 1] < 1) | (P[..., 1] > 1078)
    if win is None: win = 13 if np.median(wid) > 3 else 45
    sm = cv2.blur(strip, (win, 1)); gs = cv2.blur(gr, (win, 1)); rough = cv2.blur(np.abs(strip - sm), (win, 1))
    keep = []
    for i in range(0, len(u), step):
        c = sm[:, i]; w = wid[i]; ins = np.abs(off) <= reach
        k = int(np.argmax(np.where(ins, c, -1e9))); h = int(2 * (w / 2 + BLUR[0])) + 1
        lo_, hi_ = c[max(0, k - h):k + 1], c[k:k + h + 1]; base = max(lo_.min(), hi_.min()); con = c[k] - base
        if con < min_contrast or k in (0, len(c) - 1): continue
        half = (c[k] + base) / 2; a = b = k
        while a > 0 and c[a - 1] > half: a -= 1
        while b < len(c) - 1 and c[b + 1] > half: b += 1
        fw = (b - a + 1) * .5
        if a == 0 or b == len(c) - 1 or fw > 2.2 * w + BLUR[0] or fw < .35 * w: continue
        if name not in POSTS:
            m = int(2 * 3)
            sides = (gs[max(0, a - m - 6):max(1, a - m + 1), i].mean(), gs[b + m:b + m + 7, i].mean() if b + m < len(c) else 0)
            if min(sides) < .75: continue
        if out_of[a:b + 1, i].any(): continue
        ww = c[a:b + 1] - half; keep.append((u[i], off[a:b + 1] @ ww / ww.sum(), con, fw / max(w, 1), i))
    if len(keep) < 6: return None
    k = np.array(keep); x = (k[:, 0] - u[-1] / 2) / (u[-1] / 2); best = np.zeros(len(k), bool); rng = np.random.default_rng(0)
    J = np.argsort(rng.random((400, len(k))), axis=1)[:, :3]; xj, yj = x[J], k[J, 1]; J = np.ptp(xj, axis=1) >= .3 * np.ptp(x); xj, yj = xj[J], yj[J]
    a, b, c = xj.T; dab, dac, dbc = a - b, a - c, b - c; J = np.minimum(np.minimum(abs(dab), abs(dac)), abs(dbc)) > 1e-9
    a, b, c, dab, dac, dbc, yj = a[J], b[J], c[J], dab[J], dac[J], dbc[J], yj[J]; wa, wb, wc = yj[:, 0] / (dab * dac), -yj[:, 1] / (dab * dbc), yj[:, 2] / (dac * dbc)
    c2 = wa + wb + wc; J = np.abs(c2) <= 6
    if J.any():
        c1 = -(wa * (b + c) + wb * (a + c) + wc * (a + b)); c0 = wa * b * c + wb * a * c + wc * a * b
        ok = np.abs(c2[J, None] * x ** 2 + c1[J, None] * x + c0[J, None] - k[:, 1]) < 1.2; best = ok[ok.sum(1).argmax()]
    if best.sum() < max(6, .5 * len(k)): return None
    k = k[best]
    if np.ptp(k[:, 0]) < 60: return None
    i = k[:, 4].astype(int); r = p[i] + k[:, 1:2] * nrm[i]
    return (r, k) if detail else r


def snap_spot(im, cam, reach=8):
    q = cam.project(points3("penalty_spot"))[0]; z = ((points3("penalty_spot")[0] - cam.position) @ cam.rotation.T)[2]
    if not np.isfinite(q).all() or z < .3 or not (40 < q[0] < 1870 and 40 < q[1] < 1040): return None
    if q[0] > 1640 and q[1] < 150: return None
    X = points3("penalty_spot")[0]; c = np.array([X + [.12 * np.cos(t), .12 * np.sin(t), 0] for t in np.linspace(0, 2 * np.pi, 24)]); e = cam.project(c); hw, hh = np.ptp(e, axis=0) / 2
    if hh < 1.5: return flat_spot(im, q, hw, reach)
    x0, y0 = np.round(q - [reach + 3 * hw + 6, reach + 3 * hh + 5]).astype(int); x1, y1 = np.round(q + [reach + 3 * hw + 6, reach + 3 * hh + 5]).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0); g = cv2.GaussianBlur(im.min(2).astype(np.float32), (0, 0), 1)[y0:y1, x0:x1]
    kern = np.ones((max(3, int(2 * hh) | 1), max(3, int(2 * hw) | 1)), np.float32); m = cv2.blur(g, kern.shape[::-1])   # blob of the right size
    yy, xx = np.mgrid[y0:y0 + g.shape[0], x0:x0 + g.shape[1]]; near = (np.abs(xx - q[0]) <= reach) & (np.abs(yy - q[1]) <= reach)
    if not near.any(): return None
    k = np.argmax(np.where(near, m, -1)); cy, cx = np.unravel_index(k, m.shape); bg = np.median(g); mad = 1.48 * np.median(np.abs(g - bg)) + 1
    if m[cy, cx] - bg < max(6, 3 * mad): return None
    yy2, xx2 = np.abs(yy - (cy + y0)) <= 1.6 * hh + 2, np.abs(xx - (cx + x0)) <= 1.6 * hw + 3; loc = yy2 & xx2; half = bg + .5 * (g[loc].max() - bg); w = np.where(loc, np.clip(g - half, 0, None), 0)
    if (w > 0).sum() > 6 * hw * hh * 4 + 60: return None
    gm = grass(im)[y0:y1, x0:x1]; ring = ~(np.abs(xx - (cx + x0)) <= 2 * hw + 4) | ~(np.abs(yy - (cy + y0)) <= 2 * hh + 4)
    if gm[ring].mean() < .75: return None
    return np.array([[(w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()]])


def flat_spot(im, q, hw, reach):
    """The spot seen from pitch level: a pale dash about 2 hw wide and one or two rows high."""
    rx, ry = max(18, reach), 4; x0, y0 = int(q[0] - rx - 3 * hw), int(q[1] - ry - 8); x1, y1 = int(q[0] + rx + 3 * hw) + 1, int(q[1] + ry + 9)
    if x0 < 0 or x1 > 1905 or grass(im)[y0:y1, x0:x1].mean() < .6: return None
    g = im.min(2).astype(np.float32)[y0:y1, x0:x1]; g = g - cv2.blur(g, (1, 11)); v = cv2.GaussianBlur(g, (0, 0), 1); w = int(2 * hw) | 1; m = cv2.blur(v, (w, 1))
    yy, xx = np.mgrid[y0:y1, x0:x1]; near = (np.abs(xx - q[0]) <= rx) & (np.abs(yy - q[1]) <= ry); k = np.argmax(np.where(near, m, -1e9)); cy, cx = np.unravel_index(k, m.shape)
    if m[cy, cx] < 3.5: return None
    row = cv2.blur(v[max(0, cy - 1):cy + 2], (5, 1)).mean(0); half = row[cx - 3:cx + 4].max() / 2; a = b = cx
    while a > 0 and row[a - 1] > half: a -= 1
    while b < len(row) - 1 and row[b + 1] > half: b += 1
    if not .5 * w < b - a + 1 < 2 * w: return None
    col = np.clip(m[cy - 2:cy + 3, (a + b) // 2], 0, None); return np.array([[x0 + (a + b) / 2, y0 + cy + (col @ np.arange(-2, 3)) / col.sum()]])
