"""Turn PnLCalib's keypoints and line ends into named template points, and those into cameras. The calibration code of PnLCalib itself is not used."""
import json
import cv2, numpy as np
from assign import C0, S, T, Camera, by_names, note, polish, resolve, sane, score
from shots import HERE

KP = [[0,0],[52.5,0],[105,0],[0,13.84],[16.5,13.84],[88.5,13.84],[105,13.84],[0,24.84],[5.5,24.84],[99.5,24.84],[105,24.84],[0,30.34],[0,30.34],[105,30.34],[105,30.34],
      [0,37.66],[0,37.66],[105,37.66],[105,37.66],[0,43.16],[5.5,43.16],[99.5,43.16],[105,43.16],[0,54.16],[16.5,54.16],[88.5,54.16],[105,54.16],[0,68],[52.5,68],[105,68],
      [16.5,26.68],[52.5,24.85],[88.5,26.68],[16.5,41.31],[52.5,43.15],[88.5,41.31],[19.99,32.29],[43.68,31.53],[61.31,31.53],[85,32.29],[19.99,35.7],[43.68,36.46],[61.31,36.46],
      [85,35.7],[11,34],[16.5,34],[20.15,34],[46.03,27.53],[58.97,27.53],[43.35,34],[52.5,34],[61.5,34],[46.03,40.47],[58.97,40.47],[84.85,34],[88.5,34],[94,34]]
HIGH = {12, 15, 16, 19}
LN = {1: "box_right", 2: "box_front", 3: "box_left", 4: "R:box_left", 5: "R:box_front", 6: "R:box_right", 7: "crossbar", 8: "post_right", 9: "post_left", 10: "R:crossbar", 11: "R:post_right", 12: "R:post_left",
      13: "halfway", 14: "touch_right", 15: "goal_line", 16: "R:goal_line", 17: "touch_left", 18: "six_right", 19: "six_front", 20: "six_left", 21: "R:six_left", 22: "R:six_front", 23: "R:six_right"}
# our y = 34 - theirs, so their "top" (y = 0) side is our left (+y); the far goal is the same goal turned by half a turn


def _centre(v, table):
    for a, b in table:
        if abs(abs(v) - a) < .02: return np.sign(v) * b if v else b
    return v


def world(k):
    x, y = KP[k - 1]; y = 34 - y; right = x > 52.6
    if right: x, y = 105 - x, -y
    x = _centre(x, ((0, .06), (5.5, 5.44), (16.5, 16.44))); y = _centre(y, ((34, 33.94), (20.16, 20.10), (9.16, 9.10), (3.66, 3.72))); return np.array([x, y, 2.5 if k in HIGH else 0.0]), right


def named(rec, side, thr):
    """{line: points} and point list for one end of the pitch ('L', or 'R' turned round)."""
    pts, feats = [], {}
    for k, (u, v, p) in rec["kp"].items():
        k = int(k)
        if p < thr: continue
        X, right = world(k)
        if right != (side == "R") and abs(X[0] - 52.5) > .1: continue
        if abs(X[0] - 52.5) < .1 and side == "R": X = X * [1, -1, 1]
        pts.append((X, (u, v), p))
        for n, (a, b) in T.lines.items():
            if n.startswith("far"): continue
            a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a); t = (X - a) @ d
            if np.linalg.norm(X - a - t * d) < .05 and -.05 < t < np.linalg.norm(b - a) + .05: feats.setdefault(n, []).append((u, v))
        if k in (37, 41, 47, 31, 34, 40, 44, 55, 33, 36): feats.setdefault("arc", []).append((u, v))
        if k in (45, 57): feats["penalty_spot"] = [(u, v)]
    for i, (x1, y1, p1, x2, y2, p2) in rec["lines"].items():
        n = LN[int(i)]
        if min(p1, p2) < thr or np.hypot(x1 - x2, y1 - y2) < 25: continue
        if n.startswith("R:") != (side == "R") and n not in ("halfway", "touch_left", "touch_right"): continue
        n = n.removeprefix("R:")
        if side == "R" and n.startswith("touch"): n = "touch_right" if n == "touch_left" else "touch_left"
        feats.setdefault(n, []).extend([(x1, y1), (x2, y2)])
    return pts, {n: np.array(p, float) for n, p in feats.items() if len(p) >= 2 or n == "penalty_spot"}


def starts(rec, seed=0):
    """[(agreement, solved Camera, feats, PnP Camera)] from the network's answers. The PnP camera has not been through resolve (the least-squares solver)."""
    rng = np.random.default_rng(seed); out = []
    for side in "LR":
        for thr in (.15, .3, .5):
            pts, feats = named(rec, side, thr); X = [p[0] for p in pts]; U = [p[1] for p in pts]
            ln = {n: p for n, p in feats.items() if n in T.lines and len(p) >= 2 and np.ptp(p, axis=0).max() > 25}
            if len(ln) >= 2:
                w, q = S._corners(ln, S.LINES_ONLY)
                for a, b in zip(w, q):
                    if np.abs(b - C0).max() < 4000: X.append(a); U.append(b)
            X, U = np.array(X, float).reshape(-1, 3), np.array(U, float).reshape(-1, 2)
            if len(X) < 4 or len(feats) < 3: continue
            C = []
            subs = [np.arange(len(X))] + [rng.choice(len(X), min(len(X), 5), replace=False) for _ in range(25)]
            for f in np.geomspace(700, 22000, 22):
                K = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1]])
                for s in subs:
                    try: ok, rv, tv, _ = cv2.solvePnPGeneric(X[s], U[s], K, None, flags=cv2.SOLVEPNP_SQPNP)
                    except cv2.error as x: note("solvePnP", x); continue
                    for r, t in zip(rv, tv) if ok else ():
                        R = cv2.Rodrigues(r)[0]; cam = Camera(float(f), R, (-R.T @ t).ravel(), (1920, 1080), 0.0)
                        if not sane(cam): continue
                        e = np.linalg.norm(np.nan_to_num(cam.project(X) - U, nan=1e4), axis=1); C.append((np.minimum(e, 60).mean(), cam))
            C.sort(key=lambda c: c[0])
            for e, cam in C[:8]:
                n = resolve(feats, cam, .03 if len(feats) >= 6 else 0.0)
                if not sane(n): continue
                r = np.array(list(S.per_feature(n, feats).values())); out.append((float(np.clip(1 - np.minimum(r, 20) / 20, 0, 1).sum()), n, feats, cam))
    return sorted(out, key=lambda a: -a[0])


def solve(ev, rec):
    """(PnP camera, the same start after the solver, final result). Which start is kept is chosen by the solved camera's agreement."""
    st = starts(rec)
    if not st: return None, None, None
    A = []
    for _, c, _, _ in st[:24]: A += [c] + by_names(ev, c, (30, 12)) + by_names(ev, c, (12, 8))
    return st[0][3], st[0][1], polish(ev, A)


REC = json.loads((HERE / "work/learned.json").read_text())
