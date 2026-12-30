"""Stage 2 of the 2D track: detections guided by a rough 3D path.
rough(): per real frame, the largest set of views (not the in-goal one) whose detections triangulate within TOL px,
then a local quadratic smoother within each side of the strike fills gaps. Late, where only the in-goal camera sees the
ball well (it passes within 1-3 m of it), the ball's apparent size gives the depth. guided(): in every view and frame,
the ball is searched for near the rough path's projection. Views are put on real time with time_maps()."""
import itertools
from detect import *
from pitchcam.camera import triangulate
TOL = 10.0

def robust_point(obs, cams_t):
    for n in range(len(obs), 1, -1):
        best = None
        for sub in itertools.combinations(obs, n):
            try: X, e = triangulate([cams_t[v] for v, _ in sub], np.array([p for _, p in sub]))
            except ValueError: continue
            if e.max() < TOL and (best is None or e.max() < best[1]): best = (X, e.max(), [v for v, _ in sub])
        if best: return best
    return None

def goal_depth_point(cam, px, diam):
    d = 0.22 * cam.focal / diam
    ray = cam.rays(np.atleast_2d(px))[0]
    return cam.position + ray * d / (ray @ cam.rotation[2])

def by_time(det, tm):
    """{t: [(view, k, px)]}"""
    out = {}
    for v, d in det.items():
        for k, p in d.items():
            if k in tm[v]: out.setdefault(tm[v][k], []).append((v, k, p))
    return out

def rough(det, cams, vid, tm, goal_after=50, until=None):
    pts = {}
    bt = by_time(det, tm)
    for t, obs in bt.items():
        o = [(v, p) for v, k, p in obs if v != "goal"]
        ck = {v: cams[v][k] for v, k, p in obs}
        r = robust_point(o, ck) if len(o) >= 2 else None
        if r is not None: pts[t] = r[0]
    for t, obs in bt.items():
        for v, k, p in obs:
            if v == "goal" and t > goal_after and t not in pts:
                dia = blob_diameter(vid.view("goal", k), p, 160)
                if dia and dia > 25: pts[t] = goal_depth_point(cams["goal"][k], p, dia)
    if until is not None: pts = {t: x for t, x in pts.items() if t <= until}
    return smooth(pts)

def smooth(pts, half=4):
    out = {}
    for seg in ((LO, 0), (0, HI)):
        ks = np.array([k for k in pts if seg[0] <= k <= seg[1]])
        if len(ks) < 3: continue
        P = np.array([pts[k] for k in ks])
        for k in range(seg[0], seg[1] + 1):
            w = np.exp(-0.5 * ((ks - k) / half) ** 2)
            if w.sum() < 0.3: continue
            A = np.column_stack([np.ones(len(ks)), ks - k, (ks - k) ** 2]) * np.sqrt(w)[:, None]
            out[k] = np.linalg.lstsq(A, P * np.sqrt(w)[:, None], rcond=None)[0][0]
    return out

def at(path, t):
    ks = np.array(sorted(path)); P = np.array([path[k] for k in ks])
    if t < ks[0] or t > ks[-1]: return None
    return np.array([np.interp(t, ks, P[:, i]) for i in range(3)])

def guided(path, cams, vid, tm, gate_m=0.5):
    det = {}
    for v in VIEWS:
        det[v] = {}
        for k in sorted(cams[v]):
            if k not in tm[v]: continue
            X = at(path, tm[v][k])
            if X is None: continue
            c = cams[v][k]; q = c.project(X)[0]
            if not np.all(np.isfinite(q)): continue
            size = ball_px(c, X); g = max(8, gate_m * size / 0.22)
            if not (-size < q[0] < SIZE[0] + size and -size < q[1] < SIZE[1] + size): continue
            r = find(vid.view(v, k), q, g, size)
            if r is not None and r[1] > 0.08: det[v][k] = r[0]
    return det
