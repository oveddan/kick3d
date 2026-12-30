"""Camera check (Pulisic): is each solved camera right SIDEWAYS (picture x) on the ground near his feet?
Measures the painted lines, corners and penalty spot against their projections. Fits no camera, changes no input.
    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/camcheck/camcheck.py
Sign everywhere: projection minus paint, so + means the camera draws things too far right.
"""
import json, sys
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "experiments/ball/ball_track"), str(ROOT / "experiments/body/baseline/sam3d")]
import importlib.util
_s = importlib.util.spec_from_file_location("sam3d_common", ROOT / "experiments/body/baseline/sam3d/common.py")
S3 = importlib.util.module_from_spec(_s); _s.loader.exec_module(S3)      # experiments/ball/ball_track/ has its own common.py
import paintcheck as pc
from pitchcam.camera import Camera, triangulate
from pitchcam.template import soccer_penalty_area

CONTACT = {"live": 273, "side": 3206, "front": 2664}
OFFSETS = [-30, -26, -20, 0]
MAIN = [-30, -26, -20]
SIZE = (1920, 1080)
T = soccer_penalty_area()
HALF = 0.06                      # half a painted line, metres
REACH, STEP, CONTRAST = 12, 3, 14
POSTS = ("post_left", "post_right", "crossbar")
FLOOR = json.loads((ROOT / "experiments/body/bodyfit/floor/results.json").read_text())


def proj(cam, P):
    q = [S3.project(cam, p) for p in np.atleast_2d(P)]
    return np.array([[np.nan, np.nan] if x is None else x for x in q])


def inside(q, m=20):
    return np.isfinite(q).all(-1) & (q[..., 0] > m) & (q[..., 1] > m) & (q[..., 0] < SIZE[0] - m) & (q[..., 1] < SIZE[1] - m)


def sample(grey, pts):
    pts = np.asarray(pts, np.float32)
    return cv2.remap(grey, pts[None, :, 0], pts[None, :, 1], cv2.INTER_LINEAR)[0].astype(float)


def ridge(grey, p, n, width, reach=REACH):
    """Signed distance from p, along unit normal n, to the middle of the bright band's two half-height edges; None if none."""
    lim = reach + width / 2 + 8
    t = np.arange(-lim, lim + 0.01, 0.25)
    v = sample(grey, p + t[:, None] * n)
    ok = np.abs(t) <= reach + width / 2
    k = int(np.argmax(np.where(ok, v, -1)))
    base = max(v[:k + 1].min(), v[k:].min())
    if v[k] - base < CONTRAST:
        return None
    h = (v[k] + base) / 2
    lo = hi = k
    while lo > 0 and v[lo] > h: lo -= 1
    while hi < len(v) - 1 and v[hi] > h: hi += 1
    if v[lo] > h or v[hi] > h:
        return None
    a = t[lo] + 0.25 * (h - v[lo]) / (v[lo + 1] - v[lo])
    b = t[hi] - 0.25 * (h - v[hi]) / (v[hi - 1] - v[hi])
    w = b - a
    if not (0.5 * width <= w <= 1.6 * width + 4) or abs(a + b) / 2 > reach:
        return None
    return (a + b) / 2


def trim(s, d, tol=1.2):
    """Keep samples that agree with one gently bowed curve (players, shadows and netting drop out). Deterministic."""
    s = (s - s.mean()) / max(np.ptp(s) / 2, 1e-9)
    rng = np.random.default_rng(0); best = np.zeros(len(s), bool)
    for _ in range(400):
        i = rng.choice(len(s), 2, replace=False)
        if abs(s[i[0]] - s[i[1]]) < 0.4: continue
        c = np.polyfit(s[i], d[i], 1)
        ok = np.abs(np.polyval(c, s) - d) < tol
        if ok.sum() > best.sum(): best = ok
    return best


def measure_curve(cam, grey, P, across):
    """P: (N,3) dense centre line in metres; across: (N,3) unit vectors in metres giving the paint's width direction."""
    q = proj(cam, P); keep = inside(q)
    if keep.sum() < 3: return None
    P, across, q = P[keep], across[keep], q[keep]
    if np.linalg.norm(q[-1] - q[0]) < 15: return None
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    g = np.arange(2, arc[-1] - 2, STEP)
    if len(g) < 6: g = np.linspace(2, arc[-1] - 2, 8)
    idx = np.clip(np.searchsorted(arc, g), 1, len(q) - 2)
    out = []
    for i in np.unique(idx):
        tan = q[i + 1] - q[i - 1]; tan /= np.linalg.norm(tan)
        n = np.array([-tan[1], tan[0]])
        if n[0] < 0: n = -n
        e = proj(cam, [P[i] - HALF * across[i], P[i] + HALF * across[i]])
        width = abs((e[1] - e[0]) @ n)
        d = ridge(grey, q[i], n, width)
        if d is not None: out.append((*q[i], *n, -d, arc[i], *P[i]))       # -d = projection minus paint, along n
    out = np.array(out)
    if len(out) < 6: return None
    ok = trim(out[:, 5], out[:, 4])
    found = len(out) / len(np.unique(idx))
    out = out[ok]
    if len(out) < 6 or found * ok.mean() < 0.25: return None
    return out[:, [0, 1, 2, 3, 4, 6, 7, 8]]      # px x, y, normal x, y, offset, metres x, y, z


def curves():
    c = {}
    for n, (a, b) in T.lines.items():
        a, b = np.array(a, float), np.array(b, float)
        P = a + np.linspace(0, 1, 1500)[:, None] * (b - a)
        u = (b - a) / np.linalg.norm(b - a)
        w = np.array([0, 1, 0]) if n.startswith("post") else np.array([0, 0, 1]) if n == "crossbar" else np.cross([0, 0, 1], u)
        c[n] = (P, np.tile(w, (len(P), 1)))
    A = T.curves["arc"]; s = np.linspace(0, len(A) - 1, 1500)
    A = np.column_stack([np.interp(s, np.arange(len(A)), A[:, k]) for k in range(3)])
    r = A - np.array(T.landmarks["penalty_spot"]); c["arc"] = (A, r / np.linalg.norm(r, axis=1)[:, None])
    return c


CORNERS = [("six_front", "six_right"), ("six_front", "six_left"), ("box_front", "box_right"), ("box_front", "box_left"),
           ("goal_line", "six_right"), ("goal_line", "six_left"), ("goal_line", "box_right")]


def corner_shift(cam, M, a, b, reach=200, close=90):
    """Two-way offset of the corner where two measured lines meet, from the pieces of both within `reach` px of it."""
    A, B = (np.array(T.lines[n], float) for n in (a, b))
    c = np.array([A[0][0], B[0][1], 0.0]); q = proj(cam, [c])[0]
    N, d = [], []
    for n in (a, b):
        if n not in M: return None
        m = M[n]; r = np.linalg.norm(m[:, :2] - q, axis=1); k = (r < reach) & (r > 12)      # right at the corner the two bands merge
        if k.sum() < 6 or r.min() > close: return None
        N.append(np.median(m[k, 2:4], 0)); fit = np.polyfit(r[k], m[k, 4], 1) if np.ptp(r[k]) > 25 else [np.median(m[k, 4])]; d.append(np.polyval(fit, 0))
    if abs(np.linalg.det(N)) < 0.15: return None
    return q, np.linalg.solve(N, d)


def nudged(cam, t):
    """The camera with a small error t = zoom, three turns, three moves (m), lens bend."""
    c = dict(cam); c["focal"] = cam["focal"] * (1 + t[0])
    c["rotation"] = cv2.Rodrigues(np.array(t[1:4], float))[0] @ np.array(cam["rotation"])
    c["position"] = np.array(cam["position"]) + t[4:7]; c["k1"] = cam["k1"] + t[7]
    return c


def ankles(views, v, o):
    """His ankle points (metres) at offset o, for the view v being checked. Run-up: the floor test's points built from the other two angles.
    Offset 0 has no three-angle case: triangulate the blind hand marks of the angles that have them (live and front)."""
    if o in MAIN:
        return [c["point_m"] for c in FLOOR["cases"] if c["moment"] == o and c["joint"].endswith("ankle") and c["held_out"] == v]
    marks = {m["view"]: m["blind"]["marks"] for m in (json.loads(p.read_text()) for p in sorted((ROOT / "handmarks/marks").glob("*.json"))) if m["offset"] == o}
    out = []
    for j in ("left_ankle", "right_ankle"):
        use = [u for u in CONTACT if u in marks and marks[u][j]["status"] == "placed"]
        if len(use) < 2: continue
        C = [Camera(c["focal"], np.array(c["rotation"]), np.array(c["position"]), SIZE, c["k1"], c["k2"]) for c in (views[u][str(o)]["camera"] for u in use)]
        out.append(triangulate(C, np.array([[marks[u][j]["x"], marks[u][j]["y"]] for u in use]))[0])
    assert out
    return out


def camera_error(cam, M, spot, foot3, skip=None, noise=1.0):
    """Which small camera error best explains every measured offset, and how far sideways it puts his feet, with 1 sd.
    The last value returned is the same fitted error evaluated 0.10 m above foot3 (about ankle height).
    Only an error estimate: no camera is changed or saved. Each feature counts as ONE measurement good to `noise` px; camera place may be wrong by 1 m, lens bend by 30%."""
    step = np.array([1e-4, *[1e-5] * 3, *[1e-2] * 3, 1e-2 * abs(cam["k1"])])
    prior = np.array([0.02, *[0.02] * 3, *[1.0] * 3, 0.3 * abs(cam["k1"])])
    def J(P): return np.stack([(proj(nudged(cam, e), P) - proj(nudged(cam, -e), P)) / (2 * step[k]) for k, e in enumerate(np.diag(step))], -1)
    A, y = [np.diag(noise / prior)], [np.zeros(8)]; count = 0
    for n, m in M.items():
        if n == skip: continue
        m = m[:: max(1, len(m) // 40)]
        A.append(np.einsum("ij,ijk->ik", m[:, 2:4], J(m[:, 5:8])) / np.sqrt(len(m))); y.append(m[:, 4] / np.sqrt(len(m))); count += 2
    if spot is not None and skip != "penalty_spot":
        A.append(J([T.landmarks["penalty_spot"]])[0]); y.append(spot); count += 2
    A, y = np.vstack(A), np.concatenate(y)
    g = J([foot3])[0][0] * prior; N = np.linalg.inv((A * prior).T @ (A * prior))
    x = N @ (A * prior).T @ y
    left = float(np.sqrt(np.sum((y - A * prior @ x) ** 2) / max(count / 2 - 4, 1)))        # px left over per feature after the best camera error
    up = J([foot3 + np.array([0, 0, 0.10])])[0][0] * prior
    return float(g @ x), float(noise * np.sqrt(g @ N @ g)), left, float(up @ x)


def weights(cams, X):
    """Change in 'predicted minus mark' in each angle for 1 px of sideways camera error in each angle (same triangulation idea
    as the floor test: point from the other two angles)."""
    C = {v: Camera(c["focal"], np.array(c["rotation"]), np.array(c["position"]), SIZE, c["k1"], c["k2"]) for v, c in cams.items()}
    out = {}
    for t in C:
        o = [v for v in C if v != t]; px = np.array([C[v].project(X)[0] for v in o]); out[t] = {t: 1.0}
        for i, v in enumerate(o):
            q = px.copy(); q[i, 0] -= 1.0                 # that camera draws 1 px too far right, so a true mark sits 1 px left of its drawing
            out[t][v] = float((C[t].project(triangulate([C[a] for a in o], q)[0]) - C[t].project(X))[0, 0])
    return out


def self_test():
    """Made-up pictures: line drawn at a known place, blurred, with noise; detector must give the offset back."""
    rng = np.random.default_rng(1); rows = []
    S = 8
    for ang in (90, 60, 20):
        for width in (3.0, 15.0):
            for true in (-8.3, -2.5, 0.0, 2.9, 6.4):
                n = np.array([np.sin(np.radians(ang)), -np.cos(np.radians(ang))]); c = np.array([100.0, 100.0])
                yy, xx = np.mgrid[0:200 * S, 0:200 * S]; x = (xx + .5) / S - .5; y = (yy + .5) / S - .5
                d = (x - c[0]) * n[0] + (y - c[1]) * n[1] - true
                im = (90 + 110 * (np.abs(d) < width / 2)).astype(np.float32).reshape(200, S, 200, S).mean((1, 3))
                im = np.clip(cv2.GaussianBlur(im, (0, 0), 1.0) + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8)
                tan = np.array([-n[1], n[0]])
                got = [ridge(im, c + s * tan, n, width) for s in range(-40, 41, 3)]
                got = [g for g in got if g is not None]
                rows.append(dict(angle=ang, width=width, true=true, got=round(float(np.median(got)), 3), n=len(got)))
    # whole-line and corner path, through a real camera: paint drawn from a camera turned by a known amount
    cam = dict(S3.load_views()["front"]["-26"]["camera"]); turn = lambda px: np.array([[1, 0, px / cam["focal"]], [0, 1, 0], [-px / cam["focal"], 0, 1]])
    cam["rotation"] = (turn(300) @ np.array(cam["rotation"])).tolist()      # turned so the six-yard corner is well inside the picture
    truth = dict(cam)
    truth["rotation"] = (turn(3) @ np.array(cam["rotation"])).tolist()    # paint 3 px to the right
    im = np.full((1080, 1920), 90, np.uint8)
    for nme in ("six_front", "six_right", "box_front"):
        P, w = curves()[nme]; ext = np.array([0, HALF, 0]) if nme != "six_right" else np.array([HALF, 0, 0])
        a0, b0 = P[0] - ext, P[-1] + ext
        L = a0 + np.linspace(0, 1, 400)[:, None] * (b0 - a0)
        poly = proj(truth, np.vstack([L - HALF * w[0], L[::-1] + HALF * w[0]]))
        cv2.fillPoly(im, [np.round((poly) * 16).astype(np.int32)], 200, cv2.LINE_AA, 4)
    im = cv2.GaussianBlur(im, (0, 0), 1.0)
    m = {n: measure_curve(cam, im, *curves()[n]) for n in ("six_right", "six_front")}; e = corner_shift(cam, m, "six_front", "six_right")[1]; m = m["six_right"]
    via = dict(true_px=-3.0, six_right_px=round(float(np.median(m[:, 4] / m[:, 2])), 2), corner_px=round(float(e[0]), 2))
    err = max(abs(r["true"] - r["got"]) for r in rows)
    assert err < 0.15 and abs(via["six_right_px"] + 3) < 0.4 and abs(via["corner_px"] + 3) < 0.4, (err, via)
    return dict(worst_error_px=round(err, 3), cases=rows, through_front_camera=via)


def main():
    res = dict(clip="Pulisic bicycle kick", sign="projection minus paint; + = camera draws too far right",
               note_sideways="For lines, sideways_px and sideways_near_px are sideways-equivalent: the sideways shift that would explain the across-line offset if there were no up-down error. Corners and the spot are measured two ways.",
               self_test=self_test(), views={})
    views = S3.load_views(); cap = cv2.VideoCapture(str(ROOT / "video/pulisic-bicycle-kick.mp4"))
    for v in CONTACT:
        rec = json.loads((ROOT / f"experiments/ball/ball_track/perframe/{v}.json").read_text())["frames"]
        res["views"][v] = {}
        for o in OFFSETS:
            cam = views[v][str(o)]["camera"]
            cap.set(cv2.CAP_PROP_POS_FRAMES, CONTACT[v] + o); ok, im = cap.read(); assert ok
            grey = im.min(axis=2)
            pts = ankles(views, v, o)
            foot = proj(cam, [np.r_[np.mean(pts, 0)[:2], 0]])[0]
            near = {k: rec[str(k)]["paint"]["per_line"] for k in range(o - 4, o + 5) if str(k) in rec}
            M, F = {}, {}
            for n, (P, w) in curves().items():
                m = measure_curve(cam, grey, P, w)
                if m is None: continue
                M[n] = m
                dist = np.linalg.norm(m[:, :2] - foot, axis=1)
                st = np.nonzero(np.abs(m[:, 2]) >= 0.5)[0]                      # only pieces steep enough to check sideways
                i = st[np.argsort(dist[st])][: max(6, len(st) // 4)]            # the quarter of those nearest him
                nx = float(np.median(m[:, 2]))
                f = dict(kind="post" if n in POSTS else "ground line", samples=len(m), nearest_px=round(float(dist.min())), sideways_share=round(abs(nx), 2),
                         across_px=round(float(np.median(m[:, 4])), 2), used_in_frames_within_4=f"{sum(n in p for p in near.values())}/{len(near)}")
                if len(st) >= 6:
                    f.update(steep_samples=len(st), steep_nearest_px=round(float(dist[st].min())), sideways_px=round(float(np.median(m[st, 4] / m[st, 2])), 2), sideways_near_px=round(float(np.median(m[i, 4] / m[i, 2])), 2))
                F[n] = f
            for a, b in CORNERS:
                r = corner_shift(cam, M, a, b)
                if r is not None:
                    F[f"corner {a}+{b}"] = dict(kind="corner", nearest_px=round(float(np.linalg.norm(r[0] - foot))), sideways_share=1.0, sideways_px=round(float(r[1][0]), 2),
                                                updown_px=round(float(r[1][1]), 2), used_in_frames_within_4="its two lines, see above")
            C = Camera(cam["focal"], np.array(cam["rotation"]), np.array(cam["position"]), SIZE, cam["k1"], cam["k2"])
            s = pc.spot_near(C, grey, REACH); sp = proj(cam, [T.landmarks["penalty_spot"]])[0]
            if s is not None:
                F["penalty_spot"] = dict(kind="spot", nearest_px=round(float(np.linalg.norm(sp - foot))), sideways_share=1.0, sideways_px=round(float(sp[0] - s[0]), 2),
                                         updown_px=round(float(sp[1] - s[1]), 2), paint=np.round(s, 2).tolist(),
                                         used_in_frames_within_4=f"{sum('penalty_spot' in p for p in near.values())}/{len(near)}")
            sr = None if s is None else sp - s
            foot3 = np.r_[np.mean(pts, 0)[:2], 0]
            px, sd, left, high = camera_error(cam, M, sr, foot3)
            jk = {k: camera_error(cam, M, sr, foot3, k)[0] for k in [*M, *(["penalty_spot"] if sr is not None else [])]}
            own = camera_error(cam, M, sr, foot3, noise=max(left, 0.5))
            est = dict(sideways_px=round(px, 2), sd_px=round(sd, 2), leftover_px=round(left, 2), at_10cm_px=round(high, 2), at_10cm_minus_ground_px=round(high - px, 2), with_own_noise=[round(own[0], 2), round(own[1], 2)], leave_one_out=[round(min(jk.values()), 2), round(max(jk.values()), 2)], most_influential=max(jk, key=lambda k: abs(jk[k] - px)))
            res["views"][v][str(o)] = dict(foot_px=np.round(foot, 1).tolist(), features=F, estimate=est)
            if o == -26:                                    # known error put in: camera turned so it draws 2.5 px too far right
                bad = nudged(cam, [0, 0, 2.5 / cam["focal"], 0, 0, 0, 0, 0]); Mb = {n: measure_curve(bad, grey, P, w) for n, (P, w) in curves().items()}
                got = camera_error(bad, {n: m for n, m in Mb.items() if m is not None}, None if s is None else proj(bad, [T.landmarks["penalty_spot"]])[0] - s, foot3)[0] - px
                moved = float((proj(bad, [foot3]) - proj(cam, [foot3]))[0, 0])
                res["views"][v][str(o)]["known_error_test"] = dict(put_in_px=round(moved, 2), found_px=round(got, 2))
                picture(v, im, cam, M, F, foot)
    summarise(res, views)
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    return res


def paint_floor_test(res, views):
    """The floor test done on paint instead of feet: a painted point measured in two pictures, triangulated, predicted into the
    third, compared with where it was measured there. Does not use where the pitch model says the point is."""
    marks = {"penalty_spot": np.array(T.landmarks["penalty_spot"])}
    for k, y in (("corner six_front+six_right", "six_right"), ("corner six_front+six_left", "six_left")):
        marks[k] = np.array([T.lines["six_front"][0][0], T.lines[y][0][1], 0.0])
    out = []
    for name, X in marks.items():
        for o in OFFSETS:
            F = {v: res["views"][v][str(o)]["features"].get(name) for v in CONTACT}
            if not all(F.values()): continue
            C = {}; px = {}
            for v in CONTACT:
                c = views[v][str(o)]["camera"]
                C[v] = Camera(c["focal"], np.array(c["rotation"]), np.array(c["position"]), SIZE, c["k1"], c["k2"])
                px[v] = C[v].project(X)[0] - [F[v]["sideways_px"], F[v]["updown_px"]]
            row = dict(point=name, offset=o)
            for t in CONTACT:
                a = [v for v in CONTACT if v != t]
                row[t] = round(float((C[t].project(triangulate([C[v] for v in a], np.array([px[v] for v in a]))[0])[0] - px[t])[0]), 2)
            out.append(row)
    return out


def summarise(res, views):
    res["paint_floor_test_sideways_px"] = paint_floor_test(res, views)
    pts = [c["point_m"] for c in FLOOR["cases"] if c["joint"].endswith("ankle")]
    W = weights({v: views[v]["-26"]["camera"] for v in CONTACT}, np.mean(pts, 0))
    seen = {v: float(np.mean([c["dx_px"] for c in FLOOR["cases"] if c["held_out"] == v and c["joint"].endswith("ankle")])) for v in CONTACT}
    e = {v: float(np.mean([res["views"][v][str(o)]["estimate"]["sideways_px"] for o in MAIN])) for v in CONTACT}
    sd = {v: float(np.mean([res["views"][v][str(o)]["estimate"]["sd_px"] for o in MAIN])) for v in CONTACT}     # same paint each time: no averaging down
    est = lambda v, f: float(np.mean([f(res["views"][v][str(o)]["estimate"]) for o in MAIN]))
    es = {v: est(v, lambda x: x["with_own_noise"][0]) for v in CONTACT}
    ss = {v: est(v, lambda x: x["with_own_noise"][1]) for v in CONTACT}       # noise = leftover misfit (at least 0.5 px)
    big = {v: max(sd[v], ss[v]) for v in CONTACT}
    spread = lambda v, s: round(float(np.sqrt(sum((W[v][k] * s[k]) ** 2 for k in e))), 2)
    res["summary"] = {v: dict(camera_sideways_px=round(e[v], 2), sd_px=round(sd[v], 2), camera_sideways_scaled_noise_px=round(es[v], 2), sd_scaled_noise_px=round(ss[v], 2),
                              needed_alone_px=round(seen[v], 2), needed_minus_found_in_sd=round((seen[v] - e[v]) / sd[v], 1),
                              needed_minus_found_in_larger_sd=round((seen[v] - e[v]) / big[v], 1),
                              at_10cm_minus_ground_px=round(est(v, lambda x: x["at_10cm_minus_ground_px"]), 2), weights={k: round(x, 2) for k, x in W[v].items()},
                              discrepancy_the_three_camera_errors_would_cause_px=round(sum(W[v][k] * e[k] for k in e), 2),
                              its_sd_px=spread(v, sd), its_sd_larger_px=spread(v, big)) for v in CONTACT}


def picture(v, im, cam, M, F, foot):
    im = im.copy(); Z = 2
    w, h = 960, 540
    x0 = int(np.clip(foot[0] - w / 2, 0, SIZE[0] - w)); y0 = int(np.clip(foot[1] - h * 0.6, 0, SIZE[1] - h))
    c = cv2.resize(im[y0:y0 + h, x0:x0 + w], None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
    to = lambda q: ((np.asarray(q) - [x0, y0] + 0.5) * Z - 0.5)
    for n, (P, _) in curves().items():
        q = proj(cam, P); q = to(q[inside(q, 0)])
        if len(q) > 1: cv2.polylines(c, [np.round(q * 16).astype(np.int32)], False, (0, 220, 255), 1, cv2.LINE_AA, 4)
    dots = [m[::4, :2] - m[::4, 4:5] * m[::4, 2:4] for m in M.values()] + [np.array([f["paint"]]) for f in F.values() if "paint" in f]
    for p in np.vstack(dots):
        a = to(p)
        if 0 <= a[0] < w * Z and 0 <= a[1] < h * Z: cv2.circle(c, tuple(int(k) for k in np.round(a * 16)), 40, (255, 0, 255), -1, cv2.LINE_AA, 4)
    cv2.putText(c, f"Pulisic, {v}, offset -26: yellow = projected paint, magenta = measured paint", (16, 34), 0, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(c, f"Pulisic, {v}, offset -26: yellow = projected paint, magenta = measured paint", (16, 34), 0, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(HERE / f"paint_{v}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    r = main()
    print({k: x for k, x in r["self_test"].items() if k != "cases"})
    for v, d in r["views"].items():
        for o, x in d.items():
            print("\n", v, o, "foot", x["foot_px"])
            for n, f in x["features"].items():
                print(f"  {n:24s} near {f['nearest_px']:5d}  share {f['sideways_share']:.2f}  across {f.get('across_px', '')!s:6s} sideways {f.get('sideways_px', '-')!s:6s} updown {f.get('updown_px', '')!s:6s} steep {f.get('steep_nearest_px', '')!s:5s} used {f['used_in_frames_within_4']}")
            print("  ESTIMATE", x["estimate"])
            if "known_error_test" in x: print("  KNOWN ERROR", x["known_error_test"])
    for x in r["paint_floor_test_sideways_px"]: print(x)
    print(json.dumps(r["summary"]))
