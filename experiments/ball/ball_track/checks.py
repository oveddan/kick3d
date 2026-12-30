"""Checks of experiments/ball/ball_track/ball.json against the video, and the contact sheet experiments/ball/ball_track/ball_on_frames.jpg.
- reprojection: the fitted path projected into every view and frame vs the detections (px), per view and time band;
- ground: ball centre >= 0.11 m everywhere;
- goal line: where and when the ball crosses x = 0 (between the posts, under the bar, which side);
- net: when the netting behind the far post starts to move in the front view (pixel change in a patch of net
  away from the ball), vs the fitted net contact.
Writes experiments/ball/ball_track/checks.json. Usage: uv run -q python experiments/ball/ball_track/checks.py"""
import json, sys
from common import *
KEYS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [-112, -100, -80, -60, -40, -20, -6, 0, 6, 16, 30, 45, 54, 57, 62, 75, 90]
SHEET = sys.argv[2] if len(sys.argv) > 2 else str(BALL / "ball_on_frames.jpg")

B = json.load(open(BALL / "ball.json")); FR = {f["offset"]: f for f in B["frames"]}
cams = load_cams(); tm = time_maps(); vid = Video()
det = {v: {int(k): np.array(p) for k, p in d.items()} for v, d in json.load(open(BALL / "detections.json"))["det"].items()}
rep = json.load(open(BALL / "fit_report_joint.json"))
OFF = B.get("time_offsets_frames", rep["time_offsets_frames"]); GS = B.get("goal_clock_scale", rep["goal_clock_scale"])
TS = np.array(sorted(FR)); XYZ = np.array([FR[t]["xyz"] for t in TS])


def pos(t):
    return np.array([np.interp(t, TS, XYZ[:, i]) for i in range(3)])


def real_t(v, k):
    u = tm[v][k]
    if v == "live": return float(u)
    if v == "goal": return (GS[0] if u >= 0 else GS[1]) * u + OFF["goal"]
    return u + OFF[v]


def reprojection():
    out = {}
    bands = [(-114, -90), (-89, -46), (-45, -1), (0, 20), (21, 50), (51, 62), (63, 95)]
    for v in VIEWS:
        e = []
        for k, p in det[v].items():
            if k not in tm[v] or k not in cams[v]: continue
            t = real_t(v, k)
            if not TS[0] <= t <= TS[-1]: continue
            q = cams[v][k].project(pos(t))[0]; e.append((t, float(np.linalg.norm(q - p))))
        e = np.array(e)
        row = {}
        for a, b in bands:
            m = (e[:, 0] >= a) & (e[:, 0] <= b)
            if m.sum(): row[f"{a}..{b}"] = dict(n=int(m.sum()), median_px=round(float(np.median(e[m, 1])), 1), p90_px=round(float(np.percentile(e[m, 1], 90)), 1))
        out[v] = row
    return out


def goal_line():
    t = np.arange(40, 70, 0.01); X = np.array([pos(s) for s in t]); i = int(np.argmax(X[:, 0] <= 0))
    j = int(np.argmax(X[:, 0] <= -0.11))
    x = X[i]
    return dict(offset_centre_on_line=round(float(t[i]), 2), offset_whole_ball_over=round(float(t[j]), 2), y=round(float(x[1]), 3), z=round(float(x[2]), 3),
                between_posts=bool(abs(x[1]) + 0.11 < 3.66), under_bar=bool(x[2] + 0.11 < 2.44), side="+y (far post from the kicker)" if x[1] > 0 else "-y (near post)",
                distance_inside_post_m=round(float(3.66 - abs(x[1]) - 0.11), 3))


def net_motion():
    """Mean absolute frame difference in a patch of netting behind the far post (front view), the ball masked out."""
    rows = []
    for k in range(48, 96):
        if k not in cams["front"] or k - 1 not in cams["front"]: continue
        c = cams["front"][k]
        # patch: side/back netting region near the far post, around (-1.5, 3.9, 1.6) .. away from the ball's line of sight
        ctr = c.project(np.array([-1.2, 3.66, 1.9]))[0]; half = int(0.35 * c.focal / c.depth(np.array([[-1.2, 3.66, 1.9]]))[0])
        x, y = int(ctr[0]), int(ctr[1])
        a = cv2.cvtColor(vid.view("front", k - 1), cv2.COLOR_BGR2GRAY).astype(np.float32)
        b = cv2.cvtColor(vid.view("front", k), cv2.COLOR_BGR2GRAY).astype(np.float32)
        # compensate camera motion: warp the previous frame with the two cameras (pure rotation + zoom)
        from pitchcam.ptz import transfer
        ys, xs = np.mgrid[max(0, y - half):min(1080, y + half), max(0, x - half):min(1920, x + half)]
        pts = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
        src = transfer(c, cams["front"][k - 1], pts).astype(np.float32)
        prev = cv2.remap(a, src[:, 0].reshape(xs.shape), src[:, 1].reshape(xs.shape), cv2.INTER_LINEAR)
        cur = b[ys, xs]
        bq = c.project(pos(tm["front"][k] + OFF["front"]))[0]
        m = np.hypot(xs - bq[0], ys - bq[1]) > 0.25 * c.focal / c.depth(np.atleast_2d(pos(tm["front"][k])))[0]
        rows.append((tm["front"][k], float(np.abs(cur - prev)[m].mean())))
    return rows


def sheet():
    keys = KEYS
    HALF = {"live": 70, "side": 90, "front": 220, "low": 300, "goal": 380}
    path_t = TS
    rows = []
    for v in VIEWS:
        row = []
        inv = {}
        for k in tm[v]: inv.setdefault(int(round(real_t(v, k))), k)
        for t in keys:
            k = inv.get(t)
            if k is None or k not in cams[v]:
                row.append(np.zeros((230, 230, 3), np.uint8)); continue
            c = cams[v][k]; im = vid.view(v, k).copy()
            P = c.project(XYZ); ok = np.all(np.isfinite(P), 1)
            for a, b, oa, ob in zip(P[:-1], P[1:], ok[:-1], ok[1:]):
                if oa and ob: cv2.line(im, tuple(int(x) for x in a), tuple(int(x) for x in b), (0, 255, 255), 1, cv2.LINE_AA)
            for a, b in (((0, 3.66, 0), (0, 3.66, 2.44)), ((0, -3.66, 0), (0, -3.66, 2.44)), ((0, -3.66, 2.44), (0, 3.66, 2.44))):
                pa, pb = c.project(np.array([a, b], float))
                if np.all(np.isfinite([pa, pb])): cv2.line(im, tuple(int(x) for x in pa), tuple(int(x) for x in pb), (0, 0, 255), 1, cv2.LINE_AA)
            X = pos(real_t(v, k)); q = c.project(X)[0]; r = max(3, int(0.11 * c.focal / c.depth(np.atleast_2d(X))[0]))
            if np.all(np.isfinite(q)): cv2.circle(im, (int(q[0]), int(q[1])), r, (255, 0, 255), 2, cv2.LINE_AA)
            if k in det[v]: cv2.drawMarker(im, tuple(int(x) for x in det[v][k]), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 8, 1)
            ctr = q if np.all(np.isfinite(q)) and -200 < q[0] < 2120 and -200 < q[1] < 1280 else np.array([960, 540])
            h = HALF[v]; x, y = int(np.clip(ctr[0], 0, 1919)), int(np.clip(ctr[1], 0, 1079))
            cr = cv2.copyMakeBorder(im, h, h, h, h, cv2.BORDER_CONSTANT)[y:y + 2 * h, x:x + 2 * h]
            cr = cv2.resize(cr, (230, 230), interpolation=cv2.INTER_AREA)
            cv2.putText(cr, f"{v} {t:+d}", (3, 14), 0, .45, (0, 255, 255), 1, cv2.LINE_AA); row.append(cr)
        rows.append(np.hstack(row))
    img = np.vstack(rows)
    cv2.putText(img, "yellow: fitted path; magenta: ball at this frame (size to scale); green x: detection; red: posts and bar", (5, img.shape[0] - 6), 0, .5, (255, 255, 255), 1)
    cv2.imwrite(SHEET, img, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    out = dict(reprojection_px=reprojection(), goal_line=goal_line(),
               min_centre_height=round(float(XYZ[:, 2].min()), 3), min_centre_height_offset=int(TS[np.argmin(XYZ[:, 2])]),
               net_motion_front=[(t, round(e, 2)) for t, e in net_motion()])
    (BALL / "checks.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items(): print(k, v)
    sheet()
