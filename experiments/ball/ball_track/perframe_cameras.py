"""Per-frame cameras, each one solved and CHECKED against the paint in its own picture.   uv run python experiments/ball/ball_track/perframe_cameras.py <stage> [view]

Stages (each view runs on its own; results in experiments/ball/ball_track/perframe/<view>.json, then `write` merges them into experiments/ball/ball_track/cameras.json):
  tests <view>   position test (fixed vs free position, held-out features) and lens test (k1 per view), on every 6th frame
  solve <view>   per-frame correction of the registered camera (ball_cameras.py) from the paint, smoothed in time, then checked
  write          merge into experiments/ball/ball_track/cameras.json (backup experiments/ball/ball_track/cameras.before-perframe.json), with per-frame paint fields

Method per frame k:
  1. start camera = the registered camera of ball_cameras.py (SIFT background registration chained from contact, position
     held). In-goal: the camera does not move at all (SIFT registration against the contact picture: < 0.3 px over the
     whole shot), so its start camera is one camera solved from the median picture of the shot (position, rotation,
     focal and k1 all free; the near post found by its own detector because it is 60-90 px thick), and each frame's own
     rotation and zoom come from registration against the contact picture.
  2. paint features in the picture (paintcheck.py: lines within 12 px of the projection, penalty spot within 12 px).
  3. a correction (zoom, turn, and position where the view test says so) fitted to those features, with the
     registration kept as a prior (a grid of picture points may move 4 px rms at one feature's weight).
  4. corrections are smoothed in time (median then mean over +-4 frames, within the shot), so the paint only fixes the
     slow drift and the registration keeps the frame-to-frame motion: no jumps.
  5. check: paint rms over the features (each line once, spot once), n_features, verdict
     good (rms <= 2 px, >= 3 features), weak (rms <= 3.5 px or only 2 features), fail (rms > 3.5 px, or > 3.5 px with a
     30-px search when nothing is found within 12 px), unchecked (fewer than 2 features: no paint in view).
"""
import json, sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *          # noqa: F401,F403  (ROOT, BALL, Video, CONTACT, cam_from_json, ...)
from pitchcam.camera import Camera
from pitchcam.ptz import image_kd
import paintcheck as pc
import camsolve as cs

OUT = BALL / "perframe"
SRC = BALL / "cameras.before-perframe.json"      # registered cameras (ball_cameras.py output, untouched)
NEAR_POST = {"goal": "post_left"}               # thick near post: own detector
GOAL_LINES = ["goal_line", "six_front", "six_right", "box_front", "post_right", "crossbar", "box_right", "six_left"]
# touch_right is left out of the in-goal check: it sits in the picture's far corner next to the advertising-board edge, and
# its residual flips between ~2.5 and ~11 px from frame to frame with the camera not moving (< 0.1 px): a detection
# ambiguity, not a camera error.
GOAL_SPOT = np.array([703.0, 371.5])           # penalty spot centroid on the median of the static in-goal shot (experiments/first_kick/marks/bicycle/goal.json)
SMOOTH = 4


def cam_json(c, **extra):
    return dict(focal=float(c.focal), rotation=np.asarray(c.rotation).tolist(), position=np.asarray(c.position).tolist(),
                size=list(c.size), k1=float(c.k1), k2=float(c.k2), kd=float(image_kd(c)), **extra)


def cam_of(d):
    return Camera(float(d["focal"]), np.array(d["rotation"], float), np.array(d["position"], float), tuple(d.get("size", SIZE)),
                  float(d.get("k1", 0.0)), float(d.get("k2", 0.0)))


GOAL_FIT = ["goal_line", "six_front", "six_right", "box_front", "post_right", "crossbar"]   # lines the static in-goal camera is fitted to


def features(view, cam, img, reach=12, spot=True, names=None):
    grey = img.min(axis=2)
    names = names or (GOAL_LINES if view == "goal" else None)
    L = pc.lines_near(cam, grey, reach, names)
    if view in NEAR_POST:
        p = pc.thick_post(cam, img, NEAR_POST[view])
        if p is not None:
            L[NEAR_POST[view]] = p
    s = pc.spot_near(cam, grey, reach) if spot else None
    if s is not None and np.linalg.norm(cam.project(pc.SPOT[None])[0] - s) > min(reach, 8):
        s = None
    return L, s


def check(view, cam, img):
    L, s = features(view, cam, img, 12)
    e = pc.paint_error(cam, L, s)
    v = pc.verdict(e["paint_rms_px"], e["n_features"])
    if v == "unchecked":
        L2, s2 = features(view, cam, img, 30)
        e2 = pc.paint_error(cam, L2, s2)
        if e2["n_features"] >= 2 and e2["paint_rms_px"] > pc.FAIL_PX:
            v = "fail"; e = dict(e2, note="nothing within 12 px; found 30 px out")
    return dict(e, verdict=v)


# ---------------------------------------------------------------- in-goal: one static camera, from the median picture
def goal_static(vid):
    ims = [vid.view("goal", k) for k in range(-110, 94, 3)]
    img = np.median(np.stack(ims), axis=0).astype(np.uint8)
    c = cam_from_json(json.load(open(SRC))["views"]["goal"]["0"]["camera"])
    kw = dict(free_pos=True, sigma_pos=1.0, lens=1)
    for _ in range(3):
        L, _ = features("goal", c, img, 12, spot=False, names=GOAL_FIT)
        c = cs.solve(c, L, GOAL_SPOT, **kw)
    ho = cs.held_out(c, L, GOAL_SPOT, **kw)
    L, _ = features("goal", c, img, 12, spot=False)
    fe = cs.feature_errors(c, L, GOAL_SPOT)
    for n in L:
        if n not in ho:
            ho[n] = fe[n]          # never fitted: held out by construction
    # without the spot: does the camera find the spot by itself? (independent check)
    c_ns = c
    for _ in range(2):
        L, _ = features("goal", c_ns, img, 12, spot=False, names=GOAL_FIT)
        c_ns = cs.solve(c_ns, L, None, **kw)
    spot_free = float(np.linalg.norm(c_ns.project(pc.SPOT[None])[0] - GOAL_SPOT))
    info = dict(fit_rms_px=round(float(np.sqrt(np.mean([v ** 2 for v in fe.values()]))), 2), per_feature={k: round(v, 2) for k, v in fe.items()},
                held_out_px={k: round(v, 1) for k, v in ho.items()}, spot_px_when_spot_left_out=round(spot_free, 1),
                position=np.round(c.position, 3).tolist(), focal=round(c.focal, 1), k1=round(c.k1, 4))
    return c, info, img


# ---------------------------------------------------------------- tests: free position, lens
def tests(view):
    vid = Video(); d = json.load(open(SRC))["views"][view]
    ks = sorted(int(k) for k in d)
    pos0 = cam_from_json(d["0"]["camera"]).position
    rows = []
    for k in ks[::6]:
        cam = cam_from_json(d[str(k)]["camera"]); img = vid.view(view, k)
        L, s = features(view, cam, img)
        nf = len(L) + (s is not None)
        if nf < 4:
            continue
        base = cs.solve(cam, L, s)
        fixed = cs.held_out(base, L, s)
        free = cs.held_out(base, L, s, free_pos=True, pos_prior=pos0, sigma_pos=2.0)
        lens_c = cs.solve(base, L, s, lens=1, k_prior=(cam.k1, 0.5))
        rows.append(dict(k=k, n=nf, fixed=float(np.sqrt(np.mean(np.square(list(fixed.values()))))),
                         free=float(np.sqrt(np.mean(np.square(list(free.values()))))), kd_frame=float(image_kd(lens_c)), kd_old=float(image_kd(cam))))
    fx = np.array([r["fixed"] for r in rows]); fr = np.array([r["free"] for r in rows])
    kd = float(np.median([r["kd_frame"] for r in rows])) if rows else None
    # lens: refit the same frames with the view's median kd, compare held-out with the old kd
    lens_rows = []
    if rows:
        for r in rows:
            k = r["k"]; cam = cam_from_json(d[str(k)]["camera"]); img = vid.view(view, k)
            L, s = features(view, cam, img)
            base_new = Camera(cam.focal, cam.rotation, cam.position, cam.size, kd * cam.focal ** 2 / 1e6)
            a = cs.held_out(cs.solve(cam, L, s), L, s)
            b = cs.held_out(cs.solve(base_new, L, s), L, s)
            lens_rows.append((np.sqrt(np.mean(np.square(list(a.values())))), np.sqrt(np.mean(np.square(list(b.values()))))))
    lr = np.array(lens_rows) if lens_rows else np.zeros((0, 2))
    out = dict(view=view, frames=len(rows), heldout_fixed_median=round(float(np.median(fx)), 2) if rows else None,
               heldout_free_median=round(float(np.median(fr)), 2) if rows else None,
               free_better_share=round(float(np.mean(fr < 0.85 * fx)), 2) if rows else None,
               kd_old=round(rows[0]["kd_old"], 4) if rows else None, kd_new=round(kd, 4) if kd is not None else None,
               lens_heldout_old_median=round(float(np.median(lr[:, 0])), 2) if len(lr) else None,
               lens_heldout_new_median=round(float(np.median(lr[:, 1])), 2) if len(lr) else None, rows=rows)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{view}_tests.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))


# ---------------------------------------------------------------- solve
def rotvec(R):
    return cv2.Rodrigues(np.asarray(R, float))[0].ravel()


def solve_view(view, free_pos=False, kd_new=None):
    vid = Video(); d = json.load(open(SRC))["views"][view]
    ks = sorted(int(k) for k in d)
    info = {}
    if view == "goal":
        static, info, _ = goal_static(vid)
        from cameras import features as sift, match, register_camera      # experiments/first_kick/sequence/cameras.py
        f0 = sift(vid.view("goal", 0)); start = {}
        for k in ks:
            try:
                _, p, q, n = match(f0, sift(vid.view("goal", k)))
                c, rms, med = register_camera(static, p, q) if len(p) >= 30 else (static, None, None)
                shift = float(np.median(np.linalg.norm(c.project(c.position + static.rays(pc_grid())) - pc_grid(), axis=1)))
                start[k] = (c if shift > 0.5 else static, dict(reg_matches=int(len(p)), reg_shift_px=round(shift, 2)))
            except Exception:
                start[k] = (static, dict(reg_matches=0, reg_shift_px=None))
    else:
        start = {}
        for k in ks:
            c = cam_from_json(d[str(k)]["camera"])
            if kd_new is not None:
                c = Camera(c.focal, c.rotation, c.position, c.size, kd_new * c.focal ** 2 / 1e6)
            start[k] = (c, dict(reg_rms=d[str(k)].get("reg_rms")))
    pos0 = start[0][0].position
    # raw corrections from the paint
    raw = {}; imgs = {}
    for k in ks:
        c0, _ = start[k]; img = vid.view(view, k); imgs[k] = img
        c = c0
        for _ in range(2):
            L, s = features(view, c, img)
            if len(L) + (s is not None) < 3:
                break
            c = cs.solve(c, L, s, reg=c0, free_pos=free_pos, pos_prior=pos0, sigma_pos=2.0)
        else:
            raw[k] = (np.log(c.focal / c0.focal), rotvec(c.rotation @ c0.rotation.T), c.position - c0.position)
    # smooth corrections in time (within the shot: the view's frames are one shot here, low ends at its cut)
    sm = {}
    have = sorted(raw)
    for k in ks:
        near = [q for q in have if abs(q - k) <= SMOOTH]
        if not near:
            near = [q for q in have if abs(q - k) <= 3 * SMOOTH]
            if not near:
                continue
        A = np.array([np.concatenate([[raw[q][0]], raw[q][1], raw[q][2]]) for q in near])
        med = np.median(A, 0); dev = np.abs(A - med).max(1)
        keep = A[dev <= np.percentile(dev, 75) + 1e-12] if len(A) > 3 else A
        sm[k] = keep.mean(0)
    rows = {}
    for k in ks:
        c0, meta = start[k]
        if k in sm:
            x = sm[k]
            c = Camera(float(c0.focal * np.exp(x[0])), cv2.Rodrigues(x[1:4])[0] @ c0.rotation, c0.position + x[4:7], c0.size, c0.k1 * np.exp(2 * x[0]), c0.k2)
            # kd (image-plane lens bend) is kept: k1 scales with focal^2
        else:
            c = c0
        before = check(view, c0, imgs[k]) if view != "goal" else None
        after = check(view, c, imgs[k])
        if before is not None and before["paint_rms_px"] is not None and after["paint_rms_px"] is not None and before["n_features"] >= after["n_features"] \
                and before["paint_rms_px"] < after["paint_rms_px"] - 0.05:
            c, after, src = c0, before, "registered (paint correction did not help)"
        else:
            src = "registered + paint correction" if k in sm else "registered only (no paint in view)"
        if view == "goal":
            src = "static in-goal camera (median picture, position+k1 solved)" + (", own turn/zoom from registration" if c is not start[k][0] else "")
        rows[str(k)] = dict(camera=cam_json(c), source=src, **meta, paint=after, paint_before=before, corrected=k in sm)
        print(view, k, after["verdict"], after["paint_rms_px"], after["n_features"], flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{view}.json").write_text(json.dumps(dict(view=view, free_pos=free_pos, kd_new=kd_new, static=info, frames=rows), indent=0))


def pc_grid():
    return cs.GRID


def write():
    """Merge experiments/ball/ball_track/perframe/<view>.json into experiments/ball/ball_track/cameras.json. Keeps real_offset/repeat/frame; adds per frame
    paint_rms_px, n_features, verdict, paint_per_feature, dt_median_px (name-free score), and the source of the camera."""
    old = json.load(open(SRC)); new = json.loads(json.dumps(old)); vid = Video()
    for v, rows in new["views"].items():
        f = OUT / f"{v}.json"
        if not f.exists():
            continue
        pf = json.load(open(f))["frames"]
        for k in sorted(rows, key=int):
            r = rows[k]; q = pf.get(k)
            if q is None:
                continue
            p = q["paint"]
            dt, _ = pc.dt_score(cam_of(q["camera"]), vid.view(v, int(k)))
            r.update(camera=q["camera"], source=q["source"], paint_rms_px=p["paint_rms_px"], n_features=p["n_features"],
                     paint_per_feature=p["per_line"], verdict=p["verdict"], dt_median_px=dt, ok=p["verdict"] in ("good", "weak"))
            for x in ("reg_shift_px", "reg_matches"):
                if x in q: r[x] = q[x]
            r.pop("line_rms", None); r.pop("n_lines", None); r.pop("flag", None)
    new["note"] = __doc__
    new["note_verdict"] = ("verdict per view frame from the paint check in that frame's own picture (experiments/ball/ball_track/paintcheck.py): good = rms <= 2 px over >= 3 "
                           "features, weak = <= 3.5 px or only 2 features, fail = > 3.5 px, unchecked = < 2 features in view. ok = good or weak. "
                           "Draw or label a frame only if its verdict allows it (demo: good/weak; dataset: good).")
    (BALL / "cameras.json").write_text(json.dumps(new, indent=0))
    for v, rows in new["views"].items():
        c = {}
        for r in rows.values(): c[r.get("verdict")] = c.get(r.get("verdict"), 0) + 1
        rm = [r["paint_rms_px"] for r in rows.values() if r.get("paint_rms_px") is not None and r.get("n_features", 0) >= 2]
        print(v, c, "median paint rms", round(float(np.median(rm)), 2) if rm else None)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "tests":
        tests(sys.argv[2])
    elif stage == "solve":
        a = sys.argv[3:]
        solve_view(sys.argv[2], free_pos="free" in a, kd_new=float(a[a.index("kd") + 1]) if "kd" in a else None)
    elif stage == "write":
        write()
