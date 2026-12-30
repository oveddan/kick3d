"""The camera of every frame near contact, from the accepted camera of the contact frame. A broadcast camera stands still and only turns and zooms.

follow(pictures, start, box)   from picture to picture: points of the background are followed (optical flow) from a key picture, and the turn and
                               zoom that carry them over are fitted; position and lens bend stay those of the contact camera. A new key picture
                               is taken only when too few points are left, so errors add up slowly. Stops where too few points agree.
anchor(picture, camera)        one picture on its own: the turn and zoom pulled onto the painted lines, and the chain's own accept rule (judge.py).
correct(cameras, anchors)      the small corrections found at the anchors, spread over the frames between them.
Cameras are for a 1920x1080 picture.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pitchcam.camera import Camera  # noqa: E402
from pitchcam.ptz import image_kd, ptz_camera, transfer  # noqa: E402

CORNERS, APART = 900, 14        # points followed, and pixels between them
AGREE = 1.5                     # px: a point further off than this does not move with the background
LEAST, SHARE = 60, 0.35         # fewer agreeing points, or a smaller share of those followed: lost
RENEW = 0.55                    # a new key picture when fewer than this share of its points are left
WORST_FIT = 1.0                 # px, median: a turn and zoom must explain the points this well
FLOW = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
REACH = 7                       # px either side of a tracked line in which paint is looked for
MOST_PULL = 6.0                 # px: an anchor that moves the picture's points by more than this is not believed


def from_json(c):
    return Camera(float(c["focal"]), np.array(c["rotation"], float), np.array(c["position"], float), (1920, 1080), float(c.get("k1") or 0))


def to_json(c):
    return dict(position=c.position.tolist(), rotation=c.rotation.tolist(), focal=float(c.focal), k1=float(c.k1), size=[1920, 1080])


def turned(cam, x):
    """`cam` turned by the small rotation x[1:4] and zoomed by exp(x[0])."""
    return ptz_camera(cam.position, cv2.Rodrigues(np.asarray(x[1:4], float))[0] @ cam.rotation, cam.focal * np.exp(x[0]), cam.size, image_kd(cam))


def corners(grey, box):
    mask = np.full(grey.shape, 255, np.uint8)
    if box is not None:
        a, b, c, d = (int(v) for v in box)
        mask[max(b, 0):max(d, 0), max(a, 0):max(c, 0)] = 0
    p = cv2.goodFeaturesToTrack(grey, CORNERS, 0.005, APART, mask=mask)
    return np.zeros((0, 2), np.float32) if p is None else p[:, 0]


def fit(ref, p, q, start):
    """The camera at ref's place that sees at q what `ref` sees at p."""
    d = ref.rays(p)

    def res(x):
        return np.nan_to_num(turned(start, x).project(ref.position + d) - q, nan=1e3).ravel()
    return turned(start, least_squares(res, np.zeros(4), x_scale=[1e-3] * 4, loss="soft_l1", f_scale=0.5, max_nfev=30).x)


def follow(greys, start, box=None, agree=AGREE, worst=WORST_FIT, share=SHARE):
    """greys: full pictures in grey, the contact frame first, then outwards. -> ([camera or None], [facts])"""
    cams, facts = [start], [dict(points=None, fit_px=0.0)]
    key, key_cam, p = greys[0], start, corners(greys[0], box)
    H, last = np.eye(3), greys[0]
    first = len(p)
    for n, g in enumerate(greys[1:], 1):
        for again in (False, True):
            if len(p) < LEAST:
                return cams, facts, "too few points to follow"
            guess = cv2.perspectiveTransform(p[None], H)[0].astype(np.float32)
            q, ok, _ = cv2.calcOpticalFlowPyrLK(key, g, p, guess.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **FLOW)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(g, key, q, p.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **FLOW)
            good = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(back - p, axis=1) < 1.0) & (q > 3).all(1) & (q[:, 0] < g.shape[1] - 4) & (q[:, 1] < g.shape[0] - 4)
            h = inl = None
            if good.sum() >= LEAST:
                h, inl = cv2.findHomography(p[good], q[good], cv2.RANSAC, agree)
            count = 0 if h is None else int(inl.sum())
            if (count >= LEAST and count >= RENEW * first) or again or key is last:
                break
            key, key_cam, p, H = last, cams[-1], corners(last, box), np.eye(3)       # a new key picture: the one before this one
            first = len(p)
        if count < max(LEAST, share * good.sum()):
            return cams, facts, "the background was lost %d frames from contact" % n
        a, b = p[good][inl[:, 0] > 0].astype(float), q[good][inl[:, 0] > 0].astype(float)
        cam = fit(key_cam, a, b, cams[-1])
        miss = float(np.median(np.linalg.norm(transfer(key_cam, cam, a) - b, axis=1)))
        if miss > worst:
            return cams, facts, "the picture moves in a way no turn and zoom explains (%.1f px)" % miss
        cams.append(cam)
        facts.append(dict(points=count, fit_px=round(miss, 2)))
        H, last = h, g
    return cams, facts, None


GRID = np.array([[x, y] for x in (200, 700, 1220, 1720) for y in (250, 540, 830)], float)


def moved(a, b):
    """How far apart two cameras at one place put the picture's points: median px."""
    return float(np.nanmedian(np.linalg.norm(transfer(a, b, GRID) - GRID, axis=1)))


def anchor(im, camera):
    """-> dict(camera or None, accepted, why, markings, line_px, pull_px, paint). Runs in a camera worker."""
    import solve
    solve.warm()
    import assign as A
    import judge as J
    import paint
    if im.shape[:2] != (1080, 1920):
        im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    cam0 = cam = from_json(camera)
    feats = {}
    for _ in range(2):
        feats = {}
        for n in paint.NAMES:
            if n == "corner_arc":
                continue
            try:
                p = paint.snap(im, cam, n, reach=REACH)
            except Exception:  # noqa: BLE001
                p = None
            if p is not None and len(p):
                feats[n] = np.asarray(p)[:: max(1, len(p) // 60)]
        if len(feats) < 3:
            break

        def res(x):         # the paint, and a light pull towards the tracked camera
            return np.concatenate([A.S.feat_res(turned(cam, x), feats), np.nan_to_num((transfer(cam0, turned(cam, x), GRID) - GRID).ravel(), nan=1e3) * 0.05])
        cam = turned(cam, least_squares(res, np.zeros(4), x_scale=[1e-3] * 4, loss="soft_l1", f_scale=1.0, max_nfev=30).x)
    ev = A.Evidence(im)
    per = A.S.per_feature(cam, feats) if feats else {}
    q = A.score(ev, cam, 4.0)
    j = J.judge(dict(stage="snapped", feats=feats, cam=cam, check=q))
    pull = moved(cam0, cam)
    return dict(camera=to_json(cam) if len(feats) >= 3 and pull < MOST_PULL else None, accepted=bool(j["accepted"]), why=j["why"], markings=len(feats), pull_px=round(pull, 2),
                line_px=round(float(np.sqrt(np.mean(np.square(list(per.values()))))), 2) if per else None, paint=round(q["P"], 2), goal=None if q["goal"] is None else round(q["goal"], 2))


def correct(cams, anchors):
    """cams: {offset: camera}; anchors: {offset: camera pulled onto the lines}. Between two anchors the correction changes evenly; past the last it stays."""
    if not anchors:
        return dict(cams)
    ks = sorted(anchors)
    turn = np.array([cv2.Rodrigues(anchors[k].rotation @ cams[k].rotation.T)[0].ravel() for k in ks])
    zoom = np.array([np.log(anchors[k].focal / cams[k].focal) for k in ks])
    return {k: turned(c, [np.interp(k, ks, zoom), *(np.interp(k, ks, turn[:, i]) for i in range(3))]) for k, c in cams.items()}
