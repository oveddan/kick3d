"""Carry a solved key-frame camera through a shot's stretch, frame by frame, and collect named features in every frame.

    uv run python pipeline/ronaldo/track.py SHOT [--key FRAME ...]

Per frame k (walking out from each key frame in both directions):
  1. background matches between k-1 (or k+1) and k (SIFT on the half-size picture, UEFA logo masked, RANSAC
     homography inliers). The camera only turns and zooms, so the matches give k's rotation and focal from the
     neighbour's camera (pitchcam.ptz.transfer model).
  2. every template feature that this camera puts in the picture is snapped to the paint within 8 px
     (pitchcam.marks.snap + keep_smooth; curves: robust polynomial; spot: compact blob).
  3. rotation + focal refitted to those features plus the matches; snap again with 5 px; refit.
Key frames use their by-eye-named features (features_key.json) instead of the automatic snap.

Output: pipeline/ronaldo/work/SHOT_track.json {frame: {camera, features {name: pixels}, n_matches, match_rms}}
"""
import argparse
import json

import cv2
import numpy as np

from common import HERE, SHOTS, SIZE, T, Frames, cam_json, cam_of, feature_residual, grey_of, sample_feature
from pitchcam.marks import keep_smooth, snap
from pitchcam.ptz import image_kd, transfer
from snap_traces import snap_spot
from solver import fit_rotation, per_feature, solve_single

WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
SIFT = cv2.SIFT_create(nfeatures=3000)
MIN_PIX = 25


def logo_mask():
    m = np.full((SIZE[1] // 2, SIZE[0] // 2), 255, np.uint8)
    m[:75, 790:] = 0          # UEFA logo, fixed on screen
    return m


MASK = logo_mask()


def kp(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (SIZE[0] // 2, SIZE[1] // 2), interpolation=cv2.INTER_AREA)
    k, d = SIFT.detectAndCompute(g, MASK)
    return np.array([p.pt for p in k], np.float32) * 2, d


def match(a, b):
    (pa, da), (pb, db) = a, b
    if da is None or db is None or len(da) < 10 or len(db) < 10:
        return None
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 12:
        return None
    p, q = pa[[g.queryIdx for g in good]], pb[[g.trainIdx for g in good]]
    h, inl = cv2.findHomography(p, q, cv2.RANSAC, 2.0)
    if h is None:
        return None
    inl = inl.ravel().astype(bool)
    if inl.sum() < 12:
        return None
    p, q = p[inl].astype(float), q[inl].astype(float)
    if len(p) > 400:
        idx = np.random.default_rng(0).choice(len(p), 400, replace=False)
        p, q = p[idx], q[idx]
    return p, q


def steep_enough(cam, n, min_deg=1.0):
    """Ground features seen within `min_deg` of the horizon (far lines from a pitch-level camera) are squeezed into a
    few pixels and easily confused with board edges: not snapped automatically."""
    if n in T.lines:
        a, b = (np.array(p, float) for p in T.lines[n])
        pts = a + np.linspace(0, 1, 200)[:, None] * (b - a)
    else:
        pts = T.curves[n]
    if np.ptp(pts[:, 2]) > 0:
        return True
    d = np.linalg.norm(pts[:, :2] - cam.position[:2], axis=1).min()
    return np.degrees(np.arctan2(cam.position[2] - pts[0, 2], d)) >= min_deg


def auto_features(cam, im, reach=8, names=None):
    grey = grey_of(im)
    out = {}
    for n in names or (list(T.lines) + list(T.curves) + ["penalty_spot"]):
        if n == "penalty_spot":
            q, ok = sample_feature(cam, n)
            if ok[0] and 40 < q[0, 0] < SIZE[0] - 40 and 40 < q[0, 1] < SIZE[1] - 40:
                s = snap_spot(im, q[0], reach=min(reach, 8))
                if s is not None:
                    out[n] = s.tolist()
            continue
        if not steep_enough(cam, n):
            continue
        q, ok = sample_feature(cam, n, 300)
        ok &= (q[:, 0] > 10) & (q[:, 0] < SIZE[0] - 10) & (q[:, 1] > 10) & (q[:, 1] < SIZE[1] - 10)
        # the UEFA logo is drawn over the picture
        ok &= ~((q[:, 0] > 1580) & (q[:, 1] < 150))
        q = q[ok]
        if len(q) < 2 or np.linalg.norm(q[-1] - q[0]) < 60:
            continue
        # split into runs where consecutive samples are close (curves leaving and re-entering the picture)
        tr = q[:: max(1, len(q) // 40)]
        if np.linalg.norm(tr[-1] - q[-1]) > 0:
            tr = np.vstack([tr, q[-1:]])
        s = snap(grey, tr, reach)
        if len(s) < MIN_PIX:
            continue
        if n in T.lines:
            s = keep_smooth(s)
            if len(s) and np.median(np.abs(feature_residual(cam, n, s))) > reach + 2:
                continue  # snapped onto something that does not follow this line
        else:
            d = feature_residual(cam, n, s)
            s = s[d < reach]
        if len(s) >= MIN_PIX:
            out[n] = np.round(s, 2).tolist()
    return out


def track(shot, keys, kd_bound=0.05):
    cfg = SHOTS[shot]
    a, b = cfg["stretch"]
    keyfeats = json.load(open(HERE / "features_key.json")).get(shot, {})
    F = Frames()
    frames = list(range(a, b + 1))
    ims = {}
    kps = {}
    for f in frames:
        ims[f] = F.get(f)
        kps[f] = kp(ims[f])
    out = {}
    # key cameras
    for k in keys:
        feats = keyfeats[str(k)]
        try:
            cam, per = solve_single(feats, kd_bound=kd_bound)
        except ValueError:  # too few line crossings (long lens, parallel lines): start from cameras around the goal
            from solver import look_at_start
            st = [look_at_start((x, y, z), (0, 0, 1), f) for x in (60, 110) for y in (-40, -10, 20) for z in (1, 5) for f in (8000, 20000)]
            cam, per = solve_single(feats, kd_bound=kd_bound, extra_starts=st)
        out[k] = dict(camera=cam, features=feats, source="key: by-eye named features, snapped", per=per)
        print("key", k, "rms", round(float(np.sqrt(np.mean([v ** 2 for v in per.values()]))), 2), "pos", np.round(cam.position, 2), "f", round(cam.focal))
    # walk out from keys; the nearest key wins
    order = sorted(frames, key=lambda f: min(abs(f - k) for k in keys))
    for f in order:
        if f in out:
            continue
        nb = f - 1 if (f - 1) in out and (min(abs(f - 1 - k) for k in keys) < min(abs(f + 1 - k) for k in keys) or (f + 1) not in out) else f + 1
        if nb not in out:
            nb = f - 1 if (f - 1) in out else f + 1
        prev = out[nb]["camera"]
        m = match(kps[nb], kps[f])
        matches = [(prev, m[0], m[1])] if m is not None else []
        cam = fit_rotation({}, prev, matches) if matches else prev
        feats = {}
        for reach in (8, 5):
            feats = auto_features(cam, ims[f], reach)
            cam = fit_rotation(feats, cam, matches)
        mrms = float(np.sqrt(np.mean(np.sum((transfer(prev, cam, m[0]) - m[1]) ** 2, 1)))) if m is not None else None
        out[f] = dict(camera=cam, features=feats, source=f"carried from {nb} by {0 if m is None else len(m[0])} background matches, auto-snapped paint",
                      n_matches=0 if m is None else len(m[0]), match_rms=mrms, per=per_feature(cam, feats))
    js = {str(f): dict(camera=cam_json(v["camera"]), features=v["features"], source=v["source"], n_matches=v.get("n_matches"),
                       match_rms=v.get("match_rms"), per={k: round(x, 2) for k, x in v["per"].items()}) for f, v in sorted(out.items())}
    json.dump(dict(shot=shot, keys=keys, frames=js), open(WORK / f"{shot}_track.json", "w"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shot")
    ap.add_argument("--key", type=int, nargs="*")
    ap.add_argument("--kd", type=float, default=0.05)
    a = ap.parse_args()
    keys = a.key or [SHOTS[a.shot]["contact"]]
    out = track(a.shot, keys, a.kd)
    for f in sorted(out)[:: max(1, len(out) // 15)]:
        v = out[f]
        per = v["per"]
        print(f, "n", len(per), "rms", round(float(np.sqrt(np.mean([x ** 2 for x in per.values()]))), 2) if per else None, "matches", v.get("n_matches"), "f", round(v["camera"].focal))
