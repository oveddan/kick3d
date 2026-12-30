"""Camera solver for named features (lines, curves, the penalty spot), wrapping pitchcam.

pitchcam.camera.solve_camera only takes straight lines. Here the same model (pinhole, principal point at the image
centre, one radial term) is fitted to lines + curves + spot, each feature counting equally, soft-L1 loss, as in
pitchcam. Distortion uses pitchcam.ptz's image-plane units (kd per (1000 px)^2), so one value holds for a whole shot
whatever the zoom.

    solve_single(feats)                        one frame, everything free (PnP start from line crossings)
    solve_shot(frames_feats, start, ...)       one position + kd per shot, rotation + focal per frame
    fit_rotation(feats, cam, ...)              rotation + focal only, position + kd held
"""
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares

from common import SIZE, T, feature_residual
from pitchcam.camera import _corners
from pitchcam.ptz import image_kd, ptz_camera
from pitchcam.template import Template

LINES_ONLY = Template(T.lines)


def feat_res(cam, feats, weights=None):
    r = []
    for n, p in feats.items():
        p = np.asarray(p, float)
        e = feature_residual(cam, n, p)
        w = 1.0 if weights is None else weights.get(n, 1.0)
        if n == "penalty_spot":
            d = cam.project(np.array([T.landmarks[n]], float))[0] - p[0]
            r.append(np.nan_to_num(d, nan=1e3) * w)
        else:
            r.append(np.nan_to_num(e, nan=1e3) / np.sqrt(len(e)) * w)
    return np.concatenate(r) if r else np.zeros(1)


def per_feature(cam, feats):
    return {n: float(np.sqrt(np.mean(np.nan_to_num(feature_residual(cam, n, np.asarray(p, float)), nan=1e3) ** 2))) for n, p in feats.items()}


def rms_of(per):
    return float(np.sqrt(np.mean([v ** 2 for v in per.values()]))) if per else None


def make(x, kd=None, position=None):
    """x = [logf, rx, ry, rz] (+ position, kd as given)."""
    return ptz_camera(position, cv2.Rodrigues(np.asarray(x[1:4], float))[0], np.exp(x[0]), SIZE, kd)


def solve_single(feats, kd_bound=0.0, focal_range=(0.4, 12), extra_starts=()):
    lines = {n: np.asarray(p, float) for n, p in feats.items() if n in T.lines}
    world, pix = _corners(lines, LINES_ONLY) if len(lines) >= 2 else (np.zeros((0, 3)), np.zeros((0, 2)))
    if "penalty_spot" in feats:
        world = np.vstack([world.reshape(-1, 3), [T.landmarks["penalty_spot"]]])
        pix = np.vstack([pix.reshape(-1, 2), np.asarray(feats["penalty_spot"], float)[:1]])
    starts = list(extra_starts)
    if len(world) >= 4:
        for f in np.geomspace(*focal_range, 18) * SIZE[0]:
            k = np.array([[f, 0, SIZE[0] / 2], [0, f, SIZE[1] / 2], [0, 0, 1]])
            try:
                ok, rv, tv, _ = cv2.solvePnPGeneric(world.astype(np.float64), pix.astype(np.float64), k, None, flags=cv2.SOLVEPNP_SQPNP)
            except cv2.error:
                continue
            for r, t in zip(rv, tv) if ok else ():
                R = cv2.Rodrigues(r)[0]
                pos = (-R.T @ t).ravel()
                if pos[2] > 0:
                    starts.append(np.concatenate([[np.log(f)], r.ravel(), pos, [0.0]]))
    if not starts:
        raise ValueError(f"need 4 crossings to start, found {len(world)}")

    def res(x):
        return feat_res(make(x[:4], x[7], x[4:7]), feats)

    lo = np.array([-np.inf] * 7 + [-kd_bound - 1e-9])
    hi = np.array([np.inf] * 7 + [kd_bound + 1e-9])
    best = None
    for s in starts:
        s = s.copy()
        s[7] = np.clip(s[7], lo[7], hi[7])
        fit = least_squares(res, s, bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=1.0, max_nfev=300)
        if fit.x[6] > 0 and (best is None or fit.cost < best.cost):
            best = fit
    fit = least_squares(res, best.x, bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=1.0, max_nfev=2000)
    cam = make(fit.x[:4], fit.x[7], fit.x[4:7])
    return cam, per_feature(cam, feats)


def rot_x(cam):
    return np.concatenate([[np.log(cam.focal)], cv2.Rodrigues(cam.rotation)[0].ravel()])


def fit_rotation(feats, cam, matches=(), match_weight=2.0, prior=None, prior_sigma=None):
    """Rotation + focal of one frame with position and kd held. `matches` = [(other_cam, px_other, px_here)]:
    background points; because the camera only turns, they tie this frame's rotation/zoom to the other's."""
    from pitchcam.ptz import transfer
    kd, pos = image_kd(cam), cam.position

    def res(x):
        c = make(x, kd, pos)
        r = [feat_res(c, feats)] if feats else []
        for other, pa, pb in matches:
            r.append(np.nan_to_num((transfer(other, c, pa) - pb).ravel(), nan=1e3) * np.sqrt(match_weight / len(pa)))
        if prior is not None:
            r.append((x - prior) / prior_sigma)
        return np.concatenate(r)

    fit = least_squares(res, rot_x(cam), x_scale="jac", loss="soft_l1", f_scale=1.0, max_nfev=500)
    return make(fit.x, kd, pos)


def solve_shot(frames_feats, starts, kd_bound=0.05, fixed_position=None, free_position=False, pos_sigma=None):
    """Joint solve over frames: shared position (unless free_position) and kd; rotation + focal per frame.
    frames_feats: list of feature dicts; starts: list of cameras (same length).
    free_position: each frame gets its own position, tied to the shared one by a Gaussian of `pos_sigma` m."""
    n = len(frames_feats)
    pos0 = np.median([c.position for c in starts], axis=0) if fixed_position is None else np.asarray(fixed_position, float)
    kd0 = float(np.clip(np.median([image_kd(c) for c in starts]), -kd_bound, kd_bound))
    x0 = [pos0, [kd0]] + [rot_x(c) for c in starts]
    if free_position:
        x0 += [np.asarray(c.position, float) - pos0 for c in starts]
    x0 = np.concatenate(x0)
    lo, hi = np.full(len(x0), -np.inf), np.full(len(x0), np.inf)
    lo[3], hi[3] = -kd_bound - 1e-9, kd_bound + 1e-9

    def cams(x):
        out = []
        for i in range(n):
            p = x[:3] if fixed_position is None else pos0
            if free_position:
                p = p + x[4 + 4 * n + 3 * i: 7 + 4 * n + 3 * i]
            out.append(make(x[4 + 4 * i: 8 + 4 * i], x[3], p))
        return out

    def res(x):
        cs = cams(x)
        r = [feat_res(c, f) for c, f in zip(cs, frames_feats)]
        if free_position:
            r.append(x[4 + 4 * n:] / pos_sigma)
        return np.concatenate(r)

    # sparsity: each frame's residuals touch shared params + own block
    sizes = [len(feat_res(c, f)) for c, f in zip(starts, frames_feats)]
    rows = sum(sizes) + (3 * n if free_position else 0)
    sp = np.zeros((rows, len(x0)), bool)
    r0 = 0
    for i, s in enumerate(sizes):
        sp[r0:r0 + s, :4] = True
        sp[r0:r0 + s, 4 + 4 * i: 8 + 4 * i] = True
        if free_position:
            sp[r0:r0 + s, 4 + 4 * n + 3 * i: 7 + 4 * n + 3 * i] = True
        r0 += s
    if free_position:
        for i in range(n):
            sp[r0 + 3 * i: r0 + 3 * i + 3, 4 + 4 * n + 3 * i: 7 + 4 * n + 3 * i] = True
    fit = least_squares(res, x0, bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=1.0, jac_sparsity=sp, max_nfev=300)
    return cams(fit.x), fit.x[:3].copy(), float(fit.x[3])


def look_at_start(position, target, focal, kd=0.0):
    """Start vector [logf, rvec, pos, kd] for a camera at `position` looking at `target`, horizon level."""
    p, t = np.asarray(position, float), np.asarray(target, float)
    zc = (t - p) / np.linalg.norm(t - p)
    xc = np.cross(zc, [0, 0, 1.0])
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.vstack([xc, yc, zc])
    return np.concatenate([[np.log(focal)], cv2.Rodrigues(R)[0].ravel(), p, [kd]])


def grid_starts(target=(8, 0, 0), dists=(20, 40, 70, 110), heights=(1, 5, 12, 20), azim=np.arange(0, 360, 30), focals=(1500, 3000, 6000)):
    out = []
    t = np.asarray(target, float)
    for d in dists:
        for h in heights:
            for a in azim:
                p = t + [d * np.cos(np.radians(a)), d * np.sin(np.radians(a)), h]
                for f in focals:
                    out.append(look_at_start(p, t, f))
    return out
