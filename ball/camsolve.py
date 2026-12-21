"""Solve one camera from paint features (lines, penalty spot), with optional priors. Used by perframe_cameras.py.

Parameters: log focal, rotation vector, and optionally position (with a Gaussian prior around a given position, sigma_pos m)
and lens (k1, k2 in the Camera's normalised units). The principal point stays at the picture centre (960, 540), which is
what demo/app.js and the dataset projection assume.

A registration prior keeps the camera near a start camera unless the paint says otherwise: a 5 x 5 grid of picture
points is carried from the start camera to the new one (same position, so it measures only turn and zoom) and the
shifts, divided by `sigma_reg` px, count as one feature.
"""
import numpy as np
import cv2
from scipy.optimize import least_squares
from pitchcam.camera import Camera, line_distances
from paintcheck import T, SPOT

GRID = np.stack(np.meshgrid(np.linspace(200, 1720, 5), np.linspace(120, 960, 5)), -1).reshape(-1, 2)


def build(x, base, free_pos, lens):
    i = 4
    pos = base.position
    if free_pos:
        pos = x[i:i + 3]; i += 3
    k1, k2 = base.k1, base.k2
    if lens >= 1:
        k1 = x[i]; i += 1
    if lens >= 2:
        k2 = x[i]; i += 1
    return Camera(float(np.exp(x[0])), cv2.Rodrigues(x[1:4])[0], np.asarray(pos, float), base.size, float(k1), float(k2))


def residuals_for(cam, lines, spot, skip=None):
    r = [line_distances(cam, p, T.lines[n]) / np.sqrt(len(p)) for n, p in lines.items() if n != skip]
    if spot is not None and skip != "penalty_spot":
        r.append(np.nan_to_num(cam.project(SPOT[None])[0] - spot, nan=1e3) / np.sqrt(2))
    return r


def solve(base, lines, spot=None, *, free_pos=False, pos_prior=None, sigma_pos=2.0, lens=0, reg=None, sigma_reg=4.0,
          skip=None, k_prior=None):
    """base: start Camera. lines: {name: (N,2)}; spot: (2,) or None. reg: start camera for the registration prior (None = off).
    lens: 0 keep k1/k2, 1 fit k1, 2 fit k1 and k2. k_prior: (k1, sigma) soft prior. skip: feature left out (held-out test)."""
    x0 = [np.log(base.focal), *cv2.Rodrigues(base.rotation)[0].ravel()]
    if free_pos:
        x0 += list(base.position)
    if lens >= 1:
        x0.append(base.k1)
    if lens >= 2:
        x0.append(base.k2)
    pp = np.asarray(pos_prior if pos_prior is not None else base.position, float)
    gref = None if reg is None else reg.rays(GRID)

    def res(x):
        c = build(x, base, free_pos, lens)
        r = residuals_for(c, lines, spot, skip)
        if free_pos:
            r.append((c.position - pp) / sigma_pos)
        if gref is not None:
            q = c.project(c.position + gref)
            r.append(np.nan_to_num((q - GRID).ravel(), nan=1e3) / sigma_reg / np.sqrt(len(GRID)))
        if k_prior is not None and lens >= 1:
            r.append(np.array([(c.k1 - k_prior[0]) / k_prior[1]]))
        return np.concatenate(r) if r else np.zeros(1)

    fit = least_squares(res, np.array(x0, float), x_scale="jac", loss="soft_l1", f_scale=1.0, max_nfev=400)
    return build(fit.x, base, free_pos, lens)


def feature_errors(cam, lines, spot=None):
    e = {n: float(np.sqrt(np.mean(line_distances(cam, p, T.lines[n]) ** 2))) for n, p in lines.items()}
    if spot is not None:
        e["penalty_spot"] = float(np.linalg.norm(cam.project(SPOT[None])[0] - spot))
    return e


def held_out(base, lines, spot, **kw):
    """Leave each feature out in turn, fit on the rest, return {feature: error on it}. Needs >= 3 features."""
    feats = list(lines) + (["penalty_spot"] if spot is not None else [])
    out = {}
    for f in feats:
        c = solve(base, lines, spot, skip=f, **kw)
        out[f] = feature_errors(c, {f: lines[f]} if f in lines else {}, spot if f == "penalty_spot" else None)[f]
    return out
