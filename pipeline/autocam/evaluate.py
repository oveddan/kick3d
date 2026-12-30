"""Compare an automatic camera with the hand camera: pixel distance of known pitch points inside the picture, position, focal."""
import numpy as np
from assign import GROUND, GOAL, pts3
PTS = np.vstack([pts3(n, 1.0) for n in GROUND + GOAL] + [[[11., 0, 0]]])


def compare(auto, hand):
    c = (PTS - hand.position) @ hand.rotation.T; r = np.hypot(*(c[:, :2] / np.where(c[:, 2:] > .3, c[:, 2:], 1)).T); lim = 9 if hand.k1 >= 0 else .9 / np.sqrt(-3 * hand.k1)
    p = hand.project(PTS); ok = (c[:, 2] > .3) & (r < lim) & np.isfinite(p).all(1); ok[ok] &= (p[ok] >= 0).all(1) & (p[ok] < [1920, 1080]).all(1)
    d = np.linalg.norm(np.nan_to_num(auto.project(PTS[ok]), nan=1e4) - p[ok], axis=1); d = np.minimum(d, 5000)
    return dict(n_points=int(ok.sum()), mean_px=round(float(d.mean()), 2), median_px=round(float(np.median(d)), 2), max_px=round(float(d.max()), 2),
                position_m=round(float(np.linalg.norm(auto.position - hand.position)), 2), focal_pct=round(float(100 * (auto.focal / hand.focal - 1)), 2))
