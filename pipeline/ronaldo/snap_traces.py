"""Snap the by-eye traces (traces.json) onto the centre of the paint, posts and bar.

    uv run python pipeline/ronaldo/snap_traces.py [shot ...]      -> features_key.json, and prints pixel counts per feature

Lines: pitchcam.marks.snap (bright ridge centre, half-maximum weighted) + keep_smooth (largest gently bowed set).
Curves: same ridge snap, then a robust polynomial along the trace drops stray pixels.
Penalty spot: the centroid of the compact bright blob nearest the traced pixel.
"""
import json
import sys

import cv2
import numpy as np

from common import HERE, T, Frames, grey_of, snap_feature


def snap_curve(grey, trace, reach=12):
    from pitchcam.marks import snap
    s = snap(grey, np.asarray(trace, float), reach)
    if len(s) < 10:
        return s
    c = s.mean(0)
    ax = np.linalg.svd(s - c)[2]
    u, v = (s - c) @ ax[0], (s - c) @ ax[1]
    keep = np.ones(len(s), bool)
    for _ in range(5):
        p = np.polyfit(u[keep], v[keep], 4)
        r = np.abs(np.polyval(p, u) - v)
        keep = r < max(1.5, 2.5 * np.median(r[keep]))
    return s[keep]


def snap_spot(im, p, reach=14):
    g = grey_of(im).astype(np.float32)
    x0, y0 = int(p[0]) - 30, int(p[1]) - 30
    win = g[max(0, y0):y0 + 61, max(0, x0):x0 + 61]
    top = win - cv2.blur(win, (25, 25))
    m = (top > 20).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        if st[i, 4] < 4 or st[i, 2] > 30 or st[i, 3] > 20:
            continue
        c = np.array([max(0, x0), max(0, y0)]) + cen[i]
        d = np.linalg.norm(c - p)
        if d < reach and (best is None or d < best[0]):
            ys, xs = np.nonzero(lab == i)
            w = top[ys, xs]
            best = (d, np.array([max(0, x0) + (xs * w).sum() / w.sum(), max(0, y0) + (ys * w).sum() / w.sum()]))
    return None if best is None else best[1][None]


def snap_all(im, feats, reach=14):
    grey = grey_of(im)
    out = {}
    for name, tr in feats.items():
        tr = np.asarray(tr, float)
        if name == "penalty_spot":
            s = snap_spot(im, tr[0])
        elif name in T.curves:
            s = snap_curve(grey, tr, reach)
        else:
            s = snap_feature(grey, tr, reach)
        if s is not None and len(s) >= (1 if name == "penalty_spot" else 10):
            out[name] = np.round(s, 2).tolist()
    return out


if __name__ == "__main__":
    traces = json.load(open(HERE / "traces.json"))
    path = HERE / "features_key.json"
    done = json.load(open(path)) if path.exists() else {}
    shots = sys.argv[1:] or [k for k in traces if not k.startswith("_")]
    F = Frames()
    for shot in shots:
        done[shot] = {}
        for f, feats in traces[shot].items():
            if f.startswith("_"):
                continue
            s = snap_all(F.get(int(f)), feats)
            done[shot][f] = s
            print(shot, f, {k: len(v) for k, v in s.items()}, "missing:", sorted(set(feats) - set(s)))
    json.dump(done, open(path, "w"))
