"""Automatic paint detection for naming by eye.

    uv run python pipeline/ronaldo/segments.py FRAME [FRAME ...] --out DIR

Finds thin bright ridges on grass (white top-hat on the min-over-channels grey, grass-coloured surroundings), fits
straight segments (probabilistic Hough), merges collinear pieces, and writes a picture with each segment numbered plus a
JSON of the segments. Segments are only proposals: a person names them (pipeline/ronaldo/traces.json), and each named one is then
snapped to the paint centre (pitchcam.marks.snap) before it is used.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import Frames, grey_of


def paint_mask(im):
    g = grey_of(im)
    top = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19)))
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)).astype(np.uint8)
    near_grass = cv2.dilate(green, np.ones((15, 15), np.uint8))
    m = ((top > 22) & (near_grass > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        w, h, a = st[i, 2], st[i, 3], st[i, 4]
        if max(w, h) >= 40 and a / (w * h) < 0.35:  # long, thin
            keep[i] = True
    return keep[lab].astype(np.uint8) * 255


def segments(im):
    m = paint_mask(im)
    raw = cv2.HoughLinesP(m, 1, np.pi / 720, 60, minLineLength=70, maxLineGap=25)
    raw = [] if raw is None else [s.astype(float) for s in np.asarray(raw).reshape(-1, 4)]
    raw.sort(key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1]))
    merged = []
    for s in raw:
        a, b = s[:2], s[2:]
        d = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-d[1], d[0]])
        for g in merged:
            ga, gb = g[:2], g[2:]
            gd = (gb - ga) / np.linalg.norm(gb - ga)
            if abs(gd @ d) > 0.995 and abs((a - ga) @ np.array([-gd[1], gd[0]])) < 6 and abs((b - ga) @ np.array([-gd[1], gd[0]])) < 6:
                ts = [(p - ga) @ gd for p in (ga, gb, a, b)]
                g[:2], g[2:] = ga + min(ts) * gd, ga + max(ts) * gd
                break
        else:
            merged.append(s.copy())
    return [m.tolist() for m in merged]


def draw(im, segs, scale=0.6667):
    out = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for i, s in enumerate(segs):
        p, q = (np.array(s[:2]) * scale).astype(int), (np.array(s[2:]) * scale).astype(int)
        cv2.line(out, tuple(p), tuple(q), (255, 0, 255), 2)
        c = ((p + q) // 2)
        cv2.putText(out, str(i), tuple(c + [3, -3]), 0, 0.7, (0, 0, 0), 4)
        cv2.putText(out, str(i), tuple(c + [3, -3]), 0, 0.7, (0, 255, 255), 2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", type=int, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.6667)
    a = ap.parse_args()
    F = Frames()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allsegs = {}
    for f in a.frames:
        im = F.get(f)
        segs = segments(im)
        allsegs[f] = segs
        cv2.imwrite(str(out / f"seg_{f}.jpg"), draw(im, segs, a.scale), [cv2.IMWRITE_JPEG_QUALITY, 80])
    json.dump(allsegs, open(out / "segments.json", "w"))
    print({f: len(s) for f, s in allsegs.items()})
