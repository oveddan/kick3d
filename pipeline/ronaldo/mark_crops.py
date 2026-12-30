"""Enlarged, gridded crops around him for marking joints by eye.

    uv run python pipeline/ronaldo/mark_crops.py SHOT HIPX HIPY OUT.jpg FRAME [FRAME ...]

HIPX, HIPY: his hip midpoint at the shot's contact frame (by eye). That pixel is lifted to a world point 1 m above the
grass with the contact camera, and every listed frame is cropped around that point as its own camera sees it (the
camera turns and zooms; he moves a metre or two at most). Grid every 10 px of the full picture, labels every 50.
"""
import json
import sys

import cv2
import numpy as np

from common import HERE, SHOTS, Frames, cam_of

shot, hx, hy, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
frames = [int(f) for f in sys.argv[5:]]
S = json.load(open(HERE / "work" / f"{shot}_solved.json"))["frames"]
c0 = cam_of(S[str(SHOTS[shot]["contact"])]["camera"])
W = c0.on_ground(np.array([[hx, hy]]), 1.0)[0] if hx >= 0 else np.array([10.5, -1.0, 1.0])  # HIPX < 0: a point near the penalty spot (low cameras)
F = Frames()
tiles = []
TW = 640
for f in frames:
    c = cam_of(S[str(f)]["camera"])
    p, top, bot = c.project(np.array([W, W + [0, 0, 1.4], W - [0, 0, 1.0]]))
    h = max(110, 1.5 * abs(bot[1] - top[1]))
    w = h * 16 / 9
    x0, y0 = int(np.clip(p[0] - w / 2, 0, 1920 - w)), int(np.clip(p[1] - h / 2, 0, 1080 - h))
    im = F.get(f)[y0:y0 + int(h), x0:x0 + int(w)]
    s = TW / w
    t = cv2.resize(im, (TW, int(h * s)), interpolation=cv2.INTER_CUBIC)
    for gx in range((x0 // 10 + 1) * 10, x0 + int(w), 10):
        X = int((gx - x0) * s)
        col = (255, 0, 255) if gx % 50 == 0 else (90, 0, 90)
        if gx % 50 == 0 or s > 3:
            cv2.line(t, (X, 0), (X, t.shape[0]), col, 1)
        if gx % 50 == 0:
            cv2.putText(t, str(gx), (X + 2, t.shape[0] - 4), 0, 0.38, (255, 255, 0), 1)
    for gy in range((y0 // 10 + 1) * 10, y0 + int(h), 10):
        Y = int((gy - y0) * s)
        col = (255, 0, 255) if gy % 50 == 0 else (90, 0, 90)
        if gy % 50 == 0 or s > 3:
            cv2.line(t, (0, Y), (t.shape[1], Y), col, 1)
        if gy % 50 == 0:
            cv2.putText(t, str(gy), (2, Y - 2), 0, 0.38, (255, 255, 0), 1)
    cv2.putText(t, f"{shot} {f}", (4, 18), 0, 0.55, (0, 255, 255), 2)
    tiles.append(t)
hmax = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
while len(tiles) % 2:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
