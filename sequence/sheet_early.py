"""Wide-context contact sheet of the early frames (-36..-12) per view, to set player boxes by eye."""
import cv2, numpy as np
from seqcommon import *
P = load_players(); T = 270; rows = []
for v in VIEWS:
    x, y, s = P[v]["-12"]; cx, cy = x + s / 2, y + s / 2; w = {"live": 800, "side": 800, "front": 900, "low": 1080}[v]; row = []
    for k in (-36, -32, -28, -24, -20, -16):
        im = cv2.imread(str(frame_png(v, k))); x0 = int(np.clip(cx - w / 2, 0, 1920 - w)); y0 = int(np.clip(cy - w / 2, 0, 1080 - w))
        t = cv2.resize(im[y0:y0 + w, x0:x0 + w], (T, T)); cv2.putText(t, f"{v}{k:+d} x0={x0} y0={y0} w={w}", (3, 12), 0, 0.33, (0, 255, 255), 1); row.append(t)
    rows.append(np.hstack(row))
cv2.imwrite("/private/tmp/claude-501/s/633156717247/scratchpad/sequence/early.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
