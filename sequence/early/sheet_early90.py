import json, sys, cv2, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); from seqcommon import load_players
P = load_players(); T = 230; rows = []
for v in ("live", "side", "front"):
    x, y, s = P[v]["-36"]; cx, cy = x + s / 2, y + s / 2; w = {"live": 1000, "side": 1000, "front": 1000}[v]; row = []
    for k in range(-90, -39, 5):
        im = cv2.imread(str(HERE / "frames" / f"{v}_{k:+d}.png")); x0 = int(np.clip(cx - w / 2, 0, 1920 - w)); y0 = int(np.clip(cy - w / 2, 0, 1080 - w))
        t = cv2.resize(im[y0:y0 + w, x0:x0 + w], (T, T), interpolation=cv2.INTER_AREA); cv2.putText(t, f"{v}{k:+d} {x0},{y0}", (3, 12), 0, 0.38, (0, 255, 255), 1); row.append(t)
    rows.append(np.hstack(row))
cv2.imwrite("/private/tmp/claude-501/s/633156717247/scratchpad/sequence/early90.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
