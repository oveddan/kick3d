"""Every-frame enlarged strips around the kicker (sequential reads, no detection).
python kick_strip.py VIDEO OUTDIR NAME:F0-F1:X0,Y0,X1,Y1[:COLS[:STEP]] ...   (pixels of the 1920x1080 picture)"""
import sys, os, cv2, numpy as np
from make_sheets import frames
jobs = []
for s in sys.argv[3:]:
    p = s.split(":")
    a, b = map(int, p[1].split("-"))
    jobs.append((p[0], a, b, list(map(int, p[2].split(","))), int(p[3]) if len(p) > 3 else 5, int(p[4]) if len(p) > 4 else 1, []))
for i, im in frames(sys.argv[1]):
    for n, a, b, (x0, y0, x1, y1), c, st, out in jobs:
        if a <= i <= b and (i - a) % st == 0:
            w = 1920 // c
            t = cv2.resize(im[y0:y1, x0:x1], (w, round((y1 - y0) * w / (x1 - x0))), interpolation=cv2.INTER_CUBIC)
            t = cv2.copyMakeBorder(t, 22, 2, 1, 1, cv2.BORDER_CONSTANT)
            cv2.putText(t, str(i), (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 1, cv2.LINE_AA)
            out.append(t)
for n, a, b, box, c, st, out in jobs:
    out += [np.zeros_like(out[0])] * (-len(out) % c)
    g = np.vstack([np.hstack(out[k:k + c]) for k in range(0, len(out), c)])
    cv2.imwrite(os.path.join(sys.argv[2], f"kick_{n}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 92]); print(n, g.shape)
