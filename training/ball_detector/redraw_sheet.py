"""Sheets of the redrawn boxes, in work/ (never in git). Red: last night's box. Green: the new one.   pipeline/workflow/.venv/bin/python -B training/ball_detector/redraw_sheet.py
    redraw_near_N.jpg: every ball within 4 frames of contact. redraw_hidden_N.jpg: every box called half hidden, and those brought back. redraw_check.jpg: the sample of 60 judged by eye."""
import json, random
import cv2, numpy as np
from whole import LOOK, NEAR, W, load, off
N = {i: n for i, n in load(W / "redraw.json")["boxes"].items() if i in LOOK}


def tile(i, size=230):
    n = N[i]; b = np.array(n["new"]); o = np.array(n["old"] or n["new"]); lo, hi = np.minimum(b[:2], o[:2]), np.maximum(b[2:], o[2:]); s = max(36, 2.4 * max(hi - lo)); x, y = (lo + hi) / 2 - s / 2; z = size / s; im = cv2.imread(str(W / "frames" / (i + ".jpg")))
    q = cv2.warpAffine(im, np.float32([[z, 0, -x * z], [0, z, -y * z]]), (size, size), flags=cv2.INTER_CUBIC)
    for box, colour in ((n["old"], (0, 0, 255)), (n["new"], (0, 255, 0))):
        if box: u = [int(round((v - w) * z)) for v, w in zip(box, (x, y, x, y))]; cv2.rectangle(q, tuple(u[:2]), tuple(u[2:]), colour, 1)
    for t, y_ in ((i, size - 5), ("%+d %s" % (off(i), n["what"].split(",")[0]), 12)): cv2.putText(q, t, (3, y_), 0, .38, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(q, t, (3, y_), 0, .38, (255, 255, 255), 1, cv2.LINE_AA)
    return q


def sheet(ids, name, cols=8):
    T = [tile(i) for i in ids]; T += [np.zeros_like(T[0])] * (-len(T) % cols); cv2.imwrite(str(W / name), np.vstack([np.hstack(T[a:a + cols]) for a in range(0, len(T), cols)]), [1, 90])


if __name__ == "__main__":
    near = [i for i in N if abs(off(i)) <= NEAR]; hidden = [i for i in N if N[i]["what"].startswith(("half", "brought", "too"))]
    for name, g in (("near", near), ("hidden", hidden)): [sheet(g[k:k + 48], "redraw_%s_%d.jpg" % (name, k // 48)) for k in range(0, len(g), 48)]
    # every one called half hidden near contact first, then others near contact at random, to 60
    g = [i for i in hidden if i in near]; rest = [i for i in near if i not in g]; g = (g + random.Random(0).sample(rest, max(0, min(len(rest), 60 - len(g)))))[:60]; sheet(g, "redraw_check.jpg"); print(len(near), len(hidden), len(g))
