"""figs/feet.jpg: eight test frames, picked by number to cover the three shots and the kick, with the reference marks and the three methods' feet.
    uv run -q --with numpy --with opencv-python-headless python -B experiments/body/foottest/figure.py [all OUT]      # all: every frame, for checking"""
import json, sys
import cv2, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import mark  # noqa: E402
from score import proj, cam, B, FR, rows, METH, J  # noqa: E402
COL = {"default": (0, 220, 255), "recipe32": (255, 110, 255), "conf33": (255, 230, 60)}; N = 520
PICK = ["live_422", "live_426", "live_430", "live_434", "high_wide_1171", "high_wide_1177", "behind_1453", "behind_1463"]


def text(im, s, y, c=(255, 255, 255), x=8): cv2.putText(im, s, (x, y), 0, .52, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(im, s, (x, y), 0, .52, c, 1, cv2.LINE_AA)


def tile(q):
    x, y, s = mark.box(q, "a"); im = cv2.resize(mark.crop(q, "a"), (N, N), interpolation=cv2.INTER_AREA); px = lambda u: tuple(int(round(((u[k] + .5 - (x, y)[k]) / s * N - .5) * 8)) for k in (0, 1))   # noqa: E731
    for m in METH:
        u = proj(cam[q["shot"], q["frame"]], B["methods"][m]["at_frames"][q["id"]])[0]
        for a, t in (("left_ankle", "left_toe"), ("right_ankle", "right_toe")): cv2.line(im, px(u[J.index(a)]), px(u[J.index(t)]), COL[m], 2, cv2.LINE_AA, 3); cv2.circle(im, px(u[J.index(a)]), 4 * 8, COL[m], -1, cv2.LINE_AA, 3)
    for r in rows:
        if r["id"] == q["id"]:
            c = (60, 60, 255) if r["joint"].startswith("right") else (255, 255, 255); p = px(r["ref"]); p = (p[0] // 8, p[1] // 8)
            if r["part"] == "ankle": cv2.rectangle(im, (p[0] - 8, p[1] - 8), (p[0] + 8, p[1] + 8), c, 2, cv2.LINE_AA)
            else: cv2.drawMarker(im, p, c, cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
    text(im, f"{q['id']}  {q['t'] * 1000:+.0f} ms", 22); return im


if __name__ == "__main__":
    if sys.argv[1:2] == ["all"]:
        T = [tile(q) for q in FR]
        for k in range(3): cv2.imwrite(f"{sys.argv[2]}/sheet{k}.jpg", np.vstack([np.hstack(T[10 * k + 5 * i:10 * k + 5 * i + 5]) for i in (0, 1)]))
    else:
        T = [tile(next(q for q in FR if q["id"] == i)) for i in PICK]; im = np.vstack([np.hstack(T[:4]), np.hstack(T[4:]), np.zeros((60, 4 * N, 3), np.uint8)]); y = 2 * N
        text(im, "Agreed marks of the two vision models: square = ankle, cross = boot tip (red = right, white = left). Missing = hidden or dropped.", y + 22)
        for k, (m, s) in enumerate((("default", "default fit"), ("recipe32", "#32 slow-shot recipe"), ("conf33", "#33 per-picture confidence"))): text(im, s + " (dot = ankle, line to toe)", y + 46, COL[m], 8 + 480 * k)
        (HERE / "figs").mkdir(exist_ok=True); cv2.imwrite(str(HERE / "figs/feet.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
