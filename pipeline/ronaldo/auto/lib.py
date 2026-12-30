"""Shared by plan.py, seg_all.py, track.py, run_body.py. No network, no key."""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VIDEO = ROOT.parent / "video/Nt8198a0acA/source.f616.mp4"
SHOTS = ["live", "high_wide", "behind", "side_slow", "pitch_level"]
W, H = 1920, 1080
CAMS = ROOT / "ronaldo/cameras.json"      # phase A was planned and tracked with these; tri_fit.py sets another file


def load(p):
    return json.loads(Path(p).read_text())


def marks():
    """The only place his position is known: one point per shot, his hip by eye at the contact frame."""
    m = load(ROOT / "ronaldo/marks.json")
    return {s: (int(m[s]["frame"]), np.array(m[s]["hip"], float)) for s in SHOTS}


def cameras():
    """{shot: {frame: entry with camera, verdict}}"""
    v = load(CAMS)["views"]
    return {s: {int(e["frame"]): e for e in v[s]["frames"].values()} for s in SHOTS}


def carry(cam_a, cam_b, pts):
    """Pixels in frame a -> pixels in frame b for a camera that only turned and zoomed in between (background moves exactly so; he does not)."""
    pts = np.atleast_2d(np.asarray(pts, float))
    if not cam_a or not cam_b:
        return pts.copy()
    d = (pts - [W / 2, H / 2]) / cam_a["focal"]; xy = d.copy()
    for _ in range(20):
        xy = d / (1 + cam_a.get("k1", 0) * (xy ** 2).sum(1, keepdims=True))
    c = np.c_[xy, np.ones(len(xy))] @ np.array(cam_a["rotation"]) @ np.array(cam_b["rotation"]).T
    q = c[:, :2] / c[:, 2:]
    return cam_b["focal"] * q * (1 + cam_b.get("k1", 0) * (q ** 2).sum(1, keepdims=True)) + [W / 2, H / 2]


def square(cx, cy, side):
    """Square box of exactly this side, slid (not shrunk) to stay inside the picture."""
    x0, y0 = int(np.clip(round(cx - side / 2), 0, W - side)), int(np.clip(round(cy - side / 2), 0, H - side))
    return [x0, y0, x0 + side, y0 + side]


class Video:
    def __init__(self):
        self.cap, self.pos = cv2.VideoCapture(str(VIDEO)), -2

    def get(self, n):
        if n != self.pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, im = self.cap.read(); self.pos = n
        if not ok:
            raise SystemExit(f"could not read video frame {n}")
        return im


def sheet(tiles, dest, cols):
    """Tiles of one size -> one picture."""
    tiles = list(tiles)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(dest), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def label(im, text, y=16, col=(0, 255, 255)):
    cv2.putText(im, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(im, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
