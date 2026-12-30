"""Shared pieces for the Ronaldo clip camera solve.

World axes as in the first clip: origin at the middle of the goal line of the goal he scores in, x into the pitch,
y along the goal line, z up, metres. Right-handed, so +y is the far side as seen from the main (live) camera, which
sits on the -y touchline. Painted lines are the CENTRE of the paint (laws measure to outer edges, so every distance
is moved in by half a line width), posts and bar are their centre lines.

Template = pitchcam.template.soccer_penalty_area for this stadium's width, plus the halfway line, the centre circle,
the far goal's penalty area, and curves (penalty arc, centre circle) that the solver handles as dense polylines.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pitchcam.camera import Camera, line_distances  # noqa: E402
from pitchcam.marks import keep_smooth, snap  # noqa: E402
from pitchcam.template import Template, soccer_penalty_area  # noqa: E402

HERE = Path(__file__).resolve().parent
VIDEO = ROOT.parent / "video/Nt8198a0acA/source.f616.mp4"
SIZE = (1920, 1080)
PITCH = json.loads((HERE / "pitch.json").read_text()) if (HERE / "pitch.json").exists() else {"length_m": 105.0, "width_m": 68.0}
LENGTH, WIDTH = PITCH["length_m"], PITCH["width_m"]
LW = 0.12  # line width, m

# shots: name -> (first frame, last frame of the shot, contact frame, stretch solved)
SHOTS = {
    "live":       dict(shot=(0, 505),     contact=431,  stretch=(380, 470)),
    "high_wide":  dict(shot=(947, 1227),  contact=1176, stretch=(1120, 1205)),
    "behind":     dict(shot=(1228, 1513), contact=1458, stretch=(1420, 1485)),
    "tight":      dict(shot=(1514, 1933), contact=1732, stretch=(1700, 1760)),
    "side_slow":  dict(shot=(2571, 2858), contact=2704, stretch=(2650, 2760)),
    "low_goal":   dict(shot=(2859, 3098), contact=2924, stretch=(2895, 2960)),
    "pitch_level": dict(shot=(3099, 3353), contact=3160, stretch=(3120, 3195)),
}


def template() -> Template:
    base = soccer_penalty_area(WIDTH, LW)
    h = LW / 2
    touch = WIDTH / 2 - h
    half = LENGTH / 2
    far = LENGTH - h
    lines = dict(base.lines)
    lines["touch_left"] = ((h, touch, 0), (far, touch, 0))
    lines["touch_right"] = ((h, -touch, 0), (far, -touch, 0))
    lines["halfway"] = ((half, -touch, 0), (half, touch, 0))
    box_y = 7.32 / 2 + 16.5 - h
    six_y = 7.32 / 2 + 5.5 - h
    lines["far_goal_line"] = ((far, -touch, 0), (far, touch, 0))
    lines["far_box_front"] = ((LENGTH - 16.5 + h, -box_y, 0), (LENGTH - 16.5 + h, box_y, 0))
    lines["far_box_left"] = ((far, box_y, 0), (LENGTH - 16.5 + h, box_y, 0))
    lines["far_box_right"] = ((far, -box_y, 0), (LENGTH - 16.5 + h, -box_y, 0))
    lines["far_six_front"] = ((LENGTH - 5.5 + h, -six_y, 0), (LENGTH - 5.5 + h, six_y, 0))
    curves = dict(base.curves)
    t = np.linspace(0, 2 * np.pi, 361)
    r = 9.15 - h
    # centre circle: painted line centre at 9.15 - h (laws measure to the outer edge)
    curves["centre_circle"] = np.column_stack([half + r * np.cos(t), r * np.sin(t), 0 * t])
    lm = dict(base.landmarks)
    lm["corner_left"] = (h, touch, 0)
    lm["corner_right"] = (h, -touch, 0)
    lm["centre_spot"] = (half, 0, 0)
    # corner flag tops (1.5 m minimum height by law; flags usually 1.5 m)
    lm["flag_left_top"] = (0, WIDTH / 2, 1.5)
    lm["flag_right_top"] = (0, -WIDTH / 2, 1.5)
    return Template(lines, lm, curves)


T = template()
ALL_FEATURES = list(T.lines) + list(T.curves) + ["penalty_spot"]
ELEVATED = {"post_left", "post_right", "crossbar"}


def curve_distances(cam: Camera, pixels: np.ndarray, pts3: np.ndarray) -> np.ndarray:
    """Unsigned distance (px) from each pixel to the projected 3D polyline."""
    q = cam.project(pts3)
    ok = np.isfinite(q).all(1)
    q = q[ok]
    if len(q) < 2:
        return np.full(len(pixels), 1e3)
    a, b = q[:-1], q[1:]
    ab = b - a
    L = (ab ** 2).sum(1) + 1e-9
    p = pixels[:, None, :]
    t = np.clip(((p - a) * ab).sum(2) / L, 0, 1)
    d = np.linalg.norm(p - (a + t[..., None] * ab), axis=2)
    return d.min(1)


def feature_residual(cam: Camera, name: str, pixels: np.ndarray) -> np.ndarray:
    if name in T.lines:
        return line_distances(cam, pixels, T.lines[name])
    if name in T.curves:
        return curve_distances(cam, pixels, T.curves[name])
    if name in T.landmarks:
        return np.linalg.norm(cam.project(np.array([T.landmarks[name]], float)) - pixels, axis=1)
    raise KeyError(name)


def feature_rms(cam, name, pixels):
    return float(np.sqrt(np.mean(feature_residual(cam, name, np.asarray(pixels, float)) ** 2)))


def sample_feature(cam: Camera, name: str, n=200):
    """Projected samples of a feature (line or curve), inside the picture."""
    if name in T.lines:
        a, b = (np.array(p, float) for p in T.lines[name])
        pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
    elif name in T.curves:
        pts = T.curves[name]
    else:
        pts = np.array([T.landmarks[name]], float)
    c = (pts - cam.position) @ cam.rotation.T
    ok = c[:, 2] > 0.5
    q = cam.project(pts)
    ok &= np.isfinite(q).all(1)
    # keep inside the picture and inside the region where the 1-term lens model is monotonic
    # undistorted radius: a wide lens with k1 < 0 folds far-off points back into the picture, so cut where the lens
    # model stops being monotonic and a little outside the picture corner
    xy = c[:, :2] / np.where(c[:, 2:] > 0.05, c[:, 2:], 1)
    r = np.hypot(*xy.T)
    rmax = 1.3 * np.hypot(*SIZE) / 2 / cam.focal
    if cam.k1 < 0:
        rmax = min(rmax, 0.9 / np.sqrt(-3 * cam.k1))
    ok &= r < rmax
    return q, ok


class Frames:
    def __init__(self):
        self.cap = cv2.VideoCapture(str(VIDEO))
        self.cache = {}
        self.pos = -1

    def get(self, n):
        if n in self.cache:
            return self.cache[n]
        if n != self.pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, im = self.cap.read()
        self.pos = n
        if len(self.cache) > 300:
            self.cache.pop(next(iter(self.cache)))
        self.cache[n] = im
        return im


def grey_of(im):
    """Grey for paint snapping: the min over channels keeps white paint bright and turns grass dark."""
    return im.min(axis=2)


def snap_feature(grey, trace, reach=10, curved=False):
    """Paint-centre pixels along a rough polyline (pitchcam.marks.snap), outliers dropped."""
    s = snap(grey, np.asarray(trace, float), reach)
    if len(s) < 8:
        return s
    if curved:
        return s
    return keep_smooth(s)


def cam_json(c: Camera):
    return dict(position=[round(float(v), 4) for v in c.position], rotation=np.round(c.rotation, 7).tolist(),
                focal=round(float(c.focal), 3), k1=round(float(c.k1), 6), size=list(c.size))


def cam_of(d):
    return Camera(float(d["focal"]), np.array(d["rotation"], float), np.array(d["position"], float), tuple(d.get("size", SIZE)), float(d.get("k1", 0.0)))
