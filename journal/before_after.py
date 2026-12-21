"""Draw two skeletons on the same crops, before on top and after below.

Usage: uv run python journal/before_after.py BEFORE.json[:key] AFTER.json[:key] CAMERAS.json OUT.jpg [view,view,...]
key picks a result inside the file, such as result1. Without one, the file's "joints" are used.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pitchcam.camera import Camera  # noqa: E402

WHITE, YELLOW, RED, BLUE = (255, 255, 255), (0, 220, 255), (60, 60, 255), (255, 160, 40)
BONES = [
    ("head", "reach_sho", WHITE), ("reach_sho", "reach_elb", WHITE), ("reach_elb", "reach_wri", WHITE),
    ("reach_sho", "kick_hip", YELLOW), ("reach_sho", "trail_hip", YELLOW),
    ("kick_hip", "kick_knee", RED), ("kick_knee", "kick_ank", RED),
    ("trail_hip", "trail_knee", BLUE), ("trail_knee", "trail_ank", BLUE),
]
CROPS = {"live": (395, 465, 240), "side": (900, 395, 220), "goal": (1170, 215, 200), "front": (400, 510, 300), "low": (760, 300, 600)}
SIZE = 600


def load(spec):
    path, _, key = spec.partition(":")
    data = json.loads(Path(path).read_text())
    joints = data[key] if key else data["joints"]
    return {name: np.array(j["xyz"] if isinstance(j, dict) else j, float) for name, j in joints.items()}


def camera(c):
    return Camera(c["focal"], np.array(c["rotation"]), np.array(c["position"]), tuple(c["size"]), c["k1"])


def panel(view, cam, joints, label):
    x, y, side = CROPS[view]
    image = cv2.imread(str(ROOT / f"frames/bicycle/{view}.png"))[y : y + side, x : x + side]
    image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    at = {n: tuple(int(round(v)) for v in (cam.project(p[None])[0] - [x, y]) * SIZE / side) for n, p in joints.items()}
    for a, b, colour in BONES:
        if a in at and b in at:
            cv2.line(image, at[a], at[b], colour, 4, cv2.LINE_AA)
    for name, point in at.items():
        cv2.circle(image, point, 12 if name == "ball" else 5, (0, 255, 255), 2 if name == "ball" else -1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (SIZE, 36), (0, 0, 0), -1)
    cv2.putText(image, f"{label}: {view}", (10, 26), 0, 0.8, WHITE, 2, cv2.LINE_AA)
    return image


def main():
    before, after, cameras, out = sys.argv[1:5]
    views = sys.argv[5].split(",") if len(sys.argv) > 5 else ["live", "side", "front"]
    cams = json.loads(Path(cameras).read_text())
    rows = [np.hstack([panel(v, camera(cams[v]), load(s), label) for v in views]) for s, label in ((before, "Before"), (after, "After"))]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
