"""Check only: how far our cameras are from those of a stored scene, picture by picture.

    pipeline/workflow/.venv/bin/python -B pipeline/whole_move/compare_cameras.py FOLDER pipeline/live/out/scenes/k3d-NAME.json

For a grid of pixels low in the picture, the places on the grass both cameras give are held against
each other, metres (the middle of the grid, by second of the move).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pitchcam.camera import Camera  # noqa: E402

PIXELS = np.array([[x, y] for x in (300, 960, 1620) for y in (450, 700, 950)], float)


def main() -> None:
    """Prints a row a view."""
    folder, scene = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    ours = pickle.loads((folder / "long_cams.pkl").read_bytes())
    for view in scene["views"]:
        if view["shot"] not in ours:
            continue
        made = ours[view["shot"]]["cams"]
        by_second: dict[int, list[float]] = {}
        for seconds, frame, numbers in zip(view["times"], view["frames"], view["cameras"]):
            if numbers is None or frame not in made:
                continue
            stored = Camera(numbers[12], np.reshape(numbers[3:12], (3, 3)), np.array(numbers[:3]),
                            (1920, 1080), numbers[13])
            mine = made[frame]
            camera = Camera(mine["focal"], np.array(mine["rotation"]), np.array(mine["position"]),
                            (1920, 1080), mine["k1"])
            apart = np.linalg.norm(stored.on_ground(PIXELS) - camera.on_ground(PIXELS), axis=1)
            by_second.setdefault(int(np.floor(seconds)), []).append(float(np.median(apart)))
        print("shot", view["shot"], {second: round(float(np.median(values)), 2)
                                     for second, values in sorted(by_second.items())})


if __name__ == "__main__":
    main()
