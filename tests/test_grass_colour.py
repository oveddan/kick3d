"""Painted lines are found on turf of any green: pale, vivid, half in the shade, mown in stripes (pipeline/live/cam/paint.py).

In a program of its own: the modules of pipeline/live/cam/ have names that others here use too. The pictures are
made up: a pitch seen by a known camera, turf of one color with a little noise, white lines 12 cm wide.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LOOK = """
import json, sys
sys.path[:0] = [%r, %r, %r]
import solve
solve.warm()
import cv2, numpy as np, paint
from pitchcam.camera import Camera
from common import T

def camera_at(place, looked_at, focal):
    place, forward = np.array(place, float), np.subtract(looked_at, place)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return Camera(focal, np.array([right, np.cross(forward, right), forward]), place, (1920, 1080), 0.0)

camera = camera_at([40, -60, 18], [10, 0, 0], 1900)
rows, columns = np.mgrid[0:1080, 0:1920]
pixels = np.column_stack([columns.ravel(), rows.ravel()]).astype(float)
ground = camera.on_ground(pixels)
ground = np.where(np.isfinite(ground), ground, 1e6)
on_pitch = ((ground[:, 0] > -4) & (ground[:, 0] < 109) & (np.abs(ground[:, 1]) < 38)).reshape(1080, 1920)
noise = np.random.default_rng(0)

def in_bgr(look):
    return tuple(int(part) for part in cv2.cvtColor(np.uint8([[look]]), cv2.COLOR_HSV2BGR)[0, 0])

def picture_of(looks, stand, patches):
    # looks: [(hue, saturation, brightness)] of the turf from left to right, in equal parts; patches: [(look, left, top, right, bottom)] in front of it
    hsv = np.zeros((1080, 1920, 3), np.uint8)
    hsv[...] = stand
    edges = np.linspace(0, 1920, len(looks) + 1).astype(int)
    for look, left, right in zip(looks, edges, edges[1:]):
        hsv[:, left:right][on_pitch[:, left:right]] = look
    picture = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    for name in paint.GROUND_LINES:
        start, end = (np.array(point, float) for point in T.lines[name])
        along = (end - start) / np.linalg.norm(end - start)
        side = np.array([-along[1], along[0], 0]) * 0.06
        places = start + np.linspace(0, 1, 200)[:, None] * (end - start)
        seen = np.concatenate([camera.project(places + side), camera.project(places - side)[::-1]])
        cv2.fillPoly(picture, [np.round(seen * 16).astype(np.int32)], (225, 225, 225), cv2.LINE_AA, 4)
    for look, left, top, right, bottom in patches:
        picture[top:bottom, left:right] = in_bgr(look)
    picture = cv2.GaussianBlur(picture, (0, 0), 1.0) + noise.normal(0, 2, picture.shape)  # as a broadcast blurs it
    return np.clip(picture, 0, 255).astype(np.uint8)

asked = json.loads(sys.argv[1])
picture = picture_of(**asked)
found = {}
for name in paint.GROUND_LINES:
    pixels = paint.snap(picture, camera, name, reach=10)
    if pixels is not None:
        start, end = (camera.project(np.array([point], float))[0] for point in T.lines[name])
        across = np.array([start[1] - end[1], end[0] - start[0]]) / np.linalg.norm(end - start)
        found[name] = float(np.abs((pixels - start) @ across).max())
grass = paint.grass(picture)
in_patches = [float(grass[top + 8:bottom - 8, left + 8:right - 8].mean()) for _, left, top, right, bottom in asked["patches"]]
print(json.dumps(dict(found=found, grass_in_stand=float(grass[~on_pitch].mean()), grass_in_patches=in_patches)))
""" % tuple(str(ROOT / "pipeline" / folder) for folder in ("live/cam", "live", "."))
Look = tuple[int, int, int]
STAND = (110, 40, 70)
SEEN = {"goal_line", "six_front", "six_right", "six_left", "box_front", "box_right", "box_left"}


def lines_on(*looks: Look, stand: Look = STAND, patches: tuple = ()) -> dict:
    """What is found on turf of these colors, OpenCV's hue, saturation and brightness, from left to right.
    patches: (look, left, top, right, bottom) of what stands in front of the turf."""
    asked = json.dumps(dict(looks=looks, stand=stand, patches=patches))
    answer = subprocess.run([sys.executable, "-B", "-c", LOOK, asked], capture_output=True, text=True, check=False)
    assert answer.returncode == 0, answer.stderr
    return json.loads(answer.stdout.splitlines()[-1])


@pytest.mark.parametrize("turf", [
    pytest.param([(44, 95, 120)], id="pale"),
    pytest.param([(40, 60, 130)], id="very pale, in winter"),
    pytest.param([(40, 250, 130)], id="vivid"),
    pytest.param([(64, 120, 110)], id="bluish"),
    pytest.param([(28, 120, 130)], id="yellowish"),
    pytest.param([(42, 180, 140), (46, 85, 60)], id="half in the shade"),
    pytest.param([(41, 130, 140), (43, 100, 110)] * 4, id="mown in stripes"),
])
def test_lines_are_found_on_turf_of_any_green(turf: list[tuple[int, int, int]]) -> None:
    seen = lines_on(*turf)
    assert SEEN <= set(seen["found"]), "not found: %s" % (SEEN - set(seen["found"]))
    assert max(seen["found"].values()) < 1.5  # pixels from where the line was drawn
    assert seen["grass_in_stand"] < 0.05


def test_white_lines_on_gray_ground_are_not_taken_for_a_pitch() -> None:
    seen = lines_on((44, 12, 120))
    assert not seen["found"]


def test_a_green_board_that_fills_most_of_the_picture_does_not_shut_out_the_turf() -> None:
    """The commonest green is then the board's. What is left of the turf has the goal area and its lines."""
    board = (66, 200, 120)
    seen = lines_on((42, 130, 120), stand=board, patches=((board, 1350, 0, 1920, 1080), (board, 0, 860, 1920, 1080)))
    assert SEEN <= set(seen["found"]), "not found: %s" % (SEEN - set(seen["found"]))
    assert max(seen["found"].values()) < 1.5


def test_skin_is_not_grass_on_yellowish_turf() -> None:
    skins = ((8, 120, 190), (12, 120, 190), (16, 110, 170))
    patches = tuple((skin, 1400 + 120 * number, 650, 1480 + 120 * number, 850) for number, skin in enumerate(skins))
    seen = lines_on((28, 120, 130), patches=patches)
    assert SEEN <= set(seen["found"])
    assert max(seen["grass_in_patches"]) < 0.01
