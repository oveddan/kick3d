"""A camera is held only by painted lines that run both ways on the pitch, and lines that all miss move its place
(pipeline/whole_move/sparse_cameras.py).

In a program of its own: the modules of pipeline/whole_move/ have names that others here use too.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PIPELINE = Path(__file__).resolve().parent.parent / "pipeline"
START = """
import json, sys
sys.path[:0] = [%r, %r]
import numpy as np
import sparse_cameras
from refine import points3
from pitchcam.camera import Camera

def camera_at(place, looked_at, focal):
    place, forward = np.array(place, float), np.subtract(looked_at, place)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return Camera(focal, np.array([right, np.cross(forward, right), forward]), place, (1920, 1080), 0.0)

def seen_by(camera, names):
    lines = {}
    for name in names:
        pixels = camera.project(points3(name, 800))
        inside = (pixels > 0).all(1) & (pixels < [1920, 1080]).all(1)
        lines[name] = pixels[inside][::8]
    return lines

camera = camera_at([52, -70, 20], [14, 2, 0], 2200)
low_camera = lambda height: camera_at([44, 0, height], [0, 0, 0], 1900)  # behind the play, near the grass
""" % (str(PIPELINE / "whole_move"), str(PIPELINE / "passer"))
IS_HELD = START + """
names, height = sys.argv[1].split("@")
camera = low_camera(float(height)) if height else camera
print(json.dumps(sparse_cameras.why_not_held(camera, seen_by(camera, names.split(",")))))
"""
HOLD = START + """
names = sys.argv[1].split(",")
view = object.__new__(sparse_cameras.View)
view.pictures, view.cameras, view.lines, view.not_held, view.held_since_fit = {7: None}, {7: camera}, {}, {}, 0
sparse_cameras.find_lines = lambda picture, now, reach: seen_by(camera, names)
held = view.hold(7)
print(json.dumps(dict(held=held, has_lines=7 in view.lines, not_held=list(view.not_held.items()), same=view.cameras[7] is camera,
                      why=sparse_cameras.reasons(len(view.not_held), 0, 1, []))))
"""
OTHER_PLACE = START + """
place, off = [52, -70, 20], [17, -17, 6]  # the camera's place, and how wrong it is at first
looks = {0: ([6, 2, 0], 3000), 1: ([8, 4, 0], 2900), 2: ([10, 6, 0], 2800), 3: ([12, 8, 0], 2700), 4: ([26, 6, 0], 2300)}
true = {frame: camera_at(place, *look) for frame, look in looks.items()}
def first_guess(frame):
    looked_at, focal = looks[frame]
    guess = np.add(place, off)
    nearer = np.linalg.norm(np.subtract(guess, looked_at)) / np.linalg.norm(np.subtract(place, looked_at))
    return camera_at(guess, looked_at, focal * nearer)
NEAR = ["goal_line", "six_front", "six_left"]  # met near the goal; further out also:
MORE = ["six_right", "box_front", "box_left", "box_right", "touch_left", "arc"]
sparse_cameras.find_lines = lambda frame, now, reach: {
    name: pixels for name, pixels in seen_by(true[frame], NEAR + (MORE if frame == 4 else [])).items() if len(pixels) > 5}
view = object.__new__(sparse_cameras.View)
view.pictures = {frame: frame for frame in looks}
view.cameras, view.lines, view.not_held, view.held_since_fit = {}, {}, {}, 0
refit, view.refit = view.refit, lambda: None
for frame in range(4):
    view.cameras[frame] = first_guess(frame)
    assert view.hold(frame), frame
view.refit = refit
view.cameras[4] = first_guess(4)
camera, lines = sparse_cameras.put_on_lines(4, view.cameras[4])
far = lambda: float(np.linalg.norm(view.cameras[4].position - place))
before = [sparse_cameras.middle_miss(camera, lines), far()]
held = view.hold(4)
print(json.dumps(dict(held=held, before=before, after=[sparse_cameras.middle_miss(view.cameras[4], view.lines[4]), far()] if held else None)))
"""
STATE = dict(
    video="none.mp4", run="none.jsonl", frames_per_second=50.0, shots=[0], left_out={}, window=[-5.0, 2.5],
    kick_frame={"0": 7}, shot_range={"0": [0, 20]}, shot_speed={}, cuts=[], frames_read=20,
    launch_place=[0.0, 0.0, 0.0], launch_velocity=[0.0, 0.0, 0.0], followed=[], scorer_wears_white=False)


def answer_of(program: str, lines: str, folder: Path) -> object:
    """What the program prints for a camera that sees these lines."""
    (folder / "state.json").write_text(json.dumps(STATE))
    answer = subprocess.run([sys.executable, "-B", "-c", program, lines], capture_output=True, text=True, check=False,
                            env={**os.environ, "KICK3D_WHOLE_MOVE": str(folder)})
    assert answer.returncode == 0, answer.stderr
    return json.loads(answer.stdout.splitlines()[-1])


HELD, ONE_WAY, HARDLY_MOVE = "", "one way", "hardly move"


@pytest.mark.parametrize(("lines", "why_not"), [
    ("six_left,six_right", ONE_WAY),
    ("box_left,box_right,six_left,six_right", ONE_WAY),  # however many
    ("goal_line,six_front,box_front", ONE_WAY),
    ("box_right,six_left,six_right,six_front", HELD),
    ("goal_line,box_left", HELD),
    ("box_front,arc", HELD),  # a curve runs both ways
])
def test_only_lines_both_ways_hold_a_camera(lines: str, why_not: str, tmp_path: Path) -> None:
    assert answer_of(IS_HELD, lines + "@", tmp_path) == why_not


@pytest.mark.parametrize(("lines", "height", "why_not"), [
    ("goal_line,box_left", 1.5, HELD),  # a slide of a meter moves the goal line by 1900 * 1.5 / 44 ** 2 = 1.5 pixels
    ("goal_line,six_front", 1.5, ONE_WAY),
    ("box_left,box_right", 1.5, ONE_WAY),
    ("goal_line,box_left", 0.3, HARDLY_MOVE),  # 0.3 pixels: they cross, but nobody could tell
])
def test_a_camera_near_the_grass_is_held_by_lines_that_cross(
        lines: str, height: float, why_not: str, tmp_path: Path) -> None:
    assert answer_of(IS_HELD, "%s@%s" % (lines, height), tmp_path) == why_not


def test_a_picture_with_parallel_lines_only_counts_as_one_without_lines(tmp_path: Path) -> None:
    refused = answer_of(HOLD, "box_left,box_right,six_left,six_right", tmp_path)
    why = refused.pop("why")
    assert len(why) == 1 and why[0].startswith("in 1 of the 1 pictures") and "one way only" in why[0]
    assert refused == dict(held=False, has_lines=False, not_held=[[7, "one way"]], same=True)


def test_a_picture_with_crossing_lines_is_held(tmp_path: Path) -> None:
    held = answer_of(HOLD, "box_left,box_right,six_left,goal_line", tmp_path)
    assert held["held"] and held["has_lines"] and not held["not_held"] and not held["why"]


def test_lines_that_all_miss_move_the_camera_to_another_place(tmp_path: Path) -> None:
    """From near the goal the wrong place was good enough; where more of the pitch is seen, it is found out."""
    answer = answer_of(OTHER_PLACE, "", tmp_path)
    assert answer["before"][0] > 2.5 and answer["before"][1] > 10  # pixels, meters
    assert answer["held"]
    assert answer["after"][0] < 0.5 and answer["after"][1] < 1
