"""How long a hole the ball's path may cross before the shot and after it (pipeline/whole_move/ball_join.py).

In a program of its own: the modules of pipeline/whole_move/ have names that others here use too.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PIPELINE = Path(__file__).resolve().parent.parent / "pipeline"
STATE = dict(
    video="none.mp4", run="none", frames_per_second=25.0, shots=[1, 2], kick_frame={"1": 200, "2": 700},
    shot_range={"1": [0, 300], "2": [500, 800]}, window=[-5.0, 2.5], followed=["scorer"],
    launch_place=[11.0, 0.0, 0.11], launch_velocity=[0.0, 0.0, 0.0], shot_speed={}, scorer_wears_white=True)
PROGRAM = """
import json, sys
sys.path[:0] = [%r, %r]
import numpy as np
import ball_join
asked = json.loads(sys.argv[1])
search = object.__new__(ball_join.Joined)
search.met, search.spare, search.tell = {0: np.array([11.0, 0.0, 0.11])}, [], lambda *told: None
places = {int(instant) * ball_join.STEPS_APART: np.array(place) for instant, place in asked["places"].items()}
search.places_at = lambda step: [ball_join.Place(places[step], 2)] if step in places else []
search.join(asked["last"] * ball_join.STEPS_APART)
print(json.dumps(sorted(step // ball_join.STEPS_APART for step in search.met)))
""" % (str(PIPELINE / "whole_move"), str(PIPELINE / "passer"))


def instants_joined(folder: Path, places: dict[int, list[float]], last: int) -> list[int]:
    """The instants on the path from the shot, 0, to `last`, when the ball is only seen at these places."""
    (folder / "state.json").write_text(json.dumps(STATE))
    (folder / "clocks.json").write_text(json.dumps(dict(late={"1": 0.0, "2": 0.0})))
    done = subprocess.run(
        [sys.executable, "-B", "-c", PROGRAM, json.dumps(dict(places=places, last=last))],
        env={**os.environ, "KICK3D_WHOLE_MOVE": str(folder)}, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def rolling(*instants: int) -> dict[int, list[float]]:
    """A ball that rolls slowly, seen at these instants."""
    return {instant: [11.0 - 0.5 * instant, 0.0, 0.11] for instant in instants}


@pytest.mark.parametrize("left_out, is_crossed", [(4, True), (6, True), (7, False)])
def test_before_the_shot_a_hole_of_six_instants_is_crossed(tmp_path, left_out, is_crossed):
    beyond = [-(left_out + 2 + number) for number in range(6)]
    joined = instants_joined(tmp_path, rolling(-1, *beyond), last=-20)
    assert joined == sorted([0, -1, *(beyond if is_crossed else [])])


@pytest.mark.parametrize("left_out, is_crossed", [(4, True), (5, False)])
def test_after_the_shot_only_a_hole_of_four_is_crossed(tmp_path, left_out, is_crossed):
    beyond = [left_out + 2 + number for number in range(6)]
    joined = instants_joined(tmp_path, rolling(1, *beyond), last=15)
    assert joined == [0, 1, *(beyond if is_crossed else [])]


def test_across_a_hole_no_place_is_taken_that_a_ball_cannot_come_from(tmp_path):
    too_far = {instant: [60.0, 30.0, 0.11] for instant in range(-13, -7)}  # 55 m away, 1.12 s earlier
    assert instants_joined(tmp_path, {**rolling(-1), **too_far}, last=-15) == [-1, 0]
