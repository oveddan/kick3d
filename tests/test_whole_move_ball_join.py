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


# ---- beyond a hole of six instants: the ball rolls from instant -3 to the shot, at -3 it is at [12.5, 0, 0.11]
NEAR_SHOT = rolling(-1, -2, -3)


def test_across_a_longer_hole_one_place_alone_is_not_taken(tmp_path):
    lone = {-10: [12.5, 12.0, 0.11]}
    assert instants_joined(tmp_path, {**NEAR_SHOT, **lone}, last=-20) == [-3, -2, -1, 0]


def test_across_a_longer_hole_two_places_are_not_enough(tmp_path):
    assert instants_joined(tmp_path, rolling(-1, -2, -3, -10, -11), last=-20) == [-3, -2, -1, 0]


@pytest.mark.parametrize("meters_away", [28.0, 8.0])
def test_across_a_longer_hole_a_ball_that_lies_still_elsewhere_is_not_taken(tmp_path, meters_away):
    still = {instant: [12.5, meters_away, 0.11] for instant in range(-17, -9)}
    assert instants_joined(tmp_path, {**NEAR_SHOT, **still}, last=-20) == [-3, -2, -1, 0]


def test_a_ball_that_lies_still_where_it_was_lost_is_the_same_ball(tmp_path):
    still = {instant: [12.5, 0.0, 0.11] for instant in range(-17, -9)}
    assert instants_joined(tmp_path, {**NEAR_SHOT, **still}, last=-20) == [*range(-17, -9), -3, -2, -1, 0]


def test_a_ball_found_again_on_the_same_motion_is_taken_without_a_wrong_place_in_it(tmp_path):
    """A pass at 15 m/s that one view loses for a second; at -11 the views meet 3 m beside it."""
    coming = {instant: [12.5 + 2.4 * (-3 - instant), 0.0, 0.11] for instant in (-10, -12, -13, -14)}
    wrong = {-11: [31.7, 3.0, 0.11]}
    joined = instants_joined(tmp_path, {**NEAR_SHOT, **coming, **wrong}, last=-20)
    assert joined == [-14, -13, -12, -10, -3, -2, -1, 0]
