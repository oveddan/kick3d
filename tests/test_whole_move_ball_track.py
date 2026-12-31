"""What becomes of a wrong place of the ball, of a ball that lies about, and of a short hole (pipeline/whole_move/ball_track.py).

In a program of its own: the modules of pipeline/whole_move/ have names that others here use too.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

PIPELINE = Path(__file__).resolve().parent.parent / "pipeline"
STATE = dict(
    video="none.mp4", run="none", frames_per_second=25.0, shots=[1, 2], kick_frame={"1": 200, "2": 700},
    shot_range={"1": [0, 300], "2": [500, 800]}, window=[-5.0, 2.5], followed=["scorer"],
    launch_place=[11.0, 0.0, 0.11], launch_velocity=[0.0, 0.0, 0.0], shot_speed={}, scorer_wears_white=True)
PROGRAM = """
import json, sys
sys.path[:0] = [%r, %r]
import ball_track
name, given = json.loads(sys.argv[1])
print(json.dumps(getattr(ball_track, name)(*given)))
""" % (str(PIPELINE / "whole_move"), str(PIPELINE / "passer"))
STEP = 0.04  # seconds
CAMERA = [0.0, -50.0, 10.0]


def result_of(folder: Path, name: str, *given: Any) -> Any:
    """What a function of ball_track.py gives back."""
    (folder / "state.json").write_text(json.dumps(STATE))
    (folder / "clocks.json").write_text(json.dumps(dict(late={"1": 0.0, "2": 0.0})))
    done = subprocess.run(
        [sys.executable, "-B", "-c", PROGRAM, json.dumps([name, given])],
        env={**os.environ, "KICK3D_WHOLE_MOVE": str(folder)}, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def point_at(seconds: float, *place: float) -> dict:
    """A measured point."""
    return dict(t=round(seconds, 3), xyz=list(place), kind="measured", views=["1", "2"], miss_cm={})


def cross_at(seconds: float) -> list[float]:
    """A cross at 19 m/s."""
    return [1.5, 16.0 - 19.0 * (seconds + 2.0), 0.3]


def cross(*instants: int) -> list[dict]:
    """The cross at these instants of STEP."""
    return [point_at(instant * STEP, *cross_at(instant * STEP)) for instant in instants]


def answer_of(points: list[dict], *touched: float) -> dict:
    """An answer of kick3d-ball-track."""
    return dict(ball=points, touches=[dict(t=seconds, kind="touch") for seconds in touched],
                quality=dict(fitted=0))


def times_of(answer: dict) -> list[float]:
    """When the ball has a place."""
    return [point["t"] for point in answer["ball"]]


# ---- wild points
def test_a_wrong_place_does_not_take_the_good_one_beside_it_with_it(tmp_path):
    """The Pulisic cross: at -1.92 s two views have a spare ball, and the good place at -1.88 s is only 0.04 s on."""
    points = [point_at(-1.96, 1.532, 15.761, 0.145), point_at(-1.92, 1.307, 16.525, 0.362),
              point_at(-1.88, 1.759, 14.305, 0.827), point_at(-1.84, 1.931, 13.647, 1.122),
              point_at(-1.80, 2.020, 13.075, 1.383)]
    assert result_of(tmp_path, "wild_points", points) == [-1.92]


def test_two_wrong_places_apart_are_both_left_out(tmp_path):
    points = cross(*range(-60, -40))
    points[5]["xyz"], points[12]["xyz"] = [9.0, 0.0, 0.1], [-9.0, 30.0, 0.1]
    kept = result_of(tmp_path, "without_wild_points", answer_of(points, points[5]["t"], points[9]["t"]))
    assert set(times_of(answer_of(points))) - set(times_of(kept)) == {points[5]["t"], points[12]["t"]}
    assert [touch["t"] for touch in kept["touches"]] == [points[9]["t"]]


def test_a_flight_without_a_wrong_place_stays_whole(tmp_path):
    assert result_of(tmp_path, "wild_points", cross(*range(-60, -40))) == []


# ---- a ball that lies still
def sighting(instant: int, *places: list[float]) -> dict:
    """A picture of one view with finds of balls at these places."""
    return dict(shot="1", t=instant * STEP, pos=CAMERA, finds=[
        dict(ray=[there - here for there, here in zip(place, CAMERA)]) for place in places])


SPARE = [-6.0, 14.0, 0.11]
CROSSING = range(-60, -40)


def rough_path() -> dict[str, list[float]]:
    """ball_rough.json of the cross, at one instant wrongly at the spare ball."""
    path = {str(round(instant * STEP, 3)): cross_at(instant * STEP) for instant in CROSSING}
    return {**path, str(round(-52 * STEP, 3)): SPARE}


def test_a_ball_that_lies_still_while_the_other_moves_is_not_used(tmp_path):
    seen = [sighting(instant, cross_at(instant * STEP), SPARE) for instant in CROSSING]
    left = result_of(tmp_path, "without_lying_balls", seen, rough_path())
    assert [row["finds"] for row in left] == [row["finds"][:1] for row in seen]


def test_the_ball_in_play_may_lie_still(tmp_path):
    still = {str(round(instant * STEP, 3)): SPARE for instant in CROSSING}
    seen = [sighting(instant, SPARE) for instant in CROSSING]
    assert result_of(tmp_path, "without_lying_balls", seen, still) == seen


def test_two_finds_on_one_line_are_not_enough(tmp_path):
    seen = [sighting(instant, SPARE) if instant in (-58, -45) else sighting(instant) for instant in CROSSING]
    assert result_of(tmp_path, "without_lying_balls", seen, rough_path()) == seen


def test_without_a_path_every_find_stays(tmp_path):
    seen = [sighting(instant, SPARE) for instant in CROSSING]
    assert result_of(tmp_path, "without_lying_balls", seen, {}) == seen


# ---- short holes
def test_a_hole_of_two_instants_is_filled_and_says_so(tmp_path):
    filled = result_of(tmp_path, "with_short_holes_filled", answer_of(cross(-50, -49, -46, -45), -49 * STEP))
    assert times_of(filled) == [-2.0, -1.96, -1.92, -1.88, -1.84, -1.8]
    assert [point["kind"] for point in filled["ball"]] == ["measured"] * 2 + ["filled"] * 2 + ["measured"] * 2
    for point in filled["ball"]:
        assert point["xyz"] == pytest.approx(cross_at(point["t"]), abs=0.001)
    assert filled["quality"]["filled"] == [-1.92, -1.88]


@pytest.mark.parametrize("points, touched", [
    (cross(-50, -46), []),  # three instants
    (cross(-50, -47), [-1.93]),  # somebody touched it in there
    (cross(-1, 1), []),  # the shot itself
    ([*cross(-50), point_at(-1.92, 9.0, 0.0, 0.1)], []),  # no ball is so fast
])
def test_no_other_hole_is_filled(tmp_path, points, touched):
    answer = answer_of(points, *touched)
    assert result_of(tmp_path, "with_short_holes_filled", answer) == answer
