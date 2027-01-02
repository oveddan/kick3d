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
import importlib, json, sys
sys.path[:0] = [%r, %r]
module, name, given = json.loads(sys.argv[1])
print(json.dumps(getattr(importlib.import_module(module), name)(*given)))
""" % (str(PIPELINE / "whole_move"), str(PIPELINE / "passer"))
MAIN_PROGRAM = """
import json, sys
sys.path[:0] = [%r, %r]
import ball_track
def answer_to(track, request):
    (ball_track.OUT / "asked.json").write_text(json.dumps(request))
    return [json.loads(sys.argv[1])]
ball_track.ask, ball_track.settle_clocks = answer_to, lambda: None
ball_track.main()
""" % (str(PIPELINE / "whole_move"), str(PIPELINE / "passer"))
LEAVE_OUT_PROGRAM = """
import json, sys
sys.path[:0] = [%r, %r]
import scene
made = json.loads(sys.argv[1])
scene.leave_out(made, {"ball"})
print(json.dumps(made))
""" % (str(PIPELINE / "whole_move"), str(PIPELINE / "passer"))
STEP = 0.04  # seconds
CAMERA = [0.0, -50.0, 10.0]


def run(folder: Path, program: str, given: Any) -> str:
    """What a program prints that has this folder as its whole move."""
    (folder / "state.json").write_text(json.dumps(STATE))
    (folder / "clocks.json").write_text(json.dumps(dict(late={"1": 0.0, "2": 0.0})))
    done = subprocess.run(
        [sys.executable, "-B", "-c", program, json.dumps(given)],
        env={**os.environ, "KICK3D_WHOLE_MOVE": str(folder)}, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout


def result_of(folder: Path, name: str, *given: Any, module: str = "ball_track") -> Any:
    """What a function of pipeline/whole_move/ gives back."""
    return json.loads(run(folder, PROGRAM, [module, name, given]).strip().splitlines()[-1])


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


def test_from_the_shot_on_another_rule_says_what_is_wrong(tmp_path):
    points = cross(*range(-10, 10))
    points[9]["xyz"] = points[15]["xyz"] = [40.0, 0.0, 0.1]  # at -0.04 s, with the shot after it, and 0.2 s
    assert result_of(tmp_path, "wild_points", points) == []


# ---- a ball that lies still
def sighting(instant: int, *places: list[float], late: float = 0.0) -> dict:
    """A picture of one view with finds of balls at these places."""
    return dict(shot="1", t=instant * STEP + late, pos=CAMERA, finds=[
        dict(ray=[there - here for there, here in zip(place, CAMERA)]) for place in places])


SPARE = [-6.0, 14.0, 0.11]
CROSSING = range(-60, -40)


def rough_path() -> dict[str, list[float]]:
    """ball_rough.json of the cross, at one instant wrongly at the spare ball."""
    path = {str(round(instant * STEP, 3)): cross_at(instant * STEP) for instant in CROSSING}
    return {**path, str(round(-52 * STEP, 3)): SPARE}


def finds_left(folder: Path, seen: list[dict], rough: dict[str, list[float]]) -> list[int]:
    """How many finds each picture still has."""
    return [len(row["finds"]) for row in result_of(folder, "without_lying_balls", seen, rough)]


def test_a_ball_that_lies_still_beside_the_one_in_play_is_not_used(tmp_path):
    """Not even in the picture that has only the ball that lies still, as at the Pulisic cross."""
    seen = [sighting(instant, SPARE) if instant == -50 else sighting(instant, cross_at(instant * STEP), SPARE)
            for instant in CROSSING]
    left = result_of(tmp_path, "without_lying_balls", seen, rough_path())
    assert [row["finds"] for row in left] == [
        [] if instant == -50 else row["finds"][:1] for instant, row in zip(CROSSING, seen)]


@pytest.mark.parametrize("late", [0.0, 0.013, 0.02])
@pytest.mark.parametrize("wrong", [1, 2, 3, 6, 10])
@pytest.mark.parametrize("moves", [False, True])
def test_a_ball_at_rest_is_never_left_out(tmp_path, wrong, late, moves):
    """Before a free kick: the rough path is elsewhere for some instants, or follows something else there, which
    the view also finds. The times of the pictures are not those of the path."""
    ball = [5.0, 20.0, 0.11]
    elsewhere = {instant: [-6.0 + 0.3 * (instant + 60) * moves, 14.0, 0.11] for instant in range(-60, -60 + wrong)}
    rough = {str(round(instant * STEP, 3)): elsewhere.get(instant, ball) for instant in range(-75, -20)}
    seen = [sighting(instant, ball, *([elsewhere[instant]] if instant in elsewhere else []), late=late)
            for instant in range(-75, -20)]
    left = result_of(tmp_path, "without_lying_balls", seen, rough)
    assert all(row["finds"][0] == given["finds"][0] for row, given in zip(left, seen))


def test_a_still_find_alone_in_its_pictures_stays(tmp_path):
    """It may be the ball, and the path wrong."""
    seen = [sighting(instant, SPARE) for instant in CROSSING]
    assert finds_left(tmp_path, seen, rough_path()) == [1] * len(seen)


def test_two_pictures_are_not_enough(tmp_path):
    seen = [sighting(instant, cross_at(instant * STEP), *([SPARE] if instant in (-58, -45) else []))
            for instant in CROSSING]
    assert finds_left(tmp_path, seen, rough_path()) == [len(row["finds"]) for row in seen]


def test_a_find_that_moves_is_not_one_that_lies_still(tmp_path):
    """Half a metre from picture to picture, across the line of sight."""
    seen = [sighting(instant, cross_at(instant * STEP), [-20.0 + 0.5 * (instant + 60), 14.0, 0.11])
            for instant in CROSSING]
    assert finds_left(tmp_path, seen, rough_path()) == [2] * len(seen)


def test_while_the_path_rests_a_second_still_ball_stays(tmp_path):
    seen = [sighting(instant, [5.0, 20.0, 0.11], SPARE) for instant in CROSSING]
    rough = {str(round(instant * STEP, 3)): [5.0, 20.0, 0.11] for instant in CROSSING}
    assert finds_left(tmp_path, seen, rough) == [2] * len(seen)


def rolling_at(instant: int, aside: float = 0.0) -> list[float]:
    """A ball that rolls across the picture, half a metre from picture to picture, up to SPARE's side."""
    return [SPARE[0] - 10.0 + 0.5 * (instant + 60) + aside, SPARE[1], SPARE[2]]


def test_a_still_find_stays_where_the_path_comes_near_it(tmp_path):
    """Within a metre it may be the ball in play."""
    seen = [sighting(instant, rolling_at(instant), SPARE) for instant in CROSSING]
    rough = {str(round(instant * STEP, 3)): rolling_at(instant) for instant in CROSSING}
    assert finds_left(tmp_path, seen, rough) == [1] * 18 + [2] * 2


def test_a_find_that_is_not_on_the_path_says_nothing_of_the_still_one(tmp_path):
    seen = [sighting(instant, rolling_at(instant, aside=-0.7), SPARE) for instant in CROSSING]
    rough = {str(round(instant * STEP, 3)): rolling_at(instant) for instant in CROSSING}
    assert finds_left(tmp_path, seen, rough) == [2] * len(seen)


def test_after_the_shot_every_find_stays(tmp_path):
    seen = [sighting(instant + 65, cross_at(instant * STEP), SPARE) for instant in CROSSING]
    rough = {str(round((instant + 65) * STEP, 3)): cross_at(instant * STEP) for instant in CROSSING}
    assert finds_left(tmp_path, seen, rough) == [2] * len(seen)


def test_without_a_path_every_find_stays(tmp_path):
    seen = [sighting(instant, SPARE) for instant in CROSSING]
    assert finds_left(tmp_path, seen, {}) == [1] * len(seen)


# ---- short holes
def filled_in(folder: Path, points: list[dict], *touched: float) -> list[float]:
    """The times that are filled. The points themselves have to stay as they are."""
    answer = answer_of(points, *touched)
    got = result_of(folder, "with_short_holes_filled", answer, touched)
    assert {key: got[key] for key in answer} == answer
    return [point["t"] for point in got.get("filled", [])]


def test_a_hole_of_two_instants_is_filled_apart_from_the_points(tmp_path):
    points = cross(-50, -49, -46, -45)
    got = result_of(tmp_path, "with_short_holes_filled", answer_of(points), [-49 * STEP])
    assert got["ball"] == points
    assert [point["t"] for point in got["filled"]] == [-1.92, -1.88]
    for point in got["filled"]:
        assert point["xyz"] == pytest.approx(cross_at(point["t"]), abs=0.001)


@pytest.mark.parametrize("points, touched", [
    (cross(-50, -46), []),  # three instants
    (cross(-50, -47), [-1.93]),  # somebody touched it in there
    (cross(-1, 1), []),  # the shot itself
    ([*cross(-50), point_at(-1.92, 9.0, 0.0, 0.1)], []),  # no ball is so fast
    ([*cross(-50), dict(cross(-48)[0], kind="fitted")], []),  # not beside a place that was not measured
    ([dict(cross(-50)[0], kind="fitted"), *cross(-48)], []),
])
def test_no_other_hole_is_filled(tmp_path, points, touched):
    assert filled_in(tmp_path, points, *touched) == []


# ---- the whole step
def ball_after_main(folder: Path, seen: list[dict], answer: dict) -> tuple[dict, dict]:
    """What main() asks for, and the ball.json it writes from this answer."""
    (folder / "sightings.json").write_text(json.dumps(seen))
    (folder / "ball_rough.json").write_text(json.dumps(rough_path()))
    run(folder, MAIN_PROGRAM, answer)
    return json.loads((folder / "asked.json").read_text()), json.loads((folder / "ball.json").read_text())


def touch_at(seconds: float) -> dict:
    """A touch as kick3d-ball-track gives it."""
    return dict(t=seconds, kind="touch", change_ms=9.0, height=0.3, before_ms=[0, -19.0, 0], after_ms=[0, -19.0, 0])


def test_the_step_asks_without_the_still_ball_and_fills_the_short_hole(tmp_path):
    seen = [sighting(instant, cross_at(instant * STEP), SPARE) for instant in CROSSING]
    points = cross(*(instant for instant in CROSSING if instant != -45))
    asked, ball = ball_after_main(tmp_path, seen, answer_of(points))
    assert [row["finds"] for row in asked["sightings"]] == [row["finds"][:1] for row in seen]
    assert ball["ball"] == points
    assert [point["t"] for point in ball["filled"]] == [-1.8]


def test_the_step_fills_nothing_where_a_touch_went_with_a_wrong_place(tmp_path):
    points = cross(*CROSSING)
    points[15]["xyz"] = [9.0, 0.0, 0.1]
    answer = dict(answer_of(points), touches=[touch_at(points[15]["t"])])
    _, ball = ball_after_main(tmp_path, [sighting(instant) for instant in CROSSING], answer)
    assert points[15]["t"] not in times_of(ball)
    assert (ball["touches"], ball.get("filled")) == ([], None)


def test_the_step_puts_the_way_between_in_place_of_a_jump(tmp_path):
    """No step to it is faster than a ball, so only the way out and back says that it is wrong."""
    points = cross(*CROSSING)
    points[15]["xyz"][0] += 0.8
    answer = dict(answer_of(points), touches=[touch_at(points[15]["t"])])
    _, ball = ball_after_main(tmp_path, [sighting(instant) for instant in CROSSING], answer)
    assert (ball["ball"][15]["t"], ball["ball"][15]["kind"]) == (points[15]["t"], "interpolated")
    assert ball["touches"] == [] and "filled" not in ball
    assert [row["moved_m"] for row in ball["quality"]["repaired"]] == [pytest.approx(0.8, abs=0.02)]


def test_touches_are_found_again_by_the_rule_of_the_definition(tmp_path):
    definition = json.loads((PIPELINE / "workflows_run/hosted/kick3d-ball-track.json").read_text())
    defaults = {each["name"]: each["default_value"] for each in definition["inputs"] if "default_value" in each}
    program = MAIN_PROGRAM.split("def answer_to")[0] + "print(json.dumps(ball_track.TOUCH_RULE._asdict()))"
    assert json.loads(run(tmp_path, program, None)) == {
        name: defaults[name] for name in ("window", "change", "friction", "low")}


def test_the_step_fills_nothing_where_two_touches_became_one(tmp_path):
    """The definition has one on each side of the hole; the paths meet in it."""
    turn = [1.5, 12.0, 0.3]
    points = [point_at(instant * STEP, turn[0] + 10.0 * max(0.0, (instant + 45) * STEP),
                       turn[1] - 10.0 * min(0.0, (instant + 45) * STEP), turn[2])
              for instant in CROSSING if instant != -45]
    ways = dict(before_ms=[0, -10.0, 0], after_ms=[10.0, 0, 0], change_ms=14.1)
    answer = dict(answer_of(points), touches=[dict(touch_at(instant * STEP), **ways) for instant in (-46, -44)])
    _, ball = ball_after_main(tmp_path, [sighting(instant) for instant in CROSSING], answer)
    assert [touch["t"] for touch in ball["touches"]] == [-1.8]
    assert "filled" not in ball


# ---- a filled place counts for nothing
FILLED_ANSWER = dict(answer_of(cross(*range(-50, -3), *range(-2, 1), *range(1, 5), *range(6, 12))), filled=[
    dict(t=round(instant * STEP, 3), xyz=cross_at(instant * STEP)) for instant in (-3, 5)])


def test_the_scene_has_the_filled_places_apart_from_the_points(tmp_path):
    shown = result_of(tmp_path, "ball", FILLED_ANSWER, module="scene")
    alone = result_of(tmp_path, "ball", answer_of(FILLED_ANSWER["ball"]), module="scene")
    assert shown == {**alone, "filled": [
        dict(t=point["t"], xyz=pytest.approx(point["xyz"], abs=0.001)) for point in FILLED_ANSWER["filled"]]}


def test_a_ball_that_is_left_out_leaves_no_filled_places(tmp_path):
    shown = result_of(tmp_path, "ball", FILLED_ANSWER, module="scene")
    made = json.loads(run(tmp_path, LEAVE_OUT_PROGRAM, dict(players=[], events=[], views=[], ball=shown)))
    assert made["ball"] == dict(points=[], speed_off_foot=shown["speed_off_foot"])


def test_the_pictures_are_compared_with_the_points_only(tmp_path):
    """Neither with the filled places nor with the flight that is carried on."""
    carried = dict(FILLED_ANSWER, flight=dict(points=[dict(cross(20)[0], kind="fitted")]))
    shown = result_of(tmp_path, "ball", carried, module="scene")
    assert shown["points"][-1]["kind"] == "fitted"
    compared = result_of(tmp_path, "without_carried", dict(ball=shown), carried, module="scene")
    assert compared["ball"]["points"] == shown["points"][:-1]
    assert len(compared["ball"]["points"]) == len(FILLED_ANSWER["ball"])


def test_the_holes_of_a_verdict_are_those_of_the_measured_places(tmp_path):
    result_of(tmp_path, "judge_ball", FILLED_ANSWER, -2.0, STEP, module="verdicts")
    said = json.loads((tmp_path / "verdicts.json").read_text())["ball"]
    assert "98% of the instants" in " ".join(said["why"])
    assert "longest hole 0.08 s" in " ".join(said["why"])


def test_a_hole_after_the_shot_is_not_closed_by_filled_places(tmp_path):
    answer = dict(answer_of(cross(*range(-50, 1), 1, 2, 4, 5)), filled=[dict(t=0.12, xyz=cross_at(0.12))])
    result_of(tmp_path, "judge_ball", answer, -2.0, STEP, module="verdicts")
    said = json.loads((tmp_path / "verdicts.json").read_text())["ball"]
    assert "after the shot it is known until 0.20 s, longest hole 0.08 s" in said["why"]


@pytest.mark.parametrize("quality, verdict, words", [
    (dict(repaired=[dict(t=-1.2, why="interpolated", moved_m=0.8)], jumps_left=0), "good",
     "at -1.20 s it was measured where no ball can have been; there it is now its way between the places beside it"),
    (dict(repaired=[dict(t=-1.2, why="left out", moved_m=None)]), "good",
     "at -1.20 s it was measured where no ball can have been; there it is now a hole"),
    (dict(repaired=[], jumps_left=2), "rough", "2 places are still where no ball can have been"),
    (dict(unexplained_turns=[dict(t=-1.2, change_ms=12.0, nearest_m=2.1)]),
     "rough", "it turns in the air at -1.20 s with nobody near it"),
], ids=["interpolated", "left out", "left", "turns"])
def test_the_verdict_counts_what_no_ball_can_have_done(tmp_path, quality, verdict, words):
    result_of(tmp_path, "judge_way", quality, module="verdicts")
    said = json.loads((tmp_path / "verdicts.json").read_text())["ball"]
    assert said["verdict"] == verdict and said["why"] == [words]


def test_an_interpolated_place_does_not_count_as_measured(tmp_path):
    points = cross(*range(-50, 1))
    points[15]["kind"] = "interpolated"
    result_of(tmp_path, "judge_ball", answer_of(points), -2.0, STEP, module="verdicts")
    said = json.loads((tmp_path / "verdicts.json").read_text())["ball"]
    assert "98% of the instants" in " ".join(said["why"])
