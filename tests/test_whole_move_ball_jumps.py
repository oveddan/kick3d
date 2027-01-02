"""Places where no ball can have been: what is found, what stays, and how it is repaired (ball_jumps.py and
ball_repair.py of pipeline/whole_move/). On made-up paths."""
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

PIPELINE = Path(__file__).resolve().parent.parent / "pipeline"
STEP = 0.04  # seconds
GRAVITY = np.array([0.0, 0.0, -9.81])
CAMERAS = {"1": np.array([0.0, -50.0, 15.0]), "2": np.array([60.0, -40.0, 12.0]), "3": np.array([-20.0, 30.0, 10.0])}
LATE = {"1": 0.0, "2": 0.016, "3": 0.02}  # seconds that a view's pictures are after the instant


def load(name: str) -> ModuleType:
    """A file of pipeline/whole_move/ alone: with its folder on the path its other names would hide those of pipeline/passer/."""
    if name not in sys.modules:
        found = importlib.util.spec_from_file_location(name, PIPELINE / "whole_move" / (name + ".py"))
        sys.modules[name] = importlib.util.module_from_spec(found)
        found.loader.exec_module(sys.modules[name])
    return sys.modules[name]


ball_jumps = load("ball_jumps")
ball_repair = load("ball_repair")


def point_at(seconds: float, place: np.ndarray) -> dict:
    """A measured point."""
    return dict(t=round(seconds, 3), xyz=np.round(place, 3).tolist(), kind="measured", views=["1", "2"], miss_cm={})


def flight(start: list, velocity: list, count: int, first: float = 0.0) -> list[dict]:
    """A ball in the air, from `first` seconds on."""
    passed = np.arange(count) * STEP
    return [point_at(first + seconds, np.array(start) + np.array(velocity) * seconds + GRAVITY * seconds ** 2 / 2)
            for seconds in passed]


def then(points: list[dict], velocity: list, count: int) -> list[dict]:
    """The same ball turned at its last point."""
    return points + flight(points[-1]["xyz"], velocity, count + 1, points[-1]["t"])[1:]


def moved(points: list[dict], numbers: list[int], by: list) -> list[dict]:
    """The path with some of its places elsewhere."""
    return [dict(point, xyz=(np.array(point["xyz"]) + by).tolist()) if number in numbers else point
            for number, point in enumerate(points)]


def numbers_of(points: list[dict]) -> list[int]:
    """Which points are found to be out of the way."""
    return [number for jump in ball_jumps.find_jumps(points) for number in jump.numbers]


PASS = flight([45.0, 9.0, 0.5], [-17.0, -9.0, 7.0], 14, -2.0)
SIDEWAYS = [-0.37, 0.71, 0.0]  # 0.8 meters, square to the pass


# ---- what is found
def test_one_place_to_the_side_is_found():
    jump, = ball_jumps.find_jumps(moved(PASS, [6], SIDEWAYS))
    assert jump.numbers == (6,) and jump.off == pytest.approx(0.8, abs=0.05)


def test_no_step_to_it_is_faster_than_a_ball():
    points = moved(PASS, [6], SIDEWAYS)
    steps = [np.linalg.norm(np.subtract(later["xyz"], earlier["xyz"])) / STEP for earlier, later in zip(points, points[1:])]
    assert max(steps) < 30


def test_two_places_in_a_row_are_found():
    assert numbers_of(moved(PASS, [6, 7], SIDEWAYS)) == [6, 7]


def test_two_places_apart_are_found():
    assert numbers_of(moved(PASS, [4, 9], SIDEWAYS)) == [4, 9]


def test_a_place_just_after_the_kick_is_found():
    rest = [point_at(number * STEP - 0.4, np.array([45.0, 9.0, 0.11])) for number in range(10)]
    kicked = then([*rest, point_at(0.0, np.array([45.0, 9.0, 0.11]))], [-17.0, -9.0, 7.0], 10)
    assert numbers_of(kicked) == []
    assert numbers_of(moved(kicked, [12], SIDEWAYS)) == [12]


@pytest.mark.parametrize("number", [0, len(PASS) - 1])
def test_a_place_at_an_end_of_the_path_is_found(number):
    high = [dict(point, xyz=[*point["xyz"][:2], point["xyz"][2] + 1]) for point in PASS]
    assert numbers_of(moved(high, [number], SIDEWAYS)) == [number]


def test_noise_is_not_a_jump():
    noise = np.random.default_rng(1)
    for _ in range(50):
        points = [dict(point, xyz=(np.array(point["xyz"]) + noise.normal(0, 0.02, 3)).tolist()) for point in PASS]
        assert numbers_of(points) == []


# ---- what stays
def test_a_clean_flight_stays_whole():
    assert numbers_of(PASS) == []


@pytest.mark.parametrize("after", [[10.0, 12.0, 3.0], [-25.0, 2.0, 2.0], [0.0, 0.0, 0.0]], ids=["back", "on", "stopped"])
def test_a_touch_by_a_foot_stays(after):
    assert numbers_of(then(PASS[:7], after, 7)) == []


def test_a_bounce_stays():
    falling = flight([30.0, 0.0, 1.4], [-15.0, 3.0, -4.0], 6)
    assert numbers_of(then(falling, [-12.0, 2.5, 4.0], 7)) == []


def test_a_deflection_off_a_defender_stays():
    shot = flight([16.0, 0.0, 0.3], [-26.0, 3.0, 3.0], 7)
    assert numbers_of(then(shot, [-15.0, 14.0, 6.0], 7)) == []


def test_a_keepers_save_stays():
    shot = flight([12.0, 0.0, 0.3], [-25.0, 4.0, 5.0], 10)
    assert numbers_of(then(shot, [6.0, 10.0, 2.0], 7)) == []


def test_a_ball_that_lies_still_stays():
    assert numbers_of([point_at(number * STEP, np.array([20.0, 5.0, 0.11])) for number in range(20)]) == []


def test_nothing_is_said_beside_a_hole():
    points = moved(PASS, [6], SIDEWAYS)
    assert numbers_of(points[:4] + points[6:]) == []


def test_behind_the_goal_line_the_net_may_do_anything():
    in_net = [dict(point, xyz=[point["xyz"][0] - 60, *point["xyz"][1:]]) for point in moved(PASS, [6], SIDEWAYS)]
    assert numbers_of(in_net) == []


@pytest.mark.parametrize("name, stored", [
    ("ball.json", lambda points: dict(ball=points)), ("scene.json", lambda points: dict(ball=dict(points=points)))])
def test_the_command_prints_them(tmp_path, capsys, monkeypatch, name, stored):
    (tmp_path / name).write_text(json.dumps(stored(moved(PASS, [6], SIDEWAYS))))
    monkeypatch.setattr(sys, "argv", ["ball_jumps.py", str(tmp_path if name == "ball.json" else tmp_path / name)])
    ball_jumps.main()
    first, last = capsys.readouterr().out.splitlines()
    assert first.startswith("-1.76 s  0.8") and last == "1 of 14 places are where the ball cannot have been"


# ---- turns that nobody made
TURN = dict(t=-1.0, kind="touch", change_ms=12.0, place=[20.0, 5.0, 1.5])
DEFENDER = dict(times=[-1.05, -1.0, -0.95], joints=[[[20.3, 5.1, 1.4], [20.3, 5.1, 0.1]]] * 3)


def test_a_turn_in_the_air_with_nobody_near_is_told():
    assert ball_jumps.unexplained_turns([TURN], [], {-1.0: 2.1}) == [dict(t=-1.0, change_ms=12.0, nearest_m=2.1)]


@pytest.mark.parametrize("touch, bodies, seen_near", [
    (TURN, [DEFENDER], {-1.0: 2.1}),
    (TURN, [], {-1.0: 0.3}),
    (dict(TURN, place=[20.0, 5.0, 0.12]), [], {-1.0: 2.1}),
    (dict(TURN, kind="bounce"), [], {-1.0: 2.1}),
    (TURN, [], {}),
], ids=["a body is there", "somebody in the pictures", "on the ground", "a bounce", "nobody looked"])
def test_another_turn_is_not_told(touch, bodies, seen_near):
    assert ball_jumps.unexplained_turns([touch], bodies, seen_near) == []


def test_the_turns_of_a_folder_are_written_into_its_ball(tmp_path):
    (tmp_path / "ball.json").write_text(json.dumps(dict(ball=[], touches=[TURN], quality={})))
    (tmp_path / "who.json").write_text(json.dumps([dict(t=-1.0, people=[])]))
    ball_jumps.note_turns(tmp_path)
    assert json.loads((tmp_path / "ball.json").read_text())["quality"]["unexplained_turns"] == [
        dict(t=-1.0, change_ms=12.0, nearest_m=None)]


# ---- the repair
def repaired(points: list[dict], touches: list[dict] = (), touches_of=lambda points: []) -> dict:
    """What ball_repair.py makes of a path."""
    return ball_repair.repair(dict(ball=points, touches=list(touches), quality={}), touches_of)


def far_off(answer: dict, true: list[dict]) -> float:
    """Meters by which the furthest place is wrong."""
    places = {point["t"]: point["xyz"] for point in true}
    return max(float(np.linalg.norm(np.subtract(point["xyz"], places[point["t"]]))) for point in answer["ball"])


@pytest.mark.parametrize("numbers", [[6], [6, 7]])
def test_a_jump_becomes_the_flight_between_its_neighbors(numbers):
    answer = repaired(moved(PASS, numbers, SIDEWAYS))
    assert far_off(answer, PASS) < 0.05
    assert [number for number, point in enumerate(answer["ball"]) if point["kind"] == "interpolated"] == numbers
    assert all(answer["ball"][number]["views"] == [] for number in numbers)
    quality = answer["quality"]
    assert (quality["jumps"], quality["jumps_left"], quality["interpolated"]) == (len(numbers), 0, len(numbers))
    assert [row["moved_m"] for row in quality["repaired"]] == [pytest.approx(0.8, abs=0.01)] * len(numbers)


def test_beside_a_kick_it_is_the_straight_way_and_the_kick_stays():
    """The jump that was seen: two instants after the pass."""
    still = [point_at(number * STEP - 0.4, np.array([45.0, 9.0, 0.11])) for number in range(11)]
    kicked = then(still, [-17.0, -9.0, 7.0], 10)
    answer = repaired(moved(kicked, [12], SIDEWAYS))
    assert far_off(answer, kicked) < 0.03
    assert [point["xyz"] for point in answer["ball"][:12]] == [point["xyz"] for point in kicked[:12]]


def test_the_touch_that_only_the_jump_made_goes_and_the_others_stay():
    jump, kick = PASS[6]["t"], dict(t=-1.98, kind="touch")
    answer = repaired(moved(PASS, [6], SIDEWAYS), [kick, dict(t=jump, kind="touch"), dict(t=jump + 0.04, kind="touch")])
    assert answer["touches"] == [kick]


def test_a_real_touch_beside_a_jump_is_found_again():
    real = dict(t=-1.8, kind="touch")
    answer = repaired(moved(PASS, [6], SIDEWAYS), [dict(t=-1.78, kind="touch")], lambda points: [real])
    assert answer["touches"] == [real]


@pytest.mark.parametrize("path", [
    PASS, then(PASS[:7], [10.0, 12.0, 3.0], 7), then(flight([30.0, 0.0, 1.4], [-15.0, 3.0, -4.0], 6), [-12.0, 2.5, 4.0], 7)],
    ids=["flight", "touch", "bounce"])
def test_a_path_without_a_jump_is_left_alone(path):
    touch = dict(t=-1.76, kind="touch")
    answer = repaired(path, [touch], lambda points: pytest.fail("nothing to look for"))
    assert answer["ball"] == path and answer["touches"] == [touch] and answer["quality"]["repaired"] == []


def test_more_than_two_in_a_row_are_a_hole(monkeypatch):
    monkeypatch.setattr(ball_repair, "find_jumps", lambda points: [
        ball_jumps.Jump((5, 6), 0.8), ball_jumps.Jump((7,), 0.8)] if len(points) == len(PASS) else [])
    answer = repaired(PASS)
    assert [point["t"] for point in answer["ball"]] == [point["t"] for point in PASS[:5] + PASS[8:]]
    assert all(row["moved_m"] is None and "3 in a row" in row["why"] for row in answer["quality"]["repaired"])


def test_at_an_end_of_the_path_there_is_nothing_between():
    high = moved(PASS, list(range(len(PASS))), [0.0, 0.0, 1.0])
    answer = repaired(moved(high, [13], SIDEWAYS))
    assert answer["ball"] == high[:13] and answer["quality"]["repaired"][0]["moved_m"] is None


def test_the_shot_itself_is_never_replaced():
    before = [dict(point, t=round(point["t"] - PASS[6]["t"], 3)) for point in moved(PASS, [6], SIDEWAYS)]
    assert 6 not in numbers_of(before)
