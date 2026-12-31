"""What the scene is told of a foot that the ball placed, and when the ball is no evidence.

In programs of their own: the modules of pipeline/whole_move/ have names that others here use too.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WHOLE_MOVE = ROOT / "pipeline/whole_move"
# What the modules read of a run as they are imported is made up: only their own code is tried.
BEGINNING = """
import json, sys, types
from pathlib import Path
from unittest import mock
import numpy
sys.path[:0] = [%r, %r, %r]
sys.modules["clip"] = mock.MagicMock(FOLDER=Path(sys.argv[1]), ROOT=Path(%r))
sys.modules["shared"] = mock.MagicMock(np=numpy)
for name in ("views", "long", "sequence", "ptz_track", "scene_types", "ball_search", "live_run"):
    sys.modules[name] = mock.MagicMock()
import ball_touches
""" % (str(WHOLE_MOVE), str(WHOLE_MOVE.parent / "passer"), str(ROOT / "app/scene_format"), str(ROOT / "pipeline"))
PASS = -1.97


def said_by(program: str, folder: Path | str = "/nowhere") -> object:
    """What a program says that begins with the modules; it prints one answer in JSON."""
    done = subprocess.run([sys.executable, "-B", "-c", BEGINNING + program, str(folder)],
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def answer_of(call: str) -> object:
    return said_by("print(json.dumps(%s))" % call)


def ball_at(*points: tuple[float, float], views: tuple[str, ...] = ("0", "9"), kind: str = "measured") -> dict:
    """The ball's points, (seconds, meters forward), with a touch whose own place is elsewhere."""
    return dict(touches=[dict(t=PASS, place=[50, 50, 50], kind="touch")], ball=[
        dict(t=seconds, xyz=[forward, 2, 0], kind=kind, views=list(views)) for seconds, forward in points])


def touches_with(ball: dict) -> list[dict]:
    return answer_of("ball_touches.measured_touches(%r, %r)" % (ball, PASS))


def test_the_place_is_the_one_measured_at_the_touch() -> None:
    """The ball may have turned up to a step later, so that the place is not known to the centimeter."""
    touch, = touches_with(ball_at((-2.01, 0), (PASS, 1), (-1.93, 5)))
    assert (touch["t"], touch["place"]) == (PASS, [1, 2, 0])
    assert touch["miss"] == pytest.approx(0.18, abs=0.01)


def test_between_two_measured_places_it_may_be_further_off() -> None:
    touch, = touches_with(ball_at((-2.0, 1), (-1.96, 2)))
    assert touch["place"] == pytest.approx([1.75, 2, 0])
    middle, = touches_with(ball_at((-2.01, 1), (-1.93, 2)))
    assert middle["place"] == pytest.approx([1.5, 2, 0])
    assert 0.03 < touch["miss"] < middle["miss"] == pytest.approx(0.18, abs=0.01)


@pytest.mark.parametrize("ball", [
    ball_at((PASS, 1), views=("0",)),
    ball_at((PASS, 1), kind="fitted"),
    ball_at((-2.0, 1), (-1.96, 2), kind="fitted"),
    ball_at((-2.0, 1)),
    ball_at((-1.96, 1)),
    ball_at((-2.02, 1), (-1.92, 2)),
], ids=["one view", "fitted", "fitted on both sides", "only before", "only after", "too far apart"])
def test_without_a_measured_place_the_ball_is_no_evidence(ball: dict) -> None:
    assert touches_with(ball) == []


def test_filled_places_are_no_evidence() -> None:
    ball = dict(ball_at(), filled=[dict(t=PASS, xyz=[1, 2, 0], kind="filled", views=[])])
    assert touches_with(ball) == []


TOUCH = dict(t=PASS, place=[1.0, 2.0, 0.1], miss=0.03)
RIGHT = dict(foot="right", placed_from_ball=True)


def fitted_by(played: dict | None, placed: list[bool]) -> dict:
    return dict(feet_at_ball=[played], placed_from_ball=[[False] * 16 + [each] for each in placed])


def told(played: dict | None, placed: list[bool], times: list[float]) -> dict:
    return answer_of("ball_touches.what_it_placed(%r, %r, %r)" % (fitted_by(played, placed), times, [TOUCH]))


def test_a_foot_that_the_ball_placed_is_told_as_such() -> None:
    said = told(RIGHT, [False, True, True], [-1.99, PASS, -1.95])
    assert said["foot_at_ball"] == "right"
    assert said["placed_from_ball"] == [{"joint": 16, "from": PASS, "to": -1.95}]
    assert "not measured" in said["placed_why"][0]


def test_a_measured_foot_is_only_named() -> None:
    assert told(dict(foot="left", placed_from_ball=False), [False] * 3, [-1.99, PASS, -1.95]) == dict(
        foot_at_ball="left")
    assert told(None, [False] * 3, [-1.99, PASS, -1.95]) == {}


def test_a_gap_in_what_was_placed_reaches_the_scene_as_one() -> None:
    """The instants between two stretches are measured, and the scene is not refused for it."""
    times, placed = [-2.01, -1.99, PASS, -1.95, -1.93], [True, True, False, True, False]
    spans = told(RIGHT, placed, times)["placed_from_ball"]
    assert spans == [{"joint": 16, "from": -2.01, "to": -1.99}, {"joint": 16, "from": -1.95, "to": -1.95}]
    program = """
import check
player = dict(times=%r, support=[[3] * 16 + [0 if placed else 3] for placed in %r])
print(json.dumps([check.is_unmeasured(player, span) for span in %r]))
"""
    assert said_by(program % (times, placed, spans)) == [True, True]
    assert said_by(program % (times, placed, [{"joint": 16, "from": -2.01, "to": -1.95}])) == [False]


def test_the_scene_and_the_verdicts_say_what_the_ball_placed(tmp_path: Path) -> None:
    span = {"joint": 16, "from": PASS, "to": -1.95}
    program = """
import scene, verdicts
row = dict(miss_cm={"0": 1.0})
body = dict(times=[-2.5, %r, -1.0], joints=[], rows=[row] * 3, checks={}, dropped={}, poses={}, verdict="good", why=[],
            support=None, foot_at_ball="right", placed_from_ball=[%r], placed_why=["placed from the ball"])
verdicts.judge_man("passer", body, %r)
player, = scene.players(dict(passer=body), {})
print(json.dumps([player["placed_from_ball"], player["kicking_foot"], verdicts.read()["passer"]]))
""" % (PASS, span, PASS)
    placed, foot, verdict = said_by(program, tmp_path)
    assert (placed, foot) == ([span], "right")
    assert verdict["verdict"] == "rough"
    assert "placed from the ball" in verdict["why"]


def test_the_solver_is_given_the_touch_on_its_own_clock() -> None:
    """Which counts from the middle of the stretch."""
    program = """
import one_body
given = []
one_body.ask = lambda inputs: given.append(inputs) or (_ for _ in ()).throw(one_body.NotSolved())
one_body.views_in_numbers = lambda *_: []
motion = dict(times=[-0.02, 0.0, 0.02], fps=50)
try:
    one_body.fit(motion, types.SimpleNamespace(middle=-2.0), {}, {}, None, {}, [%r])
except one_body.NotSolved:
    pass
print(json.dumps(given[0]["motion"]["ball_touches"], default=str))
""" % TOUCH
    touch, = said_by(program)
    assert touch["t"] == pytest.approx(0.03)
    assert (touch["place"], touch["miss"]) == (TOUCH["place"], TOUCH["miss"])


def test_only_the_passer_is_given_the_touch(tmp_path: Path) -> None:
    (tmp_path / "ball.json").write_text(json.dumps(ball_at((PASS, 1))))
    program = """
import bodies
given = {}
class Enough(Exception):
    pass
def with_one_body(*everything):
    given[player] = everything[-1]
    raise Enough
state = dict(pass_time=%r)
for name, answer in dict(load_cameras={}, read_pickle={}, write_pickle=None, stored_cameras={}, drop_mixed={},
                         first_body=([], 0), stretch_round=(0, 1), is_refused=False).items():
    setattr(bodies, name, lambda *_, answer=answer: answer)
bodies.read_json, bodies.with_one_body = lambda _: state, with_one_body
bodies.long.drop_other_men.return_value = ({}, {})
for player in ("scorer", "passer"):
    try:
        bodies.make(player)
    except Enough:
        pass
print(json.dumps(given))
""" % PASS
    given = said_by(program, tmp_path)
    assert not given["scorer"]
    assert [touch["place"] for touch in given["passer"]] == [[1, 2, 0]]


def test_a_body_that_comes_during_the_run_tells_what_the_ball_placed(tmp_path: Path) -> None:
    """The live page draws a limb solid if this is missing."""
    span = {"joint": 16, "from": PASS, "to": PASS}
    program = """
import bodies
body = dict(times=[%r, -1.9, -1.8], joints=[[], [], []], solved=False, placed_from_ball=[%r])
told = []
for name, answer in dict(load_cameras={}, read_json={}, read_pickle={}, write_pickle=None, stored_cameras={}, drop_mixed={},
                         first_body=([], 0), stretch_round=(0, 1), is_refused=False, with_one_body=body).items():
    setattr(bodies, name, lambda *_, answer=answer: answer)
bodies.tell = lambda step, *_, **fields: told.append((step, fields.get("placed_from_ball")))
bodies.long.drop_other_men.return_value = ({}, {})
bodies.make("scorer")
print(json.dumps(told))
""" % (PASS, span)
    assert said_by(program, tmp_path) == [["whole_bodies", [span]]]
