"""What the scene is told of a foot that the ball placed, and when the ball is no evidence.

In a program of its own: the modules of pipeline/whole_move/ have names that others here use too.
"""
import json
import subprocess
import sys
from pathlib import Path

WHOLE_MOVE = Path(__file__).resolve().parent.parent / "pipeline/whole_move"
BEGINNING = """
import json, sys, types
sys.path[:0] = [%r, %r]
sys.modules["clip"] = types.SimpleNamespace(FOLDER=None)
import ball_touches
""" % (str(WHOLE_MOVE), str(WHOLE_MOVE.parent / "passer"))
TOUCH = dict(t=-1.97, place=[1.0, 2.0, 0.1])


def answer_of(call: str) -> object:
    done = subprocess.run([sys.executable, "-B", "-c", BEGINNING + "print(json.dumps(%s))" % call],
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def ball_seen_from(views: list[str], kind: str = "measured") -> dict:
    return dict(touches=[dict(TOUCH, kind="touch")], ball=[dict(t=-1.96, xyz=[1, 2, 0], kind=kind, views=views)])


def test_the_ball_is_evidence_only_where_two_views_measured_it() -> None:
    call = "ball_touches.measured_touches(%r, -1.97)"
    assert answer_of(call % ball_seen_from(["0", "9"])) == [TOUCH]
    assert answer_of(call % ball_seen_from(["0"])) == []
    assert answer_of(call % ball_seen_from([], kind="fitted")) == []


def fitted_by(played: dict | None, placed: list[bool]) -> dict:
    return dict(feet_at_ball=[played], placed_from_ball=[[False] * 16 + [each] for each in placed])


def test_a_foot_that_the_ball_placed_is_told_as_such() -> None:
    fitted = fitted_by(dict(foot="right", placed_from_ball=True), [False, True, True])
    said = answer_of("ball_touches.what_it_placed(%r, [-1.99, -1.97, -1.95], %r)" % (fitted, [TOUCH]))
    assert said["foot_at_ball"] == "right"
    assert said["placed_from_ball"] == [{"joint": 16, "from": -1.97, "to": -1.95}]
    assert "not measured" in said["placed_why"][0]


def test_a_measured_foot_is_only_named() -> None:
    fitted = fitted_by(dict(foot="left", placed_from_ball=False), [False] * 3)
    call = "ball_touches.what_it_placed(%r, [-1.99, -1.97, -1.95], %r)"
    assert answer_of(call % (fitted, [TOUCH])) == dict(foot_at_ball="left")
    assert answer_of(call % (fitted_by(None, [False] * 3), [TOUCH])) == {}
