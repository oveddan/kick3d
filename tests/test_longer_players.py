"""After the scene is published, run.py has every player made for longer: whatever fails there, the published scene stays.

In a program of its own: the modules of pipeline/whole_move/ have names that others here use too.
"""
import os
import subprocess
import sys
from pathlib import Path

WHOLE_MOVE = Path(__file__).resolve().parent.parent / "pipeline/whole_move"
BEGINNING = """
import json, sys, types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path[:0] = [%r]
import longer_players, run
told, steps = [], []
run.tell_end = told.append
folder = Path(sys.argv[1])
(folder / "bodies_scorer.json").write_text("{}")
def step(*command, folder=None, **more):
    steps.append(" ".join(command))
    if FAILS in command:
        raise run.Stopped("it failed")
move = types.SimpleNamespace(folder=folder, pool=ThreadPoolExecutor(4), step=step, began=0.0, timing=[])
whole = dict(verdict="rough", seconds=66.0)
""" % str(WHOLE_MOVE)


def said_by(program: str, folder: Path, fails: str = "", **switches: str) -> str:
    environment = {name: value for name, value in os.environ.items() if not name.startswith("KICK3D_")}
    done = subprocess.run([sys.executable, "-B", "-c", "FAILS = %r\n%s%s" % (fails, BEGINNING, program), str(folder)],
                          env={**environment, **switches}, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip().splitlines()[-1]


def test_it_is_off_unless_asked_for(tmp_path):
    program = "print(longer_players.is_wanted())"
    assert said_by(program, tmp_path) == "False"
    assert said_by(program, tmp_path, KICK3D_WHOLE_FULL_STRETCH="1") == "True"


def test_the_end_is_told_again_and_the_seconds_of_the_first_scene_stay(tmp_path):
    program = "after = run.add_longer_players(move, whole); print(steps, len(told), after['seconds'], 'longer_seconds' in after)"
    assert said_by(program, tmp_path) == "['longer_players scorer', 'longer_players scene'] 1 66.0 True"


def test_one_player_who_fails_does_not_stop_the_others(tmp_path):
    program = "run.add_longer_players(move, whole); print(steps[-1], len(told))"
    assert said_by(program, tmp_path, fails="scorer") == "longer_players scene 1"


def test_a_scene_that_fails_changes_nothing(tmp_path):
    program = "print(run.add_longer_players(move, whole) is whole, len(told))"
    assert said_by(program, tmp_path, fails="scene") == "True 0"


def test_a_refused_move_is_left_alone(tmp_path):
    program = "print(run.add_longer_players(move, dict(verdict='refused'))['verdict'], steps, told)"
    assert said_by(program, tmp_path) == "refused [] []"
