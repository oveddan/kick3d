"""The whole move goes on without a view in which the live run did not find the kicker (pipeline/whole_move/).

In programs of their own: the modules of pipeline/whole_move/ have names that others here use too.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

PIPELINE = Path(__file__).resolve().parent.parent / "pipeline"
FOUND, NOT_FOUND = 0, 1  # shots
CONTACT_FRAMES = {FOUND: 40, NOT_FOUND: 140}
START = "import json, sys\nsys.path[:0] = [%r, %r]\n" % (
    str(PIPELINE / "whole_move"), str(PIPELINE / "passer"))
MAKE_STATE = START + """
from pathlib import Path
from setup_views import make_state
print(json.dumps(make_state(Path(sys.argv[1]), Path(sys.argv[2]))))
"""
READ_JOINTS = START + """
from players import joints_at_shot
print(json.dumps({shot: joints.shape for shot, (_, joints) in joints_at_shot().items()}))
"""
FOLLOW_SCORER = START + """
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import run
events = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
steps, ready = [], Future()
ready.set_result(None)
whole = next(kind for kind in vars(run).values() if hasattr(kind, "follow_scorer"))
move = object.__new__(whole)
move.live = SimpleNamespace(events=events, wait_for=lambda *_: None, keep=lambda *_: None)
move.stopped, move.poses = None, ready
move.step = lambda name, folder: steps.append([int(folder.name), name])
for shot in (0, 1):
    move.follow_scorer(shot, Path(str(shot)), ready)
print(json.dumps(steps))
"""


def events_of_two_views() -> list[dict]:
    """A run of two views. In the second ViTPose saw no player where the kicker should be."""
    joints = [[30, 10]] * 17
    events = [dict(step="cuts", shots=[[0, 100, "cut"], [100, 200, "cut"]], frames_read=200)]
    for shot, frame in CONTACT_FRAMES.items():
        is_found = shot == FOUND
        camera = dict(position=[50 * shot, -60, 15])
        events += [
            dict(step="camera", shot=shot, frame=frame, accepted=True, camera=camera),
            dict(step="joints", shot=shot, frame=frame, xy=joints if is_found else None,
                 why=None if is_found else "kicker not found")]
    views = [dict(shot=FOUND, used=True, xy=joints),
             dict(shot=NOT_FOUND, used=False, why="kicker not found")]
    return [*events, dict(step="body3d", verdict="rough", joints=[[11, 0, 1]] * 17, views=views)]


def answer_of(program: str, folder: Path, *arguments: Path) -> dict:
    """What a program prints last."""
    done = subprocess.run([sys.executable, "-B", "-c", program, *map(str, arguments)],
                          env={**os.environ, "KICK3D_WHOLE_MOVE": str(folder)},
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def test_a_view_without_the_kicker_is_left_out(tmp_path: Path) -> None:
    """It gets no second chance, although there are fewer views than wanted, and is not followed. Its
    event has no joints to read."""
    run_file, video = tmp_path / "live_events.jsonl", tmp_path / "film.mp4"
    run_file.write_text("\n".join(map(json.dumps, events_of_two_views())))
    film = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 36))
    for _ in range(10):
        film.write(np.zeros((36, 64, 3), np.uint8))
    film.release()
    state = answer_of(MAKE_STATE, tmp_path, run_file, video)
    assert state["shots"] == [FOUND]
    assert list(state["left_out"]) == [str(NOT_FOUND)]
    # also where such a view was chosen all the same
    state.update(shots=[FOUND, NOT_FOUND], kick_frame=CONTACT_FRAMES,
                 shot_range={FOUND: [0, 99], NOT_FOUND: [101, 199]})
    (tmp_path / "state.json").write_text(json.dumps(state))
    assert answer_of(READ_JOINTS, tmp_path) == {str(FOUND): [17, 2]}
    assert answer_of(FOLLOW_SCORER, tmp_path, run_file) == [[FOUND, "shirt"], [FOUND, "scorer"]]
