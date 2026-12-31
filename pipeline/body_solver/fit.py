"""Fits the jointed body to one finished live run, as a program of its own.

    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/fit.py RUN_FOLDER_OR_EVENTS --out FILE

RUN_FOLDER_OR_EVENTS: the out folder of a run, or its events.jsonl; the motion.json beside that is
read, for the events do not hold the joints in the pictures. Or any .json file with `motion` and
`given`, as in motion.json, and `at_contact`, the joints of the one 3D body at contact; without that
its `body` is taken. FILE: one event as JSON, of the same shape as the `body3d_seq` event of the run.
Makes no call. Ends with an error, and no file, if the fitted body fails so badly that it is refused.

In a program: event_of_solver(motion_event, views_in_numbers, joints_at_contact).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# one thread is as fast here, and does not wait for others when the laptop is busy
for threads in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(threads, "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import body  # noqa: E402
from ball_touch import Touch  # noqa: E402
from evidence import (JOINT_COUNT, body_from_event, points_from_json,  # noqa: E402
                      views_from_motion)
from own_checks import check_fitted_body  # noqa: E402
from solver import Solved, solve  # noqa: E402

WHAT = ("One body with limbs of fixed length, and knees and elbows that bend one way, fitted to the "
        "joints seen in all views over the whole clip")
KEPT_FROM_BEFORE = ("joints", "left_toe", "right_toe", "n_views", "joint_views", "toe_views",
                    "foot_speed", "peak_foot_speed", "verdict", "why", "checks")


def event_of_solver(motion: dict[str, Any], views_in_numbers: list[dict[str, Any]],
                    joints_at_contact: list[Any] | None = None) -> dict[str, Any] | None:
    """The motion's event with the solver's body in it, or None if there is no motion to start from.

    What was there before stays in it under `before`. `placed_by_body` says for every instant which
joints (17, then the toes) fewer than two views saw: the body put them there. The verdict, its
    reasons and the checks are those of the fitted body (own_checks.py). A body with the verdict
    "refused" keeps its joints here: whoever calls decides.
    The motion may say under `ball_touches` when he played the ball and where it was then, `t` on the clock
    of its times, `place` in metres and `miss`, by how much that may be off. Then the event says under `feet_at_ball` which foot it was, for each,
    and under `placed_from_ball` for every instant which joints are where they are because of the ball.
    """
    if motion.get("verdict") == "refused" or not motion.get("joints"):
        return None
    times, first_points = body_from_event(motion)
    views = views_from_motion(views_in_numbers, motion)
    solved = solve(views, times, first_points, touches_in(motion, times))
    at_contact = points_from_json(joints_at_contact or [None] * JOINT_COUNT)
    verdict, why, checks = check_fitted_body(solved, views, motion, views_in_numbers, at_contact)
    return dict(motion, **body_fields(solved, motion), **ball_fields(solved, motion), solved_by="body solver",
                verdict=verdict, why=why, checks=checks,
                where="This laptop, local code", what=WHAT,
                before={name: motion.get(name) for name in KEPT_FROM_BEFORE},
                seconds=round(solved.seconds, 2),
                solver=dict(limb_lengths_m=dict(zip(body.LENGTH_NAMES,
                                                    np.round(solved.lengths, 3).tolist())),
                            exchanged={str(shot): groups
                                       for shot, groups in solved.exchanged.items()},
                            pictures_used={str(shot): count
                                           for shot, count in solved.pictures_used.items()},
                            clock_moved_instants={str(shot): round(late, 2)
                                                  for shot, late in solved.lateness.items()}))


def touches_in(motion: dict[str, Any], times: np.ndarray) -> list[Touch]:
    """The touches of the ball that the motion knows, on the solver's clock."""
    return [Touch((touch["t"] - times[0]) / (times[1] - times[0]), np.array(touch["place"], float),
                  touch["miss"])
            for touch in motion.get("ball_touches") or []]


def ball_fields(solved: Solved, motion: dict[str, Any]) -> dict[str, Any]:
    """What is said of the feet that played the ball; nothing if no touch was given."""
    if not motion.get("ball_touches"):
        return {}
    return dict(placed_from_ball=solved.from_ball.tolist(), feet_at_ball=[
        None if played is None else dict(
            foot=("left", "right")[played.foot], miss_m=round(played.miss, 3), views=played.views,
            placed_from_ball=played.is_placed) for played in solved.feet_at_ball])


def body_fields(solved: Solved, motion: dict[str, Any]) -> dict[str, Any]:
    """The fields of the event that the solver changes."""
    points, saw = np.round(solved.points, 3), solved.views_that_saw
    ankle = body.ANKLES[int(motion["kicking_foot"] == "right_ankle")]
    speed = (np.linalg.norm(np.diff(solved.points[:, ankle], axis=0), axis=1)
             / np.diff(solved.times))
    is_placed = solved.from_ball[1:, ankle] | solved.from_ball[:-1, ankle]      # then it is not measured
    near = (solved.times[1:] > -0.10) & (solved.times[1:] <= 0.02)      # as in live/sequence.py
    return dict(joints=points[:, :JOINT_COUNT].tolist(), left_toe=points[:, body.TOES[0]].tolist(),
                right_toe=points[:, body.TOES[1]].tolist(),
                joint_views=saw[:, :JOINT_COUNT].tolist(), toe_views=saw[:, JOINT_COUNT:].tolist(),
                placed_by_body=(~solved.measured).tolist(),
                foot_speed=[None, *(None if placed else value for value, placed in zip(
                    np.round(speed, 1).tolist(), is_placed.tolist()))],
                peak_foot_speed=round(float(speed[near].max()), 1)
                if near.any() and not is_placed[near].any() else None)


def file_of(run: Path) -> Path:
    """The file with the motion and what it was given."""
    if run.suffix == ".json":
        return run
    folder = run if run.is_dir() else run.parent
    inner = folder / "out/motion.json"
    return inner if inner.is_file() else folder / "motion.json"


def main() -> None:
    """Reads a run, writes the event."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("run", type=Path, help="out folder of a run, its events.jsonl, or a .json")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    run = json.loads(file_of(arguments.run).read_text())
    at_contact = run.get("at_contact") or (run.get("body") or {}).get("joints")
    event = event_of_solver(run["motion"], run["given"], at_contact)
    if event is None:
        sys.exit("the run has no 3D motion to start from: " + str(run["motion"].get("why")))
    if event["verdict"] == "refused":
        sys.exit("the fitted body is refused: " + "; ".join(event["why"]))
    arguments.out.write_text(json.dumps(event))
    placed = np.array(event["placed_by_body"])[:, 5:]
    print("%d instants in %.2f s; %.1f%% of the joints placed by the body -> %s"
          % (len(placed), event["seconds"], 100 * placed.mean(), arguments.out))


if __name__ == "__main__":
    main()
