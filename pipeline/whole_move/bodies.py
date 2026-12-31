"""One 3D body per instant for the scorer and the passer, by the chain's own motion step.

pipeline/passer/long.py's functions, unchanged. Each man's stretch is the time round his touch in which two
views have him, found from the poses. A view's 2D pose is left out where it is far from the body while
two other views are close to it: there it shows another man, or him mixed with one. Writes the
poses that were kept (kept_ROLE.pkl). At the end one body with limbs of fixed length is fitted to it all
(one_body.py); the triangulated one stays under `before`. Used by man.py.
"""
from typing import Any

import ball_touches
import clip
import long
import one_body
from shared import OUT, cameras as stored_cameras, np
from clip import CLIP
from file_io import read_json, read_pickle, write_json, write_pickle
from live_run import final_event
from long import Stretch
from scene_types import joints_as_array
from solver_server import is_wanted
from tell import LAPTOP, LOCAL_WORKFLOW, tell
from views import SHOTS, load_cameras, nearest_frame, seconds_from_shot

LONGEST_UNSEEN = 0.5  # seconds with fewer than two views, after which his stretch ends
TIME_STEP = 0.02
MIXED_CM, AGREES_CM = 12.0, 6.0  # the middle joint of a view from the body: too far, and close
TOLD_PER_SECOND = 10  # bodies a second in the event
KEPT_BEFORE = ("verdict", "why", "times", "joints", "checks", "rows")  # of the triangulated body
START_TRIES = (0.0, -0.1, 0.1, -0.2, 0.2, -0.4, 0.4)  # seconds from the touch, for the first body


def stretch_round(poses: dict, touch: float) -> tuple[float, float]:
    """The time round a touch in which two views have him, small holes included."""
    ends = []
    for direction in (-1, 1):
        seconds, last_seen = touch, touch
        while CLIP.earliest <= seconds <= CLIP.latest and abs(seconds - last_seen) <= LONGEST_UNSEEN:
            if sum(nearest_frame(shot, seconds) in poses[shot] for shot in SHOTS) >= 2:
                last_seen = seconds
            seconds += direction * TIME_STEP
        ends.append(round(last_seen, 3))
    return ends[0], ends[1]


def first_body(player: str, poses: dict, cameras: dict, touch: float) -> tuple[Any, float]:
    """The body to start from, and its time: the live run's at the shot, or solved at the pass."""
    if player == "scorer":
        return joints_as_array(final_event(long.events(), "body3d")["joints"]), 0.0
    for later in START_TRIES:
        body = long.solve_body(poses, cameras, touch + later)
        if body is not None:
            return joints_as_array(body.tolist()), touch + later
    return None, touch


def drop_mixed(motion: dict, stretch: Stretch, poses: dict, cameras: dict) -> dict[int, list[int]]:
    """Takes out of `poses` what disagrees with the body while two other views agree. By shot."""
    times = [seconds + stretch.middle for seconds in motion["times"]]
    dropped: dict[int, list[int]] = {}
    for row in long.compare_with_views(motion["joints"], times, poses, cameras):
        known = {shot: miss for shot, miss in row["miss_cm"].items() if miss is not None}
        for shot, miss in known.items():
            others = [each for other, each in known.items() if other != shot and each < AGREES_CM]
            if miss > MIXED_CM and len(others) >= 2:
                dropped.setdefault(int(shot), []).append(nearest_frame(int(shot), row["t"]))
    for shot, frames in dropped.items():
        gone = [each for frame in frames for each in long.drop_with_neighbours(poses[shot], frame)]
        dropped[shot] = sorted({*frames, *gone})
    return dropped


def with_one_body(made: dict, motion: dict, stretch: Stretch, poses: dict, cameras: dict, body: Any,
                  stored: dict, touches: list[dict] | None = None) -> dict:
    """`made` with the body solver's joints, `solved` true and what it was `before`; or as it is, and why."""
    if not is_wanted():
        return dict(made, solved=False)
    try:
        fitted = one_body.fit(motion, stretch, poses, cameras, body, stored, touches)
    except one_body.NotSolved as reason:
        print("the triangulated body stays:", reason, flush=True)
        return dict(made, solved=False, not_solved_why=str(reason))
    return dict(long.describe_motion(fitted, stretch, poses, cameras), solved=True,
                **ball_touches.what_it_placed(
                    fitted, [seconds + stretch.middle for seconds in motion["times"]], touches),
                support=fitted["support"], solver=fitted["solver"], solve_seconds=fitted["solve_seconds"],
                before={name: made[name] for name in KEPT_BEFORE})


def is_refused(motion: dict) -> bool:
    """Whether the motion step gives no body to go on with. It may still have times."""
    return motion["verdict"] == "refused" or not motion["times"] or motion["joints"] is None


def told_of_solver(made: dict, every: int) -> dict:
    """What an event says of the fitted body: the triangulated joints `before`, and the solver's seconds."""
    if not made["solved"]:
        return dict(solved=False, not_solved_why=made.get("not_solved_why"))
    return dict(solved=True, solve_seconds=made["solve_seconds"],
                before=dict(joints=made["before"]["joints"][::every]))


def make(player: str) -> dict:
    """One man's motion."""
    cameras, state = load_cameras(), read_json(clip.STATE_FILE)
    poses, stored = read_pickle(OUT / ("long_joints2_%s.pkl" % player)), stored_cameras()
    touch = 0.0 if player == "scorer" else state["pass_time"]
    body, middle = first_body(player, poses, cameras, touch)
    if body is None:
        return dict(verdict="refused", why=["no body at the pass"], times=[])
    start, end = stretch_round(poses, middle)
    stretch = Stretch("whole", start, end, middle)
    motion = long.make_motion(stretch, poses, cameras, body, stored)
    if is_refused(motion):
        return dict(verdict="refused", why=motion["why"], times=[], asked=[start, end])
    kept, dropped = long.drop_other_men(motion, stretch, poses, cameras)
    dropped = {int(shot): list(frames) for shot, frames in dropped.items()}
    for shot, frames in drop_mixed(motion, stretch, kept, cameras).items():
        dropped[shot] = dropped.get(shot, []) + frames
    if dropped:
        motion = long.make_motion(stretch, kept, cameras, body, stored)
        if is_refused(motion):
            return dict(verdict="refused", why=motion["why"], times=[], asked=[start, end])
        for shot, frames in drop_mixed(motion, stretch, kept, cameras).items():
            dropped[shot] = dropped.get(shot, []) + frames
    write_pickle(OUT / ("kept_%s.pkl" % player), kept)
    made = with_one_body(long.describe_motion(motion, stretch, kept, cameras), motion, stretch, kept,
                         cameras, body, stored, ball_touches.of_passer(state) if player == "passer" else None)
    made["asked"], made["dropped"] = [start, end], {str(shot): len(set(frames))
                                                    for shot, frames in dropped.items()}
    made["poses"] = {str(shot): sum(start <= seconds_from_shot(shot, frame) <= end
                                    for frame in poses[shot]) for shot in poses}
    every = max(1, round(1 / TOLD_PER_SECOND / float(np.median(np.diff(made["times"])))))
    tell("whole_bodies", LOCAL_WORKFLOW if made["solved"] else LAPTOP,
         "One body with limbs of fixed length, fitted to all views that see him." if made["solved"] else
         "One 3D body an instant, from all views that see him.",
         workflow=[one_body.WORKFLOW] if made["solved"] else None, role=player,
         **{"from": made["times"][0], "to": made["times"][-1]}, bodies=len(made["times"]),
         times=made["times"][::every], joints=made["joints"][::every],
         placed_from_ball=made.get("placed_from_ball"), **told_of_solver(made, every))
    return made
