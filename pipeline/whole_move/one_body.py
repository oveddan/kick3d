"""One jointed body with limbs of fixed length, fitted to a player over his whole stretch.

    solved = fit(motion, stretch, poses, cameras, start_body, stored)

`motion` is the answer of the chain's motion step (long.make_motion): a body triangulated instant by instant.
The fit starts from it and is made by the live run's own Workflow definition `body-solver`, asked of
solver_server.py. Only the format is changed here, no maths is copied. KICK3D_WHOLE_SOLVER=1 switches it on.
"""
import json
import os
import time
import urllib.request
from typing import Any

import clip  # noqa: F401
import long
import sequence
from shared import np
from ptz_track import to_json
from scene_types import joints_as_array
from solver_server import ADDRESS

LONGEST_FIT = 40.0  # seconds; without an answer by then the triangulated body stays
LONGEST_LOADING = 15.0  # seconds that a player waits for a solver that is still loading
LOOK_AGAIN = 0.2  # seconds
VIEWS_TO_MEASURE = 2  # a joint seen from fewer places was put there by the body
WORKFLOW = "body-solver"
JOINTS = 17
# own_checks.py is about a kicker: it refuses a body whose kicking foot is slow at the middle. Most men here
# do not kick, and long.py switches the same rule off for the motion step (SLOWEST_FOOT_ALLOWED).
FOR_KICKERS_ONLY = "the kicking foot hardly moves"
REFUSED_FOR = ("too short", "off the pictures", "limbs change their length", "not a person's height",
               "it shakes")  # how the reasons of sequence.reasons_to_refuse begin


class NotSolved(Exception):
    """Why the triangulated body stays."""


def views_in_numbers(stretch: Any, poses: dict, cameras: dict, stored: dict) -> list[dict]:
    """Every view as the live run's `view-to-numbers` gives it: cameras, clock, and the one person found.

    The clock is that of long.make_motion: instants from the stretch's middle, lateness included.
    """
    middle_clock = (stretch.middle - long.PASS_TIME) * long.FRAMES_PER_SECOND
    views = []
    for shot in stretch.shots:
        middle = long.nearest_frame(shot, stretch.middle)
        if middle not in cameras[shot]:
            continue
        given = long.cameras_in_stretch(stretch, shot, cameras[shot], middle, middle_clock)
        people = {str(offset): [dict(xy=np.asarray(record[0]).tolist(), conf=np.asarray(record[1]).tolist())]
                  for offset in given if (record := poses[shot].get(middle + offset)) is not None}
        views.append(dict(
            shot=shot, score=stored[shot]["score"], people=people, repeated=[], toes={},
            cameras={str(offset): sequence.pack(cameras[shot][middle + offset]) for offset in given},
            clock={str(offset): reading for offset, (_, reading) in given.items()}))
    return views


def with_even_times(motion: dict) -> dict:
    """The motion with an empty body at instants it left out: the solver counts in even steps."""
    times = np.array(motion["times"], float)
    places = np.round((times - times[0]) * motion["fps"]).astype(int)
    if len(places) == places[-1] + 1:
        return motion
    count = int(places[-1]) + 1
    every = dict(motion, times=(times[0] + np.arange(count) / motion["fps"]).tolist())
    for name, empty in (("joints", [None] * JOINTS), ("left_toe", None), ("right_toe", None), ("n_views", 0)):
        filled = [empty] * count
        for place, value in zip(places.tolist(), motion[name]):
            filled[place] = value
        every[name] = filled
    return every


def ask(inputs: dict) -> dict:
    """The answer of the definition."""
    if ADDRESS not in os.environ:
        raise NotSolved("the body solver did not start")
    question = json.dumps(inputs, default=lambda value: value.tolist()).encode()
    asked = urllib.request.Request(os.environ[ADDRESS], question, {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    until = time.time() + LONGEST_LOADING
    while True:
        try:
            with opener.open(asked, timeout=LONGEST_FIT) as answer:
                said = json.loads(answer.read())
            break
        except OSError as error:
            still_loading = isinstance(getattr(error, "reason", None), ConnectionRefusedError)
            if not still_loading or time.time() > until:
                raise NotSolved("the body solver gave no answer: %s" % error) from error
            time.sleep(LOOK_AGAIN)
    if said.get("error") or not said["event"]:
        raise NotSolved("the body solver failed: %s" % (said.get("error") or "no motion to start from"))
    return said["event"]


def fit(motion: dict, stretch: Any, poses: dict, cameras: dict, start_body: Any, stored: dict,
        touches: list[dict] | None = None) -> dict:
    """The motion with the fitted body in it, `solve_seconds` and `support`: from how many places each joint
    was seen at each instant, 0 where the body or the ball put it there. Raises NotSolved.

    touches: where he played the ball, ball_touches.of_passer. `feet_at_ball` then says with which foot, and
    `placed_from_ball` which joints are where they are because the ball was there."""
    began = time.time()
    even = with_even_times(motion)
    if touches:
        even = dict(even, ball_touches=[dict(touch, t=touch["t"] - stretch.middle) for touch in touches])
    event = ask(dict(motion=even, views=views_in_numbers(stretch, poses, cameras, stored),
                     at_contact=long.body_for_json(joints_as_array(start_body))))
    why = [reason for reason in event["why"] if not reason.startswith(FOR_KICKERS_ONLY)]
    if event["verdict"] == "refused" and any(reason.startswith(REFUSED_FOR) for reason in why):
        raise NotSolved("the fitted body is refused: " + "; ".join(why))
    step = 1 / motion["fps"]
    places = np.round((np.array(motion["times"]) - motion["times"][0]) / step).astype(int)
    of_ball = dict(feet_at_ball=event["feet_at_ball"], placed_from_ball=[
        event["placed_from_ball"][place][:JOINTS] for place in places]) if touches else {}
    return dict(
        motion, **of_ball, joints=[event["joints"][place] for place in places],
        support=[[count if count >= VIEWS_TO_MEASURE else 0 for count in event["joint_views"][place]]
                 for place in places],
        verdict="rough" if why else "good", why=why, checks=event["checks"], solver=event["solver"],
        solve_seconds=round(time.time() - began, 2))
