"""Places where no ball can have been (ball_jumps.py), replaced by the ball's way between the places beside them.

Such a place gets `kind: "interpolated"` and no views, so that it is never taken for a measured one. That is done for
at most two places in a row, 0.08 s. A longer bad stretch, or one at an end of the path, is left out: a hole.
A touch that only the wrong place made goes with it.
"""
from collections.abc import Callable
from itertools import groupby

import numpy as np

from ball_jumps import MOST_IN_A_ROW, find_jumps, path_of, places_between

INTERPOLATED = "interpolated"  # the kind of such a point
LONGEST_BETWEEN = 0.125  # seconds between the places on both sides: two instants and no hole beside them
ROUND_JUMP = 0.12  # seconds on each side from which the definition takes a touch's two speeds: so far a place makes one
LEFT_OUT = "left out"  # how the reason of such a place starts

TouchesOf = Callable[[list[dict]], list[dict]]


def stretches(numbers: list[int]) -> list[list[int]]:
    """The numbers, those that follow each other together."""
    return [[number for _, number in run]
            for _, run in groupby(enumerate(numbers), key=lambda each: each[1] - each[0])]


def is_short(points: list[dict], stretch: list[int]) -> bool:
    """Whether the ball is known close on both sides of it."""
    before, after = stretch[0] - 1, stretch[-1] + 1
    return (len(stretch) <= MOST_IN_A_ROW and before >= 0 and after < len(points)
            and points[after]["t"] - points[before]["t"] <= LONGEST_BETWEEN)


def touches_with(touches: list[dict], points: list[dict], jumps: list[float], touches_of: TouchesOf) -> list[dict]:
    """The touches, and round the jumps those that the repaired path has instead."""
    def is_near(touch: dict) -> bool:
        return any(abs(touch["t"] - seconds) <= ROUND_JUMP + 1e-6 for seconds in jumps)
    return sorted([touch for touch in touches if not is_near(touch)] + [
        touch for touch in touches_of(points) if is_near(touch)], key=lambda touch: touch["t"])


def repair(answer: dict, touches_of: TouchesOf) -> dict:
    """The answer without its jumps. `quality` has `jumps`, `jumps_left` and `repaired`: [{t, why, moved_m}], moved_m
    None where a place is left out. touches_of: the touches that a list of points has."""
    points = list(answer["ball"])
    wrong = sorted(number for jump in find_jumps(points) for number in jump.numbers)
    told = []
    for stretch in stretches(wrong):
        places = [None] * len(stretch)
        if is_short(points, stretch):
            first = stretch[0]
            near = [number for number in range(len(points)) if number in stretch or number not in wrong]
            places = places_between(path_of([points[number] for number in near]),
                                    [near.index(first) + place for place in range(len(stretch))])
        for number, place in zip(stretch, places):
            old = points[number]
            if place is None:
                told.append(dict(t=old["t"], moved_m=None, why="%s: no ball can have been there, and the way between "
                                 "is not known over %d in a row, a hole or an end" % (LEFT_OUT, len(stretch))))
                points[number] = None
                continue
            told.append(dict(t=old["t"], moved_m=round(float(np.linalg.norm(place - old["xyz"])), 2),
                             why="interpolated: no ball can have been there"))
            points[number] = dict(t=old["t"], xyz=np.round(place, 3).tolist(), kind=INTERPOLATED, views=[], miss_cm={})
    points = [point for point in points if point is not None]
    touches = touches_with(answer["touches"], points, [row["t"] for row in told], touches_of) if told \
        else answer["touches"]
    kinds = [point["kind"] for point in points]
    return dict(answer, ball=points, touches=touches, quality=dict(
        answer["quality"], jumps=len(told), repaired=told,
        jumps_left=sum(len(jump.numbers) for jump in find_jumps(points)),
        **{kind: kinds.count(kind) for kind in ("measured", "fitted", INTERPOLATED)}))
