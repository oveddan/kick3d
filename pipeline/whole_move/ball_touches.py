"""Where a man played the ball, as evidence for his body (one_body.py), and what the scene says of it.

Only the passer's: the scorer's body is made while the ball is still being looked for, and his foot at the shot
is measured by the views in every clip so far. Which foot it was, and whether the ball is needed to
place it, is found in pipeline/body_solver/ball_touch.py: a header is nobody's foot, as no foot is near the ball.
"""
from __future__ import annotations

import math
from itertools import groupby
from typing import Any

import clip
from file_io import read_json

VIEWS_NEEDED = 2
SAME_TIME = 0.002       # seconds: a touch this near a measured place was found at it, not between two
MAY_BE_LATER = 0.02     # seconds, half a step of ball_search.py: a touch found at a measured place is the last one before
#                         the ball turned, which it did somewhere in the step after it
LONGEST_GAP = 0.085     # seconds between two measured places, two steps: over more, a ball that is played between
#                         them was not tried
MEASURED_MISS = 0.03    # metres by which a measured place is off
TURNS_BY = 9.0          # m/s, what the ball's speed changes by at a touch, for how far the line misses its turn
# Both from every stored run, leaving a measured place out and drawing the line between its neighbors: without a touch
# two thirds of the lines were within 0.04 m of it (the middle one of nine clips), at a touch, in the middle of 0.08 s,
# within 0.18 m.
WHY = "his %s foot is placed from the ball at %.2f s, where one view alone sees it: not measured there"


def of_passer(state: dict[str, Any]) -> list[dict]:
    """[{"t", "place", "miss"}] of the pass, seconds from the shot and metres; empty if two views did not see
    the ball there."""
    file = clip.FOLDER / "ball.json"
    if state.get("pass_time") is None or not file.exists():
        return []
    return measured_touches(read_json(file), state["pass_time"])


def measured_touches(answer: dict[str, Any], seconds: float) -> list[dict]:
    """The touch at a time, with where the ball was measured then. The place that the touch itself has in
    ball.json is not used: it may be fitted, or two paths carried on to where they nearly meet."""
    found = measured_place(answer["ball"], seconds)
    return [dict(t=touch["t"], place=found[0], miss=found[1]) for touch in answer["touches"]
            if found and touch["t"] == seconds]


def measured_place(ball: list[dict], seconds: float) -> tuple[list[float], float] | None:
    """Where two views saw the ball at a time, and by how much that may be off, metres: a place measured then, or
    one on the line between the measured places just before and just after. None without them."""
    measured = [point for point in ball if point["kind"] == "measured" and len(point["views"]) >= VIEWS_NEEDED]
    for point in measured:
        if abs(point["t"] - seconds) <= SAME_TIME:
            return point["xyz"], math.hypot(MEASURED_MISS, TURNS_BY * MAY_BE_LATER)
    before = max((point for point in measured if point["t"] < seconds), key=lambda point: point["t"], default=None)
    after = min((point for point in measured if point["t"] > seconds), key=lambda point: point["t"], default=None)
    if before is None or after is None or after["t"] - before["t"] > LONGEST_GAP:
        return None
    gap = after["t"] - before["t"]
    share = (seconds - before["t"]) / gap
    place = [start + (end - start) * share for start, end in zip(before["xyz"], after["xyz"])]
    return place, math.hypot(MEASURED_MISS, TURNS_BY * gap * share * (1 - share))


def what_it_placed(fitted: dict[str, Any], times: list[float], touches: list[dict] | None) -> dict[str, Any]:
    """For the motion: the foot he played it with, if it is clear, and the joints the ball placed, with
    every stretch of instants in which it did."""
    if not touches:
        return {}
    said = {}
    known = [(touch, played) for touch, played in zip(touches, fitted["feet_at_ball"]) if played]
    if known:
        said["foot_at_ball"] = known[-1][1]["foot"]
    placed = []
    for joint in range(len(fitted["placed_from_ball"][0])):
        spans = groupby(zip(times, fitted["placed_from_ball"]), key=lambda each: each[1][joint])
        for is_placed, span in spans:
            if is_placed:
                when = [seconds for seconds, _ in span]
                placed.append({"joint": joint, "from": round(when[0], 4), "to": round(when[-1], 4)})
    if placed:
        said.update(placed_from_ball=placed, placed_why=[
            WHY % (played["foot"], touch["t"]) for touch, played in known if played["placed_from_ball"]])
    return said
