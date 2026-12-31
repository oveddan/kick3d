"""Where a man played the ball, as evidence for his body (one_body.py), and what the scene says of it.

Only the passer's: the scorer's body is made while the ball is still being looked for, and his foot at the shot
is measured by the views in every clip so far. Which foot it was, and whether the ball is needed to
place it, is found in pipeline/body_solver/ball_touch.py: a header is nobody's foot, as no foot is near the ball.
"""
from __future__ import annotations

from typing import Any

import clip
from file_io import read_json

BALL_NEAR = 0.045  # seconds: a place of the ball this near the touch, one step of ball_search.py
VIEWS_NEEDED = 2
WHY = "his %s foot is placed from the ball at %.2f s, where one view alone sees it: not measured there"


def of_passer(state: dict[str, Any]) -> list[dict]:
    """[{"t", "place"}] of the pass, seconds from the shot and metres; empty if two views did not see the ball."""
    file = clip.FOLDER / "ball.json"
    if state.get("pass_time") is None or not file.exists():
        return []
    return measured_touches(read_json(file), state["pass_time"])


def measured_touches(answer: dict[str, Any], seconds: float) -> list[dict]:
    """The touch at a time, if the ball was measured by two views beside it."""
    is_measured = any(
        abs(point["t"] - seconds) <= BALL_NEAR and point["kind"] == "measured" and len(point["views"]) >= VIEWS_NEEDED
        for point in answer["ball"])
    return [dict(t=touch["t"], place=touch["place"]) for touch in answer["touches"]
            if is_measured and touch["t"] == seconds and "place" in touch]


def what_it_placed(fitted: dict[str, Any], times: list[float], touches: list[dict] | None) -> dict[str, Any]:
    """For the motion: the foot he played it with, if it is clear, and the joints the ball placed, and when."""
    if not touches:
        return {}
    said = {}
    known = [(touch, played) for touch, played in zip(touches, fitted["feet_at_ball"]) if played]
    if known:
        said["foot_at_ball"] = known[-1][1]["foot"]
    placed = []
    for joint in range(len(fitted["placed_from_ball"][0])):
        when = [seconds for seconds, joints in zip(times, fitted["placed_from_ball"]) if joints[joint]]
        if when:
            placed.append({"joint": joint, "from": round(when[0], 4), "to": round(when[-1], 4)})
    if placed:
        said.update(placed_from_ball=placed, placed_why=[
            WHY % (played["foot"], touch["t"]) for touch, played in known if played["placed_from_ball"]])
    return said
