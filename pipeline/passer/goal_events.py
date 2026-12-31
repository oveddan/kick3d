"""What the ball of a finished scene meets after the shot, by the rules of this folder and of whole_move/.

"bounce", "post" and "net" are found by window_net.py (`find_events`), as sudden changes of the ball's
velocity; which of them a clip can have is in clip.py (`ball_events`). "goal line" is where the ball's path
passes it, and only if that is clearly inside the goal (pipeline/whole_move/ball_flight.py).

Prints {"events": [{"name", "t"}, ...]} in order of time. No file is written and no picture is looked at.

Needs more than the scene, as window_net.py loads the clocks of the clip's views: out_CLIP/clocks.json, which
window_clocks.py writes (not for Serie A). The clip's folder, out_CLIP/ or out/ for Serie A, is made if it
is not there (shared.py).

    KICK3D_CLIP=pulisic pipeline/workflow/.venv/bin/python -B pipeline/passer/goal_events.py SCENE_FILE
"""
import contextlib
import json
import sys
from pathlib import Path

from shared import HERE, np
from scene_types import BALL_RADIUS, BallPoint, JsonDict
from window_net import find_events

# Last, as files of that folder have the names of files here.
sys.path.append(str(HERE.parent / "whole_move"))
from ball_flight import crossing, says_where  # noqa: E402

IN_GOAL = "in"  # what says_where calls it


def main() -> None:
    """Reads the scene's ball and prints what it meets."""
    scene = json.loads(Path(sys.argv[1]).read_text())
    with contextlib.redirect_stdout(sys.stderr):  # find_events tells what it sees
        events = events_after_shot(scene["ball"]["points"])
    print(json.dumps(dict(events=events)))


def events_after_shot(points: list[BallPoint]) -> list[JsonDict]:
    """All events of the ball's path after the shot. points: of the whole path, in order of time."""
    measured = [point for point in points if point["t"] > 0 and point["kind"] == "measured"]
    turns = [dict(name=event["name"], t=event["t"]) for event in find_events(measured)]
    return sorted([*turns, *goal_line_events(points)], key=lambda event: event["t"])


def goal_line_events(points: list[BallPoint]) -> list[JsonDict]:
    """The ball passing the goal line, or nothing where it does not, or not clearly inside the goal."""
    after = [point for point in points if point["t"] >= 0]
    where = crossing([point["t"] for point in after], np.array([point["xyz"] for point in after]))
    error = dict(y=BALL_RADIUS, z=BALL_RADIUS)  # as whole_move/ has it for a measured crossing
    return [dict(name="goal line", t=where["t"])] if says_where(where, error) == IN_GOAL else []


if __name__ == "__main__":
    main()
