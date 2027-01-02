"""Places of the ball that no ball can have been at, though no single step to them is too fast: out of its way and back.

Between two touches a ball flies: gravity, drag and nothing else. Something that touches it turns it once. So at a
touch every place is still on the flight before it or already on the flight after it, however hard the touch, and one
or two places that are on neither are a wrong measurement. ball_track.py repairs them; this file imports nothing of
the run, so it can look at any stored path:

    pipeline/workflow/.venv/bin/python -B pipeline/whole_move/ball_jumps.py pipeline/whole_move/out/NAME
"""
from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])
DRAG = 0.0133  # 1/m, as in ball_flight.py
MOST_IN_A_ROW = 2  # places off the way: more in a row are a way of their own
OUT_OF_THE_WAY = 0.3  # meters: in 0.04 s and back, 7.5 m/s one way and then the other
POINT_ERROR = 0.05  # meters that a good place is off, as in ball_flight.py; more where its views miss it by more
SURE = 3.0  # times that error, carried on from the places beside it: the further from them, the larger
ON_ONE_FLIGHT = 0.12  # meters that places of one flight may miss it by
SIDE = (3, 4)  # places on one side that show a flight
BRIDGE = (2, 3, 4)  # places on each side for one flight that goes through both, FEWEST_ON_BRIDGE in all
FEWEST_ON_BRIDGE = 5
AT_SHOT = 0.01  # seconds
LONGEST_STEP = 0.1  # seconds: over a longer hole nobody knows the way
LOW = 0.35  # meters: so low the ground can have turned the ball
REACH = 0.9  # meters from a joint to the ball, as in who.py: further is nobody's touch
ROUND_TOUCH = 0.1  # seconds in which his body must be there
CLEAR_TURN = 6.0  # m/s: a smaller change of speed can be a path that is not exact


class Flight(NamedTuple):
    """The ball through a few places: where and how fast it is at `since`, and what pulls it."""
    since: float
    place: np.ndarray
    velocity: np.ndarray
    pull: np.ndarray

    def places_at(self, times: np.ndarray) -> np.ndarray:
        """Where the ball is then, one row each."""
        passed = (times - self.since)[:, None]
        return self.place + self.velocity * passed + self.pull * passed ** 2 / 2

    def misses(self, times: np.ndarray, places: np.ndarray) -> np.ndarray:
        """Meters from the flight to each place."""
        return np.linalg.norm(self.places_at(times) - places, axis=1)


class Way(NamedTuple):
    """The places of the ball, one row each."""
    times: np.ndarray
    places: np.ndarray
    errors: np.ndarray  # meters that each may be off


class Jump(NamedTuple):
    """One place, or two in a row, out of the ball's way."""
    numbers: tuple[int, ...]  # which points
    off: float  # meters from the way, of the one that is furthest


def flights_through(times: np.ndarray, places: np.ndarray) -> list[Flight]:
    """Through the air, and rolling: on the grass nothing pulls the ball down."""
    since = float(times.mean())
    unknown = np.c_[np.ones_like(times), times - since]
    velocity = np.linalg.lstsq(unknown, places, rcond=None)[0][1]
    flights = []
    for pull in (GRAVITY - DRAG * np.linalg.norm(velocity) * velocity, np.zeros(3)):
        straight = places - pull * (times - since)[:, None] ** 2 / 2
        flights.append(Flight(since, *np.linalg.lstsq(unknown, straight, rcond=None)[0], pull))
    return flights


def error_at(times: np.ndarray, beside: np.ndarray) -> np.ndarray:
    """How many times worse than one place the line through the places beside is known at each time."""
    since = beside - beside.mean()
    return np.sqrt(1 + 1 / len(beside) + (times - beside.mean()) ** 2 / (since @ since))


def has_hole(times: np.ndarray) -> bool:
    """Whether the ball is lost for a while between these instants."""
    return bool(np.diff(times).max() > LONGEST_STEP)


def off_flights(path: Way, beside: list[int], group: list[int]) -> np.ndarray | None:
    """How far each place of the group is from the flight through those beside it. None if they show no flight."""
    times, places, errors = path
    if beside[0] < 0 or beside[-1] >= len(times) or has_hole(times[sorted(beside + group)]):
        return None
    found, error = [], error_at(times[group], times[beside])
    for flight in flights_through(times[beside], places[beside]):
        worst = flight.misses(times[beside], places[beside]).max()
        if worst <= ON_ONE_FLIGHT:
            off = flight.misses(times[group], places[group])
            found.append(np.where(off > SURE * max(errors[beside].max(), worst) * error, off, 0.0))
    return np.min(found, axis=0) if found else None


def off_one_side(path: Way, group: list[int], is_before: bool) -> np.ndarray | None:
    """The same from the places before the group alone, or after it: the nearest that any count of them says."""
    sides = [list(range(group[0] - count, group[0])) if is_before
             else list(range(group[-1] + 1, group[-1] + 1 + count)) for count in SIDE]
    found = [off for side in sides if (off := off_flights(path, side, group)) is not None]
    return np.min(found, axis=0) if found else None


def bridges(path: Way, group: list[int]) -> Iterator[list[int]]:
    """The places on both sides of a group that one flight may go through, the most first."""
    for before, after in sorted(product(BRIDGE, BRIDGE), key=sum, reverse=True):
        beside = [*range(group[0] - before, group[0]), *range(group[-1] + 1, group[-1] + 1 + after)]
        if before + after >= FEWEST_ON_BRIDGE and beside[0] >= 0 and beside[-1] < len(path.times):
            yield beside


def off_bridge(path: Way, group: list[int]) -> np.ndarray | None:
    """The same from one flight that goes through the places before the group and after it."""
    found = (off_flights(path, beside, group) for beside in bridges(path, group))
    return next((off for off in found if off is not None), None)


def places_between(path: Way, group: list[int]) -> np.ndarray:
    """Where the ball was instead, one row for each of the group: on the one flight through the places on both sides,
    or, if there is none, as beside a touch, on the straight way between the two next to it."""
    for beside in bridges(path, group):
        times, places = path.times[beside], path.places[beside]
        if has_hole(path.times[sorted(beside + group)]):
            continue
        flight = min(flights_through(times, places), key=lambda each: each.misses(times, places).max())
        if flight.misses(times, places).max() <= ON_ONE_FLIGHT:
            return flight.places_at(path.times[group])
    ends = [group[0] - 1, group[-1] + 1]
    return np.array([np.interp(path.times[group], path.times[ends], axis) for axis in path.places[ends].T]).T


def off_the_way(path: Way, group: list[int]) -> float:
    """Meters by which a group is out of the ball's way; 0 if it is on it, or if nobody can tell."""
    bridge = off_bridge(path, group)
    if bridge is not None:
        return float(bridge.max()) if bridge.min() > OUT_OF_THE_WAY else 0.0
    sides = [off_one_side(path, group, is_before) for is_before in (True, False)]
    known = [side for side in sides if side is not None]
    is_at_end = group[0] == 0 or group[-1] == len(path.times) - 1
    if len(known) < (1 if is_at_end else 2):
        return 0.0
    if is_at_end and path.places[group, 2].min() < LOW:
        return 0.0  # the ground may have turned it, and nothing after it says that it did not
    nearest = np.min(known, axis=0)
    return float(nearest.max()) if nearest.min() > OUT_OF_THE_WAY else 0.0


def path_of(points: list[dict]) -> Way:
    """The path through measured points, each as exact as its views agree."""
    misses = [max((point.get("miss_cm") or {}).values(), default=0.0) / 100 for point in points]
    return Way(np.array([point["t"] for point in points]), np.array([point["xyz"] for point in points], float),
                np.maximum(misses, POINT_ERROR))


def find_jumps(points: list[dict]) -> list[Jump]:
    """Every place out of the ball's way, one group at a time, the furthest out first: beside a wrong place a good one
    looks wrong too. Nothing is said of the shot itself, at 0, or of a place behind the goal line, where there is a net."""
    left = [number for number, point in enumerate(points) if point["xyz"][0] > 0]
    jumps = []
    while left:
        path = path_of([points[number] for number in left])
        groups = [list(range(first, first + count)) for count in range(1, MOST_IN_A_ROW + 1)
                  for first in range(len(left) - count + 1)]
        groups = [group for group in groups if np.abs(path.times[group]).min() > AT_SHOT]
        # one place alone before two: the second is only taken where the first does not explain it
        off, _, group = max(((off_the_way(path, group), -len(group), group) for group in groups),
                            default=(0.0, 0, []))
        if off <= 0:
            break
        jumps.append(Jump(tuple(left[place] for place in group), round(off, 2)))
        left = [number for place, number in enumerate(left) if place not in group]
    return sorted(jumps)


def nearest_body(touch: dict, bodies: list[dict]) -> float | None:
    """Meters from a touch to the nearest joint of anybody whose body is known then. None if nobody's is."""
    found = []
    for body in bodies:
        joints = [joints for seconds, joints in zip(body["times"], body["joints"])
                  if abs(seconds - touch["t"]) <= ROUND_TOUCH]
        if joints:
            found.append(float(np.linalg.norm(np.array(joints, float) - touch["place"], axis=-1).min()))
    return min(found, default=None)


def unexplained_turns(touches: list[dict], bodies: list[dict], seen_near: dict[float, float]) -> list[dict]:
    """The touches in the air that nobody made, `{t, change_ms, nearest_m}`: no body is near the ball and the ground is
    not. seen_near: {time: meters to the nearest person in the pictures}, who.json. A touch at which nobody was looked
    for is not among them: not every player has a body."""
    turns = []
    for touch in touches:
        is_low = touch["kind"] == "bounce" or touch["place"][2] < LOW
        if is_low or touch["change_ms"] < CLEAR_TURN or touch["place"][0] <= 0 or touch["t"] not in seen_near:
            continue
        nearest = min(seen_near[touch["t"]], *(
            [near] if (near := nearest_body(touch, bodies)) is not None else []), float("inf"))
        if nearest > REACH:
            turns.append(dict(t=touch["t"], change_ms=touch["change_ms"],
                              nearest_m=None if nearest == float("inf") else round(nearest, 2)))
    return turns


def note_turns(folder: Path) -> None:
    """Writes the unexplained turns of a whole move into the quality of its ball.json, once its bodies are there."""
    file = folder / "ball.json"
    if not file.exists():
        return
    answer = json.loads(file.read_text())
    looked = folder / "who.json"
    seen_near = {row["t"]: min([person["nearest_joint_m"] for person in row["people"]], default=float("inf"))
                 for row in (json.loads(looked.read_text()) if looked.exists() else [])}
    bodies = [body for body in map(json.loads, (
        each.read_text() for each in [*folder.glob("bodies_*.json"), folder / "keeper/bodies_keeper.json"]
        if each.exists())) if body.get("joints")]
    turns = unexplained_turns([touch for touch in answer["touches"] if "place" in touch], bodies, seen_near)
    answer["quality"]["unexplained_turns"] = turns
    file.write_text(json.dumps(answer, indent=1))


def main() -> None:
    """Prints the jumps of a stored path: a folder of pipeline/whole_move/out, or a file with a ball in it."""
    given = Path(sys.argv[1])
    stored = json.loads((given / "ball.json" if given.is_dir() else given).read_text())
    ball = stored["ball"]
    points = ball if isinstance(ball, list) else ball["points"]
    jumps = find_jumps(points)
    for jump in jumps:
        for number in jump.numbers:
            point = points[number]
            print("%.2f s  %.2f m out of its way  at %s  from views %s" % (
                point["t"], jump.off, point["xyz"], ", ".join(point.get("views", [])) or "none"))
    print("%d of %d places are where the ball cannot have been" % (
        sum(len(jump.numbers) for jump in jumps), len(points)))


if __name__ == "__main__":
    main()
