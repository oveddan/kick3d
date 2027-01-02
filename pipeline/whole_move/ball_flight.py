"""The ball's flight after the shot: what cannot be the ball is thrown out, and where the views lose the ball
its flight is carried on.

The flight is fitted to the measured points, and to the lines of sight of views that still see the ball when
the others have lost it: gravity, the air's drag, and one steady spin that bends it. What is carried on is
`kind: "fitted"` in the scene, never "measured". Switched off with KICK3D_WHOLE_BALL_FLIGHT=0.
"""
import os
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

IS_ON = os.environ.get("KICK3D_WHOLE_BALL_FLIGHT") != "0"
GRAVITY = np.array([0.0, 0.0, -9.81])
DRAG = 0.0133  # 1/m: air 1.2 kg/m3, coefficient 0.25, a ball of 0.43 kg and 0.11 m radius
BALL_RADIUS = 0.11  # metres
HALF_GOAL, BAR = 3.66, 2.44  # metres: between the posts, and up to the bar
STEP = 0.04  # seconds between the points that are carried on, as between the measured ones
SMALL_STEP = 0.02  # seconds, of the sum along the flight
POINT_ERROR = 0.05  # metres that a measured point is off
USUAL_SPIN = 1.0  # 1/s: how strongly a kicked ball is bent; keeps the bend small where the points do not show it
FEWEST_POINTS, LEAST_SECONDS = 6, 0.2  # that a flight is fitted to
ONE_FLIGHT = 0.07  # metres: the middle miss of points that are all of one flight
LONGEST_CARRIED = 1.5  # seconds
SLOWEST = 5.0  # m/s: a slower ball is rolling or held, not on its way
HOLE = 0.06  # seconds without a point, after which the next ones must prove that they are the ball
MEETS = 1.0  # metres between the flight and the way of the points after a hole, at the touch between them
FEWEST_FOR_WAY = 3  # points after a hole from which their own way is taken
NEAR_FLIGHT = 0.4  # metres from the flight at which one view's line of sight is of this ball
LEFT_OUT_AT_ONCE = 4  # points, to see how much the crossing depends on them
FITTED_ERROR = 0.2  # metres that a fitted crossing can be off at least: up to 0.14 against measured ones


@dataclass
class Flight:
    """One flight: place and velocity at `start`, and what bends it."""
    start: float
    state: np.ndarray  # place, velocity, spin: 9 numbers

    def at(self, times: list[float]) -> np.ndarray:
        """The places at rising times, none before the start."""
        spin, state, now, places = self.state[6:], self.state[:6].copy(), self.start, []

        def change(state: np.ndarray) -> np.ndarray:
            speed = state[3:]
            (across, along, up), (over, side, twist) = speed, spin
            bend = (side * up - twist * along, twist * across - over * up, over * along - side * across)
            return np.concatenate([speed, GRAVITY - DRAG * np.sqrt(speed @ speed) * speed + bend])

        for seconds in times:
            steps = max(1, int(np.ceil((seconds - now) / SMALL_STEP - 1e-9)))
            length = (seconds - now) / steps
            for _ in range(steps):
                middle = change(state + length / 2 * change(state))
                state = state + length * middle
            now = seconds
            places.append(state[:3].copy())
        return np.array(places)


def fit(points: list[dict], sights: list[dict] = ()) -> Flight:
    """The flight through the points and past the lines of sight, each `{t, pos, ray}` with a ray of length 1."""
    seen = sorted([*points, *sights], key=lambda each: each["t"])
    times, start = [each["t"] for each in seen], points[0]["t"]
    line = np.polyfit([point["t"] for point in points], [point["xyz"] for point in points], 1)
    first = np.concatenate([points[0]["xyz"], line[0], np.zeros(3)])

    def misses(state: np.ndarray) -> np.ndarray:
        off = []
        for each, place in zip(seen, Flight(start, state).at(times)):
            off.append((place - each["xyz"]) if "xyz" in each else np.cross(each["ray"], place - each["pos"]))
        return np.concatenate([np.ravel(off) / POINT_ERROR, state[6:] / USUAL_SPIN])

    return Flight(start, least_squares(misses, first, loss="soft_l1").x)


def misses_of(flight: Flight, points: list[dict]) -> np.ndarray:
    """How far the flight misses the points, metres."""
    return np.linalg.norm(flight.at([point["t"] for point in points]) - [point["xyz"] for point in points], axis=1)


def last_flight(points: list[dict], touches: list[dict]) -> tuple[Flight, list[dict]] | None:
    """The flight that the points end with: from the shot if one flight explains them all, else from the first
    touch or bounce after which one does. None if there are too few points or the ball is not on its way."""
    starts = [0.0] + [touch["t"] for touch in touches if touch["t"] > 0]
    for start in sorted(starts):
        stretch = [point for point in points if point["t"] >= start]
        if len(stretch) < FEWEST_POINTS or stretch[-1]["t"] - stretch[0]["t"] < LEAST_SECONDS:
            return None
        flight = fit(stretch)
        if np.median(misses_of(flight, stretch)) <= ONE_FLIGHT:
            last = stretch[-1]["t"]
            before, after = flight.at([last, last + SMALL_STEP])
            return (flight, stretch) if np.linalg.norm(after - before) / SMALL_STEP >= SLOWEST else None
    return None


def is_reached(flight: Flight, last: float, run: list[dict]) -> bool:
    """Whether the ball can have come from its flight to the points after a hole: they are on the flight, or
    somebody or something met the ball in between, where the flight and their own way meet."""
    first = run[0]
    if np.linalg.norm(flight.at([first["t"]])[0] - first["xyz"]) <= MEETS:
        return True
    if len(run) < FEWEST_FOR_WAY:
        return False
    some = run[:FEWEST_FOR_WAY + 1]
    velocity = np.polyfit([point["t"] for point in some], [point["xyz"] for point in some], 1)[0]
    tried = np.linspace(last, first["t"], 15)
    way = first["xyz"] + (tried - first["t"])[:, None] * velocity
    return bool(np.linalg.norm(flight.at(list(tried)) - way, axis=1).min() <= MEETS)


def runs_of(points: list[dict]) -> list[list[dict]]:
    """The points in runs without a hole."""
    runs = [[points[0]]]
    for before, point in zip(points, points[1:]):
        if point["t"] - before["t"] > HOLE:
            runs.append([])
        runs[-1].append(point)
    return runs


def throw_out_unreachable(answer: dict) -> list[float]:
    """Takes out the runs of points after the shot that the ball cannot have come to. Returns their times."""
    after = [point for point in answer["ball"] if point["t"] >= 0]
    if not after:
        return []
    kept, thrown = [], []
    for run in runs_of(after):
        is_past_line = any(point["t"] > 0 and point["xyz"][0] <= 0 for point in kept)  # the net may do anything
        found = last_flight(kept, answer["touches"]) if kept and not is_past_line else None
        if found and not is_reached(found[0], kept[-1]["t"], run):
            thrown += [point["t"] for point in run]
        else:
            kept += run
    answer["ball"] = [point for point in answer["ball"] if point["t"] not in thrown]
    answer["touches"] = [touch for touch in answer["touches"] if touch["t"] <= kept[-1]["t"]]
    return thrown


def crossing(times: list[float], places: np.ndarray) -> dict | None:
    """Where the ball first passes the goal line, `{t, y, z}`."""
    for number in range(1, len(times)):
        before, after = places[number - 1], places[number]
        if times[number] > 0 and before[0] > 0 >= after[0]:
            share = before[0] / (before[0] - after[0])
            _, across, up = before + share * (after - before)
            return dict(t=round(float(times[number - 1] + share * (times[number] - times[number - 1])), 3),
                        y=round(float(across), 2), z=round(float(up), 2))
    return None


def sights_on(flight: Flight, last: float, sightings: list[dict]) -> list[dict]:
    """The lines of sight after the last measured point that pass near the flight: one view still sees the ball."""
    found = []
    for row in sorted(sightings, key=lambda each: each["t"]):
        if not last < row["t"] <= last + LONGEST_CARRIED:
            continue
        place = flight.at([row["t"]])[0]
        if place[0] <= 0 or place[2] <= BALL_RADIUS:
            break
        rays = [np.array(find["ray"]) / np.linalg.norm(find["ray"]) for find in row["finds"]]
        near = [(np.linalg.norm(np.cross(ray, place - row["pos"])), number) for number, ray in enumerate(rays)]
        if near and min(near)[0] <= NEAR_FLIGHT:
            found.append(dict(t=row["t"], shot=row["shot"], pos=np.array(row["pos"]), ray=rays[min(near)[1]]))
    return found


def carried(flight: Flight, last: float) -> tuple[list[float], np.ndarray]:
    """The flight from the last measured point to just past the goal line, to the ground, or LONGEST_CARRIED."""
    times = [round(last + STEP * number, 3) for number in range(round(LONGEST_CARRIED / STEP) + 1)]
    places = flight.at(times)
    ended = [number for number, place in enumerate(places) if place[0] <= 0 or place[2] <= BALL_RADIUS]
    until = ended[0] + 1 if ended else len(times)
    return times[:until], places[:until]


def how_sure(points: list[dict], sights: list[dict], last: float, where: dict) -> dict:
    """The most that the crossing moves when some of the points are left out, metres."""
    moved = [(0.0, 0.0)]
    for number in range(0, len(points), LEFT_OUT_AT_ONCE):
        fewer = points[:number] + points[number + LEFT_OUT_AT_ONCE:]
        other = crossing(*carried(fit(fewer, sights), last)) if len(fewer) >= FEWEST_POINTS else None
        if other:
            moved.append((abs(other["y"] - where["y"]), abs(other["z"] - where["z"])))
    return dict(y=round(max(each[0] for each in moved), 2), z=round(max(each[1] for each in moved), 2))


def says_where(where: dict | None, error: dict) -> str:
    """"in" the goal, "outside" it, "unclear" where the ball or the error reaches a post or the bar, or
    "not reached". error: {"y", "z"}, metres."""
    if where is None:
        return "not reached"
    beside, above = abs(where["y"]) - HALF_GOAL, where["z"] - BAR
    if beside > error["y"] or above > error["z"]:
        return "outside"
    return "in" if beside < -error["y"] and above < -error["z"] else "unclear"


def carry_on(answer: dict, sightings: list[dict]) -> dict:
    """What is known of the ball at the goal line, measured or carried on; `points` are those carried on."""
    after = [point for point in answer["ball"] if point["t"] >= 0 and point["kind"] != "interpolated"]
    none = dict(points=[], measured_until=after[-1]["t"] if after else None, goal_line=None, where="not reached")
    if not after:
        return none
    where = crossing([point["t"] for point in after], np.array([point["xyz"] for point in after]))
    if where:
        return dict(none, goal_line=dict(where, kind="measured"), 
                    where=says_where(where, dict(y=BALL_RADIUS, z=BALL_RADIUS)))
    found, last = last_flight(after, answer["touches"]), after[-1]["t"]
    if not found or after[-1]["xyz"][0] <= 0:
        return none
    flight, points = found
    sights = sights_on(flight, last, sightings)
    if sights:
        flight = fit(points, sights)
    times, places = carried(flight, last)
    where, off = crossing(times, places), 100 * misses_of(flight, points)
    moved = how_sure(points, sights, last, where) if where else dict(y=0.0, z=0.0)
    error = {axis: max(FITTED_ERROR, metres) for axis, metres in moved.items()}
    return dict(
        points=[dict(t=seconds, xyz=np.round(place, 4).tolist(), kind="fitted")
                for seconds, place in zip(times[1:], places[1:])],
        measured_until=last, goal_line=where and dict(where, kind="fitted", error=error),
        where=says_where(where, error), fitted_to=len(points), from_time=points[0]["t"],
        one_view_until=sights[-1]["t"] if sights else None, lines_of_sight=len(sights),
        miss_cm_middle=round(float(np.median(off)), 1), miss_cm_worst=round(float(off.max()), 1))


def in_words(flight: dict) -> str:
    """One plain line on what is measured and what is not."""
    said = "measured until %.2f s after the shot; from there on its flight is calculated, not measured" % (
        flight["measured_until"])
    where = flight["goal_line"]
    if where is None:
        return said + ", and it does not reach the goal line"
    place = "%.2f m from the middle and %.2f m up" % (abs(where["y"]), where["z"])
    ending = {
        "in": "it passes the goal line inside the goal, %s" % place,
        "outside": "it passes the goal line outside the goal, %s" % place,
        "unclear": "it comes to the goal line at the post or the bar, %s: too near to say if it goes in" % place}
    return "%s: %s" % (said, ending[flight["where"]])
