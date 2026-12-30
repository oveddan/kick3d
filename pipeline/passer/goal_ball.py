"""The ball from the trap to the net, step 2: 3D from the sightings of goal_look.py. No paid calls.

Clocks: the views' clocks differ by a part of a picture. One free flight between the keeper's touch
and the bounce is fitted to all sightings, with one shift per view (`fit_clocks`). The shifts add up
to zero, so time zero stays the stored run's (foot meets ball).

Points: a point is `measured` where the lines of sight of two or more views pass within LIMIT of it.
A picture taken a little early or late is carried to the shared instant with the ball's own movement
over that part of a picture. Instants without a point are listed, not filled in.

Checks: where the path crosses the goal line, how high it is at the bounce (it should be a ball's
radius), the speed off the foot, and the same with each view left out in turn.

Writes out/ball_goal.json.
"""
import json
from collections import Counter
from typing import NamedTuple

from numpy.typing import NDArray
from scipy.optimize import least_squares

from shared import OUT, np
from clip import CLIP
from file_io import read_pickle, rounded, write_json
from flight import path as flight_path
from goal_look import (
    CONTACT_FRAME, ROUGH_LIMIT, Agreement, LookInView, Sighting, agree, views_with_finds)
from scene_types import (
    BALL_RADIUS, HALF_GRAVITY, JsonDict, Metres, Points3D, Seconds, Shot, Times, Vector3D,
    place_between)
from views import FRAMES_PER_SECOND, SightLine, nearest_point_to_lines

# All times are seconds from the shot on goal. Numbers without another source were chosen by hand
# on this clip.

# ---- What touches the ball.
# Read off the measured points (where their speed jumps) and looked at in the pictures.
KEEPER_TOUCH = 0.23
BOUNCE = 1.17
NET_BULGES = 1.50
NET_TURNS_BALL = 1.54
# The path is cut at the trap, off the thigh, and at the shot, keeper, grass and net.
CUTS = CLIP.ball_cuts
CUT_SLACK = 1e-9  # so that an instant equal to a cut counts as after it

# ---- Accepting a point, metres.
LIMIT = 0.12  # from a line of sight to the point, as in ball3d.py
GATE = 0.6  # from the point found the round before, as in ball3d.py
# Where there is no such point: a rough limit (goal_look.py's) and anywhere on the pitch.
ANYWHERE = 99
SOMEWHERE = np.array([5.0, 0, 1.0])
ROUNDS = 3  # times the points are found again with the speed of the points before

# The ball's speed at an instant comes from up to this many points on the same side of every touch.
POINTS_FOR_SPEED = 7
# With more points than this, the height is a curve; with fewer, a straight line.
MOST_POINTS_FOR_LINE = 4

# ---- The free flight that the clocks come from.
FREE_START, FREE_END = CLIP.free_flight
# The fitted flight starts a little before that and ends a little after, so that sightings moved by
# a clock shift are still on it.
SPARE_BEFORE = 0.03
SPARE_LENGTH = 0.1
FLIGHT_STEPS = 200
USUAL_DRAG = 0.007  # per metre, what the fit starts from
MISS_UNIT = 0.03  # metres: a miss this large counts as 1
PUSH_UNIT = 5  # m/s2: a constant push this large costs as much
SUM_WEIGHT = 1e4  # keeps the sum of the clock shifts at zero

# ---- The stretches that the speeds and crossings are read from.
BEFORE_BOUNCE = (0.90, 1.16)
AFTER_BOUNCE = (1.18, 1.36)
BOUNCE_BETWEEN = (1.10, 1.25)
GOAL_LINE_BETWEEN = (1.1, 1.3)
OFF_THE_FOOT = (0.02, 0.20)
FIRST_HALF_END = 0.115  # the two halves of that share the point at 0.11
SECOND_HALF_START = 0.105
AFTER_KEEPER = (0.26, 0.50)

STORED_RUN_SPEED = 18.1  # m/s off the foot in the stored run, written for comparison
PARTS = {
    "trap to shot": (-0.7, -0.01),
    "shot to keeper": (0, KEEPER_TOUCH),
    "keeper to bounce": (KEEPER_TOUCH, BOUNCE),
    "bounce to net": (BOUNCE, NET_TURNS_BALL),
    "in the net": (NET_TURNS_BALL, 3),
    "after the shot, all": (0, 3),
}

Looks = dict[int, dict[Shot, LookInView]]  # {frames after the shot: what each view gave}
Places = dict[int, Agreement]  # {frames after the shot: where the views agree the ball is}
ClockShifts = dict[Shot, Seconds]  # how much is taken off each view's times
TimedSighting = tuple[Shot, Seconds, Sighting]  # the time is by the view's own clock
# The free flight's place, velocity, drag and push (see `flight.path`), then each view's shift.
FittedNumbers = NDArray[np.float64]
Curve = list[np.poly1d]  # x, y and z in metres as functions of the time


class BallPath(NamedTuple):
    """The ball's points as arrays, in order of time."""

    times: Times
    places: Points3D


class Solution(NamedTuple):
    """The ball in 3D, and the clocks and the free flight behind it."""

    places: Places
    clock_shifts: ClockShifts
    flight_misses: dict[Shot, float] | None  # cm, rms per view; None if the clocks were given
    flight: FittedNumbers | None  # None if the clocks were given


def main() -> None:
    """Solves the ball's path, checks it, and writes out/ball_goal.json."""
    data = read_pickle(OUT / "ball_goal_seen.pkl")
    seen = data["seen"]
    solution = solve(seen)
    print("clock shifts, pictures", in_pictures(solution.clock_shifts),
          "flight misses, cm", solution.flight_misses,
          "flight", rounded(solution.flight[:10], 3))

    rows = [
        describe_point(step, solution, seen[step])
        for step in sorted(seen) if step in solution.places
    ]
    quality = describe_quality(seen, solution, rows, data["calls"])
    write_json(OUT / "ball_goal.json", dict(ball=rows, quality=quality), indent=1)
    print(json.dumps(quality))


# ---- The ball in 3D

def solve(
        seen: Looks, drop: Shot | None = None, shift: ClockShifts | None = None) -> Solution:
    """The ball at every instant that two or more views agree on.

    drop: a view to leave out; shift: the clocks to use, fitted here if None.
    """
    places = find_places(seen, {}, None, {}, drop)
    flight_misses = None
    flight = None
    if shift is None:
        shift, flight_misses, flight = fit_clocks(seen, places)
    for _ in range(ROUNDS):
        places = find_places(seen, shift, ball_path(places), places, drop)
    return Solution(places, shift, flight_misses, flight)


def find_places(
        seen: Looks, shift: ClockShifts, path: BallPath | None, earlier: Places,
        drop: Shot | None) -> Places:
    """Where the views agree the ball is, at every instant they do.

    path: the ball's points so far, to carry a late picture back with; None: pictures are taken as
    they are. earlier: the points of the round before, which the new ones must be near.
    """
    places = {}
    for step, looks in seen.items():
        finds = views_with_finds(looks)
        finds.pop(drop, None)

        def shift_to_instant(shot: Shot) -> Vector3D:
            # From when the picture was taken back to the instant.
            late = looks[shot]["late"] - shift[shot]
            return -velocity_at(path, step / FRAMES_PER_SECOND) * late

        move = None if path is None else shift_to_instant
        if step in earlier:
            agreed = agree(finds, earlier[step].place, GATE, LIMIT, move)
            is_good = agreed is not None and not agreed.is_unclear
        else:
            agreed = agree(finds, SOMEWHERE, ANYWHERE, ROUGH_LIMIT, move)
            is_good = agreed is not None
        if is_good:
            places[step] = agreed
    return places


def ball_path(places: Places) -> BallPath:
    """The points as arrays, in order of time."""
    steps = sorted(places)
    return BallPath(
        np.array(steps) / FRAMES_PER_SECOND, np.array([places[step].place for step in steps]))


def velocity_at(path: BallPath, seconds: Seconds) -> Vector3D:
    """The ball's velocity (m/s), from the nearest points on the same side of every touch."""
    cuts_before = int(np.searchsorted(CUTS, seconds + CUT_SLACK))
    stretch = min(max(cuts_before - 1, 0), len(CUTS) - 2)
    is_after_start = path.times >= CUTS[stretch] - CUT_SLACK
    is_before_end = path.times < CUTS[stretch + 1] - CUT_SLACK
    in_stretch = np.where(is_after_start & is_before_end)[0]
    nearest_first = np.argsort(np.abs(path.times[in_stretch] - seconds), kind="stable")
    used = in_stretch[nearest_first[:POINTS_FOR_SPEED]]
    if len(used) < 2:
        return np.zeros(3)  # nothing is known of its speed: the picture is taken as it is

    height_degree = 2 if len(used) > MOST_POINTS_FOR_LINE else 1
    times = path.times[used] - seconds
    # The last coefficient but one is the slope at time 0, which is the instant asked for.
    return np.array([
        np.polyfit(times, path.places[used, axis], degree)[-2]
        for axis, degree in enumerate((1, 1, height_degree))
    ])


# ---- The views' clocks

def fit_clocks(
        seen: Looks, places: Places) -> tuple[ClockShifts, dict[Shot, float], FittedNumbers]:
    """Fits one free flight and one clock shift per view to all sightings of the free stretch.

    The flight has gravity, drag and a constant push. Returns the shifts, how far the sightings of
    each view are from the flight (cm, rms), and all the fitted numbers.
    The shifts sum to 0. A view that hardly sees the flight keeps its clock.
    """
    sightings = sightings_in_flight(seen, places)
    seen_by = Counter(shot for shot, _, _ in sightings)
    sees_flight = np.array([seen_by[shot] >= CLIP.fewest_for_clock for shot in CONTACT_FRAME])

    def cost(numbers: FittedNumbers) -> NDArray[np.float64]:
        push = numbers[7:10]
        shifts = numbers[10:][sees_flight]
        misses = misses_from_flight(numbers, sightings).ravel()
        return np.r_[misses / MISS_UNIT, push / PUSH_UNIT, shifts.sum() * SUM_WEIGHT]

    # How much each number is likely to change: metres, m/s, drag, push, seconds.
    scale = np.r_[[1] * 3, [5] * 3, 0.01, [3] * 3, [0.01] * len(CONTACT_FRAME)]
    fitted = least_squares(cost, first_numbers(places), loss="soft_l1", x_scale=scale).x
    shifts = np.where(sees_flight, fitted[10:], 0.0)
    return dict(zip(CONTACT_FRAME, shifts)), flight_misses_cm(fitted, sightings), fitted


def first_numbers(places: Places) -> FittedNumbers:
    """What the fit starts from: the points at FREE_START, no push and no clock shifts."""
    first_step = min(step for step in places if step / FRAMES_PER_SECOND >= FREE_START)
    return np.r_[
        places[first_step].place,
        velocity_at(ball_path(places), FREE_START),
        USUAL_DRAG,
        np.zeros(3 + len(CONTACT_FRAME)),
    ]


def misses_from_flight(numbers: FittedNumbers, sightings: list[TimedSighting]) -> Points3D:
    """From each sighting's line to the flight: vectors as long as the distance."""
    grid = np.linspace(0, FREE_END - FREE_START + SPARE_LENGTH, FLIGHT_STEPS)
    flight = flight_path(numbers[:10], grid, FLIGHT_STEPS)
    shift = dict(zip(CONTACT_FRAME, numbers[10:]))
    vectors = []
    for shot, seconds, sighting in sightings:
        since_start = seconds - shift[shot] - FREE_START + SPARE_BEFORE
        place = place_between(grid, flight, since_start)
        vectors.append(np.cross(place - sighting["pos"], sighting["ray"]))
    return np.array(vectors)


def flight_misses_cm(
        numbers: FittedNumbers, sightings: list[TimedSighting]) -> dict[Shot, float]:
    """How far each view's sightings are from the flight, cm, rms."""
    distances = np.linalg.norm(misses_from_flight(numbers, sightings), axis=1)
    misses = {}
    for shot in CONTACT_FRAME:
        squares = [
            distance * distance for distance, (seen_in, _, _) in zip(distances, sightings)
            if seen_in == shot
        ]
        misses[shot] = round(100 * float(np.sqrt(np.mean(squares))), 1)
    return misses


def sightings_in_flight(seen: Looks, places: Places) -> list[TimedSighting]:
    """The sightings behind the points of the free stretch, timed by their view's own clock."""
    return [
        (shot, step / FRAMES_PER_SECOND + seen[step][shot]["late"], sighting)
        for step, agreed in places.items()
        if FREE_START <= step / FRAMES_PER_SECOND <= FREE_END
        for shot, (sighting, _) in agreed.used.items()
    ]


# ---- The numbers asked for, from the points alone

def path_facts(places: Places) -> JsonDict:
    """The bounce, the goal line, and the speeds off the foot and after the keeper."""
    before = fit_curve(places, BEFORE_BOUNCE)
    after = fit_curve(places, AFTER_BOUNCE)
    _, _, height_before = before
    into_pitch_after, _, height_after = after
    bounce = crossing_time(height_before - height_after, 0, BOUNCE_BETWEEN)
    on_line = crossing_time(into_pitch_after, 0, GOAL_LINE_BETWEEN)
    whole_ball_over = crossing_time(into_pitch_after, -BALL_RADIUS, GOAL_LINE_BETWEEN)

    velocity, half_speeds = velocity_off_foot(places)
    keeper_start = AFTER_KEEPER[0]
    after_keeper = np.array([
        np.polyder(axis_curve)(keeper_start) for axis_curve in fit_curve(places, AFTER_KEEPER)])
    return dict(
        bounce=dict(t=round(bounce, 3), xyz=place_on(before, bounce)),
        goal_line=dict(
            t=round(on_line, 3),
            xyz=place_on(after, on_line),
            whole_ball_over_at=round(whole_ball_over, 3),
        ),
        off_the_foot=dict(
            speed_ms=round(float(np.linalg.norm(velocity)), 1),
            at_launch=rounded(velocity, 1),
            first_and_second_half_ms=rounded(half_speeds, 1),
        ),
        after_the_keeper=dict(
            speed_ms=round(float(np.linalg.norm(after_keeper)), 1),
            velocity=rounded(after_keeper, 1),
        ),
    )


def fit_curve(places: Places, stretch: tuple[Seconds, Seconds]) -> Curve:
    """Second-order curves through the points of a stretch, one for each axis."""
    start, end = stretch
    steps = [
        step for step in places
        if start - CUT_SLACK <= step / FRAMES_PER_SECOND <= end + CUT_SLACK
    ]
    times = np.array(steps) / FRAMES_PER_SECOND
    points = np.array([places[step].place for step in steps])
    return [np.poly1d(np.polyfit(times, points[:, axis], 2)) for axis in range(3)]


def crossing_time(
        curve: np.poly1d, value: Metres, between: tuple[Seconds, Seconds]) -> Seconds:
    """When a curve reaches a value within a stretch of time; NaN if it does not."""
    earliest, latest = between
    times = [
        root.real for root in (curve - value).roots
        if abs(root.imag) < 1e-9 and earliest < root.real < latest
    ]
    return float(times[0]) if times else np.nan


def place_on(curve: Curve, seconds: Seconds) -> list[Metres]:
    """The place on a curve at a time, for the JSON file."""
    return [round(float(axis_curve(seconds)), 3) for axis_curve in curve]


def velocity_off_foot(places: Places) -> tuple[Vector3D, list[float]]:
    """The velocity off the foot, and the speeds (m/s) from each half of the points there."""
    start, end = OFF_THE_FOOT
    steps = [step for step in places if start <= step / FRAMES_PER_SECOND <= end]
    times = np.array(steps) / FRAMES_PER_SECOND
    points = np.array([places[step].place for step in steps])
    half_speeds = [
        float(np.linalg.norm(launch_velocity(times[half], points[half])))
        for half in (times < FIRST_HALF_END, times > SECOND_HALF_START)
    ]
    return launch_velocity(times, points), half_speeds


def launch_velocity(times: Times, points: Points3D) -> Vector3D:
    """The one velocity at time 0 that, with gravity, fits the points best."""
    straightened = points.copy()
    straightened[:, 2] += HALF_GRAVITY * times ** 2
    return np.array([np.polyfit(times, straightened[:, axis], 1)[0] for axis in range(3)])


# ---- The result

def in_pictures(shift: ClockShifts) -> dict[Shot, float]:
    """Clock shifts in frames instead of seconds."""
    return {shot: round(seconds * FRAMES_PER_SECOND, 2) for shot, seconds in shift.items()}


def describe_point(step: int, solution: Solution, looks: dict[Shot, LookInView]) -> JsonDict:
    """One point of the ball for the JSON file."""
    place, used, _ = solution.places[step]
    row = dict(
        t=round(step / FRAMES_PER_SECOND, 4),
        xyz=rounded(place, 3),
        kind="measured",
        views=len(used),
        shots=sorted(used),
        miss_cm={str(shot): round(100 * miss, 1) for shot, (_, miss) in sorted(used.items())},
    )
    if len(used) > 2:
        row["without_one_view_cm"] = round(100 * move_without_one_view(step, solution, looks), 1)
    return row


def move_without_one_view(
        step: int, solution: Solution, looks: dict[Shot, LookInView]) -> Metres:
    """How far a point moves at most when one of its views is left out."""
    place, used, _ = solution.places[step]
    velocity = velocity_at(ball_path(solution.places), step / FRAMES_PER_SECOND)
    lines = {}
    for shot, (sighting, _) in used.items():
        late = looks[shot]["late"] - solution.clock_shifts[shot]
        lines[shot] = SightLine(sighting["pos"] - velocity * late, sighting["ray"])
    moves = []
    for left_out in lines:
        others = [line for shot, line in lines.items() if shot != left_out]
        moves.append(float(np.linalg.norm(nearest_point_to_lines(others) - place)))
    return max(moves)


def describe_quality(
        seen: Looks, solution: Solution, rows: list[JsonDict], calls: JsonDict) -> JsonDict:
    """How well the views agree, the numbers asked for, and the same without each view."""
    places, shift, flight_misses, _ = solution
    main_facts = path_facts(places)
    without_view = {}
    for shot in CONTACT_FRAME:
        remaining = solve(seen, shot, shift).places
        without_view[str(shot)] = dict(path_facts(remaining), instants=len(remaining))
    return dict(
        note="No reference 3D exists: the misses say how well the views agree, "
             "not how right they are.",
        cameras="refitted (joint.py, long_cameras.py), not the chain's stored ones: "
                "the ball at the shot in the stored scene uses the stored ones",
        shots_used=list(CONTACT_FRAME),
        clock_shift_pictures={str(shot): frames for shot, frames in in_pictures(shift).items()},
        one_flight_misses_cm={str(shot): miss for shot, miss in flight_misses.items()},
        not_measured_at=[step / FRAMES_PER_SECOND for step in sorted(seen) if step not in places],
        fitted=0,
        parts={
            name: summarize_part([row for row in rows if start <= row["t"] < end])
            for name, (start, end) in PARTS.items()
        },
        **main_facts,
        leaving_out_a_view=without_view,
        touches=dict(
            keeper=KEEPER_TOUCH,
            grass=main_facts["bounce"]["t"],
            net_first_bulges=NET_BULGES,
            net_turns_it=NET_TURNS_BALL,
            how="grass: the points before and after it meet there; keeper and net: "
                "read off the points and looked at in the pictures",
        ),
        stored_run_speed_ms=STORED_RUN_SPEED,
        calls={name: calls[name] for name in ("detector", "sam3")},
    )


def summarize_part(rows: list[JsonDict]) -> JsonDict:
    """How well one part of the path is measured."""
    misses = [miss for row in rows for miss in row["miss_cm"].values()]
    moves = [row["without_one_view_cm"] for row in rows if "without_one_view_cm" in row]
    return dict(
        instants=len(rows),
        first=rows[0]["t"],
        last=rows[-1]["t"],
        by_views={count: sum(row["views"] == count for row in rows) for count in (2, 3, 4)},
        miss_cm_middle=round(float(np.median(misses)), 1),
        miss_cm_worst=max(misses),
        without_one_view_cm=[round(float(np.median(moves)), 1), max(moves)],
    )


if __name__ == "__main__":
    main()
