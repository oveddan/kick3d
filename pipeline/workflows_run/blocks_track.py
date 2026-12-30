"""The Python blocks of hosted/kick3d-ball-track.json: sightings of the ball in, its 3D track and
what touched it out.

build_track.py copies this whole file, as text, into both blocks of the definition. In Roboflow's
sandbox a block calls its own function (`run_ball_track` or `run_ball_touches`, at the end) and
finds the others beside it. So this file must stand alone: it can import nothing from this project.

The maths is that of pipeline/passer/ball3d.py, goal_ball.py, back_ball.py and touches.py in one piece.
Those three followed one stretch each, with the places where something touches the ball set by
hand. Here the touches are found on the way, by the rule of touches.py. Numbers in, no picture, no
model.

Positions are in metres on the pitch: x into the pitch, y along the goal line, z up. A "view" is
one camera place, by name. An "instant" is a time at which the ball is wanted; instants are named
by their index in the list of times.
"""
import itertools
from typing import Iterator, NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray

CM_PER_METRE = 100
Z_AXIS = 2                          # the index of the height in x, y, z

# ---- the ball in the air: textbook values
GRAVITY = np.array([0, 0, -9.81])   # m/s2
AIR_DENSITY = 1.2                   # kg/m3
DRAG_COEFFICIENT = 0.25             # of a football at these speeds, no unit
BALL_RADIUS = 0.11                  # metres
BALL_MASS = 0.43                    # kg
DRAG = 0.5 * AIR_DENSITY * DRAG_COEFFICIENT * np.pi * BALL_RADIUS ** 2 / BALL_MASS   # per metre
ZERO_VELOCITY = np.zeros(3)         # m/s: assumed while nobody knows how the ball moves

# The values in the sections below were chosen by hand, most of them in the script that is named; no
# measurement behind them is recorded.

# ---- comparing times, seconds
TIME_SLACK = 1e-3                   # far less than the 0.02 s between two pictures
SAME_TIME = 1e-6                    # rounding only

# ---- finding touches (pipeline/passer/touches.py)
DRAG_ROUNDS = 4                     # drag depends on the speed being fitted, so it is repeated
FEWEST_POINTS_A_SIDE = 3            # to fit a free flight before a touch, or after it
SHORTEST_SIDE = 0.6                 # share of the window that the points of a side must span

# ---- working out the ball's own speed at an instant (goal_ball.py)
FEWEST_POINTS_FOR_TOUCHES = 6       # with fewer points no touch is looked for
MOST_POINTS_FOR_SPEED = 7           # the nearest ones
FEWEST_POINTS_FOR_SPEED = 3
FEWEST_POINTS_FOR_CURVE = 5         # from here on the height is fitted with a curve, for gravity
REFINEMENT_ROUNDS = 3               # of points -> speeds -> better points
ROUGH_POINT_ERROR = 0.3             # metres between two rough points of a still ball (back_ball.py)

# ---- one flight between two touches (pipeline/passer/flight.py and goal_ball.py)
# A flight is ten numbers in one array, as the fit wants them. The places in it of:
START_POSITION = slice(0, 3)        # metres
START_VELOCITY = slice(3, 6)        # m/s
DRAG_INDEX = 6                      # drag, per metre
CONSTANT_PUSH = slice(7, 10)        # m/s2, for instance from spin

PATH_STEP = 0.01                    # seconds between two steps when a flight is followed
SHORTEST_PATH = 0.02                # seconds: a flight is followed at least this far
FEWEST_PATH_STEPS = 20

FEWEST_POINTS_FOR_FLIGHT = 8
MOST_PUSH = 5                       # m/s2, about the most that spin gives. The fit pays for push in
                                    # this unit; a flight that needs more does not hold
LINE_ERROR = 0.03                   # metres by which a line of sight ordinarily misses the ball:
                                    # the unit in which the fit pays for misses
FIRST_DRAG = 0.007                  # per metre, about DRAG: where the fit starts
MOST_FIT_EVALUATIONS = 60           # of the flight's misses, before the fit stops
# About how much each of the ten numbers varies, so that the fit takes sensible steps in all of them
FIT_STEP_SCALES = np.r_[[1] * 3, [5] * 3, 0.01, [3] * 3]


# ---- kinds of arrays, all of np.float64
Vector = NDArray[np.float64]        # shape (3,): x, y, z of a position (metres), a velocity
                                    # (m/s) or a direction (one long)
VectorRows = NDArray[np.float64]    # shape (count, 3)
FloatArray = NDArray[np.float64]    # shape (count,)
Flight = NDArray[np.float64]        # shape (10,): START_POSITION, START_VELOCITY, DRAG_INDEX
                                    # and CONSTANT_PUSH say what is where


class LineOfSight(NamedTuple):
    """The line from a camera to something it took for the ball."""
    camera: Vector              # the camera's position
    direction: Vector


class Sighting(NamedTuple):
    """One picture that was looked at."""
    view: str
    time: float                 # seconds on the shared clock
    lines: list[LineOfSight]    # none if nothing was seen


class InstantViews(NamedTuple):
    """What the views have near one instant."""
    lines: dict[str, list[LineOfSight]]     # by view; only the views that saw something
    late: dict[str, float]      # {view: seconds after the instant at which its picture was taken}


class Meeting(NamedTuple):
    """Where the lines of several views meet."""
    position: Vector
    used: dict[str, tuple[LineOfSight, float]]      # {view: (its line, metres it misses by)}
    ambiguous: bool             # another choice of as many lines meets somewhere else


class Track(NamedTuple):
    """The ball as far as it is known on the way."""
    times: FloatArray           # of every instant, seconds
    meetings: dict[int, Meeting]            # {instant: Meeting}, only the instants that have one
    touched: list[float]        # the times at which something touched the ball


class TouchRule(NamedTuple):
    """When a change of speed is a touch, and when a touch is a bounce."""
    window: float               # seconds compared on either side
    change: float               # m/s, the least that counts
    friction: float             # the most a bounce pushes sideways, as a share of its push upwards
    low: float                  # metres: a bounce is no higher than this


class SpeedChange(NamedTuple):
    """The ball's velocity just before and just after one point of its track."""
    size: float                 # m/s
    time: float                 # seconds
    before: Vector
    after: Vector
    height: float               # metres


class BallPoint(TypedDict):
    """The ball at one instant, as the blocks give and take it."""
    t: float                    # seconds
    xyz: list[float]            # metres
    kind: str                   # "measured" or "fitted"
    views: list[str]            # those that saw it there
    miss_cm: dict[str, float]   # {view: centimetres its line of sight misses the point by}


# ---- lines of sight that meet
def meet_views(seen: InstantViews, near: Vector | None, gate: float, limit: float,
               speeds: list[Vector]) -> Meeting | None:
    """Where the lines of the most views meet, and of those choices the closest meeting.

    near, gate: the point must be within `gate` metres of `near`; near=None for anywhere.
    limit: metres by which a line may miss the point.
    speeds: the ball's velocity; two at a touch, before and after it. All are tried.
    Returns None if no two views meet.
    """
    for view_count in range(len(seen.lines), 1, -1):
        found = []
        for speed, chosen in candidates(seen, view_count, speeds):
            point, misses = meet_lines(chosen, seen.late, speed)
            is_near = near is None or np.linalg.norm(point - near) < gate
            if max(misses) <= limit and is_near:
                used = dict(zip(chosen, zip(chosen.values(), misses)))
                found.append((max(misses), point, used))
        if found:
            _, best, used = min(found, key=lambda candidate: candidate[0])
            is_ambiguous = any(np.linalg.norm(point - best) > limit for _, point, _ in found)
            return Meeting(best, used, is_ambiguous)
    return None


def candidates(seen: InstantViews, view_count: int,
               speeds: list[Vector]) -> Iterator[tuple[Vector, dict[str, LineOfSight]]]:
    """Gives, one at a time, every speed with every choice of so many views and of one line in each:
    (speed, {view: line})."""
    for speed in speeds:
        for views in itertools.combinations(sorted(seen.lines), view_count):
            for lines in itertools.product(*(seen.lines[view] for view in views)):
                yield speed, dict(zip(views, lines))


def meet_lines(chosen: dict[str, LineOfSight], late: dict[str, float],
               speed: Vector) -> tuple[Vector, list[float]]:
    """The point nearest to these lines, all carried to one instant, and the metres each misses it
    by. late: {view: seconds}; speed: the ball's velocity."""
    # a picture taken late saw the ball further on, so its line is moved back by that much
    moved = [LineOfSight(line.camera - speed * late[view], line.direction)
             for view, line in chosen.items()]
    point = nearest_point(moved)
    misses = [float(np.linalg.norm(np.cross(point - line.camera, line.direction)))
              for line in moved]
    return point, misses


def nearest_point(lines: list[LineOfSight]) -> Vector:
    """The point nearest to all these lines of sight, in metres."""
    # `sideways` keeps of a vector only what is square to the line: least squares in closed form
    sideways = [np.eye(3) - np.outer(line.direction, line.direction) for line in lines]
    offsets = [matrix @ line.camera for matrix, line in zip(sideways, lines)]
    return np.linalg.solve(sum(sideways), sum(offsets))



# ---- touches: pipeline/passer/touches.py, the same in what it does
def find_touches(times: FloatArray, positions: VectorRows,
                 rule: TouchRule) -> tuple[list[dict], list[float] | None]:
    """The sudden changes of the ball's speed, and which of them are a bounce on the grass.

    times: seconds; positions: a row a point.
    Returns (touches, [first, last time that could be tested], or None if none could).
    """
    changes = [speed_change_at(at, position, times, positions, rule.window)
               for at, position in zip(times, positions)]
    changes = [change for change in changes if change]
    touches = [dict(t=round(change.time, 4),
                    change_ms=round(change.size, 1),
                    height=round(change.height, 2),
                    kind="bounce" if is_bounce(change, rule) else "touch",
                    before_ms=np.round(change.before, 1).tolist(),
                    after_ms=np.round(change.after, 1).tolist())
               for change in strongest_changes(changes, rule)]
    if not changes:
        return touches, None
    return touches, [round(changes[0].time, 4), round(changes[-1].time, 4)]


def speed_change_at(at: float, position: Vector, times: FloatArray, positions: VectorRows,
                    window: float) -> SpeedChange | None:
    """The change of speed at the point of time `at`. None at an end of the track or beside a hole
    in it, where a side has too few points or they do not reach far enough."""
    # the point itself belongs to both sides
    earlier = (times >= at - window - TIME_SLACK) & (times <= at + SAME_TIME)
    later = (times <= at + window + TIME_SLACK) & (times >= at - SAME_TIME)
    if min(earlier.sum(), later.sum()) < FEWEST_POINTS_A_SIDE:
        return None
    if min(at - times[earlier][0], times[later][-1] - at) < SHORTEST_SIDE * window:
        return None
    before = speed_of_free_flight(times[earlier], positions[earlier], at)
    after = speed_of_free_flight(times[later], positions[later], at)
    size = float(np.linalg.norm(after - before))
    return SpeedChange(size, float(at), before, after, float(position[Z_AXIS]))


def speed_of_free_flight(times: FloatArray, positions: VectorRows, at: float) -> Vector:
    """The velocity (m/s) at time `at` of the free flight nearest to these points."""
    since = times - at
    velocity = np.polyfit(since, positions, 1)[0]
    for _ in range(DRAG_ROUNDS):
        acceleration = GRAVITY - DRAG * np.linalg.norm(velocity) * velocity
        # without the acceleration's part, what is left is a straight line: place and velocity
        straight = positions - 0.5 * acceleration * since[:, None] ** 2
        line, *_ = np.linalg.lstsq(np.c_[np.ones_like(since), since], straight, rcond=None)
        velocity = line[1]
    return velocity


def strongest_changes(changes: list[SpeedChange], rule: TouchRule) -> list[SpeedChange]:
    """The changes that are large enough and have no stronger one within a window of them."""
    large_enough = [change for change in changes if change.size >= rule.change]
    kept = []
    for change in sorted(large_enough, key=lambda change: -change.size):
        if all(abs(change.time - stronger.time) > rule.window for stronger in kept):
            kept.append(change)
    return sorted(kept, key=lambda change: change.time)


def is_bounce(change: SpeedChange, rule: TouchRule) -> bool:
    """Whether the grass alone can explain a change of speed: low down, falling before and rising
    after, and pushed sideways no more than friction allows."""
    turned_up = change.before[Z_AXIS] < 0 < change.after[Z_AXIS]
    push = change.after - change.before
    sideways = np.linalg.norm(push[:Z_AXIS])
    return change.height <= rule.low and turned_up and sideways <= rule.friction * abs(push[Z_AXIS])


# ---- one flight between two touches: the path of pipeline/passer/flight.py, fitted as goal_ball.py does
def fit_flight(times: FloatArray, lines: list[LineOfSight], first_position: Vector,
               first_velocity: Vector) -> tuple[Flight, FloatArray]:
    """The flight that passes nearest to these lines of sight.

    times: when each line was seen, seconds after the start of the flight.
    first_position, first_velocity: where the fit begins, metres and m/s.
    Returns (the ten numbers of the flight, metres by which each line misses it).
    """
    # imported here, not at the top: the block for touches has the same text and does without it
    from scipy.optimize import least_squares

    cameras = np.array([line.camera for line in lines])
    directions = np.array([line.direction for line in lines])

    def costs(flight: Flight) -> FloatArray:
        """What the fit makes small: the misses, and the push that the flight needs."""
        misses = misses_of_flight(flight, times, cameras, directions)
        return np.r_[misses.ravel() / LINE_ERROR, flight[CONSTANT_PUSH] / MOST_PUSH]

    no_push = np.zeros(3)
    first = np.r_[first_position, first_velocity, FIRST_DRAG, no_push]
    # soft_l1: a wrong sighting far off pulls less than it would with plain squares
    fit = least_squares(costs, first, loss="soft_l1", x_scale=FIT_STEP_SCALES,
                        max_nfev=MOST_FIT_EVALUATIONS)
    misses = misses_of_flight(fit.x, times, cameras, directions)
    return fit.x, np.linalg.norm(misses, axis=1)


def misses_of_flight(flight: Flight, times: FloatArray, cameras: VectorRows,
                     directions: VectorRows) -> VectorRows:
    """How far each line passes from the ball in flight: metres along x, y, z, a row a line."""
    after_start = np.maximum(times, 0)
    before_start = np.minimum(times, 0)[:, None]
    # a picture can be up to one picture before the start: the ball is carried back along its speed
    ball = flight_path(flight, after_start) + before_start * flight[START_VELOCITY]
    return np.cross(ball - cameras, directions)


def flight_path(flight: Flight, seconds: FloatArray) -> VectorRows:
    """Where a flight is at these times (seconds since its start): metres, a row a time."""
    last = max(float(np.max(seconds)), SHORTEST_PATH)
    count = max(int(np.ceil(last / PATH_STEP)) + 1, FEWEST_PATH_STEPS)
    steps = np.linspace(0, last, count)
    places = follow_flight(flight, count, float(steps[1]))
    return np.stack([np.interp(seconds, steps, places[:, axis]) for axis in range(3)], 1)


def follow_flight(flight: Flight, count: int, step: float) -> VectorRows:
    """The first `count` places of a flight, `step` seconds apart: metres, a row a place."""
    drag = abs(float(flight[DRAG_INDEX]))
    # Plain numbers, and no calls inside the loop: the fit follows a flight thousands of times
    pull_x, pull_y, pull_z = (GRAVITY + np.asarray(flight[CONSTANT_PUSH])).tolist()
    x, y, z = np.asarray(flight[START_POSITION]).tolist()
    speed_x, speed_y, speed_z = np.asarray(flight[START_VELOCITY]).tolist()
    places = []
    for _ in range(count):
        places.append((x, y, z))
        # the drag now, against the movement
        braking = -drag * (speed_x * speed_x + speed_y * speed_y + speed_z * speed_z) ** 0.5
        # the velocity half a step ahead, which serves for the whole step (the midpoint rule)
        half_x = speed_x + (pull_x + braking * speed_x) * step / 2
        half_y = speed_y + (pull_y + braking * speed_y) * step / 2
        half_z = speed_z + (pull_z + braking * speed_z) * step / 2
        # the next place
        x, y, z = x + half_x * step, y + half_y * step, z + half_z * step
        # the drag half a step ahead, and with it the next velocity
        braking = -drag * (half_x * half_x + half_y * half_y + half_z * half_z) ** 0.5
        speed_x += (pull_x + braking * half_x) * step
        speed_y += (pull_y + braking * half_y) * step
        speed_z += (pull_z + braking * half_z) * step
    return np.array(places)


# ---- reading the input of run_ball_track
def read_sightings(sightings: list[dict] | None) -> list[Sighting]:
    """The input of `run_ball_track`, each direction made one long."""
    read = []
    for row in sightings or []:
        lines = [LineOfSight(np.array(row["pos"], float),
                             np.array(find["ray"], float) / np.linalg.norm(find["ray"]))
                 for find in row["finds"]]
        read.append(Sighting(str(row["shot"]), float(row["t"]), lines))
    return read


def group_by_view(sightings: list[Sighting]) -> dict[str, list[Sighting]]:
    """{view: its sightings}, the views in order of name."""
    views = sorted({sighting.view for sighting in sightings})
    return {view: [sighting for sighting in sightings if sighting.view == view] for view in views}


def choose_times(instants: list[float] | None,
                 sightings_by_view: dict[str, list[Sighting]]) -> list[float]:
    """The times wanted, in order; if none are given, those of the view with the most pictures."""
    if instants:
        return sorted({float(time) for time in instants})
    if not sightings_by_view:
        return []
    most_pictures = max(sightings_by_view.values(), key=len)
    return sorted({sighting.time for sighting in most_pictures})


def views_near(time: float, sightings_by_view: dict[str, list[Sighting]],
               carry: float) -> InstantViews:
    """What each view has nearest to a time, if that is within `carry` seconds of it."""
    lines, late = {}, {}
    for view, sightings in sightings_by_view.items():
        nearest = min((sighting.time - time for sighting in sightings), key=abs)
        if abs(nearest) > carry:
            continue
        late[view] = nearest
        # one picture can have come in several rows
        found = [line for sighting in sightings if abs(sighting.time - time - nearest) < SAME_TIME
                 for line in sighting.lines]
        if found:
            lines[view] = found
    return InstantViews(lines, late)


# ---- 1. rough points
def rough_meetings(seen_at: list[InstantViews], times: FloatArray, rough_limit: float,
                   fastest: float) -> dict[int, Meeting]:
    """{instant: Meeting} while nobody knows yet how the ball moves: the lines met as they are.

    rough_limit: metres a line may miss the point. fastest: m/s, see `without_unreachable`.
    """
    met = [meet_views(seen, None, 0, rough_limit, [ZERO_VELOCITY]) for seen in seen_at]
    meetings = {instant: meeting for instant, meeting in enumerate(met) if meeting}
    return without_unreachable(meetings, times, fastest)


def without_unreachable(meetings: dict[int, Meeting], times: FloatArray,
                        fastest: float) -> dict[int, Meeting]:
    """Without the points that the ball cannot have come from or gone to at `fastest` m/s.

    A point stays if the ball can get there from the point before it, or from there to the one
    after it. A single point stays too.
    """
    if len(meetings) < 2:
        return meetings

    def is_reachable(instant: int, other: int) -> bool:
        """Whether the ball can move between the points of two instants."""
        distance = np.linalg.norm(meetings[instant].position - meetings[other].position)
        return distance <= ROUGH_POINT_ERROR + fastest * abs(times[instant] - times[other])

    order = sorted(meetings)
    kept = {}
    for place, instant in enumerate(order):
        neighbours = order[max(place - 1, 0):place] + order[place + 1:place + 2]
        if any(is_reachable(instant, other) for other in neighbours):
            kept[instant] = meetings[instant]
    return kept


# ---- 2. better points: with the ball's own speed, each line is carried to the instant
def better_meetings(meetings: dict[int, Meeting], seen_at: list[InstantViews], times: FloatArray,
                    rule: TouchRule, gate: float,
                    limit: float) -> tuple[dict[int, Meeting], dict[int, str]]:
    """The points once more, in rounds: the touches, the speed between them, the points again.

    Returns ({instant: Meeting}, {instant: why there is none}).
    """
    reasons = {instant: "fewer than two views agree" for instant in range(len(times))}
    for _ in range(REFINEMENT_ROUNDS):
        if len(meetings) < 2:
            break
        track = track_so_far(meetings, times, rule)
        meetings, reasons = meet_again(track, seen_at, {}, gate, limit)
    return meetings, reasons


def track_so_far(meetings: dict[int, Meeting], times: FloatArray, rule: TouchRule) -> Track:
    """The Track of these points, with the touches that can be found in them."""
    order = sorted(meetings)
    if len(order) < FEWEST_POINTS_FOR_TOUCHES:
        return Track(times, meetings, [])
    positions = np.array([meetings[instant].position for instant in order])
    touches, _ = find_touches(times[order], positions, rule)
    return Track(times, meetings, [touch["t"] for touch in touches])


def meet_again(track: Track, seen_at: list[InstantViews], expected: dict[int, Vector], gate: float,
               limit: float) -> tuple[dict[int, Meeting], dict[int, str]]:
    """All instants once more, now that it is roughly known where the ball is and how it moves.

    expected: {instant: position} from a flight that holds. gate, limit: metres, see `meet_views`.
    Returns ({instant: Meeting}, {instant: why there is none}).
    """
    better, reasons = {}, {}
    for instant, seen in enumerate(seen_at):
        near = place_expected(instant, track, expected)
        meeting = meet_views(seen, near, gate, limit, speeds_at(instant, track))
        if meeting and not meeting.ambiguous:
            better[instant] = meeting
        else:
            reasons[instant] = why_not_measured(meeting, seen)
    return better, reasons


def place_expected(instant: int, track: Track, expected: dict[int, Vector]) -> Vector:
    """Where to look for the ball: on a flight that holds, else at the point so far, else between
    the points either side."""
    if instant in expected:
        return expected[instant]
    if instant in track.meetings:
        return track.meetings[instant].position
    return place_between(instant, track)


def place_between(instant: int, track: Track) -> Vector:
    """The place at an instant on the straight line between the points either side of it.

    With points on one side only, the nearest of them.
    """
    times, meetings = track.times, track.meetings
    earlier = [other for other in meetings if other < instant]
    later = [other for other in meetings if other > instant]
    if not earlier:
        return meetings[min(later)].position
    if not later:
        return meetings[max(earlier)].position
    before, after = max(earlier), min(later)
    movement = meetings[after].position - meetings[before].position
    since, whole = times[instant] - times[before], times[after] - times[before]
    return meetings[before].position + movement * since / whole


def why_not_measured(meeting: Meeting | None, seen: InstantViews) -> str:
    """In words, why an instant has no point. meeting: the ambiguous one found there, or None."""
    if meeting:
        return "views disagree on which"
    if len(seen.lines) > 1:
        return "fewer than two views agree"
    return "fewer than two views see it"


def stretches_between(touched: list[float]) -> list[tuple[float, float]]:
    """The stretches_between of time between touches: [(from, to)], open at both ends."""
    edges = [-np.inf, *touched, np.inf]
    return list(zip(edges, edges[1:]))


def speeds_at(instant: int, track: Track) -> list[Vector]:
    """The ball's velocity at an instant, from the points on its side of every touch.

    Returns a list of one; at a touch of two, before it and after it; standing still if there are
    too few points.
    """
    time = track.times[instant]
    speeds = []
    for start, end in stretches_between(track.touched):
        if not start - TIME_SLACK <= time <= end + TIME_SLACK:
            continue
        inside = np.array(instants_inside(start, end, track), int)
        by_nearness = np.argsort(np.abs(track.times[inside] - time), kind="stable")
        nearest = inside[by_nearness[:MOST_POINTS_FOR_SPEED]]
        if len(nearest) >= FEWEST_POINTS_FOR_SPEED:
            positions = np.array([track.meetings[point].position for point in nearest])
            speeds.append(speed_through(track.times[nearest] - time, positions))
    return speeds or [ZERO_VELOCITY]


def instants_inside(start: float, end: float, track: Track) -> list[int]:
    """The instants with a point between two touches, without the touches themselves, in order."""
    return [instant for instant in sorted(track.meetings)
            if start + TIME_SLACK < track.times[instant] < end - TIME_SLACK]


def speed_through(since: FloatArray, positions: VectorRows) -> Vector:
    """The velocity at time zero of a ball that passes these positions. since: seconds, one each."""
    height_degree = 2 if len(since) >= FEWEST_POINTS_FOR_CURVE else 1
    # the last but one number of a fitted polynomial is its slope at zero
    return np.array([np.polyfit(since, positions[:, axis], degree)[-2]
                     for axis, degree in enumerate((1, 1, height_degree))])


# ---- 3. a flight between every two touches
def fit_flights(track: Track, seen_at: list[InstantViews],
                limit: float) -> tuple[list[dict], dict[int, Vector]]:
    """A free flight fitted to the sightings between every two touches.

    A flight holds where it passes the lines as well as the views meet (`limit`, metres) and needs
    no more push than spin can give.
    Returns ([what is said of each flight], {instant: position} on the flights that hold).
    """
    times = track.times
    flights, expected = [], {}
    for start, end in stretches_between(track.touched):
        with_ends = [instant for instant in sorted(track.meetings)
                     if start - TIME_SLACK <= times[instant] <= end + TIME_SLACK]
        if len(with_ends) < FEWEST_POINTS_FOR_FLIGHT:
            continue
        inside = instants_inside(start, end, track)
        first = inside[0]
        flight, misses = fit_through(inside, track, seen_at)
        push = float(np.linalg.norm(flight[CONSTANT_PUSH]))
        holds = bool(np.median(misses) <= limit and push <= MOST_PUSH)
        flights.append({
            "from": round(float(times[with_ends[0]]), 4),
            "to": round(float(times[with_ends[-1]]), 4),
            "starts": round(float(times[first]), 4),        # the first point after the touch
            **flight_facts(flight, misses),
            "holds": holds})
        if holds:
            expected.update(places_to_judge_by(flight, times, first, inside[-1]))
    return flights, expected


def places_to_judge_by(flight: Flight, times: FloatArray, first: int,
                       last: int) -> dict[int, Vector]:
    """{instant: where the measured point must be near}, from a flight that holds: its place at
    every instant from `first`, where it starts, to `last`."""
    # KNOWN ISSUE (2026-12-28): one flight does not describe a long pass: just after the kick it can
    # be 77 cm off (workflows_run/README.md, "Known fault"). It is still trusted here over its whole
    # length, so a good measured point is thrown out and a false touch is found
    covered = np.arange(first, last + 1)
    places = flight_path(flight, times[covered] - times[first])
    return dict(zip(covered.tolist(), places))


def fit_through(instants: list[int], track: Track,
                seen_at: list[InstantViews]) -> tuple[Flight, FloatArray]:
    """The flight through the points of these instants, and the misses: see `fit_flight`."""
    first = instants[0]
    taken, lines = [], []
    for instant in instants:
        for view, (line, _) in track.meetings[instant].used.items():
            # the time at which this picture was really taken
            taken.append(track.times[instant] + seen_at[instant].late[view])
            lines.append(line)
    since_start = np.array(taken) - track.times[first]
    first_velocity = speeds_at(first, track)[0]
    return fit_flight(since_start, lines, track.meetings[first].position, first_velocity)


def flight_facts(flight: Flight, misses: FloatArray) -> dict:
    """The numbers of a flight, rounded: metres, m/s, 1/m, m/s2, and [median, largest] miss in
    centimetres."""
    return dict(start=np.round(flight[START_POSITION], 3).tolist(),
                velocity=np.round(flight[START_VELOCITY], 2).tolist(),
                drag=round(abs(float(flight[DRAG_INDEX])), 4),
                push=np.round(flight[CONSTANT_PUSH], 2).tolist(),
                miss_cm=[round(CM_PER_METRE * float(np.median(misses)), 1),
                         round(CM_PER_METRE * float(misses.max()), 1)])


# ---- what run_ball_track gives
def ball_points(meetings: dict[int, Meeting], times: FloatArray, expected: dict[int, Vector],
                fill: int) -> list[BallPoint]:
    """The ball wherever it has a place: measured, or on a flight in a hole of at most `fill`."""
    fillable = short_holes(len(times), meetings, fill)
    points = []
    for instant, time in enumerate(times):
        if instant in meetings:
            position, used, _ = meetings[instant]
            miss_cm = {view: round(CM_PER_METRE * miss, 1)
                       for view, (_, miss) in sorted(used.items())}
            kind, views = "measured", sorted(used)
        elif instant in fillable and instant in expected:
            position, miss_cm = expected[instant], {}
            kind, views = "fitted", []
        else:
            continue
        points.append(dict(t=round(float(time), 4), xyz=np.round(position, 3).tolist(), kind=kind,
                           views=views, miss_cm=miss_cm))
    return points


def short_holes(count: int, meetings: dict[int, Meeting], longest: int) -> set[int]:
    """The instants without a point that stand in a row of at most `longest` of them.

    count: of all instants.
    """
    in_a_row = itertools.groupby(range(count), key=lambda instant: instant in meetings)
    holes = [list(instants) for has_point, instants in in_a_row if not has_point]
    short = [hole for hole in holes if len(hole) <= longest]
    return set(itertools.chain.from_iterable(short))


def track_quality(points: list[BallPoint], reasons: dict[int, str], times: FloatArray,
                  sightings: list[Sighting], touched: list[float]) -> dict:
    """How well the views agree, and what is missing.

    points: from `ball_points`; reasons: {instant: why no point}; touched: the touch times by
    which the track was split into flights.
    """
    fitted_times = {point["t"] for point in points if point["kind"] == "fitted"}
    view_counts = [len(point["views"]) for point in points if point["views"]]
    all_misses = [miss for point in points for miss in point["miss_cm"].values()]
    not_measured = []
    for instant, why in sorted(reasons.items()):
        time = round(float(times[instant]), 4)
        not_measured.append(dict(t=time, why=why, fitted=time in fitted_times))
    return dict(
        note="No reference 3D exists: "
             "the misses say how well the views agree, not how right they are.",
        instants=len(times),
        measured=len(view_counts),
        fitted=len(fitted_times),
        by_views={str(count): view_counts.count(count) for count in sorted(set(view_counts))},
        miss_cm=median_and_largest(all_misses) if all_misses else None,
        miss_cm_by_view=misses_by_view(points),
        not_measured=not_measured,
        pictures=len(sightings),
        pictures_with_a_find=sum(bool(sighting.lines) for sighting in sightings),
        touches_used_on_the_way=touched)


def median_and_largest(misses: list[float]) -> list[float]:
    """[median, largest] of misses in centimetres."""
    return [round(float(np.median(misses)), 1), max(misses)]


def misses_by_view(points: list[BallPoint]) -> dict[str, list[float]]:
    """{view: [median, largest miss in centimetres]}, the views in order of name."""
    misses = {}
    for point in points:
        for view, miss in point["miss_cm"].items():
            misses.setdefault(view, []).append(miss)
    return {view: median_and_largest(misses[view]) for view in sorted(misses)}


# ---- the two blocks. Their arguments are the inputs of the definition, by name
def run_ball_track(self: object, sightings: list[dict], instants: list[float], limit: float,
                   rough_limit: float, gate: float, fastest: float, carry: float, fill: int,
                   window: float, change: float, friction: float, low: float) -> dict:
    """The ball's 3D track from lines of sight.

    sightings: [{shot, t, pos, finds: [{ray, conf, by}]}], a row for each picture looked at,
      without finds where nothing was seen. shot: the camera place; two recordings of one camera
      must carry one name. t: seconds on the shared clock. pos: the camera's position, metres.
      ray: the direction to the ball.
    instants: the times to give the ball at, seconds; none given: the pictures of the view with the
      most of them.
    limit, rough_limit: metres a line of sight may miss the point; the rough one before the ball's
      speed is known.
    gate: metres a point may be from where the ball should be.
    fastest: m/s, the most a ball can move.
    carry: seconds a picture may be from the instant.
    fill: instants in a row that a flight may fill.
    window, change, friction, low: see TouchRule.
    Returns ball (the points), flights and quality.
    """
    rule = TouchRule(window, change, friction, low)
    looked_at = read_sightings(sightings)
    by_view = group_by_view(looked_at)
    times = np.array(choose_times(instants, by_view))
    seen_at = [views_near(time, by_view, carry) for time in times.tolist()]

    meetings = rough_meetings(seen_at, times, rough_limit, fastest)
    meetings, reasons = better_meetings(meetings, seen_at, times, rule, gate, limit)
    touched, flights, expected = [], [], {}
    if len(meetings) > 1:
        track = track_so_far(meetings, times, rule)
        touched = track.touched
        flights, expected = fit_flights(track, seen_at, limit)
        # the last word: where a flight holds, a point must be near it
        meetings, reasons = meet_again(track, seen_at, expected, gate, limit)

    points = ball_points(meetings, times, expected, fill)
    quality = track_quality(points, reasons, times, looked_at, touched)
    return {"ball": points, "flights": flights, "quality": quality}


def run_ball_touches(self: object, ball: list[BallPoint], window: float, change: float,
                     friction: float, low: float) -> dict:
    """What touched the ball, and when, from its track alone (passer/touches.py).

    ball: the points of `run_ball_track`. The rest: see TouchRule.
    Returns touches, and testable: [first, last time that could be tested], empty if none could.
    """
    times = np.array([point["t"] for point in ball], float)
    positions = np.array([point["xyz"] for point in ball], float).reshape(-1, 3)
    touches, testable = find_touches(times, positions, TouchRule(window, change, friction, low))
    return {"touches": touches, "testable": testable or []}
