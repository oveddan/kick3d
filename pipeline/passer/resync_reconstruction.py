"""The ball in 3D again, with other clocks or other views, and held against a free flight.

Used by resync_checks.py and resync_centre.py. Times are seconds from the shot on goal, on the
scene's ball clock.
"""
from typing import NamedTuple

from numpy.typing import NDArray
from scipy.optimize import least_squares

from shared import OUT, np
from file_io import read_json
from flight import path as flight_path
from goal_look import CONTACT_FRAME, ROUGH_LIMIT, Agreement, agree
from keeper import fit_path, places_on_path
from ptz_track import Camera
from resync_sightings import NEW, BallSighting, Recorded, goal_cameras, own_frame
from scene_types import (
    HALF_GRAVITY, ExactFrame, FrameIndex, JsonDict, Metres, Point3D, Points3D, Seconds, Shot, Times,
    Vector3D, place_between)
from views import FRAMES_PER_SECOND, SHOTS, SightLine, nearest_point_to_lines

# Numbers without another source were chosen by hand on this clip.
TIME_SLACK = 1e-6  # seconds, so that a point at the edge of a stretch counts as in it

# ---- Meeting the ball again.
CHECK_END = 0.5
CHECK_SPARE = 0.1  # seconds more of the old points for the first speeds
SPEED_REACH_BEFORE, SPEED_REACH_AFTER = 0.2, 0.3  # seconds of points used on each side of a touch
FIRST_POINT = 0.01  # points before this are not after the shot
CARRY_STEPS = 20  # a sighting is carried to the instant in this many steps
HOLD_ROUNDS = 3
# Accepting a point, metres.
GATE = 0.6
LIMIT = 0.12  # as in ball3d.py

# ---- The free flight that the points before the keeper are held against.
FLIGHT_FROM, FLIGHT_TO = 0.04, 0.14
USUAL_DRAG = 0.007  # per metre
FLIGHT_CHECK_SECONDS, FLIGHT_CHECK_STEPS = 0.6, 400
FLIGHT_REDRAWS = 60

# ---- The paths before and after a touch, to find where they meet.
MEETING_FROM, MEETING_GAP, MEETING_AFTER = 0.03, 0.002, 0.25
MEETING_REACH, MEETING_STEPS = 0.05, 1001

BallPlaces = dict[Seconds, Point3D]
Agreed = dict[Seconds, Agreement]
# A free flight's place and velocity at FLIGHT_FROM: six numbers.
Launch = NDArray[np.float64]


class Curves(NamedTuple):
    """The ball's path before and after a touch, as second-order curves of the time from it."""

    touch: Seconds
    before: Points3D  # three rows: what time squared, time and 1 are multiplied by
    after: Points3D

    def at(self, seconds: Seconds) -> Points3D:
        """The curve that holds at a time."""
        return self.after if seconds >= self.touch else self.before


class FlightCheck(NamedTuple):
    """Points held against the free flight through the early ones."""

    off: dict[Seconds, Vector3D]  # each point minus the flight
    scatter: Metres  # of the early points round the flight, per axis
    sure: dict[Seconds, Metres]  # how far off a perfect point could be


# ---- The ball's points

def load_goal_ball() -> list[JsonDict]:
    """The ball's points as goal_ball.py wrote them."""
    return read_json(OUT / "ball_goal.json")["ball"]


def places_by_time(ball_points: list[JsonDict]) -> BallPlaces:
    """{time: place} of ball points from a file."""
    return {point["t"]: np.array(point["xyz"]) for point in ball_points}


def place_at(places: BallPlaces, seconds: Seconds) -> Point3D:
    """The ball at a time, on straight lines between its points."""
    times = np.array(sorted(places))
    points = np.array([places[time] for time in times])
    return place_between(times, points, seconds)


# ---- The ball met again with other clocks or views

def fit_curves(places: BallPlaces, touch: Seconds, is_near_only: bool) -> Curves:
    """The path before and after a touch.

    is_near_only: use only the points soon before and after it (SPEED_REACH_BEFORE, _AFTER).
    """
    times = np.array(sorted(places))
    points = np.array([places[time] for time in times])
    if is_near_only:
        start = max(touch - SPEED_REACH_BEFORE, FIRST_POINT)
        is_before = (times < touch) & (times > start)
        is_after = (times > touch) & (times < touch + SPEED_REACH_AFTER)
    else:
        is_before = times < touch
        is_after = times >= touch
    return Curves(
        touch,
        np.polyfit(times[is_before] - touch, points[is_before], 2),
        np.polyfit(times[is_after] - touch, points[is_after], 2),
    )


def place_on_curves(curves: Curves, seconds: Seconds) -> Point3D:
    """The ball on the curves at a time."""
    since_touch = seconds - curves.touch
    coefficients = curves.at(seconds)
    return sum(coefficients[row] * since_touch ** (2 - row) for row in range(3))


def distance_moved(curves: Curves, moments: Times, span: Seconds) -> Vector3D:
    """How far the ball moves in `span` seconds, added up over equal steps.

    moments: the middle of each step. Each step has the speed of its own side of the touch, so the
    ball is never carried across a touch with the wrong speed.
    """
    moved = np.zeros(3)
    for moment in moments:
        squared, linear, _ = curves.at(moment)
        velocity = 2 * squared * (moment - curves.touch) + linear
        moved = moved + velocity * span / len(moments)
    return moved


def sight_from(camera: Camera, sighting: BallSighting) -> JsonDict:
    """A sighting as goal_look.py's `agree` wants it."""
    return dict(
        xy=sighting["xy"],
        pos=np.array(camera.position),
        ray=camera.rays(sighting["xy"][None])[0],
    )


def meet_with_clocks(
        recorded: Recorded, shift: dict[Shot, float], touch: Seconds,
        shots: tuple[Shot, ...] = SHOTS) -> Agreed:
    """The ball at every instant from the shot to CHECK_END, with these clocks (in frames).

    Each sighting is carried to the instant along the path before or after the touch.
    """
    old = places_by_time(load_goal_ball())
    places = {
        time: place for time, place in old.items()
        if -TIME_SLACK <= time <= CHECK_END + CHECK_SPARE
    }
    for _ in range(4):
        curves = fit_curves(places, touch, is_near_only=True)
        agreed = {}
        for step in range(int(round(CHECK_END * FRAMES_PER_SECOND)) + 1):
            seconds = step / FRAMES_PER_SECOND
            sights = {}
            moves = {}
            for shot in shots:
                exact = CONTACT_FRAME[shot] + shift[shot] + step
                frame = int(np.floor(exact + 0.5))
                found = recorded.sightings[shot].get(frame, [])
                if not found or frame not in recorded.cameras[shot]:
                    continue
                late = (frame - exact) / FRAMES_PER_SECOND
                moves[shot] = move_to_instant(curves, seconds, late)
                camera = recorded.cameras[shot][frame]
                sights[shot] = [sight_from(camera, sighting) for sighting in found]
            near = first_known(places, old, curves, seconds)
            met = agree(sights, near, GATE, LIMIT, moves.get)
            if met and not met.is_unclear:
                agreed[seconds] = met
        places = {seconds: met.place for seconds, met in agreed.items()}
    return agreed


def move_to_instant(curves: Curves, seconds: Seconds, late: Seconds) -> Vector3D:
    """What to add to a sighting taken `late` seconds after an instant to carry it back there."""
    start = min(seconds, seconds + late)
    end = max(seconds, seconds + late)
    half_step = (end - start) / (2 * CARRY_STEPS)
    moments = np.linspace(start, end, CARRY_STEPS + 1)[:-1] + half_step
    return -np.sign(late) * distance_moved(curves, moments, end - start)


def first_known(
        places: BallPlaces, old: BallPlaces, curves: Curves, seconds: Seconds) -> Point3D:
    """Where the ball should be: the round before's point, else goal_ball.py's, else the curves'."""
    if seconds in places:
        return places[seconds]
    if seconds in old:
        return old[seconds]
    return place_on_curves(curves, seconds)


def meet_with_fixed_views(
        recorded: Recorded, old: BallPlaces, shots: list[Shot] | tuple[Shot, ...],
        instants: list[Seconds], touch: Seconds, stretch: tuple[Seconds, Seconds],
        with_new: bool = True) -> Agreed:
    """The ball at some instants from exactly these views, on the scene's clocks.

    An instant that not all the views see is left out. Changes of the set of views are not blended.
    old: the points now; stretch: which of them the speeds come from, from and to;
    with_new: whether the sightings that stage `look` paid for are used.
    """
    start, end = stretch
    places = {
        time: np.array(place) for time, place in old.items()
        if start - TIME_SLACK <= time <= end + TIME_SLACK
    }
    agreed = {}
    for _ in range(HOLD_ROUNDS):
        curves = fit_curves(places, touch, is_near_only=False)
        agreed = {}
        for seconds in instants:
            sights = {}
            moves = {}
            for shot in shots:
                exact = own_frame(shot, seconds)
                frame, found = nearest_seen_frame(recorded.sightings[shot], exact, with_new)
                if frame is None:
                    continue
                late = (frame - exact) / FRAMES_PER_SECOND
                moments = seconds + late * (np.arange(CARRY_STEPS) + 0.5) / CARRY_STEPS
                moves[shot] = -distance_moved(curves, moments, late)
                camera = recorded.cameras[shot][frame]
                sights[shot] = [sight_from(camera, sighting) for sighting in found]
            if len(sights) < len(shots):
                continue
            met = agree(sights, old[seconds], GATE, ROUGH_LIMIT, moves.get)
            if met and len(met.used) == len(shots):
                agreed[seconds] = met
        places.update({seconds: met.place for seconds, met in agreed.items()})
    return agreed


def nearest_seen_frame(
        sightings: dict[FrameIndex, list[BallSighting]], exact: ExactFrame,
        with_new: bool) -> tuple[FrameIndex | None, list[BallSighting]]:
    """The nearer of the two frames round a moment that has sightings, and these.

    Returns (None, []) if neither has any.
    """
    frame_before = int(np.floor(exact))
    for frame in sorted((frame_before, frame_before + 1), key=lambda each: abs(each - exact)):
        found = [
            sighting for sighting in sightings.get(frame, [])
            if with_new or sighting["src"] != NEW
        ]
        if found:
            return frame, found
    return None, []


# ---- The points before the keeper against a free flight

def flight_check(places: BallPlaces) -> FlightCheck:
    """Fits a free flight (gravity, the usual drag) to the early points and carries it on."""
    early_times = np.array([
        time for time in sorted(places)
        if FLIGHT_FROM - TIME_SLACK <= time <= FLIGHT_TO + TIME_SLACK
    ])
    early_points = np.array([places[time] for time in early_times])
    launch = fit_launch(early_times, early_points)
    misses = places_in_flight(launch, early_times) - early_points
    # Six numbers were fitted, so that many fewer say how large the scatter is.
    scatter = float(np.sqrt((misses ** 2).sum() / (3 * len(early_times) - 6)))

    times = np.array([time for time in sorted(places) if time >= FLIGHT_FROM - TIME_SLACK])
    flight = places_in_flight(launch, times)
    sure = flight_error(launch, early_times, times, scatter)
    return FlightCheck(
        off={float(time): np.array(places[time]) - on_flight
             for time, on_flight in zip(times, flight)},
        scatter=scatter,
        sure=dict(zip(times.tolist(), sure.tolist())),
    )


def places_in_flight(launch: Launch, times: Times) -> Points3D:
    """Where a free flight is at some times."""
    grid = np.linspace(0, FLIGHT_CHECK_SECONDS, FLIGHT_CHECK_STEPS)
    no_push = [0, 0, 0]
    flight = flight_path([*launch, USUAL_DRAG, *no_push], grid, FLIGHT_CHECK_STEPS)
    return np.stack(
        [np.interp(times - FLIGHT_FROM, grid, flight[:, axis]) for axis in range(3)], 1)


def fit_launch(times: Times, points: Points3D) -> Launch:
    """The place and velocity at FLIGHT_FROM of the free flight nearest some points."""
    start_velocity = (points[-1] - points[0]) / (times[-1] - times[0])

    def misses(launch: Launch) -> NDArray[np.float64]:
        return (places_in_flight(launch, times) - points).ravel()

    return least_squares(misses, np.r_[points[0], start_velocity]).x


def flight_error(
        launch: Launch, early_times: Times, times: Times, scatter: Metres) -> NDArray[np.float64]:
    """How far from the flight a point could be by chance, at each time, metres.

    The flight is fitted again FLIGHT_REDRAWS times to early points moved at random.
    """
    random = np.random.default_rng(0)
    early_places = places_in_flight(launch, early_times)
    flights = np.array([
        places_in_flight(
            fit_launch(early_times, early_places + random.normal(0, scatter, early_places.shape)),
            times)
        for _ in range(FLIGHT_REDRAWS)
    ])
    return np.sqrt((flights.std(0) ** 2).sum(1) + 3 * scatter * scatter)


def meet_at_touch(
        places: BallPlaces, touch: Seconds,
) -> tuple[Seconds, Point3D, Metres, Vector3D, Vector3D]:
    """Where the paths into and out of a touch come nearest: straight lines with gravity.

    Returns the time, the place, how far apart they are there, and the velocities before and after.
    """
    before = fit_path(places, MEETING_FROM, touch - MEETING_GAP, touch)
    after = fit_path(places, touch + MEETING_GAP, touch + MEETING_AFTER, touch)
    times = np.linspace(touch - MEETING_REACH, touch + MEETING_REACH, MEETING_STEPS)
    places_before = places_on_path(before, times, touch)
    places_after = places_on_path(after, times, touch)
    gaps = np.linalg.norm(places_before - places_after, axis=1)
    nearest = int(np.argmin(gaps))
    place = (places_before[nearest] + places_after[nearest]) / 2
    return float(times[nearest]), place, float(gaps[nearest]), before.velocity, after.velocity


def made_up_ball(
        late: dict[Shot, float], views_at: dict[Seconds, tuple[Shot, ...]] | None = None,
) -> BallPlaces:
    """What perfect sightings with wrong clocks give for a made-up ball that bends at a touch only.

    late: how many frames late each view is; views_at: the views that see the ball at a time, all
    four if not named. No stage calls this: it was run by hand for the notes' "A clock error by
    itself cannot do it".
    """
    touch = 0.2243
    touch_place = np.array((8.85, 4.87, 0.72))
    velocity_before = np.array((-14.5, -8.9, 1.9))
    velocity_after = np.array((-10.0, -7.6, 4.8))
    cameras = goal_cameras()

    def ball_at(seconds: Seconds) -> Point3D:
        since_touch = seconds - touch
        velocity = velocity_before if since_touch < 0 else velocity_after
        fall = [0, 0, HALF_GRAVITY * since_touch * since_touch]
        return touch_place + velocity * since_touch - fall

    places = {}
    for step in range(2, 18):
        seconds = step / FRAMES_PER_SECOND
        lines = []
        for shot in (views_at or {}).get(seconds, SHOTS):
            camera = cameras[shot][int(round(CONTACT_FRAME[shot] + step))]
            start = np.array(camera.position)
            to_ball = ball_at(seconds + late.get(shot, 0) / FRAMES_PER_SECOND) - start
            lines.append(SightLine(start, to_ball / np.linalg.norm(to_ball)))
        places[seconds] = nearest_point_to_lines(lines)
    return places
