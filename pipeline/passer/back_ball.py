"""Working back from the ball, step 1: the ball before the pass, in 3D.

It goes back for as long as two or more camera places have a picture, from the first point of the
ball in the scene seriea-pass.json, which starts at the pass (not the long scene: that one already
holds the points made here).

Every 0.04 s a small crop round the last point found goes to our ball detector in each of the four
views, and to SAM 3 where the detector gives nothing of a ball's size (`search_back`). The search
has no idea where the ball ought to be: the guess is only the last point found, and the gate is the
distance a ball can travel since then.

A point is `measured` only where two or more views pass within LIMIT of one point and no other
choice of sightings gives another place (`measure_points`). Other instants are left out; nothing is
filled in. Before the second view starts, the one view left gives places on the grass, kept apart
(`follow_on_grass`).

Paid calls through the key helper; answers are kept in out/back_cache. Writes out/back_ball.json.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/passer/back_ball.py
"""
import json
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, NamedTuple

from numpy.typing import NDArray

from shared import OUT, ROOT, np, video
import ball
from clip import CLIP
from file_io import read_json, rounded, write_json
from goal_look import (
    ROUGH_LIMIT, Agreement, Finder, LookInView, Sighting, agree, ask_finders, ball_width_in_pixels,
    short_finds, views_with_finds)
from picture_geometry import is_in_picture
from ptz_track import Camera
from scene_types import (
    BALL_RADIUS, ColourImage, FrameIndex, JsonDict, Metres, Point3D, Points3D, Seconds, Shot,
    Vector3D)
from views import (
    FRAMES_PER_SECOND, PASS_TIME, SHOTS, CamerasByShot, frames_from_pass, load_cameras,
    nearest_frame_to_clock)

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

# Numbers without another source were chosen by hand on this clip.
STEP = round(0.04 * FRAMES_PER_SECOND)  # frames between instants: 2 at 50 or 60 a second
INSTANTS_AT_ONCE = 15  # whose pictures are read together
MOST_CALLS = CLIP.most_ball_calls  # paid calls allowed in one run

# ---- Accepting a point.
FAST = 30.0  # m/s: faster than the ball can go
POINT_ERROR = 0.3  # metres: added to what it can travel, for the error of the points
ROUGH = ROUGH_LIMIT  # metres from a line of sight, before the clocks are allowed for
LIMIT = 0.12  # metres from a line of sight, as in ball3d.py
NEAR_ROUGH_POINT = 0.6  # metres from the point of the first round, as in ball3d.py
POINTS_FOR_SPEED = 5

# Metres on the grass from one place to the next, where only one view has the ball.
LARGEST_STEP_ON_GRASS = 1.5

# Frames from the pass on the clock all views share; below 0 is before the pass.
Clock = int
LooksByClock = dict[Clock, dict[Shot, LookInView]]
PlacesByClock = dict[Clock, Point3D]

ANSWERS = OUT / "back_cache"


class Eyes(NamedTuple):
    """What is needed to look at the video: the same all through a run."""

    source: "Video"
    cameras: CamerasByShot
    finders: tuple[Finder, ...]
    errors: list[str]  # messages are added to it


def main() -> None:
    """Follows the ball back from the pass and writes out/back_ball.json."""
    scene = read_json(ROOT / "live/out/scenes/seriea-pass.json")
    eyes = Eyes(video(), load_cameras(), (ball.Detector(ANSWERS), ball.Sam(ANSWERS)), [])
    clocks = clocks_with_two_views(eyes.cameras)
    seen, met = search_back(eyes, clocks, np.array(scene["ball"][0]["xyz"]))
    points, not_measured = measure_points(seen, met)

    first_place = met[min(met)]
    shot, on_grass = follow_on_grass(eyes, clocks[-1] - STEP, first_place)
    print("one view", shot, on_grass)
    facts = describe_run(eyes, clocks, points)
    print(json.dumps(facts))
    print(not_measured)
    write_json(OUT / "back_ball.json", dict(
        points=points,
        not_measured=not_measured,
        one_view_on_the_grass=dict(shot=shot, points=on_grass),
        facts=facts,
    ), indent=1)


# ---- Looking

def frame_and_lateness(shot: Shot, clock: Clock) -> tuple[FrameIndex, Seconds]:
    """The frame of a shot nearest an instant, and how much later than the instant it was taken."""
    frame = nearest_frame_to_clock(shot, clock)
    return frame, (frames_from_pass(shot, frame) - clock) / FRAMES_PER_SECOND


def sightings(
        camera: Camera, picture: ColourImage, last_place: Point3D, finders: tuple[Finder, ...],
        errors: list[str]) -> list[Sighting] | None:
    """What could be the ball round where it was last found, in one view.

    errors: messages are added to it. Returns None if that place is outside the picture.
    """
    pixel = camera.project(last_place[None])[0]
    if not is_in_picture(pixel):
        return None

    def calls_left() -> bool:
        return sum(finder.calls for finder in finders) < MOST_CALLS

    ball_width = ball_width_in_pixels(camera, last_place)
    return ask_finders(finders, picture, pixel, camera, ball_width, calls_left, errors)


def seconds_of(clock: Clock) -> Seconds:
    """An instant in seconds from the shot on goal."""
    return clock / FRAMES_PER_SECOND + PASS_TIME


def first_clock(cameras: CamerasByShot, shot: Shot) -> float:
    """When a shot's first picture with a camera was taken, on the shared clock."""
    return frames_from_pass(shot, min(cameras[shot]))


def clocks_with_two_views(cameras: CamerasByShot) -> list[Clock]:
    """The instants to look at, from the pass back to the second view's first picture."""
    second_view_starts = sorted(first_clock(cameras, shot) for shot in cameras)[1]
    return list(range(-STEP, int(np.ceil(second_view_starts)) - 1, -STEP))


# ---- 1. The search back

def search_back(
        eyes: Eyes, clocks: list[Clock],
        start_place: Point3D) -> tuple[LooksByClock, PlacesByClock]:
    """Looks for the ball at each instant round where it was last found.

    clocks: from the pass backwards; start_place: the ball at the pass.
    Returns what each view gave at every instant, and the places where views roughly agreed.
    """
    seen = {}
    met = {}
    last_place = start_place
    last_clock = 0
    for start in range(0, len(clocks), INSTANTS_AT_ONCE):
        part = clocks[start:start + INSTANTS_AT_ONCE]
        pictures = {shot: read_pictures(eyes, shot, part) for shot in SHOTS}
        for clock in part:
            seen[clock] = look_in_all_views(eyes, pictures, clock, last_place)
            agreed = agree_on_ball(seen[clock], last_place, last_clock - clock)
            if agreed:
                met[clock] = last_place = agreed.place
                last_clock = clock
            print_instant(clock, agreed, seen[clock])
    return seen, met


def read_pictures(
        eyes: Eyes, shot: Shot, clocks: list[Clock]) -> dict[FrameIndex, ColourImage]:
    """The pictures of one shot at some instants, where it has a camera."""
    frames = [frame_and_lateness(shot, clock)[0] for clock in clocks]
    wanted = [frame for frame in frames if frame in eyes.cameras[shot]]
    return eyes.source.grab(wanted) if wanted else {}


def look_in_all_views(
        eyes: Eyes, pictures: dict[Shot, dict[FrameIndex, ColourImage]], clock: Clock,
        last_place: Point3D) -> dict[Shot, LookInView]:
    """What each view with a picture gives at one instant."""
    def look(shot: Shot) -> LookInView | None:
        frame, late = frame_and_lateness(shot, clock)
        if frame not in pictures[shot]:
            return None
        found = sightings(
            eyes.cameras[shot][frame], pictures[shot][frame], last_place, eyes.finders,
            eyes.errors)
        return LookInView(frame=frame, late=late, found=found)

    with ThreadPoolExecutor(4) as pool:
        rows = dict(zip(SHOTS, pool.map(look, SHOTS)))
    return {shot: row for shot, row in rows.items() if row is not None}


def agree_on_ball(
        looks: dict[Shot, LookInView], last_place: Point3D, frames_since: int) -> Agreement | None:
    """Where the views roughly agree the ball is, no further than it can have travelled.

    frames_since: the frames between this instant and the one at which it was at `last_place`.
    """
    reach = POINT_ERROR + FAST * frames_since / FRAMES_PER_SECOND
    return agree(views_with_finds(looks), last_place, reach, ROUGH)


def print_instant(
        clock: Clock, agreed: Agreement | None, looks: dict[Shot, LookInView]) -> None:
    """One instant of the search in the terminal."""
    finds = {
        shot: None if row["found"] is None else short_finds(row) for shot, row in looks.items()}
    print(clock, "%.2f" % seconds_of(clock), agreed and np.round(agreed.place, 2),
          agreed and misses_in_cm(agreed), finds, flush=True)


def misses_in_cm(agreed: Agreement) -> dict[Shot, float]:
    """How far each view's line passes from the agreed place, cm."""
    return {shot: round(100 * miss, 1) for shot, (_, miss) in agreed.used.items()}


# ---- 2. The points, with the clocks allowed for

def measure_points(
        seen: LooksByClock, met: PlacesByClock) -> tuple[list[JsonDict], list[JsonDict]]:
    """The measured points, and the instants without one, each with the reason; in order of time.

    Each sighting is carried to the shared instant by the ball's own movement over the part of a
    picture that its view is late.
    """
    clocks = np.array(sorted(met))
    places = np.array([met[clock] for clock in clocks])
    points = []
    not_measured = []
    for clock in sorted(seen):
        looks = seen[clock]
        velocity = velocity_at(clocks, places, clock)
        near = places[int(np.argmin(np.abs(clocks - clock)))]
        agreed = agree(
            views_with_finds(looks), near, NEAR_ROUGH_POINT, LIMIT,
            lambda shot: -velocity * looks[shot]["late"])
        if agreed and not agreed.is_unclear:
            points.append(describe_point(clock, agreed))
        else:
            why = "views disagree on which" if agreed else "fewer than two views agree"
            not_measured.append(dict(
                t=round(seconds_of(clock), 4), why=why, seen=count_finds(looks)))
    return points, not_measured


def velocity_at(clocks: NDArray[np.float64], places: Points3D, clock: Clock) -> Vector3D:
    """The ball's velocity (m/s) at an instant, from the points nearest it.

    clocks, places: the points found in the first round, side by side.
    """
    nearest = np.argsort(np.abs(clocks - clock), kind="stable")[:POINTS_FOR_SPEED]
    return np.polyfit((clocks[nearest] - clock) / FRAMES_PER_SECOND, places[nearest], 1)[0]


def describe_point(clock: Clock, agreed: Agreement) -> JsonDict:
    """One measured point for the JSON file."""
    return dict(
        t=round(seconds_of(clock), 4),
        xyz=rounded(agreed.place, 3),
        kind="measured",
        views=sorted(agreed.used),
        miss_cm={str(shot): miss for shot, miss in misses_in_cm(agreed).items()},
        by={str(shot): sighting["by"] for shot, (sighting, _) in agreed.used.items()},
    )


def count_finds(looks: dict[Shot, LookInView]) -> dict[str, int | None]:
    """How many sightings each view had; None where the ball should be outside the picture."""
    return {
        str(shot): None if row["found"] is None else len(row["found"])
        for shot, row in looks.items()
    }


# ---- 3. Further back, where only one view has a picture

def follow_on_grass(
        eyes: Eyes, start_clock: Clock, start_place: Point3D) -> tuple[Shot, list[JsonDict]]:
    """Places on the grass from the one view that starts first, if the ball is on the grass.

    These are not measured points. start_clock: the first instant to look at; start_place: the
    earliest point met in 3D. Returns the view and its places.
    """
    shot = min(eyes.cameras, key=lambda each: first_clock(eyes.cameras, each))
    cameras = eyes.cameras[shot]
    places = []
    clock = start_clock
    last_place = start_place
    frame, late = frame_and_lateness(shot, clock)
    while frame in cameras:
        picture = eyes.source.grab([frame])[frame]
        found = sightings(cameras[frame], picture, last_place, eyes.finders, eyes.errors) or []
        place = nearest_on_grass(cameras[frame], found, last_place)
        if place is not None:
            last_place = np.r_[place, BALL_RADIUS]
            places.append(dict(
                t=round(clock / FRAMES_PER_SECOND + late + PASS_TIME, 4),
                xy=rounded(place, 2),
                frame=frame,
            ))
        clock -= STEP
        frame, late = frame_and_lateness(shot, clock)
    return shot, places


def nearest_on_grass(
        camera: Camera, found: list[Sighting], last_place: Point3D) -> NDArray[np.float64] | None:
    """The sighting nearest the last place, taken as a ball lying on the grass.

    Returns None if there is none within LARGEST_STEP_ON_GRASS.
    """
    def distance(place: NDArray[np.float64]) -> Metres:
        return np.linalg.norm(place - last_place[:2])

    places = [camera.on_ground(find["xy"][None], BALL_RADIUS)[0, :2] for find in found]
    nearest = min(places, key=distance, default=None)
    if nearest is None or not distance(nearest) < LARGEST_STEP_ON_GRASS:
        return None
    return nearest


# ---- The result

def describe_run(eyes: Eyes, clocks: list[Clock], points: list[JsonDict]) -> JsonDict:
    """How many instants were measured, how well, and by what."""
    misses = [miss for point in points for miss in point["miss_cm"].values()]
    finder_names = [name for point in points for name in point["by"].values()]
    return dict(
        instants=len(clocks),
        measured=len(points),
        first=points[0]["t"],
        last=points[-1]["t"],
        by_views={count: sum(len(point["views"]) == count for point in points)
                  for count in (2, 3, 4)},
        miss_cm=[round(float(np.median(misses)), 1), max(misses)],
        by_sam=finder_names.count("SAM 3"),
        sightings=len(misses),
        calls={finder.name: finder.calls for finder in eyes.finders},
        answers_kept=len(list(ANSWERS.glob("*.json"))),
        errors=sorted(set(eyes.errors)),
    )


# The names pipeline/workflows_run/track_check.py knows some of these by.
ZERO = PASS_TIME
load = load_cameras
picture = frame_and_lateness


if __name__ == "__main__":
    main()
