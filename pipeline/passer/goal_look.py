"""The ball from the trap to the net, step 1: every sighting of it, no 3D kept.

Four camera places (shots 0, 8, 6, 9) with the cameras of long_cameras.py: joint.py's refitted
place and lens, turn and zoom held on the painted lines after the shot. The cameras are read from
out/ball_goal_cams.pkl, a copy of that file as it was on 28 December, 08:27.

At each instant a small crop round where the ball should be goes to our ball detector, and to SAM 3
where the detector gives nothing that could be the ball. Where it should be:
- after the shot: the last points met by two or more views, carried on (the stored launch at first);
- before the shot: on the straight line between the trap and the shot.
Every answer of the right size is kept, none is chosen here; goal_ball.py does the 3D.

Paid calls through the key helper; answers are kept in out/ball_goal_cache.
Writes out/ball_goal_seen.pkl.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/passer/goal_look.py
"""
import itertools
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, NamedTuple, Protocol, TypedDict

from shared import OUT, np, video
import ball
from clip import CLIP
from file_io import write_pickle
from picture_geometry import PICTURE_HEIGHT, PICTURE_WIDTH, is_in_picture
from ptz_track import Camera
from scene_types import (
    BALL_DIAMETER, BALL_RADIUS, GRAVITY, ColourImage, FrameIndex, JsonDict, Metres, PixelPoint,
    Pixels, Point3D, Seconds, Shot, Vector3D)
from views import (
    FRAMES_PER_SECOND, PASS_FRAME, PASS_TIME, SHOTS, CamerasByShot, SightLine, distance_to_line,
    frames_late, load_cameras,
    nearest_point_to_lines, speed_of)

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

ANSWERS = OUT / "ball_goal_cache"

# {shot: the frame at which the foot meets the ball}. Without stored ones, by the views' clocks.
CONTACT_FRAME = CLIP.contact_frame or {
    shot: (PASS_FRAME[shot] - PASS_TIME * FRAMES_PER_SECOND / speed_of(shot)
           - frames_late(shot) / speed_of(shot))
    for shot in SHOTS
}

# ---- Where to look: places in metres, times in seconds from the shot.
# The ball's place and velocity as it leaves the foot, from the stored run.
LAUNCH_PLACE = np.array(CLIP.launch_place)
LAUNCH_VELOCITY = np.array(CLIP.launch_velocity)
# Serie A only: the stored ball at the trap and at the shot; the ball rolls between them.
TRAP_TIME = -0.6094
TRAP_PLACE = np.array([15.777, 8.21, 0.69])
CONTACT_PLACE = np.array([12.3, 6.98, 0.194])
GRAVITY_VECTOR = np.array([0, 0, -GRAVITY])

# ---- Which instants. After the shot: every frame up to the first time, every second to the last.
EVERY_FRAME_UNTIL = CLIP.every_frame_until
LAST_TIME = CLIP.last_ball_time
# Before the shot: every second frame from this one on (0.6 s before it, just after the trap).
FIRST_FRAME = -30
# Pictures are read from this many frames before the shot: the first one, and two to spare.
FIRST_PICTURE = -32

# ---- The crop and what counts as a ball in it.
# Pixels: half the side of the square crop given to the ball finders.
HALF_CROP = 160
# The finders' confidence (0 to 1) below which an answer is not used, as in pipeline/live/ball.py.
LOWEST_CONFIDENCE = 0.3
# Sizes, in widths of a ball at that distance. The upper limit lets a blurred streak through, and
# has some pixels added for balls that are only a few pixels wide.
SMALLEST_BALL = 0.5
LONGEST_STREAK = 4.5
STREAK_EXTRA_PIXELS = 6
# Paid calls allowed, those of earlier runs included.
MOST_CALLS = 580

# ---- Following the ball after the shot; chosen by hand on this clip.
POINTS_FOR_GUESS = 6  # the last points used to say where it will be next
POINTS_BEFORE_GUESSING = 5  # with fewer than this the stored launch says where it will be
# Metres from the guess within which the ball is accepted: normally, and where the last point is
# older than RECENT seconds or the ball is before the shot.
GATE = 1.0
WIDE_GATE = 2.0
RECENT = 0.1
# Metres: how far a line of sight may pass from the ball. Wide, as the clocks are not corrected yet.
ROUGH_LIMIT = 0.25


Outline = list[list[float]]  # points (x, y) in pixels of the crop it was found in


class Sighting(TypedDict, total=False):
    """Something that could be the ball, seen in one view."""

    pos: Point3D  # the camera's place
    ray: Vector3D  # the direction it was seen in, a unit vector
    xy: PixelPoint
    conf: float  # the finder's confidence, 0 to 1
    wide: Pixels  # the longer side of its box
    by: str  # the finder's name


# {shot: the sighting used, and how far its line of sight passes from the place}
UsedSightings = dict[Shot, tuple[Sighting, Metres]]


class Agreement(NamedTuple):
    """A place that two or more views agree the ball is at."""

    place: Point3D
    used: UsedSightings
    is_unclear: bool  # whether another choice of as many views gives another place


class Finder(Protocol):
    """A ball finder of pipeline/live/ball.py (Detector or Sam)."""

    name: str
    calls: int  # paid calls made so far

    def masks(self, picture: ColourImage) -> list[tuple[Outline, float]]:
        """The outlines found, in pixels of the picture, each with its confidence."""


class LookInView(TypedDict, total=False):
    """What one view gave at one instant, as kept in out/ball_goal_seen.pkl."""

    frame: FrameIndex
    late: Seconds  # how much later than the instant the picture was taken
    px: PixelPoint  # where the ball should be
    size: Pixels  # how wide the ball should be
    found: list[Sighting]
    by: None  # never filled in, see `look_in_view`
    why: str  # only where the view was not looked at


Look = Callable[[Seconds, Point3D], dict[Shot, LookInView]]


# ---- Where the views agree

def agree(
        seen: dict[Shot, list[Sighting]], near: Point3D, gate: Metres, limit: Metres,
        move: Callable[[Shot], Vector3D] | None = None,
        is_allowed: Callable[[Point3D], bool] | None = None) -> Agreement | None:
    """The place that the most views agree the ball is at.

    seen: only views with at least one sighting; near: where the ball is expected;
    gate: how far from there it may be; limit: how far a line of sight may pass from it;
    move: move(shot) gives the metres to shift that view's lines by, to carry a picture taken a
    little early or late to the shared instant. None: no shift;
    is_allowed: whether the ball can be at a place at all. None: anywhere.

    All views are tried first, then every set with one view fewer, down to two. Of equally many
    views, the choice whose worst line passes closest wins.
    Returns None if no two views agree.
    """
    for view_count in range(len(seen), 1, -1):
        good = []
        for chosen in choices_of_sightings(seen, view_count):
            place, used = place_from_sightings(chosen, move)
            is_near = np.linalg.norm(place - near) < gate
            if worst_miss(used) <= limit and is_near and (is_allowed is None or is_allowed(place)):
                good.append((place, used))
        if good:
            best_place, best_used = min(good, key=lambda place_used: worst_miss(place_used[1]))
            is_unclear = any(np.linalg.norm(place - best_place) > limit for place, _ in good)
            return Agreement(best_place, best_used, is_unclear)
    return None


def choices_of_sightings(
        seen: dict[Shot, list[Sighting]], view_count: int) -> Iterator[dict[Shot, Sighting]]:
    """Every way to pick one sighting from each of `view_count` views."""
    for shots in itertools.combinations(sorted(seen), view_count):
        for sightings in itertools.product(*(seen[shot] for shot in shots)):
            yield dict(zip(shots, sightings))


def place_from_sightings(
        chosen: dict[Shot, Sighting],
        move: Callable[[Shot], Vector3D] | None) -> tuple[Point3D, UsedSightings]:
    """The place nearest the lines of sight, and how far each passes from it."""
    lines = {}
    for shot, sighting in chosen.items():
        shift = 0.0 if move is None else move(shot)
        lines[shot] = SightLine(sighting["pos"] + shift, sighting["ray"])
    place = nearest_point_to_lines(list(lines.values()))
    return place, {
        shot: (chosen[shot], distance_to_line(place, line)) for shot, line in lines.items()}


def worst_miss(used: UsedSightings) -> Metres:
    """How far the line of sight that passes furthest away is from the place."""
    return max(miss for _, miss in used.values())


# ---- Finding the ball in a crop

def ball_width_in_pixels(camera: Camera, place: Point3D) -> Pixels:
    """How wide a ball at `place` looks through this camera."""
    return float(camera.focal * BALL_DIAMETER / camera.depth(place[None])[0])


def crop_corner(pixel: PixelPoint) -> tuple[int, int]:
    """The left top corner of the crop centred on a pixel, moved to stay inside the picture."""
    last_corner = [PICTURE_WIDTH - 2 * HALF_CROP, PICTURE_HEIGHT - 2 * HALF_CROP]
    left, top = np.clip(pixel - HALF_CROP, 0, last_corner)
    return int(left), int(top)


def cut_crop(picture: ColourImage, corner: tuple[int, int]) -> ColourImage:
    """The square crop with this left top corner, 2 x HALF_CROP pixels a side."""
    left, top = corner
    return picture[top:top + 2 * HALF_CROP, left:left + 2 * HALF_CROP].copy()


def middle_and_width(outline: Outline, corner: tuple[int, int]) -> tuple[PixelPoint, Pixels]:
    """The middle of an outline's box, in full-picture pixels, and the box's longer side.

    outline: points in pixels of the crop; corner: the crop's left top corner in the picture.
    """
    points = np.array(outline, float)
    lowest = points.min(0)
    highest = points.max(0)
    middle = (lowest + highest) / 2 + list(corner)
    return middle, max(highest - lowest)


def could_be_ball(confidence: float, width: Pixels, ball_width: Pixels) -> bool:
    """Whether a finder's answer is sure enough and of a ball's size."""
    longest = LONGEST_STREAK * ball_width + STREAK_EXTRA_PIXELS
    return confidence >= LOWEST_CONFIDENCE and SMALLEST_BALL * ball_width < width < longest


def finds_in_crop(
        finder: Finder, crop: ColourImage, corner: tuple[int, int], camera: Camera,
        ball_width: Pixels) -> list[Sighting]:
    """What one finder sees in a crop that could be the ball, as lines of sight."""
    finds = []
    for outline, confidence in finder.masks(crop):
        middle, width = middle_and_width(outline, corner)
        if could_be_ball(confidence, width, ball_width):
            finds.append(dict(
                xy=middle,
                conf=confidence,
                wide=float(width),
                pos=np.array(camera.position),
                ray=camera.rays(middle[None])[0],
                by=finder.name,
            ))
    return finds


def ask_finders(
        finders: tuple[Finder, ...], picture: ColourImage, pixel: PixelPoint, camera: Camera,
        ball_width: Pixels, calls_left: Callable[[], bool], errors: list[str]) -> list[Sighting]:
    """What could be the ball round a pixel, from the first finder that sees anything there.

    calls_left: whether another paid call may be made; asked before each finder.
    errors: messages are added to it. Returns an empty list if nothing is found.
    """
    corner = crop_corner(pixel)
    crop = cut_crop(picture, corner)
    for finder in finders:
        if not calls_left():
            errors.append("call limit")
            return []
        try:
            finds = finds_in_crop(finder, crop, corner, camera, ball_width)
        except RuntimeError as error:
            errors.append(str(error)[:120])
            continue
        if finds:
            return finds
    return []


def look_in_view(
        camera: Camera, picture: ColourImage, frame: FrameIndex, late: Seconds,
        finders: tuple[Finder, ...], guess: Point3D, errors: list[str],
        calls_before: int) -> LookInView:
    """The sightings of the ball in one view at one instant.

    late: how much later than the instant the picture was taken; guess: where the ball should be;
    errors: messages are added to it; calls_before: paid calls of earlier runs.
    """
    pixel = camera.project(guess[None])[0]
    ball_width = ball_width_in_pixels(camera, guess)
    # KNOWN ISSUE (2026-12-28): `by` was meant to name the finder that answered, but it is never
    # filled in, so the printed text shows None. Each sighting does name its finder.
    row = LookInView(frame=frame, late=late, px=pixel, size=ball_width, found=[], by=None)
    if not is_in_picture(pixel):
        return dict(row, why="outside the picture")

    def calls_left() -> bool:
        return calls_before + sum(finder.calls for finder in finders) < MOST_CALLS

    row["found"] = ask_finders(finders, picture, pixel, camera, ball_width, calls_left, errors)
    return row


def frame_at(shot: Shot, seconds: Seconds) -> FrameIndex:
    """The frame of a shot nearest an instant.

    KNOWN ISSUE (2026-12-28): shot 8's contact is at half a frame, and `round` takes halves to the
    even number, so the odd frames of shot 8 are never looked at (resync.py asks for
    some of them).
    """
    return int(round(CONTACT_FRAME[shot] + seconds * FRAMES_PER_SECOND / speed_of(shot)))


def seconds_after_contact(shot: Shot, frame: FrameIndex) -> Seconds:
    """How long after the foot meets the ball a frame of a shot was taken."""
    return (frame - CONTACT_FRAME[shot]) * speed_of(shot) / FRAMES_PER_SECOND


def look_in_all_views(
        cameras: CamerasByShot, pictures: dict[tuple[Shot, FrameIndex], ColourImage],
        finders: tuple[Finder, ...], seconds: Seconds, guess: Point3D, errors: list[str],
        calls_before: int) -> dict[Shot, LookInView]:
    """What each view gives at one instant; views without a camera then are left out."""
    def look(shot: Shot) -> LookInView | None:
        frame = frame_at(shot, seconds)
        camera = cameras[shot].get(frame)
        if camera is None:
            return None
        late = seconds_after_contact(shot, frame) - seconds
        return look_in_view(
            camera, pictures[shot, frame], frame, late, finders, guess, errors, calls_before)

    with ThreadPoolExecutor(4) as pool:
        rows = dict(zip(CONTACT_FRAME, pool.map(look, CONTACT_FRAME)))
    return {shot: row for shot, row in rows.items() if row is not None}


def views_with_finds(rows: dict[Shot, LookInView]) -> dict[Shot, list[Sighting]]:
    """The sightings of the views that have any."""
    return {shot: row["found"] for shot, row in rows.items() if row["found"]}


# ---- Where the ball should be

def guess_after_shot(seconds: Seconds, met: list[tuple[Seconds, Point3D]]) -> Point3D:
    """Where the ball should be `seconds` after the shot. met: the points found so far."""
    if len(met) < POINTS_BEFORE_GUESSING:
        fall = GRAVITY_VECTOR * seconds * seconds / 2
        return LAUNCH_PLACE + LAUNCH_VELOCITY * seconds + fall
    # A straight line through the last points with gravity taken out.
    recent = met[-POINTS_FOR_GUESS:]
    times = np.array([time for time, _ in recent]) - seconds
    straightened = np.array([
        place - GRAVITY_VECTOR * time * time / 2 for time, (_, place) in zip(times, recent)
    ])
    guess = np.array([np.polyfit(times, straightened[:, axis], 1)[1] for axis in range(3)])
    guess[2] = max(guess[2], BALL_RADIUS)  # it cannot be below the grass
    return guess


def guess_before_shot(seconds: Seconds) -> Point3D:
    """Where the ball should be before the shot: on the line from the trap to the shot."""
    return CONTACT_PLACE + (TRAP_PLACE - CONTACT_PLACE) * (seconds / TRAP_TIME)


# ---- The run

def read_pictures(source: "Video") -> dict[tuple[Shot, FrameIndex], ColourImage]:
    """The picture of every frame that can be asked for."""
    pictures = {}
    for shot, contact_frame in CONTACT_FRAME.items():
        last_picture = int(LAST_TIME * FRAMES_PER_SECOND / speed_of(shot)) + 2
        wanted = [int(round(contact_frame + step)) for step in range(FIRST_PICTURE, last_picture)]
        for frame, picture in source.grab(wanted).items():
            pictures[shot, frame] = picture
    return pictures


def short_finds(row: LookInView) -> list[tuple[str, float]]:
    """The finder's first three letters and the confidence of each sighting, for printing."""
    return [(find["by"][:3], round(find["conf"], 2)) for find in row["found"]]


def misses_in_cm(agreed: Agreement) -> dict[Shot, int]:
    """How far each view's line passes from the agreed place, whole cm, for printing."""
    return {shot: round(100 * miss) for shot, (_, miss) in agreed.used.items()}


def steps_after_shot() -> list[int]:
    """The instants looked at from the shot on, in frames: every one at first, then every second."""
    every_frame_end = int(EVERY_FRAME_UNTIL * FRAMES_PER_SECOND) + 1
    last = int(LAST_TIME * FRAMES_PER_SECOND) + 1
    return [*range(0, every_frame_end), *range(every_frame_end, last, 2)]


def follow_after_shot(look: Look) -> dict[int, dict[Shot, LookInView]]:
    """Looks for the ball at every instant from the shot on: {frames after the shot: looks}."""
    seen = {}
    one_frame = 1 / FRAMES_PER_SECOND
    # Two points on the stored launch to begin with.
    met = [(-one_frame, LAUNCH_PLACE - one_frame * LAUNCH_VELOCITY), (0.0, LAUNCH_PLACE)]
    for step in steps_after_shot():
        seconds = step / FRAMES_PER_SECOND
        guess = guess_after_shot(seconds, met)
        seen[step] = look(seconds, guess)
        last_time, _ = met[-1]
        gate = GATE if seconds - last_time < RECENT else WIDE_GATE
        agreed = agree(views_with_finds(seen[step]), guess, gate, ROUGH_LIMIT)
        if agreed:
            met.append((seconds, agreed.place))
        if agreed and len(agreed.used) >= 3:
            details = misses_in_cm(agreed)
        else:
            # Something is missing: print what each view saw instead.
            details = {shot: (row["by"], short_finds(row)) for shot, row in seen[step].items()}
        print(step, "%.2f" % seconds, "guess", np.round(guess, 2),
              "met", agreed and np.round(agreed.place, 2), details, flush=True)
    return seen


def look_before_shot(look: Look) -> dict[int, dict[Shot, LookInView]]:
    """The same from the trap to the shot, every second frame."""
    seen = {}
    for step in range(FIRST_FRAME, 0, 2):
        seconds = step / FRAMES_PER_SECOND
        guess = guess_before_shot(seconds)
        seen[step] = look(seconds, guess)
        agreed = agree(views_with_finds(seen[step]), guess, WIDE_GATE, ROUGH_LIMIT)
        finds = {shot: short_finds(row) for shot, row in seen[step].items()}
        print(step, "%.2f" % seconds, "guess", np.round(guess, 2),
              "met", agreed and np.round(agreed.place, 2), finds,
              agreed and misses_in_cm(agreed), flush=True)
    return seen


def count_answers(finders: tuple[Finder, ...]) -> JsonDict:
    """How many answers of each finder are kept, and the calls made in this run."""
    names = [file.name for file in ANSWERS.glob("*.json")]
    from_detector = sum(name.startswith("detector") for name in names)
    return {
        "detector": from_detector,
        "sam3": len(names) - from_detector,
        "this run": {finder.name: finder.calls for finder in finders},
    }


def main() -> None:
    """Looks for the ball at every instant and writes every sighting."""
    cameras = load_cameras("ball_goal_cams.pkl")
    pictures = read_pictures(video())
    finders = (ball.Detector(ANSWERS), ball.Sam(ANSWERS))
    calls_before = len(list(ANSWERS.glob("*.json")))  # answers already paid for
    errors = []

    def look(seconds: Seconds, guess: Point3D) -> dict[Shot, LookInView]:
        return look_in_all_views(
            cameras, pictures, finders, seconds, guess, errors, calls_before)

    seen = follow_after_shot(look)
    print("after the shot: calls", [(finder.name, finder.calls) for finder in finders])
    seen.update(look_before_shot(look))

    calls = count_answers(finders)
    print("calls", calls, "errors", len(errors), sorted(set(errors)))
    write_pickle(OUT / "ball_goal_seen.pkl", dict(seen=seen, calls=calls, errors=errors))


if __name__ == "__main__":
    main()
