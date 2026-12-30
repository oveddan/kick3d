"""Every sighting of the ball by back_ball.py, ball3d.py and goal_look.py, on one clock.

Stage `look` of resync.py, and what its other stages read: the sightings, and the time of a frame.
"""
import contextlib
import os
from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple, TypedDict

from shared import OUT, ROOT, np, video
import back_ball
import ball
import ball3d
from file_io import read_json, read_pickle, rounded, write_pickle
from flight import path as flight_path
from goal_look import (
    CONTACT_FRAME, LOWEST_CONFIDENCE, Finder, crop_corner, cut_crop, middle_and_width)
from picture_geometry import is_in_picture
from scene_types import (
    ColourImage, ExactFrame, FrameIndex, JsonDict, PixelPoint, Pixels, Seconds, Shot, place_between)
from views import FRAMES_PER_SECOND, SHOTS, CamerasByShot, load_cameras

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

# Times are seconds from the shot on goal, on the scene's ball clock. Numbers without another source
# were chosen by hand on this clip.
SIGHTINGS_FILE = OUT / "resync_seen.pkl"
# How late each view's ball clock is in the scene, in frames: found by goal_ball.py.
SHIFT = {0: 0.26, 8: -0.13, 6: -0.31, 9: 0.19}
# ball3d.py used other recordings of the same views: {its shot: (ours, how many frames later)}.
TWIN = {0: (0, 0), 2: (8, 2105), 3: (6, 1002), 9: (9, 0)}
MOST_CALLS = 60
CLOCKS_BEFORE_PASS = range(-2, -15, -2)  # frames from the pass
# ball3d.py's instants, in frames from the pass: only those near the pass and near the trap.
NEAR_PASS_UNTIL = 12
NEAR_TRAP_FROM = 120
# ball3d.py's fitted flight, worked out at this many times over this many seconds.
FLIGHT_SECONDS = 3.0
FLIGHT_STEPS = 1500
ODD_FRAMES_OF_SHOT_8 = [*range(3603, 3632, 2), *range(3649, 3674, 2)]  # the keeper, the bounce
NEW = "resync"  # where the sightings that are new here say they are from


class BallSighting(TypedDict):
    """One sighting of the ball as kept in out/resync_seen.pkl."""

    xy: PixelPoint
    wide: Pixels | None  # the longer side of its box; None where it was not kept
    by: str  # the finder's name
    src: str  # the script it is from


Sightings = dict[Shot, dict[FrameIndex, list[BallSighting]]]


class Recorded(NamedTuple):
    """What the views saw and through which cameras."""

    sightings: Sightings
    cameras: CamerasByShot


def shared_time(shot: Shot, frame: ExactFrame) -> Seconds:
    """The time of a frame of one view on the scene's ball clock."""
    return (frame - CONTACT_FRAME[shot] - SHIFT[shot]) / FRAMES_PER_SECOND


def own_frame(shot: Shot, seconds: Seconds) -> ExactFrame:
    """The other way round: a time on the scene's ball clock as a frame of one view."""
    return CONTACT_FRAME[shot] + SHIFT[shot] + seconds * FRAMES_PER_SECOND


def goal_cameras() -> CamerasByShot:
    """The cameras goal_look.py used."""
    return load_cameras("ball_goal_cams.pkl")


def load_recorded() -> Recorded:
    """The sightings of stage `look`, and the cameras."""
    return Recorded(read_pickle(SIGHTINGS_FILE)["seen"], goal_cameras())


# ---- Stage `look`: every sighting there is

def look() -> None:
    """Collects the sightings and writes them to SIGHTINGS_FILE."""
    source = video()
    sightings = {shot: {} for shot in SHOTS}
    add_from_goal_look(sightings)
    with kept_answers_only():
        add_from_back_ball(sightings, source)
        add_from_ball3d(sightings, source)
    paid_calls = add_odd_frames(sightings, source)
    print("paid calls", paid_calls)
    write_pickle(SIGHTINGS_FILE, dict(seen=sightings, paid=paid_calls))


@contextlib.contextmanager
def kept_answers_only() -> Iterator[None]:
    """Takes the key helper away for a while, so that no paid call can be made."""
    helper = os.environ.pop("KICK3D_KEYHELPER", None)
    yield
    if helper:
        os.environ["KICK3D_KEYHELPER"] = helper


def add_sightings(
        sightings: Sightings, shot: Shot, frame: FrameIndex, finds: list[JsonDict],
        origin: str) -> None:
    """Adds what was found in one frame. finds: with `xy` and `by`, and `wide` if it is known."""
    for find in finds:
        sightings[shot].setdefault(frame, []).append(BallSighting(
            xy=np.array(find["xy"], float), wide=find.get("wide"), by=find["by"], src=origin))


def add_from_goal_look(sightings: Sightings) -> None:
    """From the trap to the net: what goal_look.py stored."""
    for looks in read_pickle(OUT / "ball_goal_seen.pkl")["seen"].values():
        for shot, row in looks.items():
            if row["frame"] not in sightings[shot]:
                add_sightings(sightings, shot, row["frame"], row["found"], "goal_look")


def add_from_back_ball(
        sightings: Sightings, source: "Video", clocks: range = CLOCKS_BEFORE_PASS) -> None:
    """Before the pass: the first steps of back_ball.py's own search, from its kept answers."""
    scene = read_json(ROOT / "live/out/scenes/seriea-pass.json")
    finders = (ball.Detector(back_ball.ANSWERS), ball.Sam(back_ball.ANSWERS))
    eyes = back_ball.Eyes(source, load_cameras(), finders, [])
    last_place = np.array(scene["ball"][0]["xyz"])
    last_clock = 0
    for clock in clocks:
        pictures = {shot: back_ball.read_pictures(eyes, shot, [clock]) for shot in SHOTS}
        looks = back_ball.look_in_all_views(eyes, pictures, clock, last_place)
        for shot, row in looks.items():
            # The width is left out, as it always was for these sightings.
            finds = [dict(xy=find["xy"], by=find["by"]) for find in row["found"] or []]
            add_sightings(sightings, shot, row["frame"], finds, "back_ball")
        agreed = back_ball.agree_on_ball(looks, last_place, last_clock - clock)
        if agreed:
            last_place = agreed.place
            last_clock = clock
    print("back_ball: not kept", len(eyes.errors))


def add_from_ball3d(
        sightings: Sightings, source: "Video", near_pass_until: int = NEAR_PASS_UNTIL) -> None:
    """From the pass to the trap: ball3d.py's own crops, from its kept answers."""
    fitted = read_pickle(OUT / "joint.pkl")
    flight_numbers = np.array(read_json(OUT / "flight_z.json")["z"])
    grid = np.linspace(0, FLIGHT_SECONDS, FLIGHT_STEPS)
    flight = flight_path(flight_numbers, grid, FLIGHT_STEPS)
    finders = (ball.Detector(OUT / "ball_cache"), ball.Sam(OUT / "ball_cache"))
    not_kept = 0
    for shot in ball3d.VIEWS:
        pass_frame = ball3d.PASS[shot]
        cameras = ball3d.window_cameras(source, fitted, shot, pass_frame, 2, ball3d.TRAP + 2)
        steps = [
            step for step in range(0, ball3d.TRAP + 1, 2)
            if (step <= near_pass_until or step >= NEAR_TRAP_FROM) and pass_frame + step in cameras
        ]
        pictures = source.grab([pass_frame + step for step in steps])
        own_shot, frames_later = TWIN[shot]
        for step in steps:
            frame = pass_frame + step
            seconds = max(0, (step + ball3d.late(shot)) / FRAMES_PER_SECOND)
            place = place_between(grid, flight, seconds)
            pixel = cameras[frame].project(place[None])[0]
            if is_in_picture(pixel):
                finds, failures = first_sure_finds(finders, pictures[frame], pixel)
                not_kept += failures
                add_sightings(sightings, own_shot, frame + frames_later, finds, "ball3d")
    print("ball3d: not kept", not_kept)


def first_sure_finds(
        finders: tuple[Finder, ...], picture: ColourImage,
        pixel: PixelPoint) -> tuple[list[JsonDict], int]:
    """What the first finder that sees anything finds, and how many finders had no kept answer."""
    failures = 0
    for finder in finders:
        try:
            finds = sure_finds(finder, picture, pixel)
        except RuntimeError:
            failures += 1
            continue
        if finds:
            return finds, failures
    return [], failures


def sure_finds(finder: Finder, picture: ColourImage, pixel: PixelPoint) -> list[JsonDict]:
    """Everything of any size that a finder is sure enough of in the crop round a pixel."""
    corner = crop_corner(pixel)
    finds = []
    for outline, confidence in finder.masks(cut_crop(picture, corner)):
        middle, width = middle_and_width(outline, corner)
        if confidence >= LOWEST_CONFIDENCE:
            finds.append(dict(xy=middle, wide=float(width), by=finder.name))
    return finds


def add_odd_frames(sightings: Sightings, source: "Video") -> int:
    """Asks the detector for the odd frames of shot 8. Returns the number of paid calls."""
    detector = ball.Detector(OUT / "resync_cache")
    pictures = source.grab(ODD_FRAMES_OF_SHOT_8)
    for frame in ODD_FRAMES_OF_SHOT_8:
        neighbours = [sightings[8].get(near, []) for near in (frame - 1, frame + 1)]
        # Only a neighbour with one sighting says for sure where the ball is.
        pixels = [finds[0]["xy"] for finds in neighbours if len(finds) == 1]
        if not pixels or detector.calls >= MOST_CALLS:
            continue
        finds = sure_finds(detector, pictures[frame], np.mean(pixels, 0))
        add_sightings(sightings, 8, frame, finds, NEW)
        print("shot 8", frame, [rounded(find["xy"], 1) for find in finds])
    return detector.calls
