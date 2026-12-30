"""One camera place and lens per shot, fitted to the painted lines all through a window round the
shot on goal. For clips without a long pass, this takes the place of joint.py: long_cameras.py
then goes on from its result in the same way.

The chain's camera at the shot on goal was solved from one picture, so its place and lens are only
as good as that picture's lines. Here:

1. that camera is carried through the window, held on the painted lines (long_cameras.py);
2. one place and one lens for the whole shot are fitted to the lines of every STEP-th picture, turn
   and zoom free in each (joint.py, `fit`);
3. the lines are looked for again with the fitted cameras, and fitted again, a few times over.

Writes out/joint.pkl {shot: {frame: camera}} and out/joint.json: how far each place moved, and how
well each line is met before and after.

    KICK3D_CLIP=yamal pipeline/workflow/.venv/bin/python -B pipeline/passer/window_cameras.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

from refine import OUT, found as find_lines, np, rms as line_miss, track
from shared import cameras as stored_cameras, video
from file_io import read_json, read_pickle, rounded, write_json, write_pickle
from joint import fit
from clip import CLIP
from long_cameras import FEWEST_LINES, SHOT_RANGE, Held, LineMisses, extend_cameras
from ptz_track import Camera
from scene_types import ColourImage, FrameIndex, JsonDict, PixelPoints, Shot
from views import KICK_FRAME, SHOTS

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

# Chosen by hand.
STEP = 12  # frames between two pictures whose lines are used, as in joint.py's `refit`
# Pixels round the expected line that are searched, one number for each time the lines are looked for
# and fitted: wide while the place is still wrong.
SEARCH_REACH = (14, 8, 6)

LinesFound = dict[str, PixelPoints]  # {name of a painted line: points found on it}


def cameras_from_kick(source: "Video", shot: Shot) -> tuple[dict[FrameIndex, Camera], list[str]]:
    """The stored camera, as a rule that of the shot on goal, carried to both ends of the window.

    Returns the cameras, and why they stopped before an end.
    """
    stored = stored_cameras()[shot]
    # Only a camera from clip.py belongs to another picture than the kick.
    known_frame = stored["frame"] if shot in CLIP.camera_from else KICK_FRAME[shot]
    start = Held(known_frame, track.from_json(stored["camera"]))
    first_frame, last_frame = (CLIP.fitted_range or SHOT_RANGE)[shot]
    before, _, ends_before = extend_cameras(source, start, first_frame)
    after, _, ends_after = extend_cameras(source, start, last_frame)
    return {**before, **after, known_frame: start.camera}, ends_before + ends_after


def cameras_from_marks(shot: Shot) -> tuple[dict[FrameIndex, JsonDict], JsonDict]:
    """The cameras of hand_camera.py as they are, and the facts about them.

    The posts are marked too. On the painted lines alone, a camera that sees only the lines near the
    goal could slide along the goal line.
    """
    stored = stored_cameras()[shot]
    cameras = {stored["frame"]: stored["camera"]}
    cameras.update({int(frame): camera for frame, camera in stored["more"].items()})
    position = rounded(np.array(stored["camera"]["position"]), 2)
    return cameras, dict(position=position, marked_by_hand=sorted(cameras), px={})


def carried_outwards(
        source: "Video", shot: Shot,
        fitted: dict[FrameIndex, Camera]) -> tuple[dict[FrameIndex, Camera], list[str]]:
    """Fitted cameras carried on from their first and last picture to the ends of the window."""
    first_frame, last_frame = (CLIP.fitted_range or SHOT_RANGE)[shot]
    before, _, ends_before = extend_cameras(
        source, Held(min(fitted), fitted[min(fitted)]), first_frame)
    after, _, ends_after = extend_cameras(
        source, Held(max(fitted), fitted[max(fitted)]), last_frame)
    every_step = set(frames_to_fit({**before, **after}))
    carried = {frame: camera for frame, camera in {**before, **after}.items() if frame in every_step}
    return {**carried, **fitted}, ends_before + ends_after


def frames_to_fit(cameras: dict[FrameIndex, Camera]) -> list[FrameIndex]:
    """Every STEP-th picture that has a camera, the first and the last included."""
    wanted = {*range(min(cameras), max(cameras) + 1, STEP), max(cameras)}
    return sorted(wanted & set(cameras))


def lines_in_pictures(
        pictures: dict[FrameIndex, ColourImage], cameras: dict[FrameIndex, Camera],
        reach: int) -> dict[FrameIndex, LinesFound]:
    """The painted lines found in each picture; pictures with too few of them are left out."""
    found = {
        frame: find_lines(pictures[frame], camera, reach) for frame, camera in cameras.items()}
    return {frame: lines for frame, lines in found.items() if len(lines) >= FEWEST_LINES}


def misses_of(camera: Camera, lines: LinesFound) -> LineMisses:
    """How far a camera misses each painted line found in its picture, pixels."""
    return {name: line_miss(camera, name, points) for name, points in lines.items()}


def middle_miss(cameras: dict[FrameIndex, Camera], lines: dict[FrameIndex, LinesFound]) -> float:
    """The middle miss of all lines in all pictures, pixels."""
    return round(float(np.median([
        miss for frame, found in lines.items() for miss in misses_of(cameras[frame], found).values()
    ])), 2)


def fit_to_lines(
        pictures: dict[FrameIndex, ColourImage],
        cameras: dict[FrameIndex, Camera]) -> dict[FrameIndex, Camera]:
    """One place and lens fitted to the lines, which are looked for again a few times over."""
    for reach in SEARCH_REACH:
        lines = lines_in_pictures(pictures, cameras, reach)
        cameras = fit({frame: cameras[frame] for frame in lines}, lines)
    return cameras


def fit_shot(shot: Shot) -> tuple[Shot, dict[FrameIndex, JsonDict], JsonDict]:
    """One shot's fitted cameras as JSON, and the facts about them."""
    if shot in CLIP.marked_pictures:
        return shot, *cameras_from_marks(shot)
    source = video()
    carried, ends = cameras_from_kick(source, shot)
    frames = frames_to_fit(carried)
    pictures = source.grab(frames)
    cameras = {frame: carried[frame] for frame in frames}
    before = middle_miss(cameras, lines_in_pictures(pictures, cameras, SEARCH_REACH[0]))
    cameras = fit_to_lines(pictures, cameras)
    for _ in range(CLIP.times_carried - 1):
        if not ends:
            break
        cameras, ends = carried_outwards(source, shot, cameras)
        pictures = source.grab(sorted(cameras))
        cameras = fit_to_lines(pictures, cameras)

    lines = {frame: find_lines(pictures[frame], camera, SEARCH_REACH[-1])
             for frame, camera in cameras.items()}
    stored_place = np.array(stored_cameras()[shot]["camera"]["position"])
    place = next(iter(cameras.values())).position
    facts = dict(
        position=rounded(place, 2),
        stored_position=rounded(stored_place, 2),
        moved_m=round(float(np.linalg.norm(place - stored_place)), 2),
        carried=[min({**carried, **cameras}), max({**carried, **cameras})],
        notes=ends,
        pictures=len(cameras),
        middle_miss_px_before=before,
        middle_miss_px=middle_miss(cameras, lines),
        px={str(frame): misses_of(cameras[frame], found) for frame, found in lines.items()},
    )
    print(shot, {key: value for key, value in facts.items() if key != "px"}, flush=True)
    return shot, {frame: track.to_json(camera) for frame, camera in cameras.items()}, facts


def main() -> None:
    """All shots side by side, or those named after the command; writes the two files."""
    again = [int(shot) for shot in sys.argv[1:]]  # the others stay as they are in the files
    cameras = read_pickle(OUT / "joint.pkl") if again else {}
    facts = read_json(OUT / "joint.json") if again else {}
    with ProcessPoolExecutor(len(SHOTS)) as pool:
        for shot, fitted, about in pool.map(fit_shot, again or SHOTS):
            cameras[shot] = fitted
            facts[str(shot)] = about
    write_pickle(OUT / "joint.pkl", cameras)
    write_json(OUT / "joint.json", facts, indent=1)


if __name__ == "__main__":
    main()
