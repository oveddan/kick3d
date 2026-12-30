"""Both players through the pass, step 1: a camera for every picture of four shots.

One shot per camera place (0, 8, 6, 9), starting from the refitted cameras of joint.py.
- Between two refitted pictures the background is followed from one to the next, and the result is
  corrected at both ends.
- Outside them (before the pass window, after the shot on goal) the same place and lens are held,
  and turn and zoom are put back on the painted lines every STEP frames. Where no lines are found
  for LONGEST_WITHOUT_LINES frames, or the background is lost, the camera ends.

Writes out/long_cams.pkl: {shot: {"cams": {frame: camera}, "lines": how well the painted lines are
met, "ends": why the camera stopped}}.
"""
import itertools
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, NamedTuple

from numpy.typing import NDArray

from refine import (
    OUT, cv2, found as find_lines, np, pull as pull_onto_lines, rms as line_miss, track)
from shared import video
from clip import CLIP
from file_io import read_pickle, write_pickle
from joint import grey
from ptz_track import Camera
from scene_types import ColourImage, FrameIndex, JsonDict, Pixels, Shot
from views import FRAMES_PER_SECOND, KICK_FRAME, SHOTS, speed_of

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

LineMisses = dict[str, Pixels]  # {name of a painted line: how far it is still missed}

# {shot: (first frame, last frame)} of the recording that may be used.
SHOT_RANGE = CLIP.shot_range
# Frames after the shot on goal, at most: 5 seconds.
FRAMES_AFTER_KICK = 250

# ---- Holding on to the painted lines; chosen by hand on this clip.
STEP = 8  # frames between two looks at the lines
LONGEST_WITHOUT_LINES = CLIP.longest_without_lines  # frames
WORST_LINE_MISS = 2.5  # pixels: the middle miss of the lines must be under this
# Pixels: putting the camera back on the lines may move the picture by this much.
MOST_MOVED = CLIP.most_moved_onto_lines
FEWEST_LINES = 2  # one line alone leaves the camera free to slide along it
SEARCH_REACHES = (10, 6)  # pixels round the expected line that are searched: first wide, then near

# ---- Following the background from picture to picture (pipeline/live/cam/ptz_track.py, `follow`).
MATCH_AGREEMENT = 3.0  # pixels within which a followed corner supports the camera
WORST_FIT = 6.0  # pixels
SMALLEST_SHARE = 0.2  # of the corners that must support it
# Raising the contrast, tile by tile: how much at most, and the tiles across and down.
CONTRAST_LIMIT = 8
CONTRAST_TILES = (24, 14)


def picture_to_follow(picture: ColourImage) -> NDArray[np.uint8]:
    """A picture in grey, with its local contrast raised if the clip asks for it."""
    if not CLIP.raise_contrast:
        return grey(picture)
    return cv2.createCLAHE(CONTRAST_LIMIT, CONTRAST_TILES).apply(grey(picture))


def follow_background(
        source: "Video", frames: range, start_camera: Camera
) -> tuple[dict[FrameIndex, Camera], str | None, dict[FrameIndex, ColourImage]]:
    """Cameras for consecutive frames, by following the background from the first one's camera.

    frames: forwards or backwards.
    Returns the cameras, why it stopped early (None if it did not) and the pictures.
    """
    pictures = source.grab(list(frames))
    greys = [picture_to_follow(pictures[frame]) for frame in frames]
    cameras, _, why = track.follow(
        greys, start_camera, None, agree=MATCH_AGREEMENT, worst=WORST_FIT, share=SMALLEST_SHARE)
    return dict(zip(frames, cameras)), why, pictures


def cameras_between_fitted(
        source: "Video", fitted: dict[FrameIndex, Camera]
) -> tuple[dict[FrameIndex, Camera], list[str]]:
    """Cameras from the first to the last refitted picture.

    Returns the cameras, and where the background was lost.
    """
    cameras = {}
    ends = []
    fitted_frames = sorted(fitted)
    for first, last in zip(fitted_frames, fitted_frames[1:]):
        forwards, why, _ = follow_background(source, range(first, last + 1), fitted[first])
        if not why:
            both_ends = {first: fitted[first], last: fitted[last]}
            cameras.update(track.correct(forwards, both_ends))
            continue
        # Lost on the way: come from the other side as well, and correct each part at its own end.
        backwards, why_back, _ = follow_background(
            source, range(last, first - 1, -1), fitted[last])
        ends.append("%d-%d: %s / %s" % (first, last, why, why_back))
        cameras.update(track.correct(backwards, {last: fitted[last]}))
        cameras.update(track.correct(forwards, {first: fitted[first]}))
    cameras.update(fitted)
    return cameras, ends


def put_on_lines(picture: ColourImage, camera: Camera) -> tuple[Camera, LineMisses]:
    """Turns and zooms a camera until the painted lines are met; the lines found come with it."""
    lines = {}
    for reach in SEARCH_REACHES:
        lines = find_lines(picture, camera, reach)
        if len(lines) < FEWEST_LINES:
            break
        camera = pull_onto_lines(camera, lines)
    return camera, {name: line_miss(camera, name, points) for name, points in lines.items()}


def holds_lines(followed_camera: Camera, line_camera: Camera, misses: LineMisses) -> bool:
    """Whether the camera put on the lines is good, and near the one that was followed."""
    if len(misses) < FEWEST_LINES:
        return False
    middle_miss = np.median(list(misses.values()))
    return middle_miss < WORST_LINE_MISS and track.moved(followed_camera, line_camera) < MOST_MOVED


class Held(NamedTuple):
    """The last picture in which the camera was held on the painted lines."""

    frame: FrameIndex
    camera: Camera


def extend_cameras(
        source: "Video", start: Held, last: FrameIndex,
) -> tuple[dict[FrameIndex, Camera], dict[FrameIndex, LineMisses], list[str]]:
    """Carries a camera on, forwards or backwards, to frame `last`, held on the painted lines.

    Returns the cameras, how well the lines are met in the pictures where they were, and why it
    stopped before the last frame (empty if it did not).
    """
    direction = 1 if last > start.frame else -1
    cameras = {}
    lines = {}
    ends = []
    held = start
    frame, camera = start
    followed_since = {frame: camera}  # what was followed since the lines were last met
    while frame != last:
        target = min(frame + STEP, last) if direction > 0 else max(frame - STEP, last)
        steps = range(frame, target + direction, direction)
        followed, why, pictures = follow_background(source, steps, camera)
        followed_since.update(followed)
        frame = max(followed) if direction > 0 else min(followed)
        camera = followed[frame]
        if why:
            ends.append("%d: %s" % (frame, why))
            break
        line_camera, misses = put_on_lines(pictures[frame], camera)
        if holds_lines(camera, line_camera, misses):
            lines[frame] = misses
            both_ends = {held.frame: held.camera, frame: line_camera}
            cameras.update(track.correct(followed_since, both_ends))
            camera = line_camera
            held = Held(frame, camera)
            followed_since = {frame: camera}
        elif abs(frame - held.frame) >= LONGEST_WITHOUT_LINES:
            ends.append("%d: no painted lines to hold on to since %d" % (frame, held.frame))
            break
    # The stretch after the last held picture has nothing to be corrected with.
    return {**followed_since, **cameras}, lines, ends


def cameras_for_shot(shot: Shot) -> tuple[Shot, JsonDict]:
    """Every camera of one shot. Returns the shot and its entry for out/long_cams.pkl."""
    source = video()
    stored = read_pickle(OUT / "joint.pkl")[shot]
    fitted = {frame: track.from_json(camera) for frame, camera in stored.items()}
    cameras, ends = cameras_between_fitted(source, fitted)

    first_frame, last_frame = SHOT_RANGE[shot]
    last_frame = min(last_frame, KICK_FRAME[shot] + FRAMES_AFTER_KICK)
    cameras_before, lines_before, ends_before = extend_cameras(
        source, Held(min(fitted), cameras[min(fitted)]), first_frame)
    cameras_after, lines_after, ends_after = extend_cameras(
        source, Held(max(fitted), cameras[max(fitted)]), last_frame)
    cameras = {**cameras, **cameras_before, **cameras_after}
    lines = {**lines_before, **lines_after}
    ends = ends + ends_before + ends_after

    print_shot(shot, cameras, lines, ends)
    as_json = {frame: track.to_json(camera) for frame, camera in sorted(cameras.items())}
    return shot, dict(cams=as_json, lines=lines, ends=ends)


def print_shot(
        shot: Shot, cameras: dict[FrameIndex, Camera], lines: dict[FrameIndex, LineMisses],
        ends: list[str]) -> None:
    """The stretch covered and how well the painted lines are met, in the terminal."""
    first_time = (min(cameras) - KICK_FRAME[shot]) * speed_of(shot) / FRAMES_PER_SECOND
    last_time = (max(cameras) - KICK_FRAME[shot]) * speed_of(shot) / FRAMES_PER_SECOND
    misses = list(itertools.chain.from_iterable(row.values() for row in lines.values())) or [0]
    print(shot, "pictures", min(cameras), max(cameras), len(cameras),
          "from the shot, s: %.2f to %.2f" % (first_time, last_time), ends,
          "lines px, middle %.2f worst %.2f at %d pictures" % (
              np.median(misses), max(misses), len(lines)), flush=True)


def main() -> None:
    """All four shots side by side; writes out/long_cams.pkl."""
    with ProcessPoolExecutor(len(SHOTS)) as pool:
        entries = dict(pool.map(cameras_for_shot, SHOTS))
    write_pickle(OUT / "long_cams.pkl", entries)


if __name__ == "__main__":
    main()
