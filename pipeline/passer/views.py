"""The four camera views together: their cameras, the clock they share, and lines of sight.

The cameras are those of long_cameras.py. The views were recorded with clocks up to a picture
apart; clocks.py says how late each one is.
"""
from typing import NamedTuple

from shared import OUT, np
import ptz_track as track
from clip import CLIP
from clocks import late as frames_late
from file_io import read_pickle
from ptz_track import Camera
from scene_types import (
    HIPS, ExactFrame, FrameIndex, Joints2D, Metres, Pixels, Point3D, PosesByShot, PosesInShot,
    Seconds, Shot, Vector3D)

# The four stretches of the video used, one for each camera place.
SHOTS = CLIP.shots
# {shot: the frame of the shot on goal}.
KICK_FRAME = CLIP.kick_frame
FRAMES_PER_SECOND = CLIP.frames_per_second
# The moment the views' clocks are lined up at: {shot: its frame}, and its seconds from the shot on
# goal. In Serie A it is the pass; in a clip without a long pass it is the shot itself (clip.py).
PASS_FRAME = CLIP.clock_zero_frame
PASS_TIME = CLIP.clock_zero_time
# A frame number worked out from times can come out as 1328.9999999 when it should be 1329.
# Anything within this many frames of a whole number is taken to be that whole number.
WHOLE_FRAME_SLACK = 1e-6

CamerasInShot = dict[FrameIndex, Camera]
CamerasByShot = dict[Shot, CamerasInShot]


# ---- Cameras

def load_cameras(file_name: str = "long_cams.pkl") -> CamerasByShot:
    """The cameras of the four shots, from a file in out/ that long_cameras.py wrote."""
    stored = read_pickle(OUT / file_name)
    return {
        shot: {frame: track.from_json(camera) for frame, camera in entry["cams"].items()}
        for shot, entry in stored.items()
    }


def pixels_per_metre(camera: Camera, place: Point3D) -> Pixels:
    """How many pixels a metre covers in a camera's picture, at the distance of `place`."""
    return float(camera.focal / camera.depth(place[None])[0])


# ---- The clock all views share

def speed_of(shot: Shot) -> float:
    """How fast a shot of the video runs, as a share of real speed: below 1 in slow motion."""
    return CLIP.shot_speed.get(shot, 1.0)


def without_repeats(shot: Shot, frame: FrameIndex) -> FrameIndex:
    """A frame's number if the shot had no repeated frames (clip.py), counted from the pass."""
    pass_frame = PASS_FRAME[shot]
    repeats = CLIP.repeated_frames.get(shot, ())
    between_pass_and_frame = sum(pass_frame < repeat <= frame for repeat in repeats)
    between_frame_and_pass = sum(frame < repeat <= pass_frame for repeat in repeats)
    return frame - between_pass_and_frame + between_frame_and_pass


def with_repeats(shot: Shot, moment: ExactFrame) -> ExactFrame:
    """The other way round: where the video shows a moment counted without repeated frames."""
    pass_frame = PASS_FRAME[shot]
    repeats = sorted(CLIP.repeated_frames.get(shot, ()))
    for repeat in repeats:
        if repeat > pass_frame and moment > repeat - 1:
            moment += 1
    for repeat in reversed(repeats):
        if repeat <= pass_frame and moment < repeat:
            moment -= 1
    return moment


def frames_from_pass(
        shot: Shot, frame: ExactFrame, late: float | None = None) -> ExactFrame:
    """A frame of one shot on the clock all views share: frames at real speed, 0 at the pass.

    late: how late the view is, in such frames; None: by the clip's own clocks.
    """
    late = frames_late(shot) if late is None else late
    return (without_repeats(shot, frame) - PASS_FRAME[shot]) * speed_of(shot) + late


def seconds_from_shot(shot: Shot, frame: ExactFrame, late: float | None = None) -> Seconds:
    """The time of a frame of one shot, in seconds from the shot on goal. late: see above."""
    return frames_from_pass(shot, frame, late) / FRAMES_PER_SECOND + PASS_TIME


def nearest_frame_to_clock(shot: Shot, clock: float) -> FrameIndex:
    """The frame of one shot nearest a moment on the clock all views share."""
    speed = speed_of(shot)
    moment = clock / speed + PASS_FRAME[shot] - frames_late(shot) / speed
    return int(round(with_repeats(shot, moment)))


def exact_frame(shot: Shot, seconds: Seconds, late: float | None = None) -> ExactFrame:
    """The moment `seconds` from the shot on goal as a frame of one shot, with a fraction.

    late: how late the view is, in frames; None: by the clip's own clocks.
    """
    late = frames_late(shot) if late is None else late
    speed = speed_of(shot)
    since_pass = (seconds - PASS_TIME) * FRAMES_PER_SECOND
    return with_repeats(shot, since_pass / speed + PASS_FRAME[shot] - late / speed)


def nearest_frame(shot: Shot, seconds: Seconds) -> FrameIndex:
    """The frame of one shot nearest a time given in seconds from the shot on goal."""
    return int(round(exact_frame(shot, seconds)))


def frames_either_side(exact_frame: ExactFrame) -> tuple[FrameIndex, FrameIndex]:
    """The whole frames just before and just after a frame number that has a fraction.

    exact_frame: a frame number of the video, for example 1329.4.
    Returns (frame before, frame after): (1329, 1330) here, or the same frame twice if whole.
    """
    frame_before = int(np.floor(exact_frame + WHOLE_FRAME_SLACK))
    frame_after = int(np.ceil(exact_frame - WHOLE_FRAME_SLACK))
    return frame_before, frame_after


# ---- Lines of sight

class SightLine(NamedTuple):
    """A line of sight from a camera through something seen in its picture, in world axes."""

    start: Point3D  # the camera's place
    direction: Vector3D  # a unit vector


def nearest_point_to_lines(lines: list[SightLine]) -> Point3D:
    """The point with the smallest sum of squared distances to two or more lines of sight."""
    # Each matrix takes away the part of a vector that runs along its line, which leaves the part
    # that is the distance from the line.
    across = [np.eye(3) - np.outer(line.direction, line.direction) for line in lines]
    starts_across = [matrix @ line.start for matrix, line in zip(across, lines)]
    return np.linalg.solve(sum(across), sum(starts_across))


def distance_to_line(point: Point3D, line: SightLine) -> Metres:
    """How far a point is from a line of sight."""
    return float(np.linalg.norm(np.cross(point - line.start, line.direction)))


def place_and_miss(lines: list[SightLine]) -> tuple[Point3D, Metres]:
    """The point nearest some lines of sight, and how far the furthest line passes from it."""
    place = nearest_point_to_lines(lines)
    return place, max(distance_to_line(place, line) for line in lines)


def hips_line(
        cameras: CamerasInShot, poses: PosesInShot, moment: ExactFrame) -> SightLine | None:
    """The line of sight to a man's hips in one view at a moment between two pictures.

    Returns None if he was not found in both pictures.
    """
    frame_before, frame_after = frames_either_side(moment)
    if frame_before not in poses or frame_after not in poses:
        return None
    share_after = moment - frame_before
    before = hips_direction(cameras[frame_before], poses[frame_before][0])
    after = hips_direction(cameras[frame_after], poses[frame_after][0])
    direction = before * (1 - share_after) + after * share_after
    return SightLine(cameras[frame_before].position, direction / np.linalg.norm(direction))


def hips_direction(camera: Camera, joints: Joints2D) -> Vector3D:
    """The direction from a camera to the middle of the hips."""
    return camera.rays(joints[HIPS].mean(0)[None])[0]


def hips_lines_of_others(
        cameras: CamerasByShot, poses: PosesByShot, shot: Shot,
        frame: FrameIndex) -> list[SightLine]:
    """The lines of sight to a man's hips from the other views, at the moment of this frame.

    poses: his, in all views. Views that did not see him then are left out.
    """
    clock = frames_from_pass(shot, frame)
    others = [other for other in SHOTS if other != shot]
    moments = [
        with_repeats(other, clock + PASS_FRAME[other] - frames_late(other)) for other in others]
    lines = [
        hips_line(cameras[other], poses[other], moment)
        for other, moment in zip(others, moments)
    ]
    return [line for line in lines if line is not None]
