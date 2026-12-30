"""Following one man from picture to picture in one view: used for the passer and the scorer
(long_follow.py) and for the goalkeeper (keeper_follow.py).

The guess for the next picture is carried by the camera's own turn and zoom, plus his last movement.
What tells him from other men differs from man to man, so the caller passes that in (`find_man`).
"""
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from numpy.typing import NDArray

from shared import np
from picture_geometry import PICTURE_HEIGHT, PICTURE_WIDTH
from ptz_track import Camera, transfer
from scene_types import (
    FIRST_BODY_JOINT, HIPS, JOINT_COUNT, SHOULDERS, Box, ColourImage, FrameIndex, Joints2D, Pixels,
    PoseRecord, PosesInShot)
from sequence import around, differ
from views import CamerasInShot

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

# Every number below was chosen by hand on this clip.

# Pictures in a row without him before he is given up (half a second).
LONGEST_LOST = 25
# Pictures read from the video at a time.
PICTURES_AT_ONCE = 40
# Pixels: a box this near the picture's edge is taken to be cut off.
EDGE = 4

# ---- Which poses are believed.
LOWEST_SCORE = 0.35  # the pose model's score, 0 to 1
# In body sizes: how far the joints may be from the guess, and how much more for every picture he
# has been missing.
LARGEST_JUMP = 0.35
JUMP_PER_MISS = 0.03
# The size of the body against its size so far.
SMALLEST_SIZE = 0.4
LARGEST_SIZE = 2.2
# In body sizes: the most the guess moves from one picture to the next.
LARGEST_STEP = 0.2
# Shares of the old and the new value when the body's size is brought up to date. Both are written
# out: 1 - 0.8 is not exactly 0.2 to a computer, and the results are compared to the last digit.
OLD_SIZE_SHARE = 0.8
NEW_SIZE_SHARE = 0.2

# Where the shirt is looked at, from its left side (0) to its right (1); the edges are left out.
SHIRT_ACROSS = np.linspace(0.2, 0.8, 5)

Shares = NDArray[np.float64]  # shape (count,), each 0 to 1


class NobodyFound(Exception):
    """The pose service gave no pose, so following stops here."""


class Finding(NamedTuple):
    """What was found in the box in one picture."""

    joints: Joints2D
    is_him: bool  # whether the pose is good and his
    record: PoseRecord  # what is stored for this picture if it is his


class Followed(NamedTuple):
    """What is known of a man on the way from picture to picture."""

    last: Joints2D | None = None  # his joints in the last picture; None: not found yet
    before: Joints2D | None = None  # and in the one before that
    size: Pixels | None = None  # of his body
    guess: Joints2D | None = None  # where his joints should be in this picture
    misses: int = 0  # pictures in a row in which he was not found


FindMan = Callable[[ColourImage, Box, Followed], Finding]


def follow_man(
        source: "Video", cameras: CamerasInShot, start: FrameIndex, box: Box,
        direction: int, find_man: FindMan) -> tuple[PosesInShot, str]:
    """Follows one man from picture to picture, until he or the camera is lost.

    cameras: of this shot; start: the frame where he is known; box: round him there;
    direction: 1 forwards, -1 backwards; find_man: finds him in a box in one picture.
    Returns the records of the pictures he was found in, and why it stopped.
    """
    found = {}
    pictures = {}
    followed = Followed()
    frame = start
    while frame in cameras:
        if frame not in pictures:
            pictures = read_ahead(source, cameras, frame, direction)
        if followed.last is not None:
            followed = carry_forward(followed, cameras[frame - direction], cameras[frame])
        look_in = box if followed.guess is None else box_round_joints(followed.guess)
        if not is_box_inside(look_in):
            return found, "out of the picture at %d" % frame
        try:
            finding = find_man(pictures[frame], look_in, followed)
        except NobodyFound as error:
            return found, "%s at %d" % (error, frame)
        if finding.is_him:
            found[frame] = finding.record
        followed = after_picture(followed, finding)
        if followed.misses >= LONGEST_LOST:
            return found, "lost at %d" % frame
        frame += direction
    return found, "end of the camera at %d" % frame


def read_ahead(
        source: "Video", cameras: CamerasInShot, frame: FrameIndex,
        direction: int) -> dict[FrameIndex, ColourImage]:
    """The next pictures in this direction that have a camera."""
    frames = range(frame, frame + PICTURES_AT_ONCE * direction, direction)
    return source.grab([each for each in frames if each in cameras])


def carry_forward(followed: Followed, camera_then: Camera, camera_now: Camera) -> Followed:
    """Moves what is known of him into the next picture, and guesses where his joints are there."""
    last = transfer(camera_then, camera_now, followed.last)
    if followed.before is None:
        return followed._replace(last=last, guess=last)
    before = transfer(camera_then, camera_now, followed.before)
    # He is taken to move as much as he did from the picture before to the last one.
    movement = np.median(last[FIRST_BODY_JOINT:] - before[FIRST_BODY_JOINT:], 0)
    most = LARGEST_STEP * followed.size
    guess = last + np.clip(movement, -most, most)
    return followed._replace(last=last, before=before, guess=guess)


def box_round_joints(joints: Joints2D) -> Box:
    """The box round all 17 joints, with the margin of pipeline/live/sequence.py."""
    return around(joints, np.ones(JOINT_COUNT))


def is_box_inside(box: Box) -> bool:
    """Whether a box is inside the picture, clear of its edges."""
    left, top, right, bottom = box
    is_clear_of_start = left > EDGE and top > EDGE
    is_clear_of_end = right < PICTURE_WIDTH - EDGE and bottom < PICTURE_HEIGHT - EDGE
    return bool(is_clear_of_start and is_clear_of_end)


def after_picture(followed: Followed, finding: Finding) -> Followed:
    """What is known of him after a picture has been looked at."""
    if finding.is_him:
        size = updated_size(followed.size, finding.joints)
        return Followed(last=finding.joints, before=followed.last, size=size)
    missed = followed._replace(misses=followed.misses + 1)
    if followed.last is None:
        return missed
    # Go on from where he should have been.
    return missed._replace(last=followed.guess, before=followed.last)


def updated_size(size: Pixels | None, joints: Joints2D) -> Pixels:
    """His body's size, brought up to date slowly. size: None the first time."""
    now = body_size(joints)
    return now if size is None else OLD_SIZE_SHARE * size + NEW_SIZE_SHARE * now


def body_size(joints: Joints2D) -> Pixels:
    """The diagonal of the box round the joints from the shoulders down."""
    return np.linalg.norm(np.ptp(joints[FIRST_BODY_JOINT:], 0))


def fits_guess(joints: Joints2D, followed: Followed) -> bool:
    """Whether a pose is near enough to the guess, and of the right size, to be the same man."""
    if followed.guess is None:
        return True
    largest_jump = LARGEST_JUMP + JUMP_PER_MISS * followed.misses
    if differ(joints, followed.guess, followed.size) > largest_jump:
        return False
    return bool(SMALLEST_SIZE < body_size(joints) / followed.size < LARGEST_SIZE)


def shirt_pixels(picture: ColourImage, joints: Joints2D, down: Shares) -> NDArray[np.uint8]:
    """The colours of a grid of points on the shirt.

    down: how far down each row of the grid is, 0 at the shoulders, 1 at the hips.
    """
    left_shoulder, right_shoulder = joints[SHOULDERS]
    left_hip, right_hip = joints[HIPS]
    points = []
    for across in SHIRT_ACROSS:
        at_shoulders = left_shoulder * (1 - across) + right_shoulder * across
        at_hips = left_hip * (1 - across) + right_hip * across
        points += [at_shoulders * (1 - share) + at_hips * share for share in down]
    last_pixel = [picture.shape[1] - 1, picture.shape[0] - 1]
    columns, rows = np.clip(np.round(points).astype(int), 0, last_pixel).T
    return picture[rows, columns]
