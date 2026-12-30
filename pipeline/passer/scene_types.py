"""What the scripts in this folder hand to each other: units, arrays, records and joints.

World axes, everywhere in this folder: origin at the middle of the goal line, x into the pitch,
y along the goal line, z up, in metres. Scene times are seconds from the shot on goal.
"""
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

# ---- Kinds of values, for the type hints in this folder.
Shot = int  # the number of one stretch of the video from one camera: 0, 8, 6 or 9
FrameIndex = int  # a whole frame of the video
ExactFrame = float  # a moment as a frame of the video, with a fraction
Seconds = float  # from the shot on goal, unless the docstring says otherwise
Metres = float
Pixels = float

ColourImage = NDArray[np.uint8]  # shape (height, width, 3), blue-green-red as OpenCV reads it
Colour = NDArray[np.float64]  # shape (3,), blue, green, red, each 0 to 255
Point3D = NDArray[np.float64]  # shape (3,), metres in world axes
Points3D = NDArray[np.float64]  # shape (count, 3), metres in world axes
Vector3D = NDArray[np.float64]  # shape (3,), world axes: a direction, or a velocity in m/s
Body3D = NDArray[np.float64]  # shape (17, 3), metres in world axes; NaN where a joint is missing
PixelPoint = NDArray[np.float64]  # shape (2,), x then y, in the full picture
PixelPoints = NDArray[np.float64]  # shape (count, 2), x then y, in the full picture
Joints2D = NDArray[np.float64]  # shape (17, 2), x then y, in the full picture
Times = NDArray[np.float64]  # shape (count,), seconds from the shot on goal
Box = NDArray[np.float64]  # shape (4,): left, top, right, bottom, in pixels of the full picture

# One picture's pose as the out/*_joints*.pkl files keep it: (Joints2D, confidence of each joint,
# score of the whole pose, ...). What follows differs from file to file, hence Any.
PoseRecord = tuple[Any, ...]
PosesInShot = dict[FrameIndex, PoseRecord]
PosesByShot = dict[Shot, PosesInShot]

# A value on its way to or from a JSON file. Any, as it mixes numbers, words and lists.
JsonDict = dict[str, Any]
StoredBody = list[list[float] | None]  # 17 joints in metres; None where a joint is missing


class BallPoint(TypedDict):
    """One point of the ball's path in a scene file."""

    t: Seconds
    xyz: list[float]  # metres
    kind: str  # "measured" or "fitted"


class ScenePlayer(TypedDict):
    """One player in a scene file; the three lists run side by side."""

    role: str
    times: list[Seconds]
    joints: list[StoredBody]
    track: list[list[float]]  # his place on the ground (x, y), metres


class SceneEvent(TypedDict):
    """A named moment in a scene file."""

    name: str
    t: Seconds


class Scene(TypedDict):
    """The parts of a scene file (pipeline/live/out/scenes) that this folder uses."""

    ball: list[BallPoint]
    players: list[ScenePlayer]
    joint_names: list[str]
    events: list[SceneEvent]
    quality: JsonDict
    cameras: JsonDict
    one_view_ground: JsonDict


# ---- Fixed sizes.
# Metres per second squared.
GRAVITY = 9.81
# Distance fallen from rest is this times seconds squared.
HALF_GRAVITY = GRAVITY / 2

# Metres: a match ball is 22 cm across.
BALL_RADIUS = 0.11
BALL_DIAMETER = 2 * BALL_RADIUS

# Metres: how high the ankle joint is above the grass when the foot stands on it.
ANKLE_HEIGHT = 0.09
# Metres: the top of the head of a standing man; used to size the box we look for him in.
STANDING_HEIGHT = 1.8

# Places of the joints in a list of 17 (the COCO order; names in pipeline/live/joints.py, NAMES).
JOINT_COUNT = 17
FIRST_BODY_JOINT = 5  # 0 to 4 are nose, eyes and ears
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16
SHOULDERS = [LEFT_SHOULDER, RIGHT_SHOULDER]
HIPS = [LEFT_HIP, RIGHT_HIP]
ANKLES = [LEFT_ANKLE, RIGHT_ANKLE]
LEFT_RIGHT_PAIRS = (
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_ELBOW, RIGHT_ELBOW),
    (LEFT_WRIST, RIGHT_WRIST),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_KNEE, RIGHT_KNEE),
    (LEFT_ANKLE, RIGHT_ANKLE),
)


def joints_as_array(joints: StoredBody) -> Body3D:
    """A stored body as a 17 x 3 array in metres; a joint stored as None becomes three NaNs."""
    missing = [np.nan] * 3
    return np.array([missing if joint is None else joint for joint in joints], float)


def place_between(times: Times, places: Points3D, seconds: Seconds) -> Point3D:
    """The place at a time on straight lines between known places; the end places beyond them."""
    return np.array([np.interp(seconds, times, places[:, axis]) for axis in range(3)])
