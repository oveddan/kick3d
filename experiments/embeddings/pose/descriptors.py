"""Describe a player picture by his body pose and by the side he is seen from, and compare two.

Nothing here reads a file or asks a model: it turns 2D joints into numbers.

Two axes are used throughout for a picture: right, and up (picture rows count down, so they are
turned over). The body's own axes are: forward (where the chest points), left, and up (from the
hips to the shoulders, so "up" lies flat when he does).
"""
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

# COCO's 17 joints, in the order every file of this project stores them.
JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]
JOINT_NUMBER = {name: number for number, name in enumerate(JOINT_NAMES)}
FACE_JOINTS = JOINT_NAMES[:5]

# Metres. Middle lengths of the 3D bodies of six kicks in the stored run run5, rounded.
SHOULDER_WIDTH = 0.33
HIP_WIDTH = 0.19
TORSO_LENGTH = 0.51             # middle of the hips to middle of the shoulders
LENGTH_OF_LIMB = {
    ("shoulder", "elbow"): 0.27,
    ("elbow", "wrist"): 0.24,
    ("hip", "knee"): 0.41,
    ("knee", "ankle"): 0.40,
}

FEWEST_SHARED_JOINTS = 6        # chosen by hand; below this two poses are not compared
# View distance added by one doubling of his size. Chosen by hand: as much as a turn of 29 degrees.
WEIGHT_OF_SIZE_DOUBLING = 0.5

JointPixels = NDArray[np.float64]   # shape (17, 2): column, row; NaN where a joint is not known
PoseMetres = NDArray[np.float64]    # shape (17, 2): right, up; metres in the picture plane
Direction = NDArray[np.float64]     # shape (3,), length 1: forward, left, up of the body
Distances = NDArray[np.float64]     # shape (first pictures, second pictures); NaN: not comparable


class Descriptor(NamedTuple):
    """What one picture is reduced to."""
    pose: PoseMetres
    view: Direction                 # from the body to the camera; NaN where it cannot be told
    pixels_per_metre: float         # of the video's own picture


def can_be_described(joints: JointPixels) -> bool:
    """Whether both shoulders, both hips and one part more are known: what a descriptor needs."""
    trunk = [joint(joints, name)
             for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
    return bool(np.isfinite(trunk).all() and np.isfinite(body_scale(joints)))


def describe(joints: JointPixels, picture_scale: float) -> Descriptor:
    """The descriptor of one player. picture_scale: pixels of this picture per video pixel."""
    pixels_per_metre = body_scale(joints)
    return Descriptor(
        pose=pose_descriptor(joints, pixels_per_metre),
        view=rough_view(joints, pixels_per_metre),
        pixels_per_metre=pixels_per_metre / picture_scale,
    )


# ---- the pose
def body_scale(joints: JointPixels) -> float:
    """How many pixels one metre of his body takes up, in the picture the joints are in.

    A body part that points at the camera looks short, never long. So each part gives a lower
    limit, and the largest is nearest the truth. The second largest is taken, so that one badly
    placed joint cannot set the scale. The height of the whole figure would not do: it shrinks
    when he crouches or lies along the line of sight. NaN if fewer than two parts are known.
    """
    shoulders = middle_of_pair(joints, "shoulder")
    hips = middle_of_pair(joints, "hip")
    limits = [np.linalg.norm(shoulders - hips) / TORSO_LENGTH]
    for (upper, lower), length in LENGTH_OF_LIMB.items():
        for side in ("left", "right"):
            limb = joint(joints, f"{side}_{upper}") - joint(joints, f"{side}_{lower}")
            limits.append(np.linalg.norm(limb) / length)
    known_limits = np.sort([limit for limit in limits if np.isfinite(limit)])
    return float(known_limits[-2]) if len(known_limits) >= 2 else np.nan


def pose_descriptor(joints: JointPixels, pixels_per_metre: float) -> PoseMetres:
    """Where each joint is from the middle of the hips, in metres as they appear in the picture.

    Not turned upright: a man lying in the air must differ from a man standing. A joint that is
    not known stays NaN, and `pose_distances` leaves it out instead of guessing a place.
    """
    from_hips = (joints - middle_of_pair(joints, "hip")) / pixels_per_metre
    return from_hips * [1, -1]      # rows count down; up is positive here


def mirrored(descriptor: Descriptor) -> Descriptor:
    """The same player in a mirror: left and right change names, and right becomes left."""
    names_exchanged = [JOINT_NUMBER[other_side(name)] for name in JOINT_NAMES]
    return descriptor._replace(
        pose=descriptor.pose[names_exchanged] * [-1, 1],
        view=descriptor.view * [1, -1, 1],
    )


def other_side(name: str) -> str:
    """left_knee for right_knee and the other way round; the nose stays the nose."""
    if name.startswith("left"):
        return name.replace("left", "right")
    return name.replace("right", "left")


def joint(joints: JointPixels, name: str) -> NDArray[np.float64]:
    """One joint's place, by name."""
    return joints[JOINT_NUMBER[name]]


def middle_of_pair(joints: JointPixels, part: str) -> NDArray[np.float64]:
    """Half way between his left and right shoulder, hip, ...; the known one if one is missing."""
    pair = np.array([joint(joints, f"left_{part}"), joint(joints, f"right_{part}")])
    is_known = np.isfinite(pair[:, 0])
    return pair[is_known].mean(axis=0) if is_known.any() else np.full(2, np.nan)


# ---- the viewing angle
def rough_view(joints: JointPixels, pixels_per_metre: float) -> Direction:
    """The direction from the body to the camera, guessed from the 2D joints alone.

    Seen from far away, a body axis of known length looks shorter the more it points at the
    camera. The lengths of the shoulder and hip lines and of the torso therefore give how far each
    axis is turned towards the camera, but not whether towards or away. Left from right is
    settled by the side the nose is on. For the up axis nothing settles it: "above" is always
    given as positive, so seen from over the head and from under the feet are the same here.
    """
    across = to_right_and_up(line_from_right_to_left(joints), pixels_per_metre)
    torso = middle_of_pair(joints, "shoulder") - middle_of_pair(joints, "hip")
    up = to_right_and_up(torso, pixels_per_metre) / TORSO_LENGTH
    left = across / (SHOULDER_WIDTH + HIP_WIDTH)
    # forward = left x up; this is the part of that cross product that points out of the picture
    front = left[0] * up[1] - left[1] * up[0]
    side = hidden_part(left) * sign_of_nose(joints, up)
    direction = np.array([front, side, hidden_part(up)])
    return direction / np.linalg.norm(direction)


def line_from_right_to_left(joints: JointPixels) -> NDArray[np.float64]:
    """The shoulder line and the hip line added up, pixels. NaN if one of the four is missing."""
    shoulder_line = joint(joints, "left_shoulder") - joint(joints, "right_shoulder")
    hip_line = joint(joints, "left_hip") - joint(joints, "right_hip")
    return shoulder_line + hip_line


def to_right_and_up(offset: NDArray[np.float64], pixels_per_metre: float) -> NDArray[np.float64]:
    """An offset in pixels (column, row) as metres to the right and up."""
    return offset * [1, -1] / pixels_per_metre


def hidden_part(seen: NDArray[np.float64]) -> float:
    """How much of an axis of length 1 points along the line of sight, given what is seen of it."""
    return float(np.sqrt(max(0.0, 1 - seen @ seen)))


def sign_of_nose(joints: JointPixels, up: NDArray[np.float64]) -> float:
    """1 if his left side is towards the camera, -1 if his right is, 0 if the nose is not known."""
    neck_to_nose = joint(joints, "nose") - middle_of_pair(joints, "shoulder")
    # With his left side towards us he faces the left of the picture, if he stands upright.
    facing_if_left_is_near = np.array([-up[1], up[0]])
    sign = np.sign((neck_to_nose * [1, -1]) @ facing_if_left_is_near)
    return float(np.nan_to_num(sign))


# ---- distances
def pose_distances(first: list[Descriptor], second: list[Descriptor]) -> Distances:
    """How far apart the joints are, metres: root mean square over the joints both have."""
    first_poses = np.array([descriptor.pose for descriptor in first])
    second_poses = np.array([descriptor.pose for descriptor in second])
    offsets = first_poses[:, None] - second_poses[None]
    squares = (offsets ** 2).sum(axis=-1)           # (first, second, joint)
    is_shared = np.isfinite(squares)
    weights = joint_weights() * is_shared
    mean_squares = (np.nan_to_num(squares) * weights).sum(axis=-1) / weights.sum(axis=-1)
    has_enough = is_shared.sum(axis=-1) >= FEWEST_SHARED_JOINTS
    return np.where(has_enough, np.sqrt(mean_squares), np.nan)


def joint_weights() -> NDArray[np.float64]:
    """1 a joint, but the five points of the face lie together and count as one between them."""
    return np.array([1 / len(FACE_JOINTS) if name in FACE_JOINTS else 1 for name in JOINT_NAMES])


def view_distances(first: list[Descriptor], second: list[Descriptor]) -> Distances:
    """The straight line between the two directions (0 to 2), with the change in size added."""
    first_views = np.array([descriptor.view for descriptor in first])
    second_views = np.array([descriptor.view for descriptor in second])
    between_directions = np.linalg.norm(first_views[:, None] - second_views[None], axis=-1)
    first_doublings = np.log2([descriptor.pixels_per_metre for descriptor in first])
    second_doublings = np.log2([descriptor.pixels_per_metre for descriptor in second])
    between_sizes = WEIGHT_OF_SIZE_DOUBLING * (first_doublings[:, None] - second_doublings[None])
    return np.hypot(between_directions, between_sizes)
