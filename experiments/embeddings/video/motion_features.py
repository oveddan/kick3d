"""Turn the kicker's 2D joints over time into rows of numbers, one row for each film frame.

Two descriptions are made. `poses` says where every joint is in the picture, which depends on the
side he is seen from. `motions` keeps to six numbers that change little with the camera's side:
speeds and distances measured from his own hips in his own size, an angle, and a height. The
camera's turning drops out of both, because everything is measured from the hips.

Which leg kicks is not asked, because left and right are sometimes exchanged by the pose model: the
faster ankle, the more bent knee and the higher ankle are taken, whichever side they are on.
"""
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

from alignment import Sequence
from descriptors import JOINT_NAMES, JOINT_NUMBER, body_scale
from follow_kicker import Track

SMOOTHING_SECONDS = 0.025       # chosen by hand: half the time between two samples
LIMB_JOINTS = [JOINT_NUMBER[f"{side}_{part}"] for side in ("left", "right")
               for part in ("elbow", "wrist", "knee", "ankle")]

JointsInTime = NDArray[np.float64]  # shape (frames, joints, 2): right and up from the hips, metres
OneNumber = NDArray[np.float64]     # shape (frames,)


def motions(track: Track, frames_per_second: float) -> Sequence:
    """Six numbers a frame, each brought to the same spread over the shot so that all count alike.

    speed of the limbs      mean over elbows, wrists, knees, ankles: how busy he is
    speed of the ankle      of the faster one: the leg that swings
    bend of the knee        angle of the more bent one: folded before the strike, straight after
    change of the bend      how fast that angle opens or closes: sharpest just before contact
    gap between the ankles  wide in the last step and in the follow-through
    height of the ankle     of the higher one above the hips: tells an overhead kick's course
    """
    joints = joints_from_hips(track, frames_per_second)
    speeds = np.linalg.norm(np.gradient(joints, axis=0), axis=2) * frames_per_second
    ankles = joints[:, [JOINT_NUMBER["left_ankle"], JOINT_NUMBER["right_ankle"]]]
    knee_angle = np.minimum(angle_of_knee(joints, "left"), angle_of_knee(joints, "right"))
    columns = [
        speeds[:, LIMB_JOINTS].mean(axis=1),
        speeds[:, [JOINT_NUMBER["left_ankle"], JOINT_NUMBER["right_ankle"]]].max(axis=1),
        knee_angle,
        np.gradient(knee_angle) * frames_per_second,
        np.linalg.norm(ankles[:, 0] - ankles[:, 1], axis=1),
        ankles[:, :, 1].max(axis=1),
    ]
    return np.column_stack([with_equal_spread(column) for column in columns])


def poses(track: Track, frames_per_second: float) -> Sequence:
    """The place of every joint: 34 numbers a frame, first right and then up for each joint."""
    joints = joints_from_hips(track, frames_per_second)
    return joints.reshape(len(joints), -1)


def poses_mirrored(track: Track, frames_per_second: float) -> Sequence:
    """The same as seen from the opposite side: right and left of the picture are exchanged."""
    joints = joints_from_hips(track, frames_per_second) * [-1, 1]
    return joints.reshape(len(joints), -1)


# ---- steps
def joints_from_hips(track: Track, frames_per_second: float) -> JointsInTime:
    """His joints from the middle of the hips, in metres of his own size, at every film frame.

    Between two samples a joint is placed on the straight line. One size, the middle one, is used
    for the shot. A joint that is never known stays at the hips, so it never moves.
    """
    joints = np.array([track[frame] for frame in sorted(track)])
    pixels_per_metre = np.nanmedian([body_scale(sample) for sample in joints])
    every_frame = np.arange(min(track), max(track) + 1)
    filled = np.zeros((len(every_frame), len(JOINT_NAMES), 2))
    for joint_number in range(len(JOINT_NAMES)):
        for axis in range(2):
            filled[:, joint_number, axis] = fill_gaps(
                np.array(sorted(track)), joints[:, joint_number, axis], every_frame)
    hips = filled[:, [JOINT_NUMBER["left_hip"], JOINT_NUMBER["right_hip"]]].mean(axis=1)
    is_ever_known = np.isfinite(joints).any(axis=(0, 2))
    from_hips = np.where(is_ever_known[:, None], filled - hips[:, None], 0.0)
    smooth = gaussian_filter1d(from_hips, SMOOTHING_SECONDS * frames_per_second, axis=0,
                               mode="nearest")
    return smooth * [1, -1] / pixels_per_metre      # rows count down; up is positive here


def fill_gaps(frames: NDArray[np.int64], values: OneNumber,
              wanted_frames: NDArray[np.int64]) -> OneNumber:
    """The values at the wanted frames, on straight lines between known ones; 0 if none is."""
    is_known = np.isfinite(values)
    if not is_known.any():
        return np.zeros(len(wanted_frames))
    return np.interp(wanted_frames, frames[is_known], values[is_known])


def angle_of_knee(joints: JointsInTime, side: str) -> OneNumber:
    """The angle between thigh and shin in the picture, radians: 3.14 for a straight leg."""
    knee = joints[:, JOINT_NUMBER[f"{side}_knee"]]
    thigh = joints[:, JOINT_NUMBER[f"{side}_hip"]] - knee
    shin = joints[:, JOINT_NUMBER[f"{side}_ankle"]] - knee
    across = thigh[:, 0] * shin[:, 1] - thigh[:, 1] * shin[:, 0]
    return np.abs(np.arctan2(across, (thigh * shin).sum(axis=1)))


def with_equal_spread(column: OneNumber) -> OneNumber:
    """The column less its mean, divided by its standard deviation; zeros if it never changes."""
    spread = column.std()
    return (column - column.mean()) / spread if spread > 0 else np.zeros_like(column)
