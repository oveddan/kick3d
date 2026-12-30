"""What is drawn of a scene at a time, and where a camera sees it: the rules of the page.

The page's own copy is app/explorer/src/show/scene_model.ts (`bodyAtTime`, `ballAtTime` and the constants
over them) and app/explorer/src/show/camera_math.ts. Whoever changes one changes the other.
"""
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from fields import JOINT_NAMES

Points = NDArray[np.float64]  # shape (count, 3), metres in world axes; NaN where not known
Pixels = NDArray[np.float64]  # shape (count, 2), x then y, in the full picture

# Between two instants no further apart than this a player is drawn on a straight line: this many
# seconds, or this many of his own usual steps where those are longer.
LONGEST_GAP_SECONDS = 0.05
LONGEST_GAP_STEPS = 1.5
LONGEST_BALL_GAP = 0.06  # seconds; over a longer gap between two points no ball is drawn
TIME_SLACK = 1e-3  # seconds: allows for rounded times


class Moment(NamedTuple):
    """A time as the two instants it is drawn from; both the same where it is one instant."""

    before: int
    after: int
    share_after: float  # how far the time is on the way from `before` to `after`, 0 to 1


# ---- What is drawn at a time

def usual_step(times: list[float]) -> float:
    """A player's usual time between two instants, in seconds: the middle one."""
    steps = sorted(later - earlier for earlier, later in zip(times, times[1:]))
    return steps[len(steps) // 2] if steps else 0.0


def moment_of_player(times: list[float], time: float) -> Moment | None:
    """The instants a player is drawn from at a time, or None if he is not drawn then.

    Beside a gap, before his first and after his last instant, he stays for half a usual step.
    """
    step = usual_step(times)
    longest_gap = max(LONGEST_GAP_SECONDS, step * LONGEST_GAP_STEPS)
    moment = moment_between(times, time, longest_gap)
    if moment or not times:
        return moment
    nearest = min(range(len(times)), key=lambda instant: abs(times[instant] - time))
    if abs(times[nearest] - time) <= step / 2 + TIME_SLACK:
        return Moment(nearest, nearest, 0.0)
    return None


def moment_of_ball(times: list[float], time: float) -> Moment | None:
    """The points the ball is drawn from at a time, or None if it is not drawn then."""
    return moment_between(times, time, LONGEST_BALL_GAP)


def moment_between(times: list[float], time: float, longest_gap: float) -> Moment | None:
    """The instants on both sides of a time; None outside the times and in a longer gap."""
    after = int(np.searchsorted(times, time - TIME_SLACK))
    if after == len(times):
        return None
    if abs(times[after] - time) <= TIME_SLACK:
        return Moment(after, after, 0.0)
    if after == 0 or times[after] - times[after - 1] > longest_gap + TIME_SLACK:
        return None
    before = after - 1
    return Moment(before, after, (time - times[before]) / (times[after] - times[before]))


def places_at(places: NDArray[np.float64], moment: Moment) -> NDArray[np.float64]:
    """The places at a moment, on a straight line. places: one entry an instant."""
    before, after, share_after = moment
    if before == after:
        return places[after]
    return places[before] * (1 - share_after) + places[after] * share_after


def bodies_as_array(joints: list[list[list[float] | None]]) -> NDArray[np.float64]:
    """A player's `joints` as numbers, shape (instants, 17, 3); NaN where a joint is missing."""
    unknown = [np.nan] * 3
    bodies = [[unknown if joint is None else joint for joint in body] for body in joints]
    return np.array(bodies, float).reshape(-1, len(JOINT_NAMES), 3)


# ---- Where a camera sees it

def unpack_camera(numbers: list[float]) -> tuple[Points, NDArray[np.float64], float, float]:
    """(place, rotation 3 x 3 from world to camera, focal length in pixels, lens term k1)."""
    return np.array(numbers[:3]), np.reshape(numbers[3:12], (3, 3)), numbers[12], numbers[13]


def project(camera: list[float], places: Points, size: Pixels) -> Pixels:
    """Where places are in a picture: the formula of README.md, in full."""
    position, rotation, focal, lens_term = unpack_camera(camera)
    right_down_forward = (places - position) @ rotation.T
    slopes = right_down_forward[:, :2] / right_down_forward[:, 2:]
    bend = 1 + lens_term * (slopes ** 2).sum(1, keepdims=True)
    return focal * slopes * bend + size / 2


def is_in_picture(camera: list[float], places: Points, size: Pixels) -> NDArray[np.bool_]:
    """For each place, whether it is in front of the camera and inside its picture."""
    position, rotation, _, _ = unpack_camera(camera)
    is_in_front = (places - position) @ rotation[2] > 0
    pixels = project(camera, places, size)
    return is_in_front & ((pixels > 0) & (pixels < size)).all(axis=1)
