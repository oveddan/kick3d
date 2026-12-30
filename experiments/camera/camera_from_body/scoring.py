"""Compare a camera solved from the body with the one the pitch lines gave, on one held-out view.

All misses are in % of the player's height as drawn in the picture concerned (1.8 m there). The
pitch-line camera is called "true" here; it has errors of its own, which `true_camera_timing` shows:
the same body is drawn through it, with the best timing, and compared with the 2D joints.
"""
import itertools
from dataclasses import dataclass

import numpy as np
from body_camera import EYES_AND_EARS, LEAST_SURENESS, NAMINGS, BodyCamera, Misses, carry
from numpy.typing import NDArray
from stored import (BALL, PICTURE_SIZE, PLAYER_HEIGHT, POINT_COUNT, Camera, Look, Motion, Pixels,
                    Points3D, PointsInTime, Sureness)

# Points of the pitch near the goal, metres (x into the pitch, y along the goal line, z up).
POST = 3.66                 # a goal post from the middle of the goal
BAR = 2.44                  # height of the bar
GOAL_AREA = (5.5, 9.16)     # depth, and half its width
PENALTY_AREA = (16.5, 20.16)
PENALTY_SPOT = 11.0
CORNER = 34.0
PITCH_POINTS = np.array(
    [(0, side * POST, height) for side in (-1, 1) for height in (0, BAR)]
    + [(depth, side * half_width, 0) for side in (-1, 1)
       for area_depth, half_width in (GOAL_AREA, PENALTY_AREA) for depth in (0, area_depth)]
    + [(0, side * CORNER, 0) for side in (-1, 1)] + [(PENALTY_SPOT, 0, 0)], float)

LOST = 100.0                # % of his height; a miss counts at most this much, also when not drawn
CAPPED_MISS = 15.0          # % of his height; when timing is searched, one joint costs at most this
TRUE_SPEEDS = np.array([1.13, 1.06, 1.0, 0.95, 0.9, 0.5, 0.42, 0.36, 0.33, 0.28, 0.2, 0.12])
TRUE_SHIFTS = np.arange(-2, 2.1, 0.25)      # pictures
MOST_TRUE_MISS = 15.0       # %; if the body misses by more in the true camera, that is no truth

Flags = NDArray[np.bool_]
Heights = NDArray[np.float64]           # (pictures,), pixels that 1.8 m takes at his place


@dataclass
class Timing:
    """When a view shows what: replay speed, shift in pictures, and how its sides are named."""
    speed: float
    shift: float
    naming: str


@dataclass
class CameraErrors:
    """The solved camera against the true one, in the contact picture."""
    position_metres: float
    direction_degrees: float            # between the two directions from him to the camera
    zoom_percent: float                 # focal length, signed
    distance_ratio: float               # solved / true distance from him


def body_in_view(motion: Motion, look: Look, timing: Timing) -> PointsInTime:
    """The 3D points at the moment of each picture of a view."""
    seconds = (look.clock - timing.shift) * timing.speed / look.frame_rate
    return motion.at(seconds)


def timing_of(solved: BodyCamera) -> Timing:
    """The timing the body fit found."""
    return Timing(solved.speed, solved.shift, solved.naming)


def heights_in_pixels(look: Look, middle: Points3D) -> Heights:
    """How tall 1.8 m is drawn at his place, for each picture, by the true cameras."""
    return np.array([PLAYER_HEIGHT * camera.pixels_per_metre(middle)
                     for camera in look.true_cameras])


def draw_true(look: Look, points: PointsInTime) -> Pixels:
    """Each picture's points through that picture's true camera."""
    return np.stack([camera.project(seen) for camera, seen in zip(look.true_cameras, points)])


def draw_solved(solved: BodyCamera, look: Look, points: PointsInTime) -> Pixels:
    """Each picture's points through the solved contact camera, then carried into that picture by
    the background's motion. This needs no zoom for the other pictures."""
    return carry(solved.camera.project(points), look.background)


def usable(sureness: Sureness, body: PointsInTime) -> Flags:
    """Which joints and toes (not the ball) can be compared: seen surely and with a 3D place."""
    good = (sureness >= LEAST_SURENESS) & ~np.isnan(body[..., 0])
    good[:, EYES_AND_EARS] = False
    good[:, BALL] = False
    return good


def joint_misses(drawn: Pixels, body: PointsInTime, look: Look, naming: str,
                 heights: Heights) -> Misses:
    """The drawn body against the 2D joints, %; nan where they cannot be compared."""
    order = NAMINGS[naming]
    misses = 100 * np.linalg.norm(drawn - look.pixels[:, order], axis=-1) / heights[:, None]
    misses = np.minimum(np.nan_to_num(misses, nan=LOST), LOST)
    return np.where(usable(look.sureness[:, order], body), misses, np.nan)


def true_joint_misses(motion: Motion, look: Look, timing: Timing, heights: Heights) -> Misses:
    """The body through the true cameras against the 2D joints, %."""
    body = body_in_view(motion, look, timing)
    return joint_misses(draw_true(look, body), body, look, timing.naming, heights)


def true_camera_timing(motion: Motion, look: Look, heights: Heights) -> Timing:
    """The timing with which the body fits best through the true cameras."""
    choices = [Timing(speed, shift, naming) for speed, shift, naming
               in itertools.product(TRUE_SPEEDS, TRUE_SHIFTS, NAMINGS)]
    costs = []
    for timing in choices:
        misses = true_joint_misses(motion, look, timing, heights)
        found = ~np.isnan(misses)
        enough = found.sum() >= POINT_COUNT / 2
        costs.append(np.minimum(misses[found], CAPPED_MISS).mean() if enough else np.inf)
    return choices[int(np.argmin(costs))]


def camera_errors(solved: Camera, true: Camera, middle: Points3D) -> CameraErrors:
    """Place, direction, zoom and distance of the solved camera against the true one."""
    to_solved = solved.position - middle
    to_true = true.position - middle
    distance = np.linalg.norm(to_solved)
    true_distance = np.linalg.norm(to_true)
    cosine = to_solved @ to_true / (distance * true_distance)
    return CameraErrors(float(np.linalg.norm(solved.position - true.position)),
                        float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
                        100 * (solved.focal / true.focal - 1), float(distance / true_distance))


def points_in_picture(pixels: Pixels) -> Flags:
    """Which points land inside the picture."""
    with np.errstate(invalid="ignore"):
        return ((pixels > 0) & (pixels < PICTURE_SIZE)).all(axis=-1)


def pitch_misses(solved: BodyCamera, look: Look, heights: Heights) -> NDArray[np.float64]:
    """How far the solved camera puts the pitch points that the true cameras show, %, all pictures
    together; empty if no such point is in any picture."""
    points = np.broadcast_to(PITCH_POINTS, (len(look.offsets), *PITCH_POINTS.shape))
    true_pixels = draw_true(look, points)
    apart = np.linalg.norm(draw_solved(solved, look, points) - true_pixels, axis=-1)
    misses = np.nan_to_num(100 * apart / heights[:, None], nan=LOST)
    return np.minimum(misses, LOST)[points_in_picture(true_pixels)]


def ball_misses(drawn: Pixels, look: Look, heights: Heights) -> NDArray[np.float64]:
    """The drawn ball of the other views against where this view shows it, %."""
    seen = (look.sureness[:, BALL] > 0) & ~np.isnan(drawn[:, BALL, 0])
    apart = np.linalg.norm(drawn[:, BALL] - look.pixels[:, BALL], axis=-1)
    return np.minimum(100 * apart[seen] / heights[seen], LOST)


def middle_of(misses: NDArray[np.float64]) -> float | None:
    """The middle miss, leaving out nan; None if there is none."""
    known = misses[~np.isnan(misses)]
    return float(np.median(known)) if len(known) else None

