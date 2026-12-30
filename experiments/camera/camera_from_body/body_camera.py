"""Solve a shot's camera from the kicker's 3D body, made from other views, and his 2D joints in it.

The body is the calibration object. Every picture of the shot is first carried back into its contact
picture by the background's motion, so that one still camera must see the whole movement.

Camera model: a pinhole with its centre in the middle of the picture, no lens bend, one zoom, nearly
level. It is held as numbers that hardly trade against each other (`VIEW_NAMES`), because place and
zoom do: a 1.8 m body far away looks almost the same from twice as far with twice the zoom.
    1. search   every direction round him, both ways of naming arms and legs, a few replay speeds:
                without perspective, the size and place in the picture then follow directly
    2. refine   the best of these with perspective, all numbers free, large misses counting less

A mirrored answer: the camera's axes are built right-handed, so the camera itself cannot be
mirrored. What can happen is a view from the far side with left and right exchanged. Both are
searched, and `rival` says how much worse the best answer from another direction fits.
Behind the camera: the camera is placed at a distance from him and faces him, so he cannot be.
"""
import itertools
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, least_squares
from stored import (BALL, PICTURE_CENTRE, PLAYER_HEIGHT, POINT_COUNT, Camera, Homographies, Look,
                    Matrix3, Motion, Pixels, Points3D, PointsInPictures, PointsInTime, Sureness)

# What the refinement changes, in this order. Angles in radians, distance in metres (its logarithm),
# the body's middle in pixels of the contact picture, scale in pixels per metre at him (logarithm),
# speed as real time to video time (logarithm: a replay at half speed is log 0.5), shift as pictures
# by which the contact frame is too early.
VIEW_NAMES = ("azimuth", "height angle", "log distance", "middle x", "middle y", "roll",
              "log scale", "log speed", "shift")
AZIMUTH = 0
HEIGHT_ANGLE = 1
LOG_DISTANCE = 2
ROLL = 5
LOG_SCALE = 6
LOG_SPEED = 7
SHIFT = 8
SMALLEST = np.array([-20, np.radians(-10), np.log(3), -4000, -4000, np.radians(-8), np.log(3),
                     np.log(0.08), -4])
LARGEST = np.array([20, np.radians(75), np.log(220), 6000, 5000, np.radians(8), np.log(5000),
                    np.log(1.3), 4])
# A usual change of each number, for the solver's steps.
STEP_SIZES = np.array([0.1, 0.1, 0.3, 20, 20, 0.02, 0.1, 0.1, 0.5])

# What is known before looking. Contact frames of two views are mostly within one picture.
# Broadcast cameras are level; the solved ones stand 20 to 133 m from the kicker, the middle one
# about 68 m, and two in three within a factor 1.8 of that.
USUAL_ROLL = np.radians(1.5)
USUAL_DISTANCE = 68.0
DISTANCE_SPREAD = np.log(1.8)
USUAL_SHIFT = 1.0

LEAST_SURENESS = 0.3        # a joint the 2D model gives less than this is not used
EYES_AND_EARS = slice(1, 5)     # they add nothing the nose does not
FEWEST_POINTS = 8           # points needed at the least, of all pictures together
MISS_SCALE = 0.03           # share of his height; misses well above this count less and less
LARGEST_MISS = 0.15         # share of his height; in the search a miss counts at most this much

SEARCH_AZIMUTHS = np.radians(np.arange(0, 360, 15))
SEARCH_HEIGHTS = np.radians([2, 10, 22, 40])
SEARCH_SPEEDS = (1.0, 0.5, 0.33, 0.2)
STARTS_REFINED = 6          # answers of the search that are refined, each from another direction
OTHER_DIRECTION = np.radians(25)    # further apart than this, two answers are different views

# Which stored point is taken for which body point, for each way of naming the sides.
AS_NAMED = np.arange(POINT_COUNT)
ARMS_EXCHANGED = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, *range(11, POINT_COUNT)])
LEGS_EXCHANGED = np.array([*range(11), 12, 11, 14, 13, 16, 15, 18, 17, BALL])
NAMINGS = {"as named": AS_NAMED, "arms exchanged": ARMS_EXCHANGED, "legs exchanged": LEGS_EXCHANGED,
           "both exchanged": ARMS_EXCHANGED[LEGS_EXCHANGED]}

ViewNumbers = NDArray[np.float64]       # (9,), in the order of VIEW_NAMES
Misses = NDArray[np.float64]            # (pictures, POINT_COUNT), share of his height


@dataclass
class Matches:
    """What is matched: 3D points at the pictures' moments, and where the pictures show them."""
    motion: Motion
    seconds: NDArray[np.float64]        # for each picture, video time from contact
    picture_time: float                 # seconds from one picture to the next
    pixels: PointsInPictures            # carried into the contact picture; nan replaced by 0
    weights: Sureness                   # 0 where a point is not used
    middle: Points3D                    # the body's middle at contact

    def body_at(self, speed: float, shift_seconds: float) -> PointsInTime:
        """The 3D points at each picture's moment, for a replay with this speed and shift."""
        return self.motion.at((self.seconds - shift_seconds) * speed)

    def body_for(self, numbers: "ViewNumbers") -> PointsInTime:
        """The 3D points at each picture's moment, with the timing in the numbers of a view."""
        return self.body_at(np.exp(numbers[LOG_SPEED]), numbers[SHIFT] * self.picture_time)

    def renamed(self, naming: str) -> "Matches":
        """The same matches with left and right of the 2D points named another way."""
        order = NAMINGS[naming]
        return replace(self, pixels=self.pixels[:, order], weights=self.weights[:, order])


@dataclass
class BodyCamera:
    """A camera solved from the body, for the contact picture, and how well it fits."""
    camera: Camera
    naming: str                         # a key of NAMINGS
    speed: float                        # real time to video time; 1 is live speed
    shift: float                        # pictures by which the contact frame is too early
    distance: float                     # metres from the body
    miss: float                         # middle miss of the points used, % of his height
    cost: float
    rival: float                        # cost of the best other direction / cost; large is sure


def solve_camera_from_body(motion: Motion, look: Look, use_ball: bool = False,
                           shift: float = 0.0) -> BodyCamera | None:
    """The camera of `look`'s contact picture from a body made by other views; None if too little
    is seen. shift: pictures by which the contact frame is moved before the fit."""
    matches = match_points(motion, look, use_ball, shift)
    starts = search_directions(matches)
    if not starts:
        return None
    fits = [(refine(matches.renamed(naming), start), naming) for start, naming in starts]
    fits.sort(key=cost_of_fit)
    best, naming = fits[0]
    return describe(best, naming, matches.renamed(naming), rival_cost(fits))


def cost_of_fit(fit: tuple[OptimizeResult, str]) -> float:
    """What the refinement could not explain."""
    return fit[0].cost


# ---------------------------------------------------------------- what is matched

def match_points(motion: Motion, look: Look, use_ball: bool, shift: float) -> Matches:
    """Every usable 2D point of the shot in the contact picture's pixels, with its moment."""
    weights = np.where(look.sureness >= LEAST_SURENESS, look.sureness, 0)
    weights[:, EYES_AND_EARS] = 0
    if not use_ball:
        weights[:, BALL] = 0
    pixels = carry(np.nan_to_num(look.pixels), np.linalg.inv(look.background))
    seconds = (look.clock - shift) / look.frame_rate
    return Matches(motion, seconds, 1 / look.frame_rate, pixels, weights, motion.middle())


def carry(pixels: PointsInPictures, homographies: Homographies) -> PointsInPictures:
    """Points of each picture moved by that picture's homography."""
    ones = np.ones(pixels.shape[:-1] + (1,))
    moved = np.einsum("pij,pnj->pni", homographies, np.concatenate([pixels, ones], axis=-1))
    return moved[..., :2] / moved[..., 2:]


# ---------------------------------------------------------------- search, without perspective

def search_directions(matches: Matches) -> list[tuple[ViewNumbers, str]]:
    """The most promising views to refine: numbers of the view and naming, best first."""
    speeds = SEARCH_SPEEDS if len(matches.seconds) > 1 else (1.0,)
    found = []
    for speed, naming in itertools.product(speeds, NAMINGS):
        renamed = matches.renamed(naming)
        body = renamed.body_at(speed, 0.0)
        weights = np.where(np.isnan(body[..., 0]), 0, renamed.weights)
        if (weights > 0).sum() < FEWEST_POINTS:
            continue
        for azimuth, height in itertools.product(SEARCH_AZIMUTHS, SEARCH_HEIGHTS):
            cost, numbers = flat_fit(body, renamed.pixels, weights, matches.middle, azimuth, height)
            numbers[LOG_SPEED] = np.log(speed)
            found.append((cost, numbers, naming))
    found.sort(key=first_of)
    return different_directions(found)


def different_directions(found: list[tuple[float, ViewNumbers, str]],
                         ) -> list[tuple[ViewNumbers, str]]:
    """The first rows of the sorted search that look from clearly different directions."""
    chosen: list[tuple[ViewNumbers, str]] = []
    for _, numbers, naming in found:
        if all(angle_between(numbers, other) > OTHER_DIRECTION for other, _ in chosen):
            chosen.append((numbers, naming))
        if len(chosen) == STARTS_REFINED:
            break
    return chosen


def angle_between(numbers: ViewNumbers, other: ViewNumbers) -> float:
    """The angle, radians, between the directions from which two views look at him."""
    ahead = axes_facing_him(numbers[AZIMUTH], numbers[HEIGHT_ANGLE])[2]
    other_ahead = axes_facing_him(other[AZIMUTH], other[HEIGHT_ANGLE])[2]
    return float(np.arccos(np.clip(ahead @ other_ahead, -1, 1)))


def first_of(row: tuple[float, ViewNumbers, str]) -> float:
    """The cost of a row of the search."""
    return row[0]


def flat_fit(body: PointsInTime, pixels: PointsInPictures, weights: Sureness, middle: Points3D,
             azimuth: float, height: float) -> tuple[float, ViewNumbers]:
    """The body drawn without perspective from one direction, at the best size and place."""
    across, down, _ = axes_facing_him(azimuth, height)
    from_middle = np.nan_to_num(body - middle)
    drawn = np.stack([from_middle @ across, from_middle @ down], axis=-1)
    share = (weights / weights.sum())[..., None]
    drawn_middle = (share * drawn).sum((0, 1))
    seen_middle = (share * pixels).sum((0, 1))
    drawn_spread = (share * (drawn - drawn_middle) ** 2).sum()
    agreement = (share * (drawn - drawn_middle) * (pixels - seen_middle)).sum()
    scale = max(agreement / drawn_spread, np.exp(SMALLEST[LOG_SCALE]) * 1.1)
    place = seen_middle - scale * drawn_middle          # where the body's middle is drawn
    misses = np.linalg.norm(scale * drawn + place - pixels, axis=-1) / (scale * PLAYER_HEIGHT)
    cost = (share[..., 0] * np.minimum(misses, LARGEST_MISS) ** 2).sum()
    numbers = np.array([azimuth, height, np.log(USUAL_DISTANCE), *place, 0, np.log(scale), 0, 0])
    return float(cost), numbers


# ---------------------------------------------------------------- refine, with perspective

def refine(matches: Matches, start: ViewNumbers) -> OptimizeResult:
    """The view near `start` with the smallest misses; `x` of the result holds its numbers."""
    def misses_and_priors(numbers: ViewNumbers) -> NDArray[np.float64]:
        """All misses in units of MISS_SCALE, then how unusual roll, distance and shift are."""
        misses = weighted_misses(matches, numbers) / MISS_SCALE
        roll = numbers[ROLL] / USUAL_ROLL
        distance = (numbers[LOG_DISTANCE] - np.log(USUAL_DISTANCE)) / DISTANCE_SPREAD
        return np.append(misses.ravel(), [roll, distance, numbers[SHIFT] / USUAL_SHIFT])

    inside = np.clip(start, SMALLEST + 1e-6, LARGEST - 1e-6)
    return least_squares(misses_and_priors, inside, bounds=(SMALLEST, LARGEST), x_scale=STEP_SIZES,
                         loss="soft_l1", max_nfev=40)


def weighted_misses(matches: Matches, numbers: ViewNumbers) -> PointsInPictures:
    """How far each point is drawn from where it is seen, share of his height, times its weight."""
    camera = camera_of(numbers, matches.middle)
    drawn = camera.project(matches.body_for(numbers))
    tall = PLAYER_HEIGHT * np.exp(numbers[LOG_SCALE])
    misses = (drawn - matches.pixels) / tall * np.sqrt(matches.weights)[..., None]
    return np.nan_to_num(misses)            # a point without a 3D place has no miss


def camera_of(numbers: ViewNumbers, middle: Points3D) -> Camera:
    """The camera described by the numbers of a view, looking at a body with this middle."""
    azimuth, height, log_distance, middle_x, middle_y, roll, log_scale = numbers[:LOG_SPEED]
    distance = np.exp(log_distance)
    focal = np.exp(log_scale) * distance
    facing_him = np.stack(axes_facing_him(azimuth, height))
    offset = (np.array([middle_x, middle_y]) - PICTURE_CENTRE) / focal
    rotation = turn_from_centre(offset, roll) @ facing_him
    return Camera(middle - distance * facing_him[2], rotation, focal)


def axes_facing_him(azimuth: float, height: float) -> tuple[Points3D, Points3D, Points3D]:
    """Right, down and forward, in world axes, of a level camera that faces him.

    azimuth, height: the direction from him to the camera, round the vertical and above level."""
    towards_camera = np.array([np.cos(height) * np.cos(azimuth), np.cos(height) * np.sin(azimuth),
                               np.sin(height)])
    forward = -towards_camera
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    return right, np.cross(forward, right), forward


def turn_from_centre(offset: Pixels, roll: float) -> Matrix3:
    """The turn that moves what is straight ahead to `offset` (in units of the focal length), after
    a roll about the line of sight."""
    ahead = np.array([*offset, 1.0]) / np.sqrt(1 + offset @ offset)
    right = np.cross([0.0, 1.0, 0.0], ahead)
    right /= np.linalg.norm(right)
    turn = np.stack([right, np.cross(ahead, right), ahead], axis=1)
    cosine, sine = np.cos(roll), np.sin(roll)
    return turn @ np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])


# ---------------------------------------------------------------- the answer

def rival_cost(fits: list[tuple[OptimizeResult, str]]) -> float:
    """How much worse the best answer from another direction fits: a ratio, infinite if none."""
    best = fits[0][0]
    for fit, _ in fits[1:]:
        if angle_between(best.x, fit.x) > OTHER_DIRECTION:
            return fit.cost / best.cost
    return float("inf")


def describe(fit: OptimizeResult, naming: str, matches: Matches, rival: float) -> BodyCamera:
    """The solved camera with its misses."""
    misses = np.linalg.norm(weighted_misses(matches, fit.x), axis=-1)
    body = matches.body_for(fit.x)
    used = (matches.weights > 0) & ~np.isnan(body[..., 0])
    unweighted = misses[used] / np.sqrt(matches.weights[used])
    return BodyCamera(camera=camera_of(fit.x, matches.middle), naming=naming,
                      speed=float(np.exp(fit.x[LOG_SPEED])), shift=float(fit.x[SHIFT]),
                      distance=float(np.exp(fit.x[LOG_DISTANCE])),
                      miss=100 * float(np.median(unweighted)), cost=float(fit.cost), rival=rival)

