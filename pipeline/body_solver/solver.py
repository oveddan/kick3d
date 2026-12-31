"""Fits one jointed body (body.py) to the joints in the pictures of all views, over a whole clip.

    solved = solve(views, times, first_points, touches)

views: evidence.ViewEvidence. times: the instants wanted, seconds, evenly spaced. first_points:
(instants, 19, 3), a first 3D body to start from; nan where not known. touches: where and when he played
the ball, ball_touch.Touch, if that is known.

What is made small, added up over the clip:
  pictures    how far each joint of the body is from where the pose model saw it, in metres at the
              player, weighed by the model's confidence and the camera's score, with a heavy tail: a
              joint far off hardly pulls
  continuity  changes of speed of the turnings, of the middle of the hips and of the give. Not of
              where a foot is: a kicking foot is fast because hip and knee turn, and stays so
  ball        only where he played it with a foot that one view alone saw: that foot is at the ball
              then (ball_touch.py). Never said to be measured
  limits      knees, elbows, feet and the twist of thighs and upper arms outside what a body can do,
              and feet under the grass
Left and right: in every picture the arms (with the face) and the legs each keep the pose model's
names or have them exchanged, whichever lies nearer to the one body. As the first body may itself
be broken or have them exchanged, the fit is started several ways (`starts`) and the cheapest is
kept.
Time: the clock of each view but the first may move by a picture or so (`USUAL_LATENESS`). At 17 m/s
one picture is 34 cm.

The numbers below were set from what bodies and pose models do, before any clip was measured, but
for those marked "changed". Two other ways were measured on all runs and dropped: no continuity at
all (left-out views and hand-steered scenes much further off), and ten times looser for the kicking
leg within 0.1 s of contact (no nearer to either; feet up to 7 m/s faster than in the scenes).
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import LinAlgError, solveh_banded
from scipy.spatial.transform import Rotation

import body
from ball_touch import FootAtBall, Sights, Touch, foot_at_ball
from body import Pose
from evidence import (MIRRORED_ARMS, MIRRORED_LEGS, PLACES_APART, POINT_COUNT, ViewEvidence,
                      body_at, fill_over_time)

Numbers = NDArray[np.float64]
Mask = NDArray[np.bool_]

# The pictures -------------------------------------------------------------------------------------
USUAL_MISS = 0.03               # metres: how far a good view is off a joint
MISS_IN_PIXELS = 1.5            # and at least this many pixels
# hips, shoulders, face and toe tips are less sharply placed than knees and ankles
VAGUER = np.array([2, 2, 2, 2, 2, 1.3, 1.3, 1, 1, 1, 1, 1.5, 1.5, 1, 1, 1, 1, 1.5, 1.5])
TAIL = 2.0                      # usual misses: from here on a joint pulls less the further off it is
NAMES_COST = 2.0                # what it takes to go against the pose model's left and right
TRUSTED_MISS, LEAST_TRUST = 0.03, 0.2       # as TRUSTED and LEAST_TRUST in live/sequence.py

# Continuity: usual change of speed. Turnings in radians a second squared, places in metres --------
USUAL_CHANGE = np.concatenate([
    np.full(3, 25.0),                                       # middle of the hips
    np.repeat([100.0, 100, 150, 200, 200, 200, 200], 3),    # in the order of body.TURNS
    [300.0, 300, 300, 200, 300, 200, 300, 300],             # in the order of body.ANGLES
    np.full(body.GIVE, 15.0)])

# The clocks of the views --------------------------------------------------------------------------
USUAL_LATENESS = 0.5            # pictures: how far the clock of a view may be off
MOST_LATENESS = 1.5             # pictures

# A first body to start from -----------------------------------------------------------------------
LIMB_OFF = 0.20                 # of its length: a limb further off than this has a wrong end

EVENED = 7                      # instants, odd

# Limits, radians ----------------------------------------------------------------------------------
KNEE_RANGE = np.radians([0, 150])
ELBOW_RANGE = np.radians([0, 150])
FOOT_DOWN_RANGE = np.radians([-25, 75])     # from ankle to toe tip, against square to the shin
# Changed from 30 degrees and a spread of 15 after the toes of Pulisic and Bellingham came out 3 to 5
# cm further from the hand-steered scenes: with a bent knee the shin turns too, not only the foot.
FOOT_ASIDE_RANGE = np.radians([-50, 50])
HIP_TWIST, SHOULDER_TWIST = np.radians(45), np.radians(100)
SOFTNESS = np.radians(5)                    # outside a limit by this counts as one usual miss
LOWEST = {body.ANKLES: 0.03, body.TOES: 0.0}        # metres above the grass
GRASS_SOFTNESS = 0.03                       # metres
# where a joint is when nothing says otherwise, and how loosely: usual angle, spread
AT_REST_FOOT = (body.USUAL_FOOT_DOWN, np.radians(30))
AT_REST_ASIDE = (0.0, np.radians(30))
SPINE_SPREAD, NECK_SPREAD = np.radians(30), np.radians(35)
TWIST_SPREAD = np.radians([30, 30, 70, 70])         # left and right hip, left and right shoulder
GIVE_SPREAD = 0.03                          # metres

# The ball -----------------------------------------------------------------------------------------
BALL_TO_FOOT = 0.15             # metres from the ball's centre to the middle of the foot, half a boot and a ball
OUT_OF_REACH = 0.10             # metres: a foot that stays further off than this, and than twice what the place
#                                 may be off (the root of both squared), did not play it. First set for one cross
#                                 that 0.10 alone turned away, then tried on the feet that two or more views measure
#                                 at a kick: 0.10 alone would turn away 32 of 68 of the feet that played the ball,
#                                 this 12. The other foot was never nearer than 0.27 m
KNOWN_WELL = 0.10               # metres: a place that may be off by more only says which foot it was. Tried on two
#                                 passes that several views measure, with all but one hidden: such a place brought
#                                 the foot no nearer. A better known one brought it up to 0.42 m nearer in one pass.
#                                 In the other, where the one view had it within 0.06 m, it put it up to 0.055 m off
MOVED = 0.02                    # metres: from here on a joint is where it is because of the ball

# Solving ------------------------------------------------------------------------------------------
ROUNDS_TO_CHOOSE, ROUNDS_TO_FINISH = 6, 25
SETTLED = 1e-4                  # part of the cost: a smaller gain ends the fit
FIRST_DAMPING, LEAST_DAMPING, MOST_DAMPING = 1e-2, 1e-6, 1e6
BLOCKS_APART = 2                # instants that one term of continuity reaches

# Measured or not ----------------------------------------------------------------------------------
AGREES = 0.10                   # metres: a view nearer than this to the body's joint has seen it
PICTURE_NEAR = 1.55             # instants: the picture may be this far off
VIEWS_TO_MEASURE = 2            # from different places


@dataclass
class Pictures:
    """The pictures of all views in one table, a row a picture."""

    view: NDArray[np.int64]     # (pictures,), place in the list of views
    place: Numbers              # (pictures,), when it was taken, in instants from the first
    cameras: list               # evidence.Cameras of each view, in the same order
    pixels: Numbers             # (pictures, 19, 2)
    confidence: Numbers         # (pictures, 19)
    score: Numbers              # (pictures,), of the camera
    scale: Numbers              # (pictures,), pixels a metre at the player


@dataclass
class Moments:
    """Between which instants the pictures lie, for given clocks of the views."""

    earlier: NDArray[np.int64]  # (pictures,), the instant before
    part: Numbers               # (pictures,), of the way to the next instant, 0 to 1
    inside: Mask                # (pictures,), whether it is in the window at all


def moments_of(pictures: Pictures, lateness: Numbers, count: int) -> Moments:
    """lateness: (views,), instants to add to the clock of each view. count: instants."""
    wanted = pictures.place + lateness[pictures.view]
    place = np.clip(wanted, 0, count - 1)
    earlier = np.minimum(place.astype(int), count - 2)
    return Moments(earlier, place - earlier, place == wanted)


@dataclass
class Solved:
    """The one body over the clip, and what is known about it."""

    times: Numbers                      # (instants,)
    points: Numbers                     # (instants, 19, 3), metres
    pose: Pose
    lengths: Numbers                    # (9,), metres, see body.LENGTH_NAMES
    views_that_saw: NDArray[np.int64]   # (instants, 19): from how many places it was seen there
    measured: Mask                      # (instants, 19): seen from enough places. Else the body
    #                                     put it there
    from_ball: Mask                     # (instants, 19): where it is because the ball was there
    feet_at_ball: list[FootAtBall | None]       # of every touch, which foot played it; None: not known
    lateness: dict[int, float]          # by shot: pictures of real time added to its clock
    exchanged: dict[int, dict[str, list[int]]]  # by shot, then "arms" or "legs": offsets of the
    #                                     pictures whose left and right were exchanged
    pictures_used: dict[int, int]       # by shot
    trust: dict[int, float]             # by shot, 0.2 to 1
    start: str                          # which of the starts won
    cost: float
    cost_of_starts: dict[str, float]
    rounds: int
    seconds: float


@dataclass
class Problem:
    """Everything that stays the same during a fit."""

    pictures: Pictures
    first_lengths: Numbers
    step: float                         # seconds between instants
    count: int                          # instants
    trust: Numbers                      # (views,)
    shots: list[int]
    at_ball: list[tuple[int, int, Touch]]       # feet that the ball places: 0 left or 1 right, the
    #                                     instant, and the touch


# The pictures in one table ------------------------------------------------------------------------

def gather(views: list[ViewEvidence], times: Numbers, first_points: Numbers) -> Pictures:
    """The pictures of all views that lie within the window."""
    step, rows = times[1] - times[0], []
    middle = first_points[:, 5:17].mean(1)
    for number, view in enumerate(views):
        place = (view.times - times[0]) / step
        here = body_at(times, middle, view.times)
        rows.append((np.full(len(place), number), place, view.cameras, view.pixels,
                     view.confidence, np.full(len(place), view.score),
                     view.cameras.pixels_per_metre(here)))
    columns = list(zip(*rows))
    joined = [column if number == 2 else np.concatenate(column)
              for number, column in enumerate(columns)]
    joined[2] = list(joined[2])
    return Pictures(*joined)


def project(pictures: Pictures, points: Numbers, with_slope: bool = False):
    """Every picture's points in pixels; each view's cameras do their own rows."""
    found, first = [], 0
    for cameras in pictures.cameras:
        last = first + len(cameras.focal)
        found.append(cameras.project(points[first:last], with_slope))
        first = last
    if not with_slope:
        return np.concatenate(found)
    return tuple(np.concatenate(part) for part in zip(*found))


def between(moments: Moments, values: Numbers) -> Numbers:
    """Values by instant (instants, ...) at the times of the pictures, on straight lines."""
    part = moments.part.reshape(-1, *[1] * (values.ndim - 1))
    return values[moments.earlier] * (1 - part) + values[moments.earlier + 1] * part


def sharpness(problem: Problem) -> Numbers:
    """One over the usual miss of every joint in every picture, (pictures, 19), in 1/pixels, less
    where the model is unsure; 0 where a joint was not seen."""
    pictures = problem.pictures
    miss = np.hypot(USUAL_MISS * pictures.scale, MISS_IN_PIXELS)[:, None] * VAGUER
    certainty = pictures.confidence * (pictures.score * problem.trust[pictures.view])[:, None]
    return np.sqrt(np.minimum(certainty, 1)) / miss


def heavy_tail(squared: Numbers) -> Numbers:
    """What a squared miss costs (Cauchy): itself when small, hardly more when large."""
    return TAIL ** 2 * np.log1p(squared / TAIL ** 2)


# Left and right -----------------------------------------------------------------------------------

GROUPS = {"arms": (np.arange(0, 11), MIRRORED_ARMS),
          "legs": (np.arange(11, POINT_COUNT), MIRRORED_LEGS)}


def choose_names(problem: Problem, points: Numbers, moments: Moments,
                 ) -> tuple[NDArray[np.int64], dict[str, Mask]]:
    """For every picture and group, whether the names or their exchange lie nearer to the body.

    points: (instants, 19, 3). Returns the joint of the pose model to read for each point,
    (pictures, 19), and by group which pictures are exchanged.
    """
    pictures, weight = problem.pictures, sharpness(problem)
    in_picture = project(pictures, between(moments, points))
    order = np.tile(np.arange(POINT_COUNT), (len(pictures.view), 1))
    exchanged = {}
    for group, (members, mirrored) in GROUPS.items():
        costs = []
        for names in (np.arange(POINT_COUNT), mirrored):
            miss = np.linalg.norm(in_picture - pictures.pixels[:, names], axis=-1)
            costs.append(heavy_tail((miss * weight[:, names]) ** 2)[:, members].sum(1))
        exchanged[group] = costs[1] + NAMES_COST < costs[0]
        order[np.ix_(exchanged[group], members)] = mirrored[members]
    return order, exchanged


def mirrored_points(points: Numbers, arms: bool, legs: bool) -> Numbers:
    """The points with left and right of the arms and/or legs changed over."""
    if arms:
        points = points[:, MIRRORED_ARMS]
    return points[:, MIRRORED_LEGS] if legs else points


# The sums of least squares ------------------------------------------------------------------------

class Sums:
    """The normal equations: a band of blocks for the pose, and a border for what is the same at
    every instant, first the lengths, then the lateness of each view."""

    def __init__(self, count: int, view_count: int) -> None:
        size, lengths = body.COLUMNS, len(body.LENGTH_NAMES) + view_count
        self.blocks = np.zeros((BLOCKS_APART + 1, count, size, size))   # [apart, instant]
        self.pull = np.zeros((count, size))
        self.border = np.zeros((count, size, lengths))
        self.corner, self.corner_pull = np.zeros((lengths, lengths)), np.zeros(lengths)
        self.cost = 0.0

    def step(self, damping: float) -> tuple[Numbers, Numbers]:
        """The step (instants, COLUMNS) of the pose and that of the border."""
        count, size = self.pull.shape
        width = (BLOCKS_APART + 1) * size
        band = np.zeros((width, count * size))
        columns = np.arange(count * size).reshape(count, size)
        for apart in range(BLOCKS_APART + 1):
            for row, column in itertools.product(range(size), repeat=2):
                below = apart * size + row - column
                if below >= 0:
                    band[below, columns[:count - apart, column]] = (
                        self.blocks[apart, :count - apart, row, column])
        band[0] = band[0] * (1 + damping) + 1e-9
        right = np.concatenate([self.pull.reshape(-1, 1),
                                self.border.reshape(count * size, -1)], 1)
        answer = solveh_banded(band, right, lower=True, check_finite=False)
        alone, through = answer[:, 0], answer[:, 1:]
        border = self.border.reshape(count * size, -1)
        corner = self.corner * (1 + damping * np.eye(len(self.corner))) - border.T @ through
        whole = np.linalg.solve(corner, self.corner_pull - border.T @ alone)
        return (alone - through @ whole).reshape(count, size), whole


def add_pictures(sums: Sums, problem: Problem, order: NDArray[np.int64], points: Numbers,
                 by_pose: Numbers, by_length: Numbers, moments: Moments) -> None:
    """The misses in the pictures."""
    pictures = problem.pictures
    rows = np.arange(len(order))[:, None]
    weight = sharpness(problem)[rows, order]
    in_picture, slope = project(pictures, between(moments, points), True)
    miss = (pictures.pixels[rows, order] - in_picture) * weight[..., None]
    squared = (miss ** 2).sum(-1)
    sums.cost += heavy_tail(squared).sum()
    softened = 1 / np.sqrt(1 + squared / TAIL ** 2)
    miss = (miss * softened[..., None]).reshape(len(order), -1)
    slope = slope * (weight * softened)[..., None, None]
    flat = (len(order), 2 * POINT_COUNT, -1)
    near = [(slope @ by_pose[moments.earlier + later]).reshape(flat)
            * share[:, None, None]
            for later, share in ((0, 1 - moments.part), (1, moments.part))]
    of_length = (slope @ between(moments, by_length)).reshape(flat)
    # a later clock moves every point on by its speed; pictures outside the window stand still
    speed = (points[moments.earlier + 1] - points[moments.earlier]) * moments.inside[:, None, None]
    of_clock = np.zeros((*of_length.shape[:2], len(problem.shots)))
    of_clock[np.arange(len(order)), :, pictures.view] = (
        slope @ speed[..., None]).reshape(len(order), -1)
    of_whole = np.concatenate([of_length, of_clock], -1)
    for later, moves in enumerate(near):
        turned = moves.transpose(0, 2, 1)
        np.add.at(sums.blocks[0], moments.earlier + later, turned @ moves)
        np.add.at(sums.pull, moments.earlier + later, (turned @ miss[..., None])[..., 0])
        np.add.at(sums.border, moments.earlier + later, turned @ of_whole)
    np.add.at(sums.blocks[1], moments.earlier, near[1].transpose(0, 2, 1) @ near[0])
    turned = of_whole.transpose(0, 2, 1)
    sums.corner += (turned @ of_whole).sum(0)
    sums.corner_pull += (turned @ miss[..., None]).sum(0)[:, 0]


def cross_matrix(vectors: Numbers) -> Numbers:
    """Matrices (count, 3, 3) that take the cross product with vectors (count, 3)."""
    matrices = np.zeros((*vectors.shape[:-1], 3, 3))
    first, second, third = np.moveaxis(vectors, -1, 0)
    matrices[..., 0, 1], matrices[..., 0, 2], matrices[..., 1, 2] = -third, second, -first
    return matrices - np.swapaxes(matrices, -1, -2)


def slope_of_rotation_vector(vectors: Numbers) -> Numbers:
    """How the rotation vector of a turning changes when it is turned on a little,
    (count, 3, 3)."""
    angle = np.linalg.norm(vectors, axis=-1)[..., None, None]
    small = angle < 1e-4
    safe = np.where(small, 1.0, angle)
    factor = np.where(small, 1 / 12, 1 / safe ** 2
                      - (1 + np.cos(safe)) / (2 * safe * np.maximum(np.sin(safe), 1e-6)))
    cross = cross_matrix(vectors)
    return np.eye(3) - cross / 2 + factor * cross @ cross


def add_continuity(sums: Sums, problem: Problem, pose: Pose) -> None:
    """Changes of speed from one pair of instants to the next."""
    count = problem.count
    if count < 3:
        return
    sharp = 1 / (USUAL_CHANGE * problem.step ** 2)
    plain = np.concatenate([np.arange(body.TURN_COLUMNS.start),
                            np.arange(body.ANGLE_COLUMNS.start, body.COLUMNS)])
    values = np.concatenate([pose.root, pose.angles, pose.give], 1)
    change = (values[2:] - 2 * values[1:-1] + values[:-2]) * sharp[plain]
    sums.cost += (change ** 2).sum()
    shares = (1.0, -2.0, 1.0)
    pairs = [(one, other) for one in range(3) for other in range(one + 1)]
    for one, other in pairs:
        sums.blocks[one - other][other:other + count - 2, plain, plain] += (
            shares[one] * shares[other] * sharp[plain] ** 2)
    for later, share in enumerate(shares):
        sums.pull[later:later + count - 2, plain] -= share * sharp[plain] * change
    for number in range(len(body.TURNS)):
        first = body.TURN_COLUMNS.start + 3 * number
        columns, turns = slice(first, first + 3), pose.turns[:, number]
        between_two = turns[1:] @ turns[:-1].transpose(0, 2, 1)
        vectors = Rotation.from_matrix(between_two).as_rotvec()
        by_later = slope_of_rotation_vector(vectors)
        by_earlier = -slope_of_rotation_vector(-vectors)
        factor = sharp[first]
        change = (vectors[1:] - vectors[:-1]) * factor
        sums.cost += (change ** 2).sum()
        slopes = [slope * factor for slope in
                  (-by_earlier[:-1], by_earlier[1:] - by_later[:-1], by_later[1:])]
        for one, other in pairs:
            sums.blocks[one - other][other:other + count - 2, columns, columns] += (
                slopes[one].transpose(0, 2, 1) @ slopes[other])
        for later, slope in enumerate(slopes):
            sums.pull[later:later + count - 2, columns] -= (
                slope.transpose(0, 2, 1) @ change[..., None])[..., 0]


def outside(values: Numbers, least: float, most: float) -> Numbers:
    """How far values are outside a range; 0 inside it."""
    return np.minimum(values - least, 0) + np.maximum(values - most, 0)


def twist_of(turns: Numbers) -> tuple[Numbers, Numbers, Numbers]:
    """How far limbs are turned about their own length, for turnings (count, 3, 3).

    Returns the angle; how it changes when the limb is turned on, (count, 3); and how much it means,
    1 for a limb that hangs, 0 for one that points straight up, where twist cannot be told.
    """
    parts = Rotation.from_matrix(turns).as_quat()
    parts = parts * np.where(parts[:, 3:] < 0, -1, 1)
    across, along, up, whole = parts.T
    meaning = np.maximum(up ** 2 + whole ** 2, 1e-6)
    of_whole = -np.stack([across, along, up], 1) / 2
    of_up = np.stack([along, -across, whole], 1) / 2
    slope = 2 * (whole[:, None] * of_up - up[:, None] * of_whole) / meaning[:, None]
    return 2 * np.arctan2(up, whole), slope, np.sqrt(meaning)


def add_term(sums: Sums, columns, misses: Numbers, slopes: Numbers) -> None:
    """One miss an instant that depends on some columns of its pose. slopes: (instants,
    columns)."""
    sums.cost += (misses ** 2).sum()
    index = np.asarray(columns)
    sums.blocks[0][:, index[:, None], index] += slopes[:, :, None] * slopes[:, None]
    sums.pull[:, index] -= slopes * misses[:, None]


def add_limits(sums: Sums, problem: Problem, pose: Pose, points: Numbers, by_pose: Numbers,
               ) -> None:
    """What a body cannot do, and what it does when nothing says otherwise."""
    count = problem.count
    first_angle = body.ANGLE_COLUMNS.start
    ranges = [(body.KNEES, KNEE_RANGE), (body.ELBOWS, ELBOW_RANGE),
              (body.FEET_DOWN, FOOT_DOWN_RANGE), (body.FEET_ASIDE, FOOT_ASIDE_RANGE)]
    for numbers, (least, most) in ranges:
        for number in numbers:
            over = outside(pose.angles[:, number], least, most)
            add_term(sums, [first_angle + number], over / SOFTNESS,
                     (over != 0)[:, None] / SOFTNESS)
    for numbers, (usual, spread) in ((body.FEET_DOWN, AT_REST_FOOT),
                                     (body.FEET_ASIDE, AT_REST_ASIDE)):
        for number in numbers:
            add_term(sums, [first_angle + number], (pose.angles[:, number] - usual) / spread,
                     np.full((count, 1), 1 / spread))
    limits = (HIP_TWIST, HIP_TWIST, SHOULDER_TWIST, SHOULDER_TWIST)
    for place, number in enumerate((body.LEFT_HIP, body.RIGHT_HIP, body.LEFT_SHOULDER,
                                    body.RIGHT_SHOULDER)):
        twist, slope, meaning = twist_of(pose.turns[:, number])
        first = body.TURN_COLUMNS.start + 3 * number
        columns, over = range(first, first + 3), outside(twist, -limits[place], limits[place])
        add_term(sums, columns, over * meaning / SOFTNESS,
                 slope * ((over != 0) * meaning / SOFTNESS)[:, None])
        add_term(sums, columns, twist * meaning / TWIST_SPREAD[place],
                 slope * (meaning / TWIST_SPREAD[place])[:, None])
    for number, spread in ((body.SPINE, SPINE_SPREAD), (body.NECK_TURN, NECK_SPREAD)):
        vectors = Rotation.from_matrix(pose.turns[:, number]).as_rotvec()
        slope = slope_of_rotation_vector(vectors)
        first = body.TURN_COLUMNS.start + 3 * number
        for axis in range(3):
            add_term(sums, range(first, first + 3), vectors[:, axis] / spread,
                     slope[:, axis] / spread)
    for number in range(body.GIVE):
        add_term(sums, [body.GIVE_COLUMNS.start + number], pose.give[:, number] / GIVE_SPREAD,
                 np.full((count, 1), 1 / GIVE_SPREAD))
    for numbers, lowest in LOWEST.items():
        for number in numbers:
            under = np.minimum(points[:, number, 2] - lowest, 0)
            add_term(sums, range(body.COLUMNS), under / GRASS_SOFTNESS,
                     by_pose[:, number, 2] * (under < 0)[:, None] / GRASS_SOFTNESS)


def add_ball(sums: Sums, problem: Problem, points: Numbers, by_pose: Numbers) -> None:
    """The middle of a foot is at the ball at the instant of the touch. Continuity carries it to the instants
    round it, less and less: a foot moves on by 20 cm a picture, so nothing is asked of it there."""
    for foot, instant, touch in problem.at_ball:
        ends = [body.ANKLES[foot], body.TOES[foot]]
        apart = points[instant, ends].mean(0) - touch.place
        distance = max(float(np.linalg.norm(apart)), 1e-6)
        misses, slopes = np.zeros(problem.count), np.zeros((problem.count, body.COLUMNS))
        if distance > BALL_TO_FOOT:
            misses[instant] = (distance - BALL_TO_FOOT) / touch.miss
            slopes[instant] = apart / distance @ by_pose[instant, ends].mean(0) / touch.miss
        add_term(sums, range(body.COLUMNS), misses, slopes)


def add_whole(sums: Sums, problem: Problem, whole: "Whole") -> None:
    """The lengths stay near what the first body says and near what players have; the clocks stay
    near what they were, and that of the first view is the clock."""
    number = len(body.LENGTH_NAMES)
    for usual in (problem.first_lengths, body.USUAL_LENGTHS):
        misses = (whole.lengths - usual) / body.LENGTHS_DIFFER
        sums.cost += (misses ** 2).sum()
        sums.corner[range(number), range(number)] += 1 / body.LENGTHS_DIFFER ** 2
        sums.corner_pull[:number] -= misses / body.LENGTHS_DIFFER
    spread = np.full(len(whole.lateness), USUAL_LATENESS)
    spread[0] = 1e-6
    misses, clocks = whole.lateness / spread, np.arange(number, len(sums.corner))
    sums.cost += (misses ** 2).sum()
    sums.corner[clocks, clocks] += 1 / spread ** 2
    sums.corner_pull[number:] -= misses / spread


@dataclass
class Whole:
    """What is the same at every instant."""

    lengths: Numbers        # (9,), metres
    lateness: Numbers       # (views,), instants to add to the clock of each view

    def moved(self, step: Numbers) -> "Whole":
        """After a step of the border."""
        count = len(self.lengths)
        return Whole(self.lengths + step[:count],
                     np.clip(self.lateness + step[count:], -MOST_LATENESS, MOST_LATENESS))


def sums_at(problem: Problem, order: NDArray[np.int64], pose: Pose, whole: Whole) -> Sums:
    """All terms at one pose."""
    sums = Sums(problem.count, len(problem.shots))
    points, by_pose, by_length = body.points_of(pose, whole.lengths, True)
    moments = moments_of(problem.pictures, whole.lateness, problem.count)
    add_pictures(sums, problem, order, points, by_pose, by_length, moments)
    add_continuity(sums, problem, pose)
    add_limits(sums, problem, pose, points, by_pose)
    add_ball(sums, problem, points, by_pose)
    add_whole(sums, problem, whole)
    return sums


# Solving ------------------------------------------------------------------------------------------

@dataclass
class Fit:
    """A pose with its names and its cost."""

    pose: Pose
    whole: Whole
    order: NDArray[np.int64]
    exchanged: dict[str, Mask]
    cost: float
    rounds: int

    def points(self) -> Numbers:
        """(instants, 19, 3), metres."""
        return body.points_of(self.pose, self.whole.lengths)


def names_cost(exchanged: dict[str, Mask]) -> float:
    """What all exchanged pictures cost together."""
    return NAMES_COST * sum(int(which.sum()) for which in exchanged.values())


def names_at(problem: Problem, pose: Pose, whole: Whole):
    """`choose_names` for a pose."""
    return choose_names(problem, body.points_of(pose, whole.lengths),
                        moments_of(problem.pictures, whole.lateness, problem.count))


def improve(problem: Problem, pose: Pose, whole: Whole, rounds: int) -> Fit:
    """The fit from one start: names, then a step, over and over (Levenberg-Marquardt)."""
    damping, done, calm = FIRST_DAMPING, 0, 0
    order, exchanged = names_at(problem, pose, whole)
    sums = sums_at(problem, order, pose, whole)
    for done in range(1, rounds + 1):
        before = sums.cost + names_cost(exchanged)
        while damping < MOST_DAMPING:
            try:
                step, of_whole = sums.step(damping)
            except LinAlgError:
                damping *= 10
                continue
            tried, tried_whole = pose.moved(step), whole.moved(of_whole)
            tried_sums = sums_at(problem, order, tried, tried_whole)
            if tried_sums.cost <= sums.cost:
                damping = max(damping / 5, LEAST_DAMPING)
                break
            damping *= 10
        else:
            break
        pose, whole, sums = tried, tried_whole, tried_sums
        new_order, exchanged = names_at(problem, pose, whole)
        if (new_order != order).any():
            order = new_order
            sums = sums_at(problem, order, pose, whole)
        gained = before - sums.cost - names_cost(exchanged)
        calm = calm + 1 if gained < SETTLED * before else 0
        if calm == 2:
            break
    return Fit(pose, whole, order, exchanged, sums.cost + names_cost(exchanged), done)


def misses_in_metres(problem: Problem, fit: Fit) -> Numbers:
    """How far each point is off in each picture, (pictures, 19), metres at the player; nan where it
    was not seen."""
    pictures, order = problem.pictures, fit.order
    rows = np.arange(len(order))[:, None]
    moments = moments_of(pictures, fit.whole.lateness, problem.count)
    in_picture = project(pictures, between(moments, fit.points()))
    miss = np.linalg.norm(in_picture - pictures.pixels[rows, order], axis=-1)
    return np.where(pictures.confidence[rows, order] > 0, miss / pictures.scale[:, None], np.nan)


def trust_in_views(problem: Problem, fit: Fit) -> Numbers:
    """What each view counts for: less if its middle miss is large."""
    misses = misses_in_metres(problem, fit)
    trust = np.ones(len(problem.shots))
    for number in range(len(trust)):
        own = misses[problem.pictures.view == number][:, 5:17]
        if not np.isnan(own).all():
            trust[number] = np.clip(TRUSTED_MISS / max(np.nanmedian(own), 1e-3), LEAST_TRUST, 1)
    return trust


def views_seeing(problem: Problem, fit: Fit, views: list[ViewEvidence]) -> NDArray[np.int64]:
    """From how many places each point was seen at each instant, near where the body has it,
    (instants, 19)."""
    pictures = problem.pictures
    misses = misses_in_metres(problem, fit)
    place = pictures.place + fit.whole.lateness[pictures.view]
    near = np.abs(place[:, None] - np.arange(problem.count)) <= PICTURE_NEAR
    agrees = misses < AGREES
    counts, places = np.zeros((problem.count, POINT_COUNT), int), numbered_places(views)
    for place in dict.fromkeys(places):
        here = np.isin(pictures.view, [number for number, other in enumerate(places)
                                       if other == place])
        counts += (near[here][:, :, None] & agrees[here][:, None]).any(0)
    return counts


def numbered_places(views: list[ViewEvidence]) -> list[int]:
    """For every view, the number of the first view that looks from the same place."""
    numbers: list[int] = []
    for view in views:
        same = [first for first in numbers
                if np.linalg.norm(views[first].place - view.place) < PLACES_APART]
        numbers.append(same[0] if same else len(numbers))
    return numbers


# The ball -----------------------------------------------------------------------------------------

def sights_at(problem: Problem, fit: Fit, place: Numbers) -> Sights:
    """Where both ankles are in every picture, seen from a place on the pitch, in metres there."""
    pictures, ankles = problem.pictures, list(body.ANKLES)
    rows, joints = np.arange(len(fit.order))[:, None], fit.order[:, ankles]
    here = np.broadcast_to(place, (len(rows), 1, 3))
    scale = np.concatenate([cameras.pixels_per_metre(here[:len(cameras.focal), 0])
                            for cameras in pictures.cameras])
    apart = pictures.pixels[rows, joints] - project(pictures, here)
    return Sights(pictures.view, pictures.place + fit.whole.lateness[pictures.view],
                  apart / scale[:, None, None], pictures.confidence[rows, joints])


def with_feet_at_ball(problem: Problem, fit: Fit, touches: list[Touch], views: list[ViewEvidence],
                      ) -> tuple[Fit, list[FootAtBall | None], Mask]:
    """The fit with the ball as evidence where it is needed; which foot played it at each touch; and the
    joints (instants, 19) that are where they are because of it. Without such a touch the fit is as it was."""
    from_ball = np.zeros((problem.count, POINT_COUNT), bool)
    places = numbered_places(views)
    feet = [foot_at_ball(touch, sights_at(problem, fit, touch.place), places, problem.step)
            for touch in touches]
    needed = {number: (played.foot, int(round(touches[number].instant)), touches[number])
              for number, played in enumerate(feet) if played is not None and not played.is_measured
              and touches[number].miss <= KNOWN_WELL
              and 0 <= round(touches[number].instant) < problem.count}
    if not needed:
        return fit, feet, from_ball
    problem.at_ball = list(needed.values())
    tried = improve(problem, fit.pose, fit.whole, ROUNDS_TO_FINISH)
    before, after = fit.points(), tried.points()
    for foot, instant, touch in needed.values():
        ends = [body.ANKLES[foot], body.TOES[foot]]
        reach = BALL_TO_FOOT + np.hypot(OUT_OF_REACH, 2 * touch.miss)
        if np.linalg.norm(after[instant, ends].mean(0) - touch.place) > reach:
            problem.at_ball = []
            kept = [None if number in needed else played for number, played in enumerate(feet)]
            return fit, kept, np.zeros_like(from_ball)
        leg = [body.KNEE_POINTS[foot], *ends]
        from_ball[:, leg] |= np.linalg.norm(after[:, leg] - before[:, leg], axis=-1) > MOVED
        from_ball[instant, ends] = True
    for number in needed:
        feet[number].is_placed = True
    return tried, feet, from_ball


def usable_first_points(times: Numbers, first_points: Numbers) -> Numbers:
    """The first body without holes. Toes that are nowhere hang square to nothing: they get the
    ankle, as only their direction would be used. The same for a face."""
    filled = fill_over_time(times, first_points)
    for toe, ankle in zip(body.TOES, body.ANKLES):
        if np.isnan(filled[:, toe]).any():
            filled[:, toe] = filled[:, ankle]
    if np.isnan(filled[:, 5:]).any():
        raise ValueError("a joint of the first body is never known")
    return filled


def without_wrong_limbs(times: Numbers, points: Numbers, lengths: Numbers) -> Numbers:
    """The points with those taken out that hang on a limb of the wrong length, and the holes filled
    from the instants round them. A start that a broken instant cannot spoil."""
    kept = points.copy()
    for number, chain in ((body.THIGH, (body.HIPS, body.KNEE_POINTS)),
                          (body.SHIN, (body.KNEE_POINTS, body.ANKLES)),
                          (body.UPPER_ARM, (body.SHOULDERS, body.ELBOW_POINTS)),
                          (body.FOREARM, (body.ELBOW_POINTS, body.WRISTS))):
        for upper, lower in zip(*chain):
            length = np.linalg.norm(points[:, upper] - points[:, lower], axis=1)
            wrong = np.abs(length - lengths[number]) > LIMB_OFF * lengths[number]
            if (~wrong).sum() >= 2:
                kept[wrong, lower] = np.nan
    return fill_over_time(times, kept)


def evened_out(points: Numbers) -> Numbers:
    """The points averaged over EVENED instants. Only to start from: where an arm is nearly straight,
    a jittery start gives a twist that jumps, and the fit does not find out of that."""
    half = EVENED // 2
    padded = np.concatenate([points[:1].repeat(half, 0), points, points[-1:].repeat(half, 0)])
    return np.mean([padded[first:first + len(points)] for first in range(EVENED)], axis=0)


def starts(times: Numbers, points: Numbers, lengths: Numbers) -> dict[str, Numbers]:
    """The first bodies to try: as given, with left and right of arms or legs exchanged all the way,
    without the instants in which a limb has the wrong length, and that evened out over time."""
    return {"as given": points,
            "arms exchanged": mirrored_points(points, True, False),
            "legs exchanged": mirrored_points(points, False, True),
            "both exchanged": mirrored_points(points, True, True),
            "wrong limbs left out": without_wrong_limbs(times, points, lengths),
            "evened out": evened_out(without_wrong_limbs(times, points, lengths))}


def solve(views: list[ViewEvidence], times: Numbers, first_points: Numbers,
          touches: list[Touch] | None = None) -> Solved:
    """The one jointed body over the clip. See the top of this file."""
    started = time.time()
    filled = usable_first_points(times, first_points)
    lengths = body.lengths_from_points(first_points, ~np.isnan(first_points[..., 0]))
    problem = Problem(gather(views, times, filled), lengths, float(times[1] - times[0]),
                      len(times), np.ones(len(views)), [view.shot for view in views], [])
    whole, fits = Whole(lengths, np.zeros(len(views))), {}
    for name, points in starts(times, filled, lengths).items():
        fits[name] = improve(problem, body.pose_from_points(points), whole, ROUNDS_TO_CHOOSE)
    best = min(fits, key=lambda name: fits[name].cost)
    problem.trust = trust_in_views(problem, fits[best])
    fit = improve(problem, fits[best].pose, fits[best].whole, ROUNDS_TO_FINISH)
    fit, feet_at_ball, from_ball = with_feet_at_ball(problem, fit, touches or [], views)
    seen = np.where(from_ball, 0, views_seeing(problem, fit, views))
    exchanged, first = {}, 0
    for view in views:
        rows = slice(first, first + len(view.times))
        exchanged[view.shot] = {group: view.offsets[which[rows]].tolist()
                                for group, which in fit.exchanged.items()}
        first = rows.stop
    return Solved(times, fit.points(), fit.pose, fit.whole.lengths, seen,
                  seen >= VIEWS_TO_MEASURE, from_ball, feet_at_ball,
                  dict(zip(problem.shots, fit.whole.lateness.tolist())), exchanged,
                  {view.shot: len(view.times) for view in views},
                  dict(zip(problem.shots, problem.trust.tolist())), best, fit.cost,
                  {name: other.cost for name, other in fits.items()}, fit.rounds,
                  time.time() - started)
