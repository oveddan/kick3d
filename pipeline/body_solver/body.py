"""One jointed body: fixed limb lengths, joints that turn, knees and elbows that are hinges.

A `Pose` holds the turnings of all instants at once. `points_of` gives the 19 points (17 joints and
two toes) and, if asked, how each moves with every turning. The body's own frame: x forward, y to
its left, z up; every limb hangs down in the rest pose, the feet point forward.

What can turn, and what cannot:
  hips, shoulders, spine, neck    any way (ball joints); hips and shoulders not too far about the
                                  limb's own length
  knees, elbows                   one angle, from straight to folded: the shin only goes back, the
                                  forearm only forward
  feet                            up, down and a little sideways from the shin, never backwards
Trunk and shoulders give a few centimetres (`GIVE`), as a real spine and shoulder girdle do. The
arms, legs and feet do not.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

Numbers = NDArray[np.float64]

LENGTH_NAMES = ("half_hips", "trunk", "half_shoulders", "neck", "upper_arm", "forearm", "thigh",
                "shin", "foot")
(HALF_HIPS, TRUNK, HALF_SHOULDERS, NECK, UPPER_ARM, FOREARM, THIGH, SHIN,
 FOOT) = range(len(LENGTH_NAMES))
# metres: usual for a player, and how much players differ. From body proportions, not from clips.
USUAL_LENGTHS = np.array([0.10, 0.50, 0.18, 0.24, 0.28, 0.25, 0.42, 0.42, 0.19])
LENGTHS_DIFFER = np.array([0.02, 0.04, 0.02, 0.03, 0.025, 0.025, 0.035, 0.035, 0.025])

TURNS = ("pelvis", "spine", "neck", "left_hip", "right_hip", "left_shoulder", "right_shoulder")
PELVIS, SPINE, NECK_TURN, LEFT_HIP, RIGHT_HIP, LEFT_SHOULDER, RIGHT_SHOULDER = range(len(TURNS))
ANGLES = ("left_knee", "right_knee", "left_foot_down", "left_foot_aside", "right_foot_down",
          "right_foot_aside", "left_elbow", "right_elbow")
KNEES, FEET_DOWN, FEET_ASIDE, ELBOWS = (0, 1), (2, 4), (3, 5), (6, 7)
GIVE = 7                    # metres: trunk longer, then x, y, z of the left and right shoulder

ROOT_COLUMNS = slice(0, 3)
TURN_COLUMNS = slice(3, 3 + 3 * len(TURNS))
ANGLE_COLUMNS = slice(TURN_COLUMNS.stop, TURN_COLUMNS.stop + len(ANGLES))
GIVE_COLUMNS = slice(ANGLE_COLUMNS.stop, ANGLE_COLUMNS.stop + GIVE)
COLUMNS = GIVE_COLUMNS.stop

FACE = slice(0, 5)
# nose, eyes, ears from the middle of the head, metres: the same head for everybody
FACE_POINTS = np.array([[0.10, 0, -0.01], [0.085, 0.032, 0.025], [0.085, -0.032, 0.025],
                        [0, 0.075, 0], [0, -0.075, 0]])
SIDES = (0, 1)                          # left, right
SIDE_SIGN = (1.0, -1.0)
SHOULDERS, ELBOW_POINTS, WRISTS = (5, 6), (7, 8), (9, 10)
HIPS, KNEE_POINTS, ANKLES, TOES = (11, 12), (13, 14), (15, 16), (17, 18)
POINT_COUNT = 19
SMALL = 1e-9

FORWARD, LEFTWARD, UPWARD = np.eye(3)


@dataclass
class Pose:
    """The body at every instant. All arrays have one row an instant."""

    root: Numbers       # (instants, 3): the middle of the hips, metres
    turns: Numbers      # (instants, 7, 3, 3): each against its parent, in the order of TURNS
    angles: Numbers     # (instants, 8): radians, in the order of ANGLES
    give: Numbers       # (instants, 7): metres

    def moved(self, step: Numbers) -> "Pose":
        """The pose after a step (instants, COLUMNS). Turnings are turned on in the parent's
        frame."""
        turning = Rotation.from_rotvec(step[:, TURN_COLUMNS].reshape(-1, 3)).as_matrix()
        return Pose(self.root + step[:, ROOT_COLUMNS],
                    turning.reshape(self.turns.shape) @ self.turns,
                    self.angles + step[:, ANGLE_COLUMNS], self.give + step[:, GIVE_COLUMNS])


def turn_about_left(angle: Numbers) -> Numbers:
    """Turnings (count, 3, 3) about the leftward axis: a hanging limb goes back."""
    return Rotation.from_rotvec(np.multiply.outer(angle, LEFTWARD)).as_matrix()


def turn_about_up(angle: Numbers) -> Numbers:
    """Turnings (count, 3, 3) about the upward axis."""
    return Rotation.from_rotvec(np.multiply.outer(angle, UPWARD)).as_matrix()


def frames_of(pose: Pose) -> dict[str, Numbers]:
    """The frame of every part against the pitch, (instants, 3, 3): columns are its forward,
    leftward and upward axes."""
    pelvis = pose.turns[:, PELVIS]
    chest = pelvis @ pose.turns[:, SPINE]
    frames = {"pelvis": pelvis, "chest": chest, "head": chest @ pose.turns[:, NECK_TURN]}
    for side, name in enumerate(("left", "right")):
        thigh = pelvis @ pose.turns[:, LEFT_HIP + side]
        shin = thigh @ turn_about_left(pose.angles[:, KNEES[side]])
        upper_arm = chest @ pose.turns[:, LEFT_SHOULDER + side]
        foot_down = shin @ turn_about_left(pose.angles[:, FEET_DOWN[side]])
        frames.update({
            name + " thigh": thigh, name + " shin": shin, name + " upper arm": upper_arm,
            name + " forearm": upper_arm @ turn_about_left(-pose.angles[:, ELBOWS[side]]),
            name + " foot down": foot_down,
            name + " foot": foot_down @ turn_about_up(pose.angles[:, FEET_ASIDE[side]])})
    return frames


def points_of(pose: Pose, lengths: Numbers, with_slopes: bool = False):
    """The 19 points (instants, 19, 3), metres.

    with_slopes: also how they move with the pose, (instants, 19, 3, COLUMNS), and with the
    lengths, (instants, 19, 3, 9).
    """
    frames, count = frames_of(pose), len(pose.root)
    points = np.empty((count, POINT_COUNT, 3))
    chest_up = frames["chest"][..., 2]
    neck_base = pose.root + (lengths[TRUNK] + pose.give[:, :1]) * chest_up
    head = neck_base + lengths[NECK] * frames["head"][..., 2]
    points[:, FACE] = head[:, None] + np.einsum("nab,fb->nfa", frames["head"], FACE_POINTS)
    for side, name in enumerate(("left", "right")):
        aside = SIDE_SIGN[side]
        points[:, HIPS[side]] = (pose.root
                                 + aside * lengths[HALF_HIPS] * frames["pelvis"][..., 1])
        points[:, KNEE_POINTS[side]] = (points[:, HIPS[side]]
                                        - lengths[THIGH] * frames[name + " thigh"][..., 2])
        points[:, ANKLES[side]] = (points[:, KNEE_POINTS[side]]
                                   - lengths[SHIN] * frames[name + " shin"][..., 2])
        points[:, TOES[side]] = (points[:, ANKLES[side]]
                                 + lengths[FOOT] * frames[name + " foot"][..., 0])
        shrug = pose.give[:, 1 + 3 * side:4 + 3 * side]
        points[:, SHOULDERS[side]] = (
            neck_base + aside * lengths[HALF_SHOULDERS] * frames["chest"][..., 1]
            + np.einsum("nab,nb->na", frames["chest"], shrug))
        points[:, ELBOW_POINTS[side]] = (
            points[:, SHOULDERS[side]] - lengths[UPPER_ARM] * frames[name + " upper arm"][..., 2])
        points[:, WRISTS[side]] = (points[:, ELBOW_POINTS[side]]
                                   - lengths[FOREARM] * frames[name + " forearm"][..., 2])
    if not with_slopes:
        return points
    return points, slopes_of_pose(pose, frames, points, neck_base), slopes_of_lengths(frames)


def slopes_of_pose(pose: Pose, frames: dict[str, Numbers], points: Numbers,
                   neck_base: Numbers) -> Numbers:
    """How every point moves with every column of the pose, (instants, 19, 3, COLUMNS)."""
    count = len(points)
    slopes = np.zeros((count, POINT_COUNT, 3, COLUMNS))
    slopes[:, :, range(3), range(3)] = 1
    everything = list(range(POINT_COUNT))
    face, arms = list(range(5)), [5, 6, 7, 8, 9, 10]

    def turned(columns, axes: Numbers, pivot: Numbers, moved: list[int]) -> None:
        """Points `moved` turn about `axes` (instants, 3, axes) through a pivot."""
        arm = points[:, moved] - pivot[:, None]
        for place, column in enumerate(columns):
            slopes[..., column][:, moved] = np.cross(axes[:, None, :, place], arm)

    def columns_of_turn(number: int) -> range:
        first = TURN_COLUMNS.start + 3 * number
        return range(first, first + 3)

    whole_pitch = np.broadcast_to(np.eye(3), (count, 3, 3))
    turned(columns_of_turn(PELVIS), whole_pitch, pose.root, everything)
    turned(columns_of_turn(SPINE), frames["pelvis"], pose.root, face + arms)
    turned(columns_of_turn(NECK_TURN), frames["chest"], neck_base, face)
    for side, name in enumerate(("left", "right")):
        hip, knee, ankle, toe = (group[side] for group in (HIPS, KNEE_POINTS, ANKLES, TOES))
        shoulder, elbow, wrist = (group[side] for group in (SHOULDERS, ELBOW_POINTS, WRISTS))
        turned(columns_of_turn(LEFT_HIP + side), frames["pelvis"], points[:, hip],
               [knee, ankle, toe])
        turned(columns_of_turn(LEFT_SHOULDER + side), frames["chest"], points[:, shoulder],
               [elbow, wrist])
        first = ANGLE_COLUMNS.start
        turned([first + KNEES[side]], frames[name + " thigh"][..., 1:2], points[:, knee],
               [ankle, toe])
        turned([first + ELBOWS[side]], -frames[name + " upper arm"][..., 1:2], points[:, elbow],
               [wrist])
        turned([first + FEET_DOWN[side]], frames[name + " shin"][..., 1:2], points[:, ankle],
               [toe])
        turned([first + FEET_ASIDE[side]], frames[name + " foot down"][..., 2:3],
               points[:, ankle], [toe])
        start = GIVE_COLUMNS.start + 1 + 3 * side
        for number in (shoulder, elbow, wrist):
            slopes[:, number, :, start:start + 3] = frames["chest"]
    slopes[..., GIVE_COLUMNS.start][:, face + arms] = frames["chest"][:, None, :, 2]
    return slopes


def slopes_of_lengths(frames: dict[str, Numbers]) -> Numbers:
    """How every point moves with every length, (instants, 19, 3, 9)."""
    slopes = np.zeros((len(frames["pelvis"]), POINT_COUNT, 3, len(LENGTH_NAMES)))
    slopes[:, :11, :, TRUNK] = frames["chest"][:, None, :, 2]
    slopes[:, FACE, :, NECK] = frames["head"][:, None, :, 2]
    for side, name in enumerate(("left", "right")):
        aside = SIDE_SIGN[side]
        leg = [group[side] for group in (HIPS, KNEE_POINTS, ANKLES, TOES)]
        arm = [group[side] for group in (SHOULDERS, ELBOW_POINTS, WRISTS)]
        slopes[..., HALF_HIPS][:, leg] = aside * frames["pelvis"][:, None, :, 1]
        slopes[..., THIGH][:, leg[1:]] = -frames[name + " thigh"][:, None, :, 2]
        slopes[..., SHIN][:, leg[2:]] = -frames[name + " shin"][:, None, :, 2]
        slopes[..., FOOT][:, leg[3:]] = frames[name + " foot"][:, None, :, 0]
        slopes[..., HALF_SHOULDERS][:, arm] = aside * frames["chest"][:, None, :, 1]
        slopes[..., UPPER_ARM][:, arm[1:]] = -frames[name + " upper arm"][:, None, :, 2]
        slopes[..., FOREARM][:, arm[2:]] = -frames[name + " forearm"][:, None, :, 2]
    return slopes


# A first pose from loose points -------------------------------------------------------------------

def unit(vectors: Numbers) -> Numbers:
    """Vectors (..., 3) made one long."""
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), SMALL)


def frame_from(leftward: Numbers, upward: Numbers) -> Numbers:
    """Frames (count, 3, 3) whose up is `upward` and whose left is as near `leftward` as can be."""
    up = unit(upward)
    left = unit(leftward - (leftward * up).sum(-1, keepdims=True) * up)
    return np.stack([np.cross(left, up), left, up], -1)


def angle_between(one: Numbers, other: Numbers) -> Numbers:
    """The angle between vectors, radians."""
    return np.arccos(np.clip((unit(one) * unit(other)).sum(-1), -1, 1))


LEAST_BEND = np.radians(15)     # a limb straighter than this does not say where its hinge points
LEAST_AGREEMENT = 0.3           # of a knee's hinge with the hips: with less it would bend backwards
USUAL_FOOT_DOWN = np.radians(25)        # from ankle to toe tip, standing


def pose_from_points(points: Numbers) -> Pose:
    """The pose nearest to loose points (instants, 19, 3), as a start for the fit.

    Only directions are taken over. A knee that bends backwards there starts out straight.
    """
    count = len(points)
    hips = points[:, HIPS[0]], points[:, HIPS[1]]
    shoulders = points[:, SHOULDERS[0]], points[:, SHOULDERS[1]]
    root, neck_base = (hips[0] + hips[1]) / 2, (shoulders[0] + shoulders[1]) / 2
    pelvis = frame_from(hips[0] - hips[1], neck_base - root)
    chest = frame_from(shoulders[0] - shoulders[1], neck_base - root)
    turns = np.broadcast_to(np.eye(3), (count, len(TURNS), 3, 3)).copy()
    angles = np.zeros((count, len(ANGLES)))
    turns[:, PELVIS], turns[:, SPINE] = pelvis, pelvis.transpose(0, 2, 1) @ chest
    angles[:, list(FEET_DOWN)] = USUAL_FOOT_DOWN
    for side in SIDES:
        for upper, middle, lower, parent, number, bend, way in (
                (HIPS, KNEE_POINTS, ANKLES, pelvis, LEFT_HIP, KNEES, 1),
                (SHOULDERS, ELBOW_POINTS, WRISTS, chest, LEFT_SHOULDER, ELBOWS, -1)):
            first = points[:, middle[side]] - points[:, upper[side]]
            second = points[:, lower[side]] - points[:, middle[side]]
            fold = angle_between(first, second)
            hinge = way * unit(np.cross(first, second))
            unsure = fold < LEAST_BEND
            if way == 1:
                unsure = unsure | ((hinge * parent[..., 1]).sum(-1) < LEAST_AGREEMENT)
                fold = np.where((hinge * parent[..., 1]).sum(-1) < 0, 0, fold)
            hinge = np.where(unsure[:, None], parent[..., 1], hinge)
            turns[:, number + side] = parent.transpose(0, 2, 1) @ frame_from(hinge, -first)
            angles[:, bend[side]] = fold
    return Pose(root, turns, angles, np.zeros((count, GIVE)))


def lengths_from_points(points: Numbers, trusted: NDArray[np.bool_]) -> Numbers:
    """The nine lengths from loose points: the middle over the trusted instants, left and right
    together, held within what players' limbs can be. The usual length where nothing is trusted.

    trusted: (instants, 19), whether the views agree well on a point there.
    """
    pairs = {UPPER_ARM: (SHOULDERS, ELBOW_POINTS), FOREARM: (ELBOW_POINTS, WRISTS),
             THIGH: (HIPS, KNEE_POINTS), SHIN: (KNEE_POINTS, ANKLES), FOOT: (ANKLES, TOES)}
    lengths = USUAL_LENGTHS.copy()

    def middle(values: Numbers, usable: NDArray[np.bool_], number: int) -> None:
        usable = usable & ~np.isnan(values)
        if usable.any():
            lengths[number] = np.median(values[usable])

    for number, (upper, lower) in pairs.items():
        ends = points[:, list(upper)] - points[:, list(lower)]
        middle(np.linalg.norm(ends, axis=-1), trusted[:, list(upper)] & trusted[:, list(lower)],
               number)
    for number, (left, right) in ((HALF_HIPS, HIPS), (HALF_SHOULDERS, SHOULDERS)):
        middle(np.linalg.norm(points[:, left] - points[:, right], axis=-1) / 2,
               trusted[:, left] & trusted[:, right], number)
    trunk = points[:, list(SHOULDERS)].mean(1) - points[:, list(HIPS)].mean(1)
    middle(np.linalg.norm(trunk, axis=-1), trusted[:, [*SHOULDERS, *HIPS]].all(1), TRUNK)
    return np.clip(lengths, USUAL_LENGTHS - 3 * LENGTHS_DIFFER, USUAL_LENGTHS + 3 * LENGTHS_DIFFER)
