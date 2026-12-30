"""Decide which of the stock pose model's joints are good enough to be training labels.

Nothing here reads a file or asks a model. A joint must be one the model is sure of and must move
smoothly, with the same left and right as in most of the shot. A joint that fails is left without
a label; it is never guessed. Where a solved camera shows the 3D body, a crop that disagrees with
it grossly is dropped whole: the wrong man, or exchanged legs. The 3D body does not judge single
joints: experiments/camera/camera_from_body/README.md found that it rejects many good wrists and ankles.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# The descriptors are a script in a neighbouring folder, not an installed package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pose"))
from descriptors import (JOINT_NAMES, JOINT_NUMBER, JointPixels, PoseMetres,  # noqa: E402
                         can_be_described, describe, other_side)

JointMask = NDArray[np.bool_]       # shape (17,), in the order of JOINT_NAMES
JointScores = NDArray[np.float64]   # shape (17,), 0 to 1
JointShares = NDArray[np.float64]   # shape (17,), shares of his height; NaN if it cannot be said

# How sure the stock model must be of a joint, 0 to 1: the limit of the project's own scoring.
SURE_ENOUGH = 0.5

# Share of his height. Generous on purpose: about 27 cm on a man of 1.80 m, several times what the
# 3D body is usually off, but less than what exchanged legs or another man make in a stride.
GROSS_DISAGREEMENT = 0.15
# Share of his height between a joint and the middle of its places 1/30 s before and after. A foot
# at 20 m/s that turns sharply bends its path by about this much; a jump to another limb is more.
LARGEST_JUMP = 0.06
# Share of his height. A joint this near the edge of the film is where the body was cut off.
EDGE_OF_FILM = 0.02
# Joints from shoulders to ankles that may fail before the crop is dropped, of 12. Training c
# leaves 13 % of its joints without a label; more would teach mostly from half-seen men.
MOST_FAILED_JOINTS = 3
# Left and right count as exchanged if the other names fit this much better: the 30 % rule of the
# project's own scoring.
EXCHANGED_FITS_BETTER = 0.7

BODY_JOINTS = np.array([number >= JOINT_NUMBER["left_shoulder"]
                        for number in range(len(JOINT_NAMES))])
# Parts whose left and right are exchanged together when a pose model confuses them.
NAMED_TOGETHER = [("shoulder", "hip"), ("elbow", "wrist"), ("knee", "ankle")]


@dataclass(frozen=True)
class Evidence:
    """What is known about one crop. Places are in pixels of the crop."""
    joints: JointPixels             # the stock model's
    confidence: JointScores         # the stock model's
    body_height: float              # pixels
    film: tuple[float, float, float, float]     # left, top, right, bottom of the video frame
    projected_body: JointPixels | None  # the 3D body in this picture; None: no solved camera
    before: JointPixels | None      # his joints 1/30 s earlier; None: he was not followed there
    after: JointPixels | None       # and later
    names_hold: JointMask           # from `names_that_hold`
    refused_by_eye: JointMask       # joints seen to be on another man when earlier labels were made


def trusted_joints(evidence: Evidence) -> JointMask | None:
    """Which joints of one crop may be labels; None if the whole crop is to be dropped.

    The five points of the face pass on the model's word alone; they are not scored anywhere.
    """
    is_supported = moves_smoothly(evidence) & evidence.names_hold
    passes = evidence.confidence >= SURE_ENOUGH
    passes &= is_supported | ~BODY_JOINTS
    passes &= inside_film(evidence) & ~evidence.refused_by_eye
    if is_vetoed(evidence) or not is_whole_enough(evidence.joints, passes):
        return None
    return passes


def is_vetoed(evidence: Evidence) -> bool:
    """Whether the 3D body, where there is one, says that this is another man or another leg.

    One part that is far off is enough: exchanged legs leave the shoulders where they were.
    """
    if evidence.projected_body is None:
        return False
    shares = distance_shares(evidence, evidence.projected_body)
    middle_shares = [np.nanmedian(shares[numbers_of(parts)]) for parts in NAMED_TOGETHER
                     if np.isfinite(shares[numbers_of(parts)]).any()]
    return any(share > GROSS_DISAGREEMENT for share in middle_shares)


def moves_smoothly(evidence: Evidence) -> JointMask:
    """Whether each joint lies near the middle of its places just before and just after."""
    if evidence.before is None or evidence.after is None:
        return np.zeros(len(JOINT_NAMES), bool)
    half_way = (evidence.before + evidence.after) / 2
    return distance_shares(evidence, half_way) <= LARGEST_JUMP


def distance_shares(evidence: Evidence, places: JointPixels) -> JointShares:
    """How far the model's joints are from the given places."""
    return np.linalg.norm(evidence.joints - places, axis=1) / evidence.body_height


def inside_film(evidence: Evidence) -> JointMask:
    """Whether each joint is clear of the edges of the video frame."""
    left, top, right, bottom = evidence.film
    margin = EDGE_OF_FILM * evidence.body_height
    columns, rows = evidence.joints.T
    return ((columns > left + margin) & (columns < right - margin)
            & (rows > top + margin) & (rows < bottom - margin))


def is_whole_enough(joints: JointPixels, passes: JointMask) -> bool:
    """Whether enough of him is left to learn from, and to say what pose it is."""
    failed_joints = int((BODY_JOINTS & ~passes).sum())
    labelled = np.where(passes[:, None], joints, np.nan)
    return failed_joints <= MOST_FAILED_JOINTS and can_be_described(labelled)


# ---- left and right along a shot
def names_that_hold(track: dict[int, JointPixels]) -> dict[int, JointMask]:
    """{frame: joints whose left and right are named as in most of the shot}.

    track: {frame: the kicker's joints}, one shot. Where the names of a part are exchanged from
    one frame to the next, one side of that moment is wrong. Which one cannot be seen from the
    motion, so the names that most of the shot carries are believed.
    """
    frames = sorted(track)
    poses = [describe(track[frame], 1.0).pose for frame in frames]
    holds = np.ones((len(frames), len(JOINT_NAMES)), bool)
    for parts in NAMED_TOGETHER:
        numbers = numbers_of(parts)
        exchanges = [is_exchanged(earlier, later, numbers)
                     for earlier, later in zip(poses, poses[1:])]
        holds[np.ix_(~named_as_most(exchanges), numbers)] = False
    return dict(zip(frames, holds))


def numbers_of(parts: tuple[str, ...]) -> list[int]:
    """The joint numbers of both sides of these parts."""
    return [JOINT_NUMBER[f"{side}_{part}"] for part in parts for side in ("left", "right")]


def is_exchanged(earlier: PoseMetres, later: PoseMetres, numbers: list[int]) -> bool:
    """Whether the later pose fits the earlier one clearly better with left and right renamed."""
    as_named = np.linalg.norm(later - earlier, axis=1)[numbers].sum()
    renamed = np.linalg.norm(with_sides_renamed(later) - earlier, axis=1)[numbers].sum()
    return bool(renamed < EXCHANGED_FITS_BETTER * as_named)


def with_sides_renamed(pose: PoseMetres) -> PoseMetres:
    """The same picture with every left joint called right, and the other way round."""
    names_exchanged = [JOINT_NUMBER[other_side(name)] for name in JOINT_NAMES]
    return pose[names_exchanged]


def named_as_most(exchanges: list[bool]) -> JointMask:
    """Which frames carry the names that most of the shot carries.

    exchanges[i]: whether the names change sides between frames i and i + 1. Each exchange turns
    the names over, so after two of them the first names are back.
    """
    is_turned_over = np.concatenate([[0], np.cumsum(exchanges)]).astype(int) % 2 == 1
    most_are_turned_over = is_turned_over.mean() > 0.5
    return is_turned_over == most_are_turned_over
