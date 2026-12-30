"""Left and right, settled before any body is fitted.

The pose model exchanges left and right in some pictures. For the arms (with the face) and for the
legs, every instant has 2 to the power of its views ways to name them. Each way is triangulated;
it costs what the lines of sight miss each other by, what it takes to go against the pose model,
and how far the points then jump from the instant before. The cheapest path through all instants
wins (Viterbi). The chain's own 3D body is not used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evidence import MIRRORED_ARMS, MIRRORED_LEGS, ViewEvidence

Numbers = NDArray[np.float64]

GROUPS = {"arms": (MIRRORED_ARMS, [5, 7, 9]), "legs": (MIRRORED_LEGS, [11, 13, 15, 17])}
MEMBERS = {"arms": np.arange(0, 11), "legs": np.arange(11, 19)}
USUAL_MISS = 0.05       # metres between a line of sight and a point: a view that agrees
WORST_MISS = 3.0        # usual misses: a joint that is further off costs no more
AGAINST_MODEL = 2.0     # cost, at full confidence, of a view named against the pose model
CHANGE_OF_NAMES = 1.0   # cost of a view changing its naming between two instants
JUMP = 0.12             # metres a joint may be off a steady path without costing much
WORST_JUMP = 3.0
PICTURE_REACH = 1.5     # instants: a picture further away in time says nothing


@dataclass
class Sights:
    """Lines of sight to the joints at every instant."""

    centre: Numbers         # (views, instants, 3)
    ray: Numbers            # (views, instants, 19, 3), unit, nan-free
    weight: Numbers         # (views, instants, 19); 0 where nothing was seen
    picture: NDArray[np.int64]      # (views, instants): the picture it is named after, or -1


def undistorted(view: ViewEvidence, pixels: Numbers) -> Numbers:
    """Pixels from the picture's centre as a lens without bend would give them, (pictures, n, 2)."""
    focal, bend = view.cameras.focal[:, None, None], view.cameras.bend[:, None, None]
    bent = (pixels - np.array([960.0, 540.0])) / focal
    flat = bent.copy()
    for _ in range(12):
        flat = bent / (1 + bend * (flat ** 2).sum(-1, keepdims=True))
    return flat * focal


def rays_of(view: ViewEvidence) -> Numbers:
    """Unit lines of sight of every joint in every picture, (pictures, 19, 3)."""
    flat = undistorted(view, view.pixels) / view.cameras.focal[:, None, None]
    ahead = np.concatenate([flat, np.ones((*flat.shape[:2], 1))], -1)
    rays = np.einsum("pba,pjb->pja", view.cameras.rotation, ahead)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def sights_at(views: list[ViewEvidence], times: Numbers) -> Sights:
    """Every view at every instant: between the two pictures round it, the later one named so that
    it follows on from the nearer one."""
    step, count = times[1] - times[0], len(times)
    sights = Sights(np.zeros((len(views), count, 3)), np.zeros((len(views), count, 19, 3)),
                    np.zeros((len(views), count, 19)), np.full((len(views), count), -1))
    for number, view in enumerate(views):
        rays = rays_of(view)
        for instant, now in enumerate(times):
            away = np.abs(view.times - now)
            near = int(np.argmin(away))
            if away[near] > PICTURE_REACH * step:
                continue
            ray, sure = rays[near].copy(), view.confidence[near].copy()
            other = near + (1 if view.times[near] < now else -1)
            if away[near] > 1e-6 and 0 <= other < len(view.times) and (
                    abs(view.times[other] - view.times[near]) <= 2.5 * step):
                part = (now - view.times[near]) / (view.times[other] - view.times[near])
                for group, (mirrored, _) in GROUPS.items():
                    members = MEMBERS[group]
                    seen = np.minimum(sure[members], view.confidence[other][members]) > 0
                    as_named = np.linalg.norm(rays[other][members] - ray[members], axis=-1)
                    changed = np.linalg.norm(rays[other][mirrored[members]] - ray[members], axis=-1)
                    order = (mirrored if (changed * seen).sum() < (as_named * seen).sum()
                             else np.arange(19))
                    both = seen & (view.confidence[other][order[members]] > 0)
                    mixed = ((1 - part) * ray[members]
                             + part * rays[other][order[members]])[both]
                    ray[members[both]] = mixed / np.linalg.norm(mixed, axis=-1, keepdims=True)
            sights.centre[number, instant] = view.cameras.position[near]
            sights.ray[number, instant] = ray
            sights.weight[number, instant] = sure * view.score
            sights.picture[number, instant] = near
    return sights


def meet(centres: Numbers, rays: Numbers, weights: Numbers) -> tuple[Numbers, Numbers, Numbers]:
    """Where lines of sight meet, with a heavy tail.

    centres, rays (..., views, 3), weights (..., views). Returns the points (..., 3), each view's
    miss in metres (..., views), and how well the point is held (..., ), metres-free: the smallest
    eigenvalue.
    """
    across = np.eye(3) - rays[..., :, None] * rays[..., None, :]
    softened = weights
    for _ in range(4):
        total = (softened[..., None, None] * across).sum(-3)
        right = (softened[..., None] * (across @ centres[..., None])[..., 0]).sum(-2)
        points = np.linalg.solve(total + 1e-6 * np.eye(3), right[..., None])[..., 0]
        miss = np.linalg.norm((across @ (points[..., None, :] - centres)[..., None])[..., 0],
                              axis=-1)
        softened = weights / (1 + (miss / USUAL_MISS) ** 2 / 4)
    held = np.linalg.eigvalsh((weights[..., None, None] * across).sum(-3))[..., 0]
    return points, miss, held


def settle_group(sights: Sights, group: str) -> tuple[NDArray[np.bool_], Numbers, Numbers]:
    """For one group: (views, instants) exchanged or not, and the joints (instants, joints, 2
    sides, 3) with how well each is held."""
    mirrored, joints = GROUPS[group]
    view_count, count = sights.picture.shape
    ways = ((np.arange(2 ** view_count)[:, None] >> np.arange(view_count)) & 1).astype(bool)
    sides = np.array([[joint, mirrored[joint]] for joint in joints])
    # (ways, instants, joints, sides, views, ...): what each side reads in each view
    read = np.where(ways[:, None, None, :], sides[None, :, ::-1, None], sides[None, :, :, None])
    each_view = np.arange(view_count)
    rays = np.stack(
        [sights.ray[view][:, read[..., view]] for view in each_view], -2).transpose(1, 0, 2, 3, 4, 5)
    weights = np.stack([sights.weight[view][:, read[..., view]] for view in each_view],
                       -1).transpose(1, 0, 2, 3, 4)
    centres = np.broadcast_to(sights.centre.transpose(1, 0, 2)[None, :, None, None], rays.shape)
    points, miss, held = meet(centres, rays, weights)
    cost = (weights * np.minimum(miss / USUAL_MISS, WORST_MISS) ** 2).sum((2, 3, 4))
    present = sights.picture >= 0
    trust = sights.weight[:, :, sides.ravel()].mean(-1)
    cost = cost + AGAINST_MODEL * ways.astype(float) @ (trust * present)
    known = held > 0.02
    flips = (ways[:, None] != ways[None]).astype(float)
    total, came_from = cost[:, 0].copy(), np.zeros((len(ways), count), int)
    for instant in range(1, count):
        both_there = present[:, instant] & present[:, instant - 1]
        step = np.linalg.norm(points[:, None, instant] - points[None, :, instant - 1], axis=-1)
        both = known[:, None, instant] & known[None, :, instant - 1]
        jump = (both * np.minimum(step / JUMP, WORST_JUMP) ** 2).sum((-1, -2)) / 4
        change = jump + CHANGE_OF_NAMES * flips @ both_there + 1e-3 * flips.sum(-1)
        ahead = total[None] + change
        came_from[:, instant] = ahead.argmin(1)
        total = ahead.min(1) + cost[:, instant]
    chosen = np.zeros(count, int)
    chosen[-1] = int(total.argmin())
    for instant in range(count - 1, 0, -1):
        chosen[instant - 1] = came_from[chosen[instant], instant]
    every = np.arange(count)
    return ways[chosen].T, points[chosen, every], held[chosen, every]


def settle(views: list[ViewEvidence], times: Numbers) -> tuple[list[dict], Numbers]:
    """The naming of every picture, and the 3D points that go with it.

    Returns, for every view, {"arms": (pictures,) bool, "legs": ...}, and points (instants, 19, 3)
    with nan where fewer than two views hold one.
    """
    sights = sights_at(views, times)
    points = np.full((len(times), 19, 3), np.nan)
    exchanged = [{} for _ in views]
    for group, (mirrored, joints) in GROUPS.items():
        named, met, held = settle_group(sights, group)
        met = np.where(held[..., None] > 0.02, met, np.nan)
        for row, joint in enumerate(joints):
            points[:, joint], points[:, mirrored[joint]] = met[:, row, 0], met[:, row, 1]
        for number, view in enumerate(views):
            nearest = np.abs(view.times[:, None] - times[None]).argmin(1)
            exchanged[number][group] = named[number, nearest]
    return exchanged, points
