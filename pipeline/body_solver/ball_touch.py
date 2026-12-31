"""Which foot played the ball at a touch, and whether the pictures alone say where that foot was.

    played = foot_at_ball(touch, sights, places)

A ball that two views see has a place in 3D. The foot that plays it is there too, so where one view alone
sees that foot, the ball says how far along the line of sight it is. Where two views see the foot well, they
have measured it: then only which foot it was is said here, and nothing is moved.

The limits were chosen on 105 touches and shots of 46 stored runs of six clips, most of them repeats of about 15
different kicks: each view was asked alone, and its answer held against the foot that all views together show.
With these numbers 147 answers were right and none wrong; with CLEARLY_NEARER at 0.10, 8 were wrong.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Numbers = NDArray[np.float64]

SURE_JOINT = 0.3        # the pose model's confidence: below it an ankle is a guess (as in workflows_run/run.py)
TOUCH_MAY_BE_OFF = 0.04     # seconds: the ball is placed this often, so a touch is known no better
NEAR_BALL = 0.30        # metres from the ball's centre to the line of sight through the ankle
CLEARLY_NEARER = 0.15   # metres by which one foot must be nearer than the other
VIEWS_THAT_MEASURE = 2  # from different places: with so many, the foot needs no ball


@dataclass
class Touch:
    """One touch of the ball."""

    instant: float      # when, in instants from the first
    place: Numbers      # (3,), of the ball's centre, metres


@dataclass
class Sights:
    """Both ankles, left then right, in every picture near a touch."""

    view: NDArray[np.int64]     # (pictures,)
    instant: Numbers            # (pictures,), when it was taken
    misses: Numbers             # (pictures, 2), metres from the ball to the line of sight
    confidence: Numbers         # (pictures, 2)


@dataclass
class FootAtBall:
    """The foot that played the ball."""

    foot: int           # 0 left, 1 right
    miss: float         # metres from the ball to its line of sight, the worst of the views that are sure
    views: int          # from how many places it was surely seen

    @property
    def is_measured(self) -> bool:
        """Whether the pictures alone say where the foot was."""
        return self.views >= VIEWS_THAT_MEASURE


def foot_at_ball(touch: Touch, sights: Sights, places: list[int], step: float) -> FootAtBall | None:
    """The foot that played the ball, or None if neither is near it or neither clearly nearer.

    places: for every view, the number of the place it looks from. step: seconds between instants.
    Every view that is sure of a foot must have it near the ball: one that has it elsewhere speaks against it.
    """
    near = np.abs(sights.instant - touch.instant) * step <= TOUCH_MAY_BE_OFF + 1e-6
    found = [ankle_near_ball(foot, near, sights, places) for foot in (0, 1)]
    known = [each for each in found if each is not None]
    if not known:
        return None
    best = min(known, key=lambda each: each.miss)
    other = found[1 - best.foot]
    if best.miss > NEAR_BALL or other is not None and other.miss - best.miss < CLEARLY_NEARER:
        return None
    return best


def ankle_near_ball(foot: int, near: NDArray[np.bool_], sights: Sights, places: list[int],
                    ) -> FootAtBall | None:
    """How near the ball the sure views have one ankle at some moment of the touch; None if no view is sure."""
    misses, seen_from = [], set()
    for view in np.unique(sights.view[near]):
        pictures = np.flatnonzero(near & (sights.view == view))
        # the middle one: a single sure picture among guesses is a guess too
        if np.median(sights.confidence[pictures, foot]) < SURE_JOINT:
            continue
        sure = pictures[sights.confidence[pictures, foot] >= SURE_JOINT]
        misses.append(float(sights.misses[sure, foot].min()))
        seen_from.add(places[view])
    if not misses:
        return None
    return FootAtBall(foot, max(misses), len(seen_from))
