"""Which foot played the ball at a touch, and whether the pictures alone say where that foot was.

    played = foot_at_ball(touch, sights, places)

A ball that two views see has a place in 3D. The foot that plays it is there too, so where one view alone
sees that foot, the ball says how far along the line of sight it is. Where two views see the foot well, they
have measured it: then only which foot it was is said here, and nothing is moved.

The foot that played it is the one that swings: its ankle moves clearly faster than the other's just before the
touch, while the standing foot is planted. The speed is measured in the picture against the ball's place on the
pitch, in metres at his distance, so neither a camera that turns nor its zoom counts. Four things speak against it,
and then nobody knows:
  its line of sight does not pass near the ball, or the other foot's passes clearly nearer
  two views have different feet swinging
  the other foot is clearly the faster just after the touch: the touch is a picture off, and what moved before it was
  the standing foot landing
  no view measures the speed of both feet: it needs three pictures, whatever their number a second
A foot that is only nearer the ball is no answer, as in a dribble: beside a kicked ball that is the standing foot
until the last picture. That rule was tried where two views see both feet. In the stored runs it
added one dribble, and wrong feet where the clocks were a picture off.

The limits were chosen on the shots, and on the passes that three views settle, of all stored runs: 69 of them with
a place of the ball, but only 9 different kicks. Asked of all views and of each view alone, with every picture,
every second and every third one, and with the clocks a sixtieth of a second off, no answer was wrong; nor with
SWINGS_FASTER anywhere from 2 to 5.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Numbers = NDArray[np.float64]

SURE_JOINT = 0.3        # the pose model's confidence: below it an ankle is a guess (as in workflows_run/run.py)
TOUCH_MAY_BE_OFF = 0.04     # seconds: the ball is placed this often, so a touch is known no better
NEAR_BALL = 0.45        # metres from the ball's centre to the line of sight through the ankle: at the touch it is
#                         within 0.30, and at 10 m/s 0.2 m further off one picture earlier
CLEARLY_NEARER = 0.15   # metres by which the other foot must be nearer to speak against the swinging one
SWING_LASTS = 0.08      # seconds before the touch in which a foot's speed is measured, or a little more: from the
#                         first picture at least so long before it
SWING_BEGINS = 0.14     # seconds before the touch: no speed is measured from a picture older than this
SWINGS_FASTER = 3.0     # m/s by which the swinging foot must be faster than the other
PICTURES_FOR_SPEED = 3  # so many at least: fewer give one step, which a single wrong joint spoils
VIEWS_THAT_MEASURE = 2  # from different places: with so many, the foot needs no ball


@dataclass
class Touch:
    """One touch of the ball."""

    instant: float      # when, in instants from the first
    place: Numbers      # (3,), of the ball's centre, metres
    miss: float         # metres by which that place may be off


@dataclass
class Sights:
    """Both ankles, left then right, in every picture near a touch."""

    view: NDArray[np.int64]     # (pictures,)
    instant: Numbers            # (pictures,), when it was taken
    from_ball: Numbers          # (pictures, 2, 2), from the ball to the ankle in the picture, metres at the ball
    confidence: Numbers         # (pictures, 2)

    @property
    def misses(self) -> Numbers:
        """(pictures, 2), metres from the ball to the line of sight."""
        return np.linalg.norm(self.from_ball, axis=-1)


@dataclass
class FootAtBall:
    """The foot that played the ball."""

    foot: int           # 0 left, 1 right
    miss: float         # metres from the ball to its line of sight, the worst of the views that are sure
    views: int          # from how many places it was surely seen
    is_placed: bool = False     # whether the solver has put it at the ball

    @property
    def is_measured(self) -> bool:
        """Whether the pictures alone say where the foot was."""
        return self.views >= VIEWS_THAT_MEASURE


def foot_at_ball(touch: Touch, sights: Sights, places: list[int], step: float) -> FootAtBall | None:
    """The foot that played the ball, or None if the two signs do not settle it. See the top of this file.

    places: for every view, the number of the place it looks from. step: seconds between instants.
    Every view that is sure of a foot must have it near the ball: one that has it elsewhere speaks against it.
    """
    since_touch = (sights.instant - touch.instant) * step
    near = np.abs(since_touch) <= TOUCH_MAY_BE_OFF + 1e-6
    found = [ankle_near_ball(foot, near, sights, places) for foot in (0, 1)]
    speeds = speeds_before(sights, since_touch)
    swinging = {int(right > left) for left, right in speeds.values() if abs(right - left) >= SWINGS_FASTER}
    if len(swinging) != 1:
        return None
    foot = swinging.pop()
    played, other = found[foot], found[1 - foot]
    if played is None or played.miss > NEAR_BALL or other_swings_after(foot, sights, since_touch):
        return None
    return None if other is not None and played.miss - other.miss >= CLEARLY_NEARER else played


def speeds_before(sights: Sights, since_touch: Numbers) -> dict[int, tuple[float, float]]:
    """How fast the left and the right ankle move before the touch, m/s, in every view that measures both."""
    speeds = {}
    for view in np.unique(sights.view):
        pictures = pictures_of_swing(np.flatnonzero(sights.view == view), since_touch)
        left, right = (ankle_speed(sights, since_touch, pictures, foot) for foot in (0, 1))
        if left is not None and right is not None:
            speeds[int(view)] = (left, right)
    return speeds


def pictures_of_swing(pictures: NDArray[np.int64], since_touch: Numbers) -> NDArray[np.int64]:
    """Those of one view's pictures that show the swing, in order: from the last one at least SWING_LASTS before
    the touch, so that a view with few pictures a second has as long a swing as one with many. None where the
    view has no picture so early, or only a much older one."""
    pictures = pictures[since_touch[pictures] <= 1e-6]
    pictures = pictures[np.argsort(since_touch[pictures])]
    early = np.flatnonzero(since_touch[pictures] <= -SWING_LASTS + 1e-6)
    if not len(early) or since_touch[pictures[early[-1]]] < -SWING_BEGINS - 1e-6:
        return pictures[:0]
    return pictures[early[-1]:]


def ankle_speed(sights: Sights, since_touch: Numbers, pictures: NDArray[np.int64], foot: int) -> float | None:
    """How fast one ankle moves across one view, m/s; None if the view is not sure of it."""
    sure = pictures[sights.confidence[pictures, foot] >= SURE_JOINT]
    if len(sure) < PICTURES_FOR_SPEED or 2 * len(sure) < len(pictures):
        return None
    steps = np.linalg.norm(np.diff(sights.from_ball[sure, foot], axis=0), axis=1)
    return middle_speed(steps / np.diff(since_touch[sure]))


def middle_speed(speeds: Numbers) -> float:
    """The middle one of an ankle's steps, the slower of two: a joint wrong in one picture makes two of them huge."""
    return float(np.sort(speeds)[(len(speeds) - 1) // 2])


def other_swings_after(foot: int, sights: Sights, since_touch: Numbers) -> bool:
    """Whether some view has the other foot moving clearly faster just after the touch. A foot that kicks goes on
    and the standing one stays, so then the touch is a picture off, and what swung was the standing foot landing."""
    for view in np.unique(sights.view):
        sure = np.flatnonzero((sights.view == view) & (sights.confidence >= SURE_JOINT).all(axis=1)
                              & (since_touch >= -1e-6) & (since_touch <= SWING_LASTS + 1e-6))
        if len(sure) < 2:
            continue
        sure = sure[np.argsort(since_touch[sure])]
        steps = np.linalg.norm(np.diff(sights.from_ball[sure], axis=0), axis=-1)
        speeds = steps / np.diff(since_touch[sure])[:, None]
        if middle_speed(speeds[:, 1 - foot]) - middle_speed(speeds[:, foot]) >= SWINGS_FASTER:
            return True
    return False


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
