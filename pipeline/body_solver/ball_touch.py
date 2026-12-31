"""Which foot played the ball at a touch, and whether the pictures alone say where that foot was.

    played = foot_at_ball(touch, sights, places)

A ball that two views see has a place in 3D. The foot that plays it is there too, so where one view alone
sees that foot, the ball says how far along the line of sight it is. Where two views see the foot well, they
have measured it: then only which foot it was is said here, and nothing is moved.

Two signs say which foot it was.
  near      the line of sight through its ankle passes the ball, clearly nearer than the other's
  swinging  its ankle moves clearly faster than the other's just before the touch: the standing foot is planted.
            Measured in the picture against the ball's place on the pitch, in metres at his distance, so neither
            a camera that turns nor its zoom counts
If a foot is swinging it is that one, unless its line is not near the ball, the other foot is clearly nearer, or two
views have different feet swinging: then nobody knows. If none is, as in a dribble, the nearer one counts, but only
where both feet are seen, also after the touch: before it the standing foot is the one beside the ball, and the
swinging one is often a blur that the pose model does not find.

The limits were chosen on the shots, and on the passes that three views settle, of all stored runs: 69 of them with
a place of the ball, but only 9 different kicks. Asked of all views, of each view alone and with the clocks a
picture off, no answer was wrong; nor with SWINGS_FASTER anywhere from 2 to 4.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Numbers = NDArray[np.float64]

SURE_JOINT = 0.3        # the pose model's confidence: below it an ankle is a guess (as in workflows_run/run.py)
TOUCH_MAY_BE_OFF = 0.04     # seconds: the ball is placed this often, so a touch is known no better
NEAR_BALL = 0.30        # metres from the ball's centre to the line of sight through the ankle
NEAR_BALL_SWINGING = 0.45   # the same for a swinging foot: at 10 m/s it is 0.2 m further off one picture earlier
CLEARLY_NEARER = 0.15   # metres by which one foot must be nearer than the other
SWING_LASTS = 0.08      # seconds before the touch in which a foot's speed is measured
SWINGS_FASTER = 3.0     # m/s by which the swinging foot must be faster than the other
PICTURES_FOR_SPEED = 3  # so many at least: fewer give one step, which a single wrong joint spoils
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
    swinging = swinging_feet(sights, since_touch)
    if len(swinging) > 1:
        return None
    if swinging:
        foot = swinging.pop()
        played, other = found[foot], found[1 - foot]
        if played is None or played.miss > NEAR_BALL_SWINGING:
            return None
        return None if other is not None and played.miss - other.miss >= CLEARLY_NEARER else played
    if found[0] is None or found[1] is None or not is_seen_after(sights, since_touch):
        return None
    best, other = sorted(found, key=lambda each: each.miss)
    return best if best.miss <= NEAR_BALL and other.miss - best.miss >= CLEARLY_NEARER else None


def swinging_feet(sights: Sights, since_touch: Numbers) -> set[int]:
    """The feet that some view, sure of both, has moving clearly faster than the other before the touch."""
    before = (since_touch >= -SWING_LASTS - 1e-6) & (since_touch <= 1e-6)
    swinging = set()
    for view in np.unique(sights.view[before]):
        pictures = np.flatnonzero(before & (sights.view == view))
        speeds = [ankle_speed(sights, since_touch, pictures, foot) for foot in (0, 1)]
        if None not in speeds and abs(speeds[1] - speeds[0]) >= SWINGS_FASTER:
            swinging.add(int(speeds[1] > speeds[0]))
    return swinging


def ankle_speed(sights: Sights, since_touch: Numbers, pictures: NDArray[np.int64], foot: int) -> float | None:
    """How fast one ankle moves across one view, m/s; None if the view is not sure of it.
    The middle of its steps, the slower of two: a joint that is wrong in one picture makes two of them huge."""
    if np.median(sights.confidence[pictures, foot]) < SURE_JOINT:
        return None
    sure = pictures[sights.confidence[pictures, foot] >= SURE_JOINT]
    if len(sure) < PICTURES_FOR_SPEED:
        return None
    sure = sure[np.argsort(since_touch[sure])]
    steps = np.linalg.norm(np.diff(sights.from_ball[sure, foot], axis=0), axis=1)
    speeds = np.sort(steps / np.diff(since_touch[sure]))
    return float(speeds[(len(speeds) - 1) // 2])


def is_seen_after(sights: Sights, since_touch: Numbers) -> bool:
    """Whether some view is sure of both ankles in a picture taken after the touch."""
    after = (since_touch > 0) & (since_touch <= TOUCH_MAY_BE_OFF + 1e-6)
    return bool((sights.confidence[after] >= SURE_JOINT).all(axis=1).any())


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
