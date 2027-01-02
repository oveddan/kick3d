"""The contact frame of one shot, read off the ball's and the boot's own motion in the picture.

Two signs must agree: the ball's motion changes at once, and the kicking boot is then at the ball.
Either alone misleads: a boot also passes over a ball without playing it, and a ball also bounces or
hits a post. Everything is in pixels of the picture, so no camera is needed. A steady turn of the
camera adds the same speed before and after the kick and does not show as a change.

`contact_from_ball_and_boot` looks at the pictures (contact_by_ball_looks.py); `contact_from_looks`
and all it uses are plain arithmetic on what was seen.
"""
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

Look = dict[str, Any]  # one picture, as contact_by_ball_looks.look_at_stretch gives it
Points = NDArray[np.float64]  # shape (pictures, 2), pixels; NaN where nothing was seen
Box = list[float]  # left, top, right, bottom in pixels

SECONDS_BEFORE, SECONDS_AFTER = 1.5, 1.0  # of the rough frame: the pictures looked at

# Limits in seconds follow the film's frame rate. Those in pictures do not: they say how exactly a
# frame can be read, and were tried on films of 24 to 60 pictures a second.

# The size of a ball, and which finds can be one.
BALL_IN_HEIGHTS = 0.12  # a ball's width against a player's height in the picture
SURE_FIND = 0.6  # confidence, 0 to 1: such finds near the kicker say how large the ball is
FEWEST_SURE_FINDS = 5
SMALLEST_BALL, LARGEST_BALL = 0.45, 2.2  # the short side of a find, in balls
LONGEST_STREAK = 5.0  # its long side, in balls

# Following one ball through the finds of all pictures.
FASTEST_BALL = 180.0  # balls a second, about 40 m/s
LONGEST_HOLE = 0.35  # seconds without a find, within one track
TRUST_IN_SAM3 = 0.6  # its confidence counts this much of the detector's
WORTH_OF_BEING_NEAR = 0.5  # what a find at the boot is worth more than one far off
NEAR_FADES_IN = 2.5  # balls
COST_OF_FASTEST = 0.8  # of a step at FASTEST_BALL
COST_OF_MISSED_PICTURE = 0.03
COST_OF_TURN = 0.5  # of a speed change of TURN_OF_ONE balls a picture, at most this much
TURN_OF_ONE = 3.0

# The change of speed.
HALF_WINDOWS = (0.08, 0.15, 0.3)  # seconds before and after a moment, the ball in straight lines
FEWEST_PICTURES_A_SIDE = 3
LEAST_SHARE_SEEN = 0.5  # of the pictures on either side: a few finds far apart can be anything
MOMENTS_IN_PICTURE = 4  # the moment of the change is found to a quarter of a picture
NOISE = 0.12  # balls: how well a find's middle is known
LEAST_CHANGE = 0.8  # balls: what the change adds up to over the window
LEAST_CLEARNESS = 4.0  # times the misfit of the two lines
AS_GOOD = 1.6  # a moment whose misfit is less than this times the best could be it too
LEAST_SECONDS_APART = 0.1  # of two different changes

# The boot.
BOOT_AT_BALL = 1.5  # balls from the ball's middle to the line from ankle to toe
NEAR_KICKER = 6.0  # balls: within a player's reach, so perhaps a boot that the pose model misplaced
LEFT_THE_BOOT = 2.0  # balls: a kicked ball gets at least so far from the boot
SECONDS_TO_LEAVE = 0.5
CLOSEST_ROUND_CHANGE = 4  # pictures
SAME_DISTANCE = 0.35  # balls more than the least: still at its closest
FURTHEST_APART = 3  # pictures between the two signs when they agree
LONGEST_GAP_BRIDGED = 6  # pictures: a boot or ball not seen for so long is taken from both sides

# The verdict.
NEAR_ROUGH_FADES_IN = 0.35  # seconds: how fast a change counts for less away from the rough frame
FURTHEST_FROM_ROUGH = 0.6  # seconds: further off it may be another touch than the one meant
WORTH_OF_STAYING = 0.5  # of a change after which the ball stays at the boot: a touch, not a kick
AS_STRONG = 0.6  # another change that counts this share of the chosen one: which one is the kick?
CLEAR_ENOUGH = 10.0  # the clearness of a change that is believed
LONGEST_SURE_INTERVAL = 7  # pictures
MOST_HIDDEN = 4  # pictures without the ball just at the change, or without the boot


class Change(NamedTuple):
    """The ball's motion changes here."""

    moment: float  # in frames
    first: float  # the moments that explain the track nearly as well
    last: float
    speed_change: float  # balls a picture
    clearness: float  # what it adds up to, against the misfit
    distance: float  # balls from the boot to the ball, at its closest round this moment
    closest_first: float  # the frames at which the boot is at its closest
    closest_last: float
    foot: int  # 0 left, 1 right
    leaves: bool  # whether the ball gets away from that boot afterwards


class Evidence(NamedTuple):
    """The signs, one number a picture. Distances in balls, NaN where something was not seen."""

    frames: NDArray[np.int64]
    ball: Points
    ball_width: float  # pixels
    ankles: NDArray[np.float64]  # shape (pictures, 2 feet, 2)
    toes: NDArray[np.float64]
    distance: NDArray[np.float64]  # shape (pictures, 2 feet)
    speed: NDArray[np.float64]  # balls a picture


class Contact(NamedTuple):
    """The answer for one shot."""

    frame: int | None  # the best guess, also where the verdict is "uncertain"
    first: int | None  # the contact is not before this frame
    last: int | None  # nor after this one
    verdict: str  # "found", "uncertain" or "not found"
    why: str | None  # what is missing, where it is not "found"
    foot: str | None  # "left" or "right", as the pose model names it in the first picture
    changes: list[Change]  # every change of the ball's motion with a boot at the ball
    evidence: Evidence | None


def contact_from_ball_and_boot(film: Any, shot_first: int, shot_last: int, rough_frame: int,
                               kicker_box: Box, box_frame: int | None = None,
                               ask: Any = None) -> Contact:
    """Where the kicker's boot meets the ball in one shot of a video.

    film: opened by contact_by_ball_looks.open_film. rough_frame: near the kick; kicker_box: the
    kicker in box_frame (without it, in rough_frame). ask: asks a hosted Workflow definition;
    without it, Roboflow through the key helper.
    """
    import contact_by_ball_looks as looks
    first = max(shot_first, rough_frame - round(SECONDS_BEFORE * film.fps))
    last = min(shot_last, rough_frame + round(SECONDS_AFTER * film.fps))
    start = min(max(rough_frame if box_frame is None else box_frame, first), last)
    seen = looks.look_at_stretch(film, first, last, start, kicker_box, ask or looks.ask_hosted)
    return contact_from_looks(seen, film.fps, rough_frame)


def contact_from_looks(looks: list[Look], frames_per_second: float, rough_frame: int) -> Contact:
    """The contact frame from what was seen in consecutive pictures.

    rough_frame only says which of several touches is meant: one near it counts for more.
    """
    width = width_of_ball(looks)
    if width is None:
        return nothing("the kicker was not found")
    track = follow_ball(looks, width, frames_per_second)
    if len(track) < 2 * FEWEST_PICTURES_A_SIDE:
        return nothing("the ball was not detected near the kicker")
    evidence = gather(looks, track, width)
    changes = find_changes(evidence, frames_per_second)
    if not changes:
        return nothing("the ball's speed does not change", evidence)
    at_boot = ([change for change in changes if change.distance <= BOOT_AT_BALL]
               or [change for change in changes if change.distance <= NEAR_KICKER])
    if not at_boot:
        return nothing("no boot is near the ball when its speed changes", evidence)
    counts = [how_much_it_counts(change, rough_frame, frames_per_second) for change in at_boot]
    contact = decide(at_boot, counts, evidence)
    away = abs(contact.frame - rough_frame) / frames_per_second
    if contact.verdict == "found" and away > FURTHEST_FROM_ROUGH:
        return contact._replace(verdict="uncertain", why="%.1f s from the rough frame" % away)
    return contact


def nothing(why: str, evidence: Evidence | None = None) -> Contact:
    """No contact."""
    return Contact(None, None, None, "not found", why, None, [], evidence)


# ---- the ball

def width_of_ball(looks: list[Look]) -> float | None:
    """How wide the ball should be, in pixels: as the sure finds near him, else from his height."""
    heights = [max(look["box"][2] - look["box"][0], look["box"][3] - look["box"][1])
               for look in looks if look["box"]]
    if not heights:
        return None
    by_height = BALL_IN_HEIGHTS * float(np.median(heights))
    if by_height <= 0:
        return None
    sure = [ball["short"] for look in looks for ball in look["balls"]
            if ball["conf"] >= SURE_FIND and ball["by"] == "detector"
            and SMALLEST_BALL <= ball["short"] / by_height <= LARGEST_BALL]
    return float(np.median(sure)) if len(sure) >= FEWEST_SURE_FINDS else by_height


def follow_ball(looks: list[Look], width: float, frames_per_second: float
                ) -> dict[int, dict[str, Any]]:
    """{frame: the find that is the ball}: of all ways through the finds, the one that is best seen,
    nearest the kicker's boots and smoothest. A spare ball he does not come near loses."""
    step_limit = FASTEST_BALL / frames_per_second * width  # pixels from one picture to the next
    longest_hole = max(3, round(LONGEST_HOLE * frames_per_second))
    finds: list[tuple[int, NDArray[np.float64], float, dict[str, Any]]] = []
    for look in looks:
        for ball in look["balls"]:
            if (SMALLEST_BALL * width <= ball["short"] <= LARGEST_BALL * width
                    and ball["long"] <= LONGEST_STREAK * width):
                finds.append((look["frame"], np.array(ball["xy"], float),
                              worth_of_find(ball, look, width), ball))
    # Each find keeps the best way that ends in it, with its value and its speed.
    best: list[tuple[float, int | None, NDArray[np.float64]]] = []
    for number, (frame, place, worth, _) in enumerate(finds):
        chosen: tuple[float, int | None, NDArray[np.float64]] = (worth, None, np.full(2, np.nan))
        for before in range(number - 1, -1, -1):
            pictures = frame - finds[before][0]
            if pictures > longest_hole:
                break
            step = (place - finds[before][1]) / max(pictures, 1)
            share = float(np.linalg.norm(step)) / step_limit
            if pictures == 0 or share > 1:
                continue
            value, _, step_before = best[before]
            turn = float(np.linalg.norm(step - step_before)) / width / TURN_OF_ONE
            value += (worth - COST_OF_FASTEST * share - COST_OF_MISSED_PICTURE * (pictures - 1)
                      - COST_OF_TURN * (0.0 if np.isnan(turn) else min(turn, 1.0)))
            if value > chosen[0]:
                chosen = value, before, step
        best.append(chosen)
    if not finds:
        return {}
    at: int | None = max(range(len(finds)), key=lambda number: best[number][0])
    track = {}
    while at is not None:
        track[finds[at][0]] = finds[at][3]
        at = best[at][1]
    return dict(sorted(track.items()))


def worth_of_find(ball: dict[str, Any], look: Look, width: float) -> float:
    """How much one find speaks for being the ball in play: seen surely, and near a boot."""
    sure = ball["conf"] * (1.0 if ball["by"] == "detector" else TRUST_IN_SAM3)
    away = min((distance_to_boot(np.array(ball["xy"], float), ankle, toe)
                for ankle, toe in zip(look["ankles"], look["toes"]) if ankle), default=np.inf)
    return sure + WORTH_OF_BEING_NEAR * float(np.exp(-away / width / NEAR_FADES_IN))


def distance_to_boot(ball: NDArray[np.float64], ankle: Any, toe: Any) -> float:
    """Pixels from the ball's middle to the line from ankle to toe; to the ankle without a toe."""
    start = np.array(ankle, float)
    along = np.array(ankle if toe is None or np.isnan(toe).any() else toe, float) - start
    length = float(along @ along)
    share = float(np.clip((ball - start) @ along / length, 0, 1)) if length > 0 else 0.0
    return float(np.linalg.norm(ball - start - share * along))


def gather(looks: list[Look], track: dict[int, dict[str, Any]], width: float) -> Evidence:
    """The places of ball and boots in every picture, and what follows from them."""
    frames = np.array([look["frame"] for look in looks])
    ball = np.array([track[frame]["xy"] if frame in track else [np.nan] * 2 for frame in frames],
                    float)
    ankles, toes = (np.array([[foot or [np.nan] * 2 for foot in look[part]] for look in looks],
                             float) for part in ("ankles", "toes"))
    ankles, toes = same_sides(ankles, toes)
    ankles, toes = without_outliers(ankles, width), without_outliers(toes, width)
    bridged_ball = bridged(ball)
    bridged_ankles = np.stack([bridged(ankles[:, foot]) for foot in range(2)], axis=1)
    distance = np.array([[
        np.nan if np.isnan(place).any() or np.isnan(ankle).any()
        else distance_to_boot(place, ankle, toe) / width
        for ankle, toe in zip(feet, tips)]
        for place, feet, tips in zip(bridged_ball, bridged_ankles, toes)])
    speed = np.full(len(frames), np.nan)
    speed[1:] = np.linalg.norm(np.diff(bridged_ball, axis=0), axis=1) / width
    return Evidence(frames, ball, width, ankles, toes, distance, speed)


def same_sides(ankles: NDArray[np.float64], toes: NDArray[np.float64]
               ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The feet with left and right exchanged wherever that makes them move less from the picture
    before: the pose model mixes them up now and then."""
    ankles, toes = ankles.copy(), toes.copy()
    last = ankles[0].copy()
    for number in range(1, len(ankles)):
        kept = np.nansum(np.linalg.norm(ankles[number] - last, axis=1))
        exchanged = np.nansum(np.linalg.norm(ankles[number][::-1] - last, axis=1))
        both_known = not np.isnan(ankles[number]).any() and not np.isnan(last).any()
        if both_known and exchanged < kept:
            ankles[number], toes[number] = ankles[number][::-1].copy(), toes[number][::-1].copy()
        seen = ~np.isnan(ankles[number]).any(axis=1)
        last[seen] = ankles[number][seen]
    return ankles, toes


def without_outliers(feet: NDArray[np.float64], width: float) -> NDArray[np.float64]:
    """Places that jump away from both neighbors, which agree with each other, are dropped."""
    cleaned = feet.copy()
    before, here, after = feet[:-2], feet[1:-1], feet[2:]
    between = (before + after) / 2
    jump = np.linalg.norm(here - between, axis=2)
    spread = np.linalg.norm(after - before, axis=2)
    cleaned[1:-1][jump > spread + width] = np.nan
    return cleaned


def bridged(places: Points) -> Points:
    """Short holes filled on a straight line; longer ones stay NaN."""
    filled = places.copy()
    seen = np.flatnonzero(~np.isnan(places).any(axis=1))
    for start, end in zip(seen, seen[1:]):
        if 1 < end - start <= LONGEST_GAP_BRIDGED + 1:
            share = np.arange(1, end - start)[:, None] / (end - start)
            filled[start + 1:end] = (1 - share) * places[start] + share * places[end]
    return filled


# ---- the change of speed

def find_changes(evidence: Evidence, frames_per_second: float) -> list[Change]:
    """Every moment at which the ball's motion clearly changes, the strongest first."""
    found: list[Change] = []
    for seconds in HALF_WINDOWS:
        half = max(FEWEST_PICTURES_A_SIDE + 1, round(seconds * frames_per_second))
        found += changes_in_window(evidence, half, frames_per_second)
    apart = max(3.0, LEAST_SECONDS_APART * frames_per_second)
    kept: list[Change] = []
    for change in sorted(found, key=lambda change: -change.clearness):
        if all(abs(change.moment - other.moment) > apart for other in kept):
            kept.append(change)
    return sorted(kept, key=lambda change: -change.speed_change)


def changes_in_window(evidence: Evidence, half: int, frames_per_second: float) -> list[Change]:
    """The changes seen with this many pictures on either side.

    Round each moment the ball is taken to move in two straight lines that meet there. The moment
    with the least misfit is where the motion changes, also if the ball was not seen just then.
    """
    seen = ~np.isnan(evidence.ball).any(axis=1)
    frames, places = evidence.frames[seen].astype(float), evidence.ball[seen] / evidence.ball_width
    moments = np.arange(frames[0], frames[-1] + 1e-6, 1 / MOMENTS_IN_PICTURE)
    misfit = np.full(len(moments), np.inf)
    change = np.zeros(len(moments))
    for number, moment in enumerate(moments):
        fitted = two_lines(frames, places, moment, half)
        if fitted is not None:
            misfit[number], change[number] = fitted
    clearness = change * half / np.hypot(misfit, NOISE)
    good = (change * half >= LEAST_CHANGE) & (clearness >= LEAST_CLEARNESS)
    found = []
    for number in np.flatnonzero(good):
        near = np.abs(moments - moments[number]) <= half / 2
        if clearness[number] < clearness[near].max():
            continue
        could_be = near & good & (np.hypot(misfit, NOISE)
                                  <= AS_GOOD * np.hypot(misfit[number], NOISE))
        best = moments[number]
        closest = closest_boot(evidence, best)
        if closest is not None:
            found.append(Change(float(best), float(moments[could_be].min()),
                                float(moments[could_be].max()), float(change[number]),
                                float(clearness[number]), *closest,
                                leaves_boot(evidence, best, closest[3], frames_per_second)))
    return found


def two_lines(frames: NDArray[np.float64], places: Points, moment: float, half: int
              ) -> tuple[float, float] | None:
    """(misfit in balls, change of speed in balls a picture) of two lines that meet at a moment."""
    near = np.abs(frames - moment) <= half
    since = frames[near] - moment
    fewest = max(FEWEST_PICTURES_A_SIDE, LEAST_SHARE_SEEN * half)
    if min((since < 0).sum(), (since > 0).sum()) < fewest:
        return None
    parts = np.column_stack([np.ones(len(since)), np.minimum(since, 0), np.maximum(since, 0)])
    solved = np.linalg.lstsq(parts, places[near], rcond=None)[0]
    misses = np.linalg.norm(places[near] - parts @ solved, axis=1)
    free = max(len(since) - 3, 1)
    return float(np.sqrt((misses ** 2).sum() / free)), float(np.linalg.norm(solved[2] - solved[1]))


# ---- the boot

def closest_boot(evidence: Evidence, moment: float) -> tuple[float, float, float, int] | None:
    """(least distance, first and last frame at which it is that close, foot) round a moment."""
    near = np.abs(evidence.frames - moment) <= CLOSEST_ROUND_CHANGE
    distance = evidence.distance[near]
    if np.isnan(distance).all():
        return None
    foot = int(np.nanargmin(np.nanmin(np.where(np.isnan(distance), np.inf, distance), axis=0)))
    least = float(np.nanmin(distance[:, foot]))
    close = evidence.frames[near][distance[:, foot] <= least + SAME_DISTANCE]
    return least, float(close.min()), float(close.max()), foot


def leaves_boot(evidence: Evidence, moment: float, foot: int, frames_per_second: float) -> bool:
    """Whether the ball gets away from this boot soon after a moment; also if it is not seen again."""
    after = ((evidence.frames > moment)
             & (evidence.frames <= moment + SECONDS_TO_LEAVE * frames_per_second))
    distance = evidence.distance[after, foot]
    return bool(np.isnan(distance).all() or np.nanmax(distance) >= LEFT_THE_BOOT)


def signs_apart(change: Change) -> float:
    """Pictures between the change of speed and the frames at which the boot is closest."""
    return max(change.closest_first - change.moment, change.moment - change.closest_last, 0.0)


def sure_interval(change: Change) -> tuple[int, int]:
    """The first and last frame that both signs allow; those of the speed alone if there is none."""
    first = max(change.first, change.closest_first)
    last = min(change.last, change.closest_last)
    if first > last:
        first, last = change.first, change.last
    return int(np.floor(first)), int(np.ceil(last))


# ---- the verdict

def how_much_it_counts(change: Change, rough_frame: int, frames_per_second: float) -> float:
    """What one change speaks for being the kick: strong, near the rough frame, and the ball is off."""
    away = abs(change.moment - rough_frame) / frames_per_second
    return (change.speed_change * float(np.exp(-away / NEAR_ROUGH_FADES_IN))
            * (1.0 if change.leaves else WORTH_OF_STAYING))


def decide(at_boot: list[Change], counts: list[float], evidence: Evidence) -> Contact:
    """The change that counts most is the kick. What speaks against it?

    at_boot: the changes with a boot at the ball; counts: how much each counts.
    """
    order = sorted(range(len(at_boot)), key=lambda number: -counts[number])
    kick = at_boot[order[0]]
    frames = evidence.frames
    frame = int(np.clip(round(kick.moment), frames[0], frames[-1]))
    first, last = sure_interval(kick)
    rivals = [at_boot[number] for number in order[1:]
              if counts[number] >= AS_STRONG * counts[order[0]]
              and not kick.first <= at_boot[number].moment <= kick.last]
    at_change = np.abs(frames - kick.moment) <= LONGEST_SURE_INTERVAL / 2
    ball_unseen = np.isnan(evidence.ball[at_change]).any(axis=1).sum()
    boot_unseen = np.isnan(evidence.ankles[at_change, kick.foot]).any(axis=1).sum()
    why = None
    if rivals:
        why = "two candidates: also at %s" % ", ".join(
            str(round(change.moment)) for change in rivals)
    elif kick.distance > BOOT_AT_BALL:
        why = "the ball's speed changes %.1f balls from the nearest boot" % kick.distance
    elif not kick.leaves:
        why = "the ball stays at the boot"
    elif kick.clearness < CLEAR_ENOUGH:
        why = "the change of speed is not clear"
    elif signs_apart(kick) > FURTHEST_APART:
        why = "the boot is closest %.0f pictures from the change of speed" % signs_apart(kick)
    elif ball_unseen > MOST_HIDDEN:
        why = "the ball is hidden just at the change of speed"
    elif boot_unseen > MOST_HIDDEN:
        why = "the boot is not seen just at the change of speed"
    elif last - first > LONGEST_SURE_INTERVAL:
        why = "the change of speed is spread over %d pictures" % (last - first)
    first, last = min(first, frame - 1), max(last, frame + 1)
    return Contact(frame, first, last, "uncertain" if why else "found", why,
                   ("left", "right")[kick.foot], [at_boot[number] for number in order],
                   evidence)
