"""Which of the spots others_who.py found are the same man. Used by others_follow.py."""
from statistics import median

from clip import CLIP
from others_who import TIME_STEP, WHITE_SHIRT, Spot, ground_distance
from scene_types import Metres, Point3D, Seconds

# Every number below was chosen by hand on this clip.
LONGEST_UNSEEN = CLIP.longest_unseen  # seconds between two spots
LARGEST_JUMP = 0.9  # metres in one TIME_STEP from where his speed puts him
JUMP_WITHOUT_SPEED = 2  # times that, while he has one spot only and so no speed
FEWEST_SPOTS = 3
NEAR_PLAY = 10.0  # metres from the ball or the scorer, at his nearest


def link_spots(spots: list[Spot]) -> list[list[Spot]]:
    """The spots of each man, in order of time."""
    men = []
    for seconds in sorted({spot["t"] for spot in spots}):
        here = [spot for spot in spots if spot["t"] == seconds]
        owners = find_owners(men, here, seconds)
        for index, spot in enumerate(here):
            if index in owners:
                man, step_off = owners[index]
                men[man].append(Spot(**spot, step_off=step_off))
            else:
                men.append([spot])
    return men


def find_owners(
        men: list[list[Spot]], here: list[Spot],
        seconds: Seconds) -> dict[int, tuple[int, Metres]]:
    """{spot: (the man it belongs to, metres from where he should be)}, all as places in the lists.

    The nearest pair is taken first; each man and each spot is used once.
    """
    pairs = []
    for man, man_spots in enumerate(men):
        if seconds - man_spots[-1]["t"] > LONGEST_UNSEEN:
            continue
        expected = expected_hips(man_spots, seconds)
        for index, spot in enumerate(here):
            if CLIP.link_by_shirt and wears_white(man_spots[-1]) != wears_white(spot):
                continue
            step_off = ground_distance(expected, spot["hips"])
            if step_off < largest_step_off(man_spots, seconds):
                pairs.append((step_off, man, index))
    owners = {}
    used_men = set()
    for step_off, man, index in sorted(pairs):
        if man not in used_men and index not in owners:
            used_men.add(man)
            owners[index] = (man, step_off)
    return owners


def wears_white(spot: Spot) -> bool:
    """Whether the shirt is white in the middle one of the views that met him there."""
    return median(min(view["bgr"]) for view in spot["views"].values()) > WHITE_SHIRT


def expected_hips(spots: list[Spot], seconds: Seconds) -> Point3D:
    """Where a man's hips should be, carried on by his speed between his last two spots."""
    last = spots[-1]
    if len(spots) == 1:
        return last["hips"]
    before = spots[-2]
    velocity = (last["hips"] - before["hips"]) / (last["t"] - before["t"])
    return last["hips"] + velocity * (seconds - last["t"])


def largest_step_off(spots: list[Spot], seconds: Seconds) -> Metres:
    """How far from there he may be: more after a longer time, and while his speed is not known."""
    without_speed = JUMP_WITHOUT_SPEED if len(spots) == 1 else 1
    return LARGEST_JUMP * without_speed * (seconds - spots[-1]["t"]) / TIME_STEP


def nearest_to_play(spots: list[Spot]) -> Metres:
    """How near a man came to the ball or the scorer."""
    return min(spot["near"] for spot in spots)


def is_counted(spots: list[Spot]) -> bool:
    """Whether a man was met often enough, and came near enough to the play."""
    return len(spots) >= FEWEST_SPOTS and nearest_to_play(spots) <= NEAR_PLAY
