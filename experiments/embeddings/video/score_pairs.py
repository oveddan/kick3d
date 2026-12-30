"""Lay every shot on every other shot and store how well it went.

From the project root, after follow_kicker.py and embed_frames.py (no calls are made here):
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/video/score_pairs.py

Writes out/pairs.json (not in git): a row for each pair of shots, way of describing them and way of
choosing the film rate. See `PairScore`. tables.py makes the tables from it.
"""
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np

import alignment
import kicks
from timelines import NARROW_TIMELINES, WIDE_TIMELINES, Timeline

PAIRS_FILE = kicks.OUT / "pairs.json"

NARROW, WIDE = "narrow", "wide"

# What two shots have in common.
SAME_KICK = "same kick"
OTHER_CLIP = "other clip"
NO_KICK = "same clip, one without a kick"

# How the film rate is chosen.
STORED_SPEED = "stored speed"       # the run's speeds; real time where it has none
SEARCHED_SPEED = "searched speed"   # that, times each of RATE_CHANGES: whichever matches best
RATE_CHANGES = [1 / 3, 1 / 2, 2 / 3, 1.0, 3 / 2, 2.0, 3.0]


@dataclass(frozen=True)
class PairScore:
    """How the first shot was laid on the second. Errors are None without two contact frames."""
    stretch: str                    # NARROW or WIDE
    description: str                # a name in TIMELINES
    relation: str
    speed_choice: str
    first: str                      # shot names
    second: str
    both_checked: bool              # both contact frames were checked by hand
    similarity: float
    error_frames: float | None      # of the second film; positive: laid too late
    error_seconds: float | None     # of real time, where the second shot's speed is stored
    chance_within: dict[str, float] | None  # {"2": share of all starts within 2 frames, "5": ...}
    chance_middle_error: float | None       # frames; the middle over all starts


CLOSE_ERRORS = [2, 5]               # frames; what counts as a hit


def main() -> None:
    """Score all pairs of both stretches."""
    scores = [
        *score_stretch(NARROW),
        *score_stretch(WIDE),
    ]
    PAIRS_FILE.write_text(json.dumps([asdict(score) for score in scores]))
    print(f"{len(scores)} scores stored")


def load_scores() -> list[PairScore]:
    """The stored scores."""
    return [PairScore(**row) for row in json.loads(PAIRS_FILE.read_text())]


def score_stretch(stretch: str) -> Iterator[PairScore]:
    """All pairs, for every description of one stretch."""
    makers = NARROW_TIMELINES if stretch == NARROW else WIDE_TIMELINES
    for description, make in makers.items():
        made = [make(shot) for shot in kicks.all_shots() if shot.contact or not shot.is_kick]
        timelines = [timeline for timeline in made if timeline is not None]
        print(f"{stretch}, {description}: {len(timelines)} shots", flush=True)
        for first, second in combinations(timelines, 2):
            yield from score_pair(stretch, description, first, second)


def score_pair(stretch: str, description: str, first: Timeline,
               second: Timeline) -> Iterator[PairScore]:
    """The scores of one pair: none for pairs that no table uses."""
    relation = relation_of(first.shot, second.shot)
    if relation is None:
        return
    # A searched speed is only of interest for lining up, not for telling kicks apart.
    choices = [STORED_SPEED, SEARCHED_SPEED] if relation == SAME_KICK else [STORED_SPEED]
    for speed_choice in choices:
        match = best_match(first, second, film_rates(first.shot, second.shot, speed_choice))
        yield PairScore(
            stretch=stretch, description=description, relation=relation,
            speed_choice=speed_choice, first=first.shot.name, second=second.shot.name,
            both_checked=is_checked(first.shot) and is_checked(second.shot),
            similarity=match.similarity,
            **errors_of(match, first, second),
        )


def relation_of(first: kicks.Shot, second: kicks.Shot) -> str | None:
    """What the pair is used for; None for nothing."""
    if first.is_kick and second.is_kick:
        return SAME_KICK if first.clip == second.clip else OTHER_CLIP
    if first.clip == second.clip and (first.is_kick or second.is_kick):
        return NO_KICK
    return None


def is_checked(shot: kicks.Shot) -> bool:
    """Whether a person checked its contact frame."""
    return shot.checked_contact is not None


# ---- laying one on the other
def film_rates(first: kicks.Shot, second: kicks.Shot, speed_choice: str) -> list[float]:
    """Frames of the second film for one frame of the first, all that are to be tried."""
    seconds_of_first_frame = first.known_speed / first.frames_per_second
    seconds_of_second_frame = second.known_speed / second.frames_per_second
    stored_rate = seconds_of_first_frame / seconds_of_second_frame
    if speed_choice == STORED_SPEED:
        return [stored_rate]
    return [stored_rate * change for change in RATE_CHANGES]


def best_match(first: Timeline, second: Timeline, rates: list[float]) -> alignment.Match:
    """The best offset; the first shot is also tried as seen from the other side."""
    sides = [rows for rows in (first.rows, first.mirrored_rows) if rows is not None]
    matches = [alignment.find_best_offset(rows, second.rows, rates) for rows in sides]
    return max(matches, key=alignment.similarity_of)


# ---- compared with the contact frames
def errors_of(match: alignment.Match, first: Timeline, second: Timeline) -> dict[str, object]:
    """The fields of `PairScore` that need a contact frame inside both stretches."""
    if not (shows_contact(first) and shows_contact(second)):
        return dict(error_frames=None, error_seconds=None, chance_within=None,
                    chance_middle_error=None)
    error = contact_error(match, first, second)
    rate = film_rates(first.shot, second.shot, STORED_SPEED)[0]
    all_starts = alignment.possible_starts(len(first.rows), len(second.rows), rate)
    chance_errors = np.abs([
        contact_error(alignment.Match(0, start, rate), first, second) for start in all_starts])
    return dict(
        error_frames=error,
        error_seconds=error / second.shot.frames_per_second * second.shot.known_speed,
        chance_within={str(limit): float((chance_errors <= limit).mean())
                       for limit in CLOSE_ERRORS},
        chance_middle_error=float(np.median(chance_errors)),
    )


def shows_contact(timeline: Timeline) -> bool:
    """Whether the trusted contact frame lies inside the stretch."""
    contact = timeline.shot.contact
    return contact is not None and 0 <= contact - timeline.first_frame < len(timeline.rows)


def contact_error(match: alignment.Match, first: Timeline, second: Timeline) -> float:
    """Where the match puts the first shot's contact, less where the second's is; frames."""
    row_in_first = first.shot.contact - first.first_frame
    row_in_second = second.shot.contact - second.first_frame
    return match.position_of(row_in_first) - row_in_second


if __name__ == "__main__":
    main()
