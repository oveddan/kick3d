"""Slide one sequence of numbers along another and find where they match best.

Nothing here reads a file. A sequence has one row for every film frame and one column for every
feature; which feature a column holds does not matter, as long as both sequences agree.

A film rate is how many frames of the second film pass while one frame of the first passes: 1 if
both play equally fast, 2 if the second shows the same movement twice as slowly.
"""
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

SMALLEST_SHARED_PART = 0.6      # of the shorter sequence; chosen by hand before any scoring
NO_MATCH = -1.0                 # the lowest similarity there is

Sequence = NDArray[np.float64]      # shape (frames, features)
Positions = NDArray[np.float64]     # shape (count,): rows of the second sequence, also in between


class Match(NamedTuple):
    """One way of laying the first sequence on the second, and how well they agree there."""
    similarity: float           # -1 to 1; 1: the same movement
    start: float                # the row of the second sequence that the first one's row 0 falls on
    film_rate: float

    def position_of(self, row: float) -> float:
        """The row of the second sequence that shows what this row of the first one shows."""
        return self.start + self.film_rate * row


def find_best_offset(first: Sequence, second: Sequence, film_rates: list[float]) -> Match:
    """The match with the highest similarity, over every whole-frame start and every film rate."""
    matches = all_matches(first, second, film_rates)
    return max(matches, key=similarity_of)


def similarity_of(match: Match) -> float:
    """What the matches are ranked by."""
    return match.similarity


def all_matches(first: Sequence, second: Sequence, film_rates: list[float]) -> list[Match]:
    """Every start that leaves enough of both sequences in common, with its similarity."""
    return [
        Match(similarity_at(first, second, start, film_rate), float(start), film_rate)
        for film_rate in film_rates
        for start in possible_starts(len(first), len(second), film_rate)
    ]


def possible_starts(first_length: int, second_length: int, film_rate: float) -> range:
    """The rows of the second sequence, also before its beginning, where the first may start.

    Lengths are in frames of each film. At least SMALLEST_SHARED_PART of the shorter one is shared.
    """
    length_in_second = film_rate * (first_length - 1)
    fewest_shared = SMALLEST_SHARED_PART * min(length_in_second, second_length - 1)
    earliest = np.ceil(fewest_shared - length_in_second)
    latest = np.floor(second_length - 1 - fewest_shared)
    return range(int(earliest), int(latest) + 1)


def similarity_at(first: Sequence, second: Sequence, start: float, film_rate: float) -> float:
    """How alike the two are over the frames they share: a correlation over all features at once.

    Each feature's mean over the shared frames is taken off first. What stays the same during the
    shot (the kit, the stadium, the side he is seen from) therefore counts for nothing, and only
    what changes, and when, is compared.
    """
    positions = start + film_rate * np.arange(len(first))
    is_shared = (positions >= 0) & (positions <= len(second) - 1)
    first_changes = without_mean(first[is_shared])
    second_changes = without_mean(rows_at(second, positions[is_shared]))
    size = np.linalg.norm(first_changes) * np.linalg.norm(second_changes)
    return float((first_changes * second_changes).sum() / size) if size > 0 else NO_MATCH


def without_mean(sequence: Sequence) -> Sequence:
    """The sequence with every feature's mean taken off."""
    return sequence - sequence.mean(axis=0)


def rows_at(sequence: Sequence, positions: Positions) -> Sequence:
    """The rows at these positions; between two frames, a mix of both."""
    row_before = np.floor(positions).astype(int)
    row_after = np.minimum(row_before + 1, len(sequence) - 1)
    share_of_after = (positions - row_before)[:, None]
    return (1 - share_of_after) * sequence[row_before] + share_of_after * sequence[row_after]
