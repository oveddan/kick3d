"""Which toes are good enough to be labels: the rule that trust.py has for the other joints.

A toe is placed by another head of the teacher than the ankle, so it is tied to the ankle first
(`joints.own_toes` in pipeline/live). It must then be sure, hang on an ankle that is itself trusted,
be no farther from it than a foot reaches, move smoothly, and lie inside the film.
"""
import numpy as np
from numpy.typing import NDArray

# The teacher's confidence. On hand-marked pictures 5 of 8 toes below it were misses, 3 of 52 above.
SURE_TOE = 0.5
LONGEST_FOOT = 0.22         # share of his height between ankle and toe; the labeling page's limit
LARGEST_TOE_JUMP = 0.06     # share of his height off the middle of the places 1/30 s before and after
EDGE_OF_FILM = 0.02         # share of his height

Pair = NDArray[np.float64]          # shape (2, 2): left and right; column, row; NaN where unknown
PairMask = NDArray[np.bool_]        # shape (2,)


def trusted_toes(toes: Pair, confidence: NDArray[np.float64], ankles: Pair, ankles_pass: PairMask,
                 before: Pair | None, after: Pair | None, body_height: float,
                 film: tuple[float, float, float, float]) -> PairMask:
    """For the left and the right toe, whether it may be a label."""
    if before is None or after is None:
        return np.zeros(2, bool)
    foot = np.linalg.norm(toes - ankles, axis=1) / body_height
    jump = np.linalg.norm(toes - (before + after) / 2, axis=1) / body_height
    left, top, right, bottom = film
    margin = EDGE_OF_FILM * body_height
    is_inside = ((toes[:, 0] > left + margin) & (toes[:, 0] < right - margin)
                 & (toes[:, 1] > top + margin) & (toes[:, 1] < bottom - margin))
    with np.errstate(invalid="ignore"):     # a comparison with NaN is False: no label
        return ((confidence >= SURE_TOE) & ankles_pass & (foot <= LONGEST_FOOT)
                & (jump <= LARGEST_TOE_JUMP) & is_inside)
