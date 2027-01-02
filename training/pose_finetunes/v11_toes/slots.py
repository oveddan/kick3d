"""Two ways to fit toes into COCO's 17 joints, so that the platform sees the skeleton it can export.

Attempt A puts each toe where COCO has the ankle: toes, no ankles, and the slot starts near the toe.
Attempt B keeps the ankles and puts each toe where COCO has the ear: both, but the slot starts on
the head. A keeps its ears: every model of this type that finished had labels in all 17 slots, and
whether one exports with a slot that never had a label is not known.
"""
import numpy as np
from numpy.typing import NDArray

COCO_JOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]
TOES = ["left_toe", "right_toe"]
ALL_POINTS = COCO_JOINTS + TOES     # the order of every label row before it is fitted into slots

# {attempt: {COCO's name of the slot: what the slot holds}}; every other slot holds the joint it is named after
SLOTS = {
    "a": {"left_ankle": "left_toe", "right_ankle": "right_toe"},
    "b": {"left_ear": "left_toe", "right_ear": "right_toe"},
}

Triples = NDArray[np.float64]       # shape (points, 3): column, row, COCO's flag (0: no label)


def fit_into_slots(points: Triples, attempt: str) -> Triples:
    """The 19 points of one player as the 17 rows that are uploaded for this attempt."""
    rows = np.zeros((len(COCO_JOINTS), 3))
    for number, slot in enumerate(COCO_JOINTS):
        rows[number] = points[ALL_POINTS.index(SLOTS[attempt].get(slot, slot))]
    return rows


def read_from_slots(answer: dict[str, NDArray[np.float64]], attempt: str | None) -> dict[str, NDArray[np.float64]]:
    """A model's answer by what its slots hold. attempt None: a model with COCO's own meaning."""
    if attempt is None:
        return dict(answer)
    return {SLOTS[attempt].get(slot, slot): place for slot, place in answer.items()}
