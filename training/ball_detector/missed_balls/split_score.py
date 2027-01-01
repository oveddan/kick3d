"""Counting match balls apart from spare ones. The pipeline wants the match ball and takes the surest find for it, so a case is
decided by what the surest find is on. No pictures, no network."""
from collections import Counter, defaultdict
from typing import Any, Callable, NamedTuple

import numpy as np

from kinds import MATCH, SPARE

Box = list[float]


class Case(NamedTuple):
    """A crop to ask about. Boxes are in the whole picture's pixels."""

    group: str  # "before" or "held out"
    row: str
    name: str
    kind: str
    crop: tuple[int, int, int]  # left, top, side
    truths: list[Box]  # none: a picture with no ball
    ball_like: list[Box]
    picture: Callable[[], np.ndarray]
    target: Box | None = None  # the one ball asked for; none: the surest find must be on one of the truths
    matches: list[Box] = []  # the match ball and the spare ones anywhere in the picture: a crop's edge may cut one
    spares: list[Box] = []
    target_kind: str = MATCH


def in_crop(box: Box, crop: tuple[int, int, int]) -> bool:
    x, y = (box[0] + box[2]) / 2 - crop[0], (box[1] + box[3]) / 2 - crop[1]
    return 0 <= x <= crop[2] and 0 <= y <= crop[2]


def hit(found: Box, truth: Box) -> bool:
    """../score.py's rule: the centers are within 30 pixels, or 0.4 of a ball for a big one."""
    apart = np.hypot(found[0] + found[2] - truth[0] - truth[2], found[1] + found[3] - truth[1] - truth[3]) / 2
    return bool(apart <= max(30, 0.4 * max(truth[2] - truth[0], truth[3] - truth[1])))


def visible_part(box: Box, crop: tuple[int, int, int]) -> Box | None:
    """What a crop shows of a ball, in the picture's pixels. None: nothing."""
    left, top, side = crop
    part = [max(box[0], left), max(box[1], top), min(box[2], left + side), min(box[3], top + side)]
    return part if part[0] < part[2] and part[1] < part[3] else None


def split_verdict(case: Case, balls: list[dict[str, Any]], cut: float) -> str | None:
    """What the pipeline would get, which takes the surest find for the match ball. A ball cut by the crop's edge is compared
    by the part that shows. None: a crop round a spare ball that also shows the match ball, which has a case of its own."""
    sure = [ball for ball in balls if ball["conf"] >= cut]
    matches, spares = ([part for box in boxes if (part := visible_part(box, case.crop))]
                       for boxes in (case.matches, case.spares))
    if matches and case.target_kind == SPARE:
        return None
    if not sure:
        return "missed" if matches else "no match ball, silent"
    if any(hit(sure[0]["box"], box) for box in matches):
        return "found"
    fired = "took a spare" if any(hit(sure[0]["box"], box) for box in spares) else "false find"
    return fired if matches else "no match ball, " + fired


def split_table(verdicts: dict[str, dict[str, str | None]], cases: list[Case]) -> dict[str, dict[str, dict[str, int]]]:
    """{group / clip: {model: {split verdict: how many}}}, with a line for all held-out pictures."""
    counts: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for case in cases:
        for row in [case.row] + ["ALL"] * (case.group == "held out"):
            for tag, given in verdicts.items():
                if given[case.name]:
                    counts[case.group + " / " + row][tag][given[case.name]] += 1
    return {row: {tag: dict(count) for tag, count in by_model.items()} for row, by_model in counts.items()}


def pictures_with_both(cases: list[Case], answers: dict[str, list[dict[str, Any]]], cut: float) -> dict[str, dict[str, int]]:
    """{clip: {what the surest find is on: how many}} for the held-out pictures that have a match ball and a spare one.

    Hardly any single crop shows both, so the finds of all crops of a picture are put together. That is not quite the same
    as asking about the whole picture."""
    crops: dict[str, list[Case]] = defaultdict(list)
    for case in cases:
        if case.group == "held out" and case.matches and case.spares:
            crops[case.name.split("__")[0]].append(case)
    counts: dict[str, Counter] = defaultdict(Counter)
    for same_picture in crops.values():
        sure = [ball for case in same_picture for ball in answers[case.name] if ball["conf"] >= cut]
        case, outcome = same_picture[0], "nothing found"
        if sure:
            surest = max(sure, key=lambda ball: ball["conf"])["box"]
            outcome = "match ball" if any(hit(surest, box) for box in case.matches) else \
                "spare ball" if any(hit(surest, box) for box in case.spares) else "something else"
        for row in (case.row, "ALL"):
            counts[row][outcome] += 1
    return {row: dict(count) for row, count in counts.items()}
