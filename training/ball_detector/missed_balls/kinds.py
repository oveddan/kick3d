"""Which ball a box of this round is on: the match ball, or a spare one by the boards, on a cone or in someone's hands.

The judge's stored answer decides (judge_verdicts.json). Its "not a ball" is not trusted: those boxes passed the first check,
so they count as the match ball. kinds_by_eye.json corrects the answers that were plainly wrong on contact sheets, and
spares_unboxed.json lists spare balls that no scoring label had a box for, as the finds of versions 2 and 3 showed them.
"""
import json
from typing import Any

from judge import answers_so_far, parse_answer
from places import HERE, read

MATCH, SPARE = "match", "spare"
KIND_OF_ANSWER = {"match_ball": MATCH, "other_ball": SPARE}
BY_EYE = HERE / "kinds_by_eye.json"
SPARES_UNBOXED = HERE / "spares_unboxed.json"  # {scoring picture: [boxes of spare balls]}

Box = list[float]
Kinds = dict[tuple[str, str], str]


def place(name: str, box: Box) -> tuple[str, str]:
    """One box of one frame, with the coordinates rounded as in the verdicts."""
    return name, ",".join("%.1f" % value for value in box)


def kinds_from(verdicts: list[dict[str, Any]], corrections: list[dict[str, Any]]) -> Kinds:
    """{box: match or spare}. A correction wins over the judge."""
    kinds = {place(row["id"], row["box"]): KIND_OF_ANSWER.get(parse_answer(row["raw"])["content"], MATCH)
             for row in verdicts if row["group"] == "kept"}
    for row in corrections:
        if place(row["id"], row["box"]) not in kinds:
            raise ValueError("a correction of a box the judge never saw: %s" % json.dumps(row))
        kinds[place(row["id"], row["box"])] = row["kind"]
    return kinds


def round_kinds(by_eye: bool = True) -> Kinds:
    return kinds_from(list(answers_so_far().values()), read(BY_EYE) if by_eye else [])


def kind_of(kinds: Kinds, name: str, box: Box) -> str:
    """Every box of this round has a verdict, so a box without one is a mistake and not a match ball."""
    return kinds[place(name, box)]
