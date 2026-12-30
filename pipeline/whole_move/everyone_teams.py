"""Whose side a man is on, from his shirt against those of the men who are known. Used by everyone_who.py.

Shirts are only compared in the same view: each camera shows colours its own way. Two shirts are alike if they are
less than half as far apart as goalkeeper_rule.py wants for "a colour difference that anybody sees".
"""
from typing import Any

import numpy as np

from goalkeeper_rule import TELLS_APART

ALIKE = TELLS_APART / 2
FEWEST_SHIRTS = 2  # looks at a shirt in a view, to count there
ATTACKING, DEFENDING, NEITHER = "attacker", "defender", "neither"
ATTACKERS = ("scorer", "passer")


def shirts_in_views(track: list[dict]) -> dict[int, Any]:
    """{shot: the middle colour of his shirt there}."""
    seen: dict[int, list] = {}
    for place in track:
        for shot, view in place["views"].items():
            seen.setdefault(shot, []).append(view["lab"])
    return {shot: np.median(colours, axis=0) for shot, colours in seen.items() if len(colours) >= FEWEST_SHIRTS}


def apart(one: dict, other: dict) -> float:
    """How far two men's shirts are apart: the middle of the views that show both; infinite if none does."""
    both = [float(np.linalg.norm(one[shot] - other[shot])) for shot in one if shot in other]
    return float(np.median(both)) if both else float("inf")


def nearest(shirt: dict, group: list[dict]) -> float:
    """How far a shirt is from the one most like it in a group."""
    return min((apart(shirt, other) for other in group), default=float("inf"))


def largest_group(shirts: list[dict], among: list[int]) -> list[int]:
    """The most men whose shirts are like one man's."""
    groups = [[other for other in among if other == index or apart(shirts[index], shirts[other]) < ALIKE]
              for index in among]
    return max(groups, key=len, default=[])


def sides_of(tracks: list[dict]) -> list[str]:
    """Each track's side. An attacker's shirt is like the scorer's or the passer's, or like that of a man already
    found to be an attacker: one man in the sun and one in the shade can be further apart than either is from a third.
    The defenders are the largest group in shirts alike among the rest, and whoever is like one
    of them though near the goalkeeper's colour too, if theirs is the nearer. Whoever is in neither is an official, a
    goalkeeper, or somebody we are unsure of."""
    shirts = [shirts_in_views(track["track"]) for track in tracks]
    attackers = [index for index, track in enumerate(tracks) if track["known"] in ATTACKERS]
    keepers = [shirts[index] for index, track in enumerate(tracks) if track["known"] == "keeper"]
    rest = [index for index, track in enumerate(tracks)
            if track["known"] is None and nearest(shirts[index], keepers) >= ALIKE]
    near_scorer = [index for index in rest if nearest(shirts[index], [shirts[one] for one in attackers]) < ALIKE]
    defenders = largest_group(shirts, [index for index in rest if index not in near_scorer])
    of_defenders = [shirts[index] for index in defenders]
    defenders += [index for index, track in enumerate(tracks) if track["known"] is None and index not in rest
                  and nearest(shirts[index], of_defenders) < min(ALIKE, nearest(shirts[index], keepers))]
    attackers += near_scorer
    left = [index for index in rest if index not in attackers and index not in defenders]
    while alike := [index for index in left
                    if nearest(shirts[index], [shirts[one] for one in attackers]) < ALIKE
                    < TELLS_APART < nearest(shirts[index], of_defenders)]:
        attackers += alike
        left = [index for index in left if index not in alike]
    return [ATTACKING if index in attackers else DEFENDING if index in defenders else NEITHER
            for index in range(len(tracks))]
