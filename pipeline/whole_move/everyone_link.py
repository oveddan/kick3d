"""Which places met at different instants are the same man. Used by everyone_who.py.

pipeline/passer/others_linking.py says where a man should be and how far off he may be. Three things are added for a
clip nobody has looked at: all pairs of an instant are settled together, not the nearest first; a shirt that is
clearly another colour in the same view is another man; a man met twice at an instant, by two pairs of views, is one; and a place that is a known man's is only linked to him.
"""
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from goalkeeper_rule import TELLS_APART
from others_joints import NEAR_PLACE
from others_linking import expected_hips, largest_step_off
from others_who import ground_distance

LONGEST_UNSEEN = 0.65  # seconds between two places of one man: two instants missed
NEVER = 1e6
LAST_SHIRTS = 5  # places of a man whose shirt is looked at


def shirt_of(track: list[dict], shot: int) -> Any:
    """His middle shirt colour of late in one view, or None."""
    seen = [place["views"][shot]["lab"] for place in track[-LAST_SHIRTS:] if shot in place["views"]]
    return np.median(seen, axis=0) if seen else None


def is_other_shirt(track: list[dict], place: dict) -> bool:
    """Whether every view that has both says that the shirts are of different colours."""
    apart = [np.linalg.norm(before - place["views"][shot]["lab"]) for shot in place["views"]
             if (before := shirt_of(track, shot)) is not None]
    return bool(apart) and min(apart) > TELLS_APART


def role_of(track: list[dict]) -> str | None:
    """Which known man he is."""
    return next((place["role"] for place in track if place["role"]), None)


def cost(track: list[dict], place: dict) -> float:
    """Metres from where he should be; NEVER if it cannot be him."""
    unseen = place["t"] - track[-1]["t"]
    role = role_of(track)
    if role and place["role"] == role:
        return 0.0
    if unseen > LONGEST_UNSEEN or (role and place["role"]) or is_other_shirt(track, place):
        return NEVER
    off = ground_distance(expected_hips(track, place["t"]), place["hips"])
    return off if off < largest_step_off(track, place["t"]) else NEVER


def are_one_man(one: dict, other: dict) -> bool:
    """Whether two places of one instant are one man, met twice by different views: nobody else stands that close, and
    a view that had both would have told them apart."""
    if one["role"] and other["role"] or set(one["views"]) & set(other["views"]):
        return False
    return ground_distance(one["hips"], other["hips"]) < NEAR_PLACE and not unlike_shirts(one, other)


def unlike_shirts(one: dict, other: dict) -> bool:
    """Whether the shirts are of clearly different colours, over all views, as the two share none."""
    colours = [np.median([view["lab"] for view in place["views"].values()], axis=0)
               for place in (one, other) if place["views"]]
    return len(colours) == 2 and bool(np.linalg.norm(colours[0] - colours[1]) > TELLS_APART)


def join_split(here: list[dict]) -> list[dict]:
    """The places of one instant, with those of one man made one."""
    joined: list[dict] = []
    for place in here:
        same = next((other for other in joined if are_one_man(other, place)), None)
        if same is None:
            joined.append(place)
            continue
        if not same["role"]:
            weights = [max(len(each["views"]), 1) for each in (same, place)]
            same["hips"] = np.average([same["hips"], place["hips"]], axis=0, weights=weights)
        same["views"] = {**same["views"], **place["views"]}
    return joined


def link(places: list[dict]) -> list[list[dict]]:
    """The places of each man, in order of time."""
    tracks: list[list[dict]] = []
    for seconds in sorted({place["t"] for place in places}):
        here = join_split([place for place in places if place["t"] == seconds])
        costs = np.array([[cost(track, place) for place in here] for track in tracks]).reshape(
            len(tracks), len(here))
        owned = set()
        for man, index in zip(*linear_sum_assignment(costs)):
            if costs[man, index] < NEVER:
                tracks[man].append(here[index])
                owned.add(index)
        tracks += [[place] for index, place in enumerate(here) if index not in owned]
    return tracks
