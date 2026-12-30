"""The search for the same person in several views: used by back_touch.py and others_follow.py.

A group is a guess that some sightings are one person. The callers list every possible group, score
each one in their own way, throw out those that cannot be one person, and accept the rest from best
to worst.
"""
import itertools
from collections.abc import Callable, Iterator
from typing import Any, Protocol, TypeVar

from scene_types import Shot

Group = dict[Shot, int]  # {shot: the person's place in that shot's list of people}
# The people each view shows. Any: each caller has its own kind of person.
PeopleInViews = dict[Shot, list[Any]]


class Match(Protocol):
    """A group with whatever its caller has worked out about it."""

    group: Group


AnyMatch = TypeVar("AnyMatch", bound=Match)


def possible_groups(
        people: PeopleInViews,
        may_be_one: Callable[[Any, Any], bool] | None = None) -> Iterator[Group]:
    """Every way to pick one person from each of two or more views, most views first.

    may_be_one: whether two sightings can be one person. A group with two that cannot is not made;
    with twenty people in six views there are too many to look at.
    """
    for shots in sets_of_views(people):
        yield from groups_from(shots, people, may_be_one, {})


def groups_from(
        shots: tuple[Shot, ...], people: PeopleInViews,
        may_be_one: Callable[[Any, Any], bool] | None, begun: Group) -> Iterator[Group]:
    """Every way to add one person from each of some views to a group already begun."""
    if not shots:
        yield begun
        return
    first, others = shots[0], shots[1:]
    for place, person in enumerate(people[first]):
        fits = may_be_one is None or all(
            may_be_one(people[shot][chosen], person) for shot, chosen in begun.items())
        if fits:
            yield from groups_from(others, people, may_be_one, {**begun, first: place})


def sets_of_views(people: PeopleInViews) -> Iterator[tuple[Shot, ...]]:
    """Every set of two or more views, largest first: (0, 6, 8), then (0, 6), (0, 8), (6, 8)."""
    for size in range(len(people), 1, -1):
        yield from itertools.combinations(sorted(people), size)


def accept_best_first(
        matches: list[AnyMatch], disagreement: Callable[[AnyMatch], float]) -> list[AnyMatch]:
    """Accepts matches from best to worst, using each sighting once.

    Better means seen by more views; among equally many, a smaller disagreement.
    """
    def more_views_then_agreement(match: AnyMatch) -> tuple[int, float]:
        return -len(match.group), disagreement(match)

    accepted = []
    used_sightings = set()
    for match in sorted(matches, key=more_views_then_agreement):
        sightings = match.group.items()
        if used_sightings.isdisjoint(sightings):
            used_sightings.update(sightings)
            accepted.append(match)
    return accepted
