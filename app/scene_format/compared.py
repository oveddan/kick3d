"""How much of a scene check.py could hold against the pictures, and what it could not.

A small distance says nothing of the instants it was not measured at. So for each player and the
ball this counts the instants and the pictures in which something is drawn, and those of them where
the source had found something to compare it with.
"""
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from drawn import (
    Moment, Pixels, Points, bodies_as_array, is_in_picture, moment_of_ball, moment_of_player,
    places_at)
from fields import Player, Scene, View

BALL = "ball"
FIRST_BODY_JOINT = 5  # of 17; those before it are the face, which is not compared
PERCENT = 100


@dataclass
class Compared:
    """What was held against the pictures of one player, or of the ball."""

    instants: int  # that he has in the scene
    compared_instants: set[int] = field(default_factory=set)
    pictures: dict[int, int] = field(default_factory=lambda: defaultdict(int))  # {shot: drawn in}
    compared_pictures: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    # Pictures with several sightings, where the source does not say which one it used: the nearest
    # one is compared, which flatters.
    nearest_of_several: int = 0

    def add(self, shot: int, moment: Moment, has_sighting: bool) -> None:
        """Counts one picture in which it is drawn."""
        self.pictures[shot] += 1
        if has_sighting:
            self.compared_pictures[shot] += 1
            self.compared_instants.update([moment.before, moment.after])


def count_compared(scene: Scene, sightings: dict[str, Any]) -> dict[str, Compared]:
    """{player's id, or "ball": what of him was compared}. sightings: as for check.py."""
    size = np.array([scene["video"]["width"], scene["video"]["height"]])
    counts = {player["id"]: Compared(len(player["times"])) for player in scene["players"]}
    counts[BALL] = Compared(len(scene["ball"]["points"]))
    for view in scene["views"]:
        shot = str(view["shot"])
        for player in scene["players"]:
            seen = sightings["joints"].get(player["id"], {}).get(shot, {})
            for frame, moment in pictures_with_player(player, view, size):
                counts[player["id"]].add(view["shot"], moment, bool(seen.get(frame)))
        seen = sightings["ball"].get(shot, {})
        for frame, moment in pictures_with_ball(scene, view, size):
            found = seen.get(frame, [])
            counts[BALL].add(view["shot"], moment, bool(found))
            counts[BALL].nearest_of_several += len(found) > 1
    return counts


def pictures_with_player(
        player: Player, view: View, size: Pixels) -> Iterator[tuple[str, Moment]]:
    """(frame, moment) of each picture of a view in which some of a player's body is drawn."""
    bodies = bodies_as_array(player["joints"])
    for time, frame, camera in shown_moments(view):
        moment = moment_of_player(player["times"], time)
        if moment and is_seen(camera, places_at(bodies, moment)[FIRST_BODY_JOINT:], size):
            yield frame, moment


def pictures_with_ball(
        scene: Scene, view: View, size: Pixels) -> Iterator[tuple[str, Moment]]:
    """(frame, moment) of each picture of a view in which the ball is drawn."""
    times = [point["t"] for point in scene["ball"]["points"]]
    places = np.array([point["xyz"] for point in scene["ball"]["points"]])
    for time, frame, camera in shown_moments(view):
        moment = moment_of_ball(times, time)
        if moment and is_seen(camera, places_at(places, moment)[None], size):
            yield frame, moment


def is_seen(camera: list[float], places: Points, size: Pixels) -> bool:
    """Whether any of some places is in the picture."""
    known = places[np.isfinite(places).all(axis=1)]
    return bool(len(known)) and bool(is_in_picture(camera, known, size).any())


def shown_moments(view: View) -> Iterator[tuple[float, str, list[float]]]:
    """The (time, frame, camera) of a view wherever it has a camera."""
    for time, frame, camera in zip(view["times"], view["frames"], view["cameras"]):
        if frame is not None and camera is not None:
            yield time, str(frame), camera


# ---- In words

def share_compared(counts: list[Compared]) -> str:
    """The share of the instants that were compared, rounded down: 100% means every one."""
    instants = sum(count.instants for count in counts)
    compared = sum(len(count.compared_instants) for count in counts)
    return f"{PERCENT * compared // instants}%" if instants else "none"


def share_of_pictures(counts: list[Compared]) -> str:
    """The share of the pictures they are drawn in that had something to compare with."""
    pictures = sum(sum(count.pictures.values()) for count in counts)
    compared = sum(sum(count.compared_pictures.values()) for count in counts)
    return f"{PERCENT * compared // pictures}%" if pictures else "none"


def describe_compared(counts: dict[str, Compared]) -> str:
    """How much was compared, for the file's line."""
    players = [count for who, count in counts.items() if who != BALL]
    ball = counts[BALL]
    said = (f"compared at {share_compared(players)} of the players' instants "
            f"({share_of_pictures(players)} of the pictures) and {share_compared([ball])} "
            f"of the ball's ({share_of_pictures([ball])}")
    if ball.nearest_of_several:
        share = PERCENT * ball.nearest_of_several / sum(ball.compared_pictures.values())
        said += f"; {share:.0f}% of those by the nearest of several sightings"
    said += ")"
    return said


def list_not_compared(counts: dict[str, Compared]) -> list[str]:
    """What is drawn but was never held against anything, or is not there at all."""
    said = []
    for who, count in counts.items():
        if not count.instants:
            said.append(f"{who} (no 3D)")
        elif not count.compared_instants:
            said.append(f"{who} (all {count.instants} instants)")
        else:
            said += [
                f"{who} in shot {shot} ({pictures} picture{"s" if pictures > 1 else ""})"
                for shot, pictures in count.pictures.items() if not count.compared_pictures[shot]]
    return said


def print_compared(counts: dict[str, Compared]) -> None:
    """One line for each player and the ball."""
    print("%-24s %18s %18s" % ("compared", "instants", "pictures"))
    for who, count in counts.items():
        compared_pictures = sum(count.compared_pictures.values())
        print("%-24s %18s %18s" % (
            who, f"{len(count.compared_instants)} of {count.instants}",
            f"{compared_pictures} of {sum(count.pictures.values())}"))
