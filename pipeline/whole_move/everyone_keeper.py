"""Which of the men met is the goalkeeper, when the stored scene has none. Used by everyone_who.py.

He can wear a colour near his team's, so the shirts alone would make a defender of him. The goalkeeper's own step is
asked who he is (goalkeeper.py's `choose`: a vision model and a plain rule). He is then left out here: whether
he is drawn is for his own step to say. If that step names nobody, the man nearest the goal among those in
question is left out, as he may be the goalkeeper.
"""
from typing import Any

import goalkeeper
import numpy as np
from everyone_teams import DEFENDING
from goalkeeper_ask import SAME_MAN, from_goalmouth
from others_who import ground_distance

KEEPER = "keeper"
AT_THE_TIME = 0.15  # seconds
MAY_BE_HIM = "may be the goalkeeper, whom nobody could name"
IS_HIM = "the goalkeeper: his own step says whether he is drawn"


def place_at(track: list[dict], seconds: float) -> Any:
    """Where a man was met nearest a time, or None if not then."""
    nearest = min(track, key=lambda place: abs(place["t"] - seconds))
    return nearest["hips"] if abs(nearest["t"] - seconds) <= AT_THE_TIME else None


def name_keeper(tracks: list[dict], cameras: dict, scene: dict) -> str:
    """Marks him among the tracks as known. Returns how that went."""
    if any(track["known"] == KEEPER for track in tracks):
        return "he is in the scene"
    said: dict = {}
    try:
        seconds, man = goalkeeper.choose(cameras, scene, said)
    except (goalkeeper.Refused, goalkeeper.NotAsked) as error:
        return "not named: %s" % error
    away = [(ground_distance(np.array(man["hips"]), place), index) for index, track in enumerate(tracks)
            if (place := place_at(track["track"], seconds)) is not None and track["known"] is None]
    if not away or min(away)[0] > SAME_MAN:
        return "named, but not among those met"
    track = tracks[min(away)[1]]
    track.update(known=KEEPER, left_out=IS_HIM)
    return said["choice"]


def leave_out_likeliest(tracks: list[dict]) -> None:
    """With nobody named: the defender nearest the goal at the shot does not count."""
    near = [(from_goalmouth(place), index) for index, track in enumerate(tracks)
            if track["side"] == DEFENDING and track["left_out"] is None
            and (place := place_at(track["track"], 0.0)) is not None]
    if near:
        tracks[min(near)[1]]["left_out"] = MAY_BE_HIM
