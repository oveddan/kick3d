"""Feet that several cameras agree on: labels that can be better than the teacher's in any one picture.

    $PYTHON consensus.py        # after contact_window.py; writes work/consensus.json

Where two or more solved cameras see the player at the same instant, the teacher's raw toe and ankle
points are triangulated, smoothed lightly over time, and drawn back into each picture. No skeleton is
used: limb lengths would pull the points off the boot.

The limits below were set once, before any label was compared with a mark.
"""
from collections import defaultdict
from itertools import combinations
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

import cameras
import places
from places import WORK
from follow import RUN_WIDTH
from solved_views import body_array

FEET = ("left_ankle", "right_ankle", "left_toe", "right_toe")
WORTH_HEARING = 0.3             # the teacher's confidence; its weight in the triangulation
CAMERAS_AGREE = 0.05            # share of his height between a point and where the consensus is drawn
LONGEST_FOOT = 0.20             # share of his height in 3D between an ankle and its toe
SMOOTHED_OVER = 5               # instants in a row: a parabola through them, which keeps the swing's curve
SLOWEST_TO_SMOOTH = 1 / 40      # seconds between instants; slower film turns too much between two
MEN_HEIGHT = 1.80               # meters


class Heard(NamedTuple):
    """The teacher's word on one point in one camera."""
    shot: str
    camera: cameras.Camera
    place: NDArray[np.float64]      # pixels of the 1920 frame
    sure: float
    height: float                   # his, in those pixels


def main() -> None:
    """{clip: {shot: {frame: {joint: [column, row, "agrees" or "moved"] or None}}}}, in video pixels.

    None: the cameras disagree, so the joint is to be left without a label.
    """
    found, counts = {}, {}
    for name in [*places.training_clips(), *places.OLD_CLIPS]:
        motion = places.solved_motion(name)
        if motion:
            found[name], counts[name] = of_clip(motion, places.read(WORK / "followed" / f"{name}.json"))
            print(name, counts[name])
    places.write(WORK / "consensus.json", found)
    places.write(WORK / "consensus_counts.json", counts)


def of_clip(motion: dict[str, Any], followed: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """All feet of one clip, and how many instants agreed."""
    zoom = followed["size"][0] / RUN_WIDTH
    instants = range(len(motion["joints"]))
    words = {joint: [words_on(motion, followed, number, joint, zoom) for number in instants] for joint in FEET}
    points = {joint: [agreed_point(heard) for heard in words[joint]] for joint in FEET}
    for side in ("left", "right"):
        for number in instants:     # a toe that is no foot's length from its ankle is another man's
            ankle, toe = points[f"{side}_ankle"][number], points[f"{side}_toe"][number]
            if ankle is not None and toe is not None and np.linalg.norm(toe - ankle) > LONGEST_FOOT * MEN_HEIGHT:
                points[f"{side}_toe"][number] = None
    seconds = float(np.median(np.diff(motion["times"])))
    drawn: dict[str, Any] = defaultdict(lambda: defaultdict(dict))
    counts: dict[str, int] = defaultdict(int)
    for joint in FEET:
        smooth = smoothed(points[joint]) if seconds < SLOWEST_TO_SMOOTH else points[joint]
        for number in instants:
            heard = words[joint][number]
            if len(heard) < 2:
                continue            # one view only: the teacher's own point is for the filter to judge
            counts[f"{joint[joint.index('_') + 1:]}: {'agreed' if smooth[number] is not None else 'disagreed'}"] += 1
            for view in views_at(motion, number):
                drawn[str(view["shot"])][str(view["frames"][number])][joint] = (
                    None if smooth[number] is None
                    else drawn_back(smooth[number], np.array(view["cameras"][number]), str(view["shot"]), heard, zoom))
    return drawn, dict(counts)


def views_at(motion: dict[str, Any], number: int) -> list[dict[str, Any]]:
    """The views whose camera is solved at this instant."""
    return [view for view in motion["views"] if view.get("frames") and view.get("cameras")
            and view["cameras"][number] is not None and view["frames"][number] is not None]


def words_on(motion: dict[str, Any], followed: dict[str, Any], number: int, joint: str, zoom: float) -> list[Heard]:
    """The teacher's raw point in every camera that is solved at this instant."""
    body = body_array(motion["joints"][number])
    middle = np.nanmean(body, axis=0)
    heard = []
    for view in views_at(motion, number):
        look = followed["shots"].get(str(view["shot"]), {}).get(str(view["frames"][number]))
        if look is None:
            continue
        side, part = (0 if joint.startswith("left") else 1), joint.split("_")[1]
        place, sure = ((look["toes"][side], look["toe_conf"][side]) if part == "toe"
                       else (look["xy"][15 + side], look["conf"][15 + side]))
        if sure < WORTH_HEARING or None in place or not np.isfinite(place).all():
            continue
        camera = np.array(view["cameras"][number])
        height = camera[12] / np.linalg.norm(middle - camera[:3]) * MEN_HEIGHT
        heard.append(Heard(str(view["shot"]), camera, (np.array(place) + 0.5) / zoom, sure, float(height)))
    return heard


def agreed_point(heard: list[Heard]) -> NDArray[np.float64] | None:
    """The point with the most weight behind it: from each pair, then from all that fit that pair's point."""
    best, best_weight = None, 0.0
    for pair in combinations(heard, 2):
        members = fitting(point_from(list(pair)), heard)
        if len(members) < 2:
            continue
        point = point_from(members)
        members = fitting(point, members)
        weight = sum(one.sure for one in members)
        if len(members) >= 2 and weight > best_weight:
            best, best_weight = point, weight
    return best


def point_from(heard: list[Heard]) -> NDArray[np.float64]:
    """Triangulated, weighted by the teacher's confidence."""
    return cameras.triangulate([one.camera for one in heard], np.array([one.place for one in heard]),
                               np.array([one.sure for one in heard]))


def fitting(point: NDArray[np.float64], heard: list[Heard]) -> list[Heard]:
    """Those whose place is near where the point is drawn in their picture."""
    return [one for one in heard
            if np.linalg.norm(cameras.project(one.camera, point[None])[0] - one.place) <= CAMERAS_AGREE * one.height]


def smoothed(points: list[NDArray[np.float64] | None]) -> list[NDArray[np.float64] | None]:
    """Each point from the parabola through itself and two on each side; as it is where one is missing."""
    half = SMOOTHED_OVER // 2
    steps = np.arange(-half, half + 1)
    share = np.linalg.pinv(np.vander(steps, 3))[2]      # the weights that give the parabola's middle
    result = list(points)
    for number in range(half, len(points) - half):
        near = points[number - half:number + half + 1]
        if all(point is not None for point in near):
            result[number] = share @ np.array(near)
    return result


def drawn_back(point: NDArray[np.float64], camera: cameras.Camera, shot: str, heard: list[Heard],
               zoom: float) -> list[Any]:
    """The place in this picture, and whether the teacher's own point there was near it."""
    place = cameras.project(camera, point[None])[0]
    own = next((one for one in heard if one.shot == shot), None)
    agrees = own is not None and np.linalg.norm(own.place - place) <= CAMERAS_AGREE * own.height
    return [*(place * zoom).tolist(), "agrees" if agrees else "moved"]


if __name__ == "__main__":
    main()
