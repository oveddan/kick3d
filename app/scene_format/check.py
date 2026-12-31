"""Checks files in the `kick3d-scene` format, one line a file; exit status 1 if any has a fault.

    pipeline/workflow/.venv/bin/python -B app/scene_format/check.py --all
    pipeline/workflow/.venv/bin/python -B app/scene_format/check.py k3d-pulisic --table

Two checks: the file against the format (fields.py), and its 3D against the pictures: every body
and the ball are put through the file's cameras and held against the joints and the ball that the
source found in those pictures. --table prints that second check in full.

A file is "ok", "WRONG", or "NOT COMPARED" where its source found nothing to hold it against; that
is no fault. An "ok" is only about the share of the instants its line names (compared.py). Of the
ball a source may keep several sightings in a picture without saying which one it used; then the
nearest one is taken, and the line says how often.
"""
import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from types import NoneType, UnionType
from typing import Any, Literal, get_args, get_origin, get_type_hints, is_typeddict

import numpy as np
from numpy.typing import NDArray

import compared
import live_run
import offline_scene
from drawn import (
    TIME_SLACK, Pixels, Points, bodies_as_array, moment_of_ball, moment_of_player, places_at,
    project, unpack_camera)
from fields import (
    CAMERA_LENGTH, FORMAT_NAME, FORMAT_VERSION, JOINT_NAMES, Example, PlacedFromBall, Player, Scene,
    Toes, ToeSupport, View)
from sources import Source, chosen_sources

READER_BY_KIND = {"live run": live_run, "built offline": offline_scene}

Misses = NDArray[np.float64]  # shape (count, 2): each distance in pixels, and in centimetres
MissesByRow = dict[tuple[int, str], list[Misses]]  # {(shot, who): one entry a picture}

# How far a rotation's rows may be from three unit vectors at right angles, for rounded numbers.
ROTATION_SLACK = 1e-3
# A view is off in the middle by more than LOOSE_PIXELS: worth knowing, and said on the file's line.
# In a close-up that can be a few centimetres of 3D, so it is only a fault if it is also more than
# so many centimetres at the distance of the player or ball. Wrong cameras, times or numbers in the
# wrong order give metres. All chosen by hand.
LOOSE_PIXELS = 10
WRONG_BODY_CENTIMETRES = 20  # half the width of the shoulders: the body is beside the man
# The ball of the files of 2026-12-28 that is furthest off is a fast one at 25 pictures a second,
# 27 cm off, which moves 1.3 m from one picture to the next.
WRONG_BALL_CENTIMETRES = 40
CENTIMETRES = 100  # in a metre
MOST_OFTEN = 90  # percent: "nine in ten are within"
# The fields of a player that say how well each instant was seen.
LISTS_OF_SUPPORT = ("support", "score", "miss_cm")
# Shoulders, elbows, wrists, hips, knees, ankles: (left, right) places in JOINT_NAMES.
LEFT_RIGHT_PAIRS = [(left, left + 1) for left in range(5, len(JOINT_NAMES), 2)]


def main() -> None:
    """Checks the files that were asked for."""
    names = [name for name in sys.argv[1:] if name != "--table"]
    results = [check_file(source, "--table" in sys.argv) for source in chosen_sources(names)]
    sys.exit(0 if all(results) else 1)


def check_file(source: Source, print_table: bool) -> bool:
    """Prints one line on a file, or more with its table. Returns whether it is right."""
    if not source.file.exists():
        print(source.name, "WRONG: there is no such file")
        return False
    scene = json.loads(source.file.read_text())
    problems = problems_with(scene)
    if problems:
        print(source.name, "WRONG: " + "; ".join(problems), "not compared with the pictures")
        return False
    sightings = READER_BY_KIND[source.kind].read_sightings(source)
    rows = compare_with_pictures(scene, sightings)
    counts = compared.count_compared(scene, sightings)
    if print_table:
        print_rows(rows)
        compared.print_compared(counts)
    problems = far_off(rows, wrong_only=True)
    print(source.name, state_of(rows, problems), describe_fit(rows, counts))
    return not problems


def state_of(rows: MissesByRow, problems: list[str]) -> str:
    """The first word on a file, with its faults if it has any."""
    if problems:
        return "WRONG: " + "; ".join(problems) + ";"
    return "ok," if rows else "NOT COMPARED:"


# ---- The format

def problems_with(scene: Any) -> list[str]:
    """Everything in a decoded file that is not as the format says; empty if it is right."""
    problems = problems_of_kind(scene, Scene, "scene")
    # The rules below read the fields, so they need them to be there.
    return problems or [
        *problems_with_header(scene),
        *(problem for player in scene["players"] for problem in problems_with_player(player)),
        *problems_with_events(scene),
        *(problem for view in scene["views"] for problem in problems_with_view(view, scene)),
    ]


def problems_of_kind(value: Any, kind: Any, where: str) -> list[str]:
    """What is wrong with a value for a type of fields.py. Any: types are not one Python class."""
    if kind is Any:
        return []
    if is_typeddict(kind):
        return problems_of_record(value, kind, where)
    if get_origin(kind) is UnionType or type(None) in get_args(kind):
        return problems_of_choice(value, get_args(kind), where)
    if get_origin(kind) is Literal:
        allowed = get_args(kind)
        return [] if value in allowed else [f"{where} is {value!r}, not one of {allowed}"]
    if get_origin(kind) is list:
        return problems_of_list(value, get_args(kind)[0], where)
    if get_origin(kind) is dict:
        return problems_of_mapping(value, get_args(kind)[1], where)
    plain = get_origin(kind) or kind
    return [] if is_plain(value, plain) else [f"{where} is not a {plain.__name__}"]


def problems_of_record(value: Any, record: Any, where: str) -> list[str]:
    """Missing and unknown fields, and what is wrong inside the others."""
    if not isinstance(value, dict):
        return [f"{where} is not a record"]
    fields = get_type_hints(record)
    missing = [
        f"{where}.{name} is missing" for name in fields
        if name not in value and name in record.__required_keys__]
    unknown = [f"{where}.{name} is not in the format" for name in value if name not in fields]
    inside = [
        problem for name, kind in fields.items() if name in value
        for problem in problems_of_kind(value[name], kind, f"{where}.{name}")
    ]
    return missing + unknown + inside


def problems_of_choice(value: Any, kinds: tuple[Any, ...], where: str) -> list[str]:
    """What is wrong with a value that may also be null."""
    if value is None and NoneType in kinds:
        return []
    wanted = next(kind for kind in kinds if kind is not NoneType)
    return problems_of_kind(value, wanted, where)


def problems_of_list(value: Any, kind: Any, where: str) -> list[str]:
    """What is wrong with the first wrong entry of a list."""
    if not isinstance(value, list):
        return [f"{where} is not a list"]
    checked = (
        problems_of_kind(entry, kind, f"{where}[{index}]") for index, entry in enumerate(value))
    return next((problems for problems in checked if problems), [])


def problems_of_mapping(value: Any, kind: Any, where: str) -> list[str]:
    """What is wrong with the entries of a mapping from names."""
    if not isinstance(value, dict):
        return [f"{where} is not a mapping"]
    return [
        problem for name, entry in value.items()
        for problem in problems_of_kind(entry, kind, f"{where}.{name}")
    ]


def is_plain(value: Any, kind: type) -> bool:
    """Whether a value is of a plain type. A whole number will do for a float; true is no number."""
    if kind in (int, float) and isinstance(value, bool):
        return False
    return isinstance(value, (int, float) if kind is float else kind)


def is_right_example(example: Example, shots: list[int]) -> bool:
    """Whether an example's shot, joints, marks and two figures go together."""
    by_model, by_views = example["one_picture"]["joints"], example["several_views"]["joints"]
    marks = example["hand_marks"]
    places = [*by_model.items(), *by_views.items(), *marks.items()]
    return (
        example["shot"] in shots and len(example["figures"]) == 2
        and all(name in JOINT_NAMES and len(place) == 2 for name, place in places)
        and all(name in by_model and name in marks for name in example["wrong_joints"]))


def problems_with_header(scene: Scene) -> list[str]:
    """The format's name and version, the joints, and the names that must exist once."""
    ids = [player["id"] for player in scene["players"]]
    shots = [view["shot"] for view in scene["views"]]
    rules = {
        f"the format is not {FORMAT_NAME} {FORMAT_VERSION}":
            (scene["format"], scene["version"]) == (FORMAT_NAME, FORMAT_VERSION),
        "joint_names are not the format's 17": scene["joint_names"] == JOINT_NAMES,
        "two players have the same id": len(set(ids)) == len(ids),
        "two views have the same shot": len(set(shots)) == len(shots),
        "a comparison without captions, or captions without a comparison":
            ("kind" in scene) == ("captions" in scene),
        "examples in a scene that is no comparison": "examples" not in scene or "kind" in scene,
        "an example names an unknown shot or joint, or rings a joint without a hand mark":
            all(is_right_example(example, shots) for example in scene.get("examples", [])),
        "sound_shot is not one of the views": scene["sound_shot"] in shots,
        "ball points are not in order of time":
            is_rising([point["t"] for point in scene["ball"]["points"]]),
        "a ball point has not 3 numbers":
            all(len(point["xyz"]) == 3 for point in [*scene["ball"]["points"], *scene["ball"].get("filled", [])]),
        "a filled place of the ball is at the time of a point":
            not {point["t"] for point in scene["ball"].get("filled", [])}
            & {point["t"] for point in scene["ball"]["points"]},
        "a ball speed is to be shown but there is none":
            scene["ball"]["speed_off_foot"]["metres_per_second"] is not None
            or not scene["ball"]["speed_off_foot"]["show"],
    }
    return broken(rules)


def broken(rules: dict[str, bool]) -> list[str]:
    """What to say of the rules that do not hold. rules: {what is wrong if not: it holds}."""
    return [problem for problem, holds in rules.items() if not holds]


def is_rising(times: list[float]) -> bool:
    """Whether every time is later than the one before it."""
    return all(later > earlier for earlier, later in zip(times, times[1:]))


def problems_with_player(player: Player) -> list[str]:
    """One player's lists."""
    count = len(player["times"])
    who = f"player {player['id']}"
    toes = player["toes"]
    toe_support = player.get("toe_support")
    known_joints = [joint for body in player["joints"] for joint in body if joint is not None]
    return broken({
        f"{who}: times are not rising": is_rising(player["times"]),
        f"{who}: times and joints differ in length": len(player["joints"]) == count,
        f"{who}: a body has not 17 joints":
            all(len(body) == len(JOINT_NAMES) for body in player["joints"]),
        f"{who}: a joint has not 3 numbers": all(len(joint) == 3 for joint in known_joints),
        f"{who}: times and toes differ in length":
            toes is None or len(toes["left"]) == len(toes["right"]) == count,
        f"{who}: toe_support does not say 0 where there is no toe, and only there":
            toe_support is None or (toes is not None and agrees_with_toes(toe_support, toes)),
        f"{who}: times and {'/'.join(LISTS_OF_SUPPORT)} differ in length":
            all(player[name] is None or len(player[name]) == count for name in LISTS_OF_SUPPORT),
        f"{who}: support or score has not 17 numbers at an instant":
            all(len(numbers) == len(JOINT_NAMES)
                for name in ("support", "score") for numbers in player[name] or []),
        f"{who}: a joint placed from the ball is said to be measured":
            all(is_unmeasured(player, placed) for placed in player.get("placed_from_ball", [])),
        f"{who}: a doubtful joint has no such name": set(player["doubtful"]) <= set(JOINT_NAMES),
        f"{who}: refused, but has a body": player["verdict"] != "refused" or count == 0,
        f"{who}: no body and no reason": count > 0 or bool(player["why"]),
    })


def is_unmeasured(player: Player, placed: PlacedFromBall) -> bool:
    """Whether no view is counted for a joint while the ball places it."""
    return player["support"] is not None and all(
        counts[placed["joint"]] == 0 for time, counts in zip(player["times"], player["support"])
        if placed["from"] <= time <= placed["to"])


def agrees_with_toes(toe_support: ToeSupport, toes: Toes) -> bool:
    """Whether the counts are as many as the toes, and 0 exactly where there is no toe."""
    return all(
        [count > 0 for count in toe_support[side]] == [toe is not None for toe in toes[side]]
        for side in ("left", "right"))


def problems_with_events(scene: Scene) -> list[str]:
    """Events of players who are not there."""
    ids = [player["id"] for player in scene["players"]]
    return [
        f"event {event['name']}: there is no player {event['player']}"
        for event in scene["events"] if event["player"] not in [None, *ids]
    ]


def problems_with_view(view: View, scene: Scene) -> list[str]:
    """One view's lists, frames and cameras."""
    where = f"shot {view['shot']}"
    frames = [frame for frame in view["frames"] if frame is not None]
    cameras = [camera for camera in view["cameras"] if camera is not None]
    first, last = view["first_frame"], view["last_frame"]
    return broken({
        f"{where}: times are not rising": is_rising(view["times"]),
        f"{where}: times, frames and cameras differ in length":
            len(view["times"]) == len(view["frames"]) == len(view["cameras"]),
        f"{where}: fit_px has not one list a player, as long as frames":
            set(view["fit_px"]) == {player["id"] for player in scene["players"]}
            and all(len(fits) == len(view["frames"]) for fits in view["fit_px"].values()),
        f"{where}: frames go back": frames == sorted(frames),
        f"{where}: a frame outside the shot": all(first <= frame <= last for frame in frames),
        f"{where}: the shot is outside the video": 0 <= first <= last < scene["video"]["frames"],
        f"{where}: contact outside the shot":
            view["contact_frame"] is None or first <= view["contact_frame"] <= last,
        f"{where}: used without a camera": bool(cameras) or not view["used"],
        f"{where}: not used and no reason": view["used"] or bool(view["why"]),
        f"{where}: a camera is not 14 numbers with a rotation in the right place":
            all(is_camera(camera) for camera in cameras),
    })


def is_camera(numbers: list[float]) -> bool:
    """Whether these can be a camera: 14 numbers, a true rotation at its place, a focal length."""
    if len(numbers) != CAMERA_LENGTH:
        return False
    _, rotation, focal, _ = unpack_camera(numbers)
    return np.abs(rotation @ rotation.T - np.eye(3)).max() < ROTATION_SLACK and focal > 0


# ---- The 3D against the pictures

def compare_with_pictures(scene: Scene, sightings: dict[str, Any]) -> MissesByRow:
    """How far the 3D is from what was seen, by view and by player or part of the ball's path.

    sightings: what live_run.py or offline_scene.py read; shots and frames are text in it.
    """
    size = np.array([scene["video"]["width"], scene["video"]["height"]])
    rows = defaultdict(list)
    for view in scene["views"]:
        shot = str(view["shot"])
        for player in scene["players"]:
            seen = sightings["joints"].get(player["id"], {}).get(shot, {})
            misses = joint_misses(player, view, seen, size)
            rows[view["shot"], player["id"]] += [here for here in misses if here is not None]
        for stretch, misses in ball_misses(scene, view, sightings["ball"].get(shot, {}), size):
            rows[view["shot"], stretch].append(misses)
    return {key: misses for key, misses in rows.items() if misses}


def fits_in_view(
        view: View, players: list[Player], seen_joints: dict[str, Any],
        size: Pixels) -> dict[str, list[float | None]]:
    """The view's `fit_px`. seen_joints: {player's id: {shot: {frame: 17 pixels}}}, as text."""
    fits = {}
    for player in players:
        seen = seen_joints.get(player["id"], {}).get(str(view["shot"]), {})
        fits[player["id"]] = [
            None if misses is None else round(float(np.median(misses[:, 0])), 1)
            for misses in joint_misses(player, view, seen, size)
        ]
    return fits


def joint_misses(
        player: Player, view: View, seen: dict[str, Any], size: Pixels) -> list[Misses | None]:
    """For each picture of a view, how far a player's joints in it are from his body's.

    None where there is no camera, no body, or he was not found.
    """
    bodies = bodies_as_array(player["joints"])
    misses = []
    for time, frame, camera in zip(view["times"], view["frames"], view["cameras"]):
        found = seen.get(str(frame)) if camera is not None else None
        moment = moment_of_player(player["times"], time) if found else None
        body = places_at(bodies, moment) if moment else None
        pixels = [] if body is None else distances_to_joints(
            project(camera, body, size), np.array(found))
        misses.append(with_centimetres(pixels, camera, body) if pixels else None)
    return misses


def with_centimetres(pixels: list[float], camera: list[float], places: Points) -> Misses:
    """Distances in a picture, and what they are at the distance of `places` from the camera."""
    position, rotation, focal, _ = unpack_camera(camera)
    depth = float(np.nanmean((places - position) @ rotation[2]))
    return np.array([[pixel, pixel * depth / focal * CENTIMETRES] for pixel in pixels])


def distances_to_joints(drawn: Pixels, seen: Pixels) -> list[float]:
    """How far the drawn joints are from the seen ones, shoulders to ankles.

    A picture can have left and right the wrong way round, so of each pair the better way of
    naming them counts, as in the scripts that made the bodies.
    """
    distances = []
    for left, right in LEFT_RIGHT_PAIRS:
        as_named = np.linalg.norm(drawn[[left, right]] - seen[[left, right]], axis=1)
        other_way = np.linalg.norm(drawn[[left, right]] - seen[[right, left]], axis=1)
        better = min(as_named, other_way, key=np.nansum)
        distances += better[np.isfinite(better)].tolist()
    return distances


def ball_misses(
        scene: Scene, view: View, seen: dict[str, Any],
        size: Pixels) -> Iterator[tuple[str, Misses]]:
    """For each picture with the ball: (the part of its path, how far the nearest sighting is)."""
    times = [point["t"] for point in scene["ball"]["points"]]
    places = np.array([point["xyz"] for point in scene["ball"]["points"]])
    for time, frame, camera in compared.shown_moments(view):
        moment = moment_of_ball(times, time) if seen.get(frame) else None
        if moment is None:
            continue
        place = places_at(places, moment)
        drawn = project(camera, place[None], size)[0]
        if ((0 < drawn) & (drawn < size)).all():
            distances = np.linalg.norm(np.array(seen[frame]) - drawn, axis=1)
            misses = with_centimetres([float(distances.min())], camera, place[None])
            yield ball_stretch(scene, time), misses


def ball_stretch(scene: Scene, time: float) -> str:
    """Which part of the ball's path a time is in, named after the last event before it."""
    passed = [event for event in scene["events"] if event["t"] <= time + TIME_SLACK]
    if not passed:
        return "ball before the first event"
    return "ball from the " + max(passed, key=lambda event: event["t"])["name"]


def far_off(rows: MissesByRow, wrong_only: bool = False) -> list[str]:
    """The rows that are loose in the middle, or only those so far off that it is a fault."""
    said = []
    for (shot, who), misses in rows.items():
        pixels, centimetres = np.median(np.concatenate(misses), axis=0)
        is_ball = who.startswith(compared.BALL)
        limit = WRONG_BALL_CENTIMETRES if is_ball else WRONG_BODY_CENTIMETRES
        if pixels > LOOSE_PIXELS and (centimetres > limit or not wrong_only):
            said.append(
                f"shot {shot}, {who}: {pixels:.0f} pixels, {centimetres:.0f} cm off (middle)")
    return said


def describe_fit(rows: MissesByRow, counts: dict[str, compared.Compared]) -> str:
    """The middle distance over all that was compared, how much that was, and what was not."""
    said = ["nothing was found in the pictures to compare with"]
    if rows:
        everything = np.concatenate([picture for misses in rows.values() for picture in misses])
        pixels, centimetres = np.median(everything, axis=0)
        said = [
            f"{pixels:.1f} pixels, {centimetres:.1f} cm from what was seen (middle), "
            + compared.describe_compared(counts)]
    said += ["loose in " + row for row in far_off(rows)]
    not_compared = compared.list_not_compared(counts)
    if not_compared:
        said.append("not compared: " + ", ".join(not_compared))
    return "; ".join(said)


def print_rows(rows: MissesByRow) -> None:
    """The whole table."""
    print("%-38s %7s %7s %7s %6s  %s" % (
        "pixels", "middle", "9 in 10", "worst", "cm", "pictures"))
    for (shot, who), misses in sorted(rows.items()):
        pixels, centimetres = np.concatenate(misses).T
        print("%-38s %7.1f %7.1f %7.1f %6.1f  %d" % (
            f"shot {shot}, {who}", np.median(pixels), np.percentile(pixels, MOST_OFTEN),
            pixels.max(), np.median(centimetres), len(misses)))


if __name__ == "__main__":
    main()
