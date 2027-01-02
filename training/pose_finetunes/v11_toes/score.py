"""Score the stored answers: one table row per clip and model.

    $PYTHON score.py vitpose                # ViTPose's answers, from the local service; once
    $PYTHON score.py table [model ...]      # no network; writes results.json and score_table.md

Fixed before the first training of this round was started, together with held_out.json. A new model
is added in models.json only. One change since: swaps are given out of the pictures in which a swap could be
seen, not out of all. No distance and no number of swaps changed.

Three kinds of numbers, and only the first is accuracy:
- marks: distance to a mark, percent of his height. Who placed the mark is in the table.
- swaps: pictures whose left and right joints fit clearly better with their names exchanged.
- cameras: the toe is triangulated from the other cameras and measured in the one left out. With
  one other camera only the distance to its line of sight is left. This is consistency: a point
  that is wrong in the same way in every camera scores well. So it is done twice: with the model's
  own toes in the other cameras, and with ViTPose's there.
"""
import json
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

import cameras
import places
from places import DATA, HERE, WORK
from ask_models import VITPOSE, answer_path
import joints as teacher  # noqa: E402  (pipeline/live)
from scored_pictures import CAMERAS, FRONT, HAND_MARKED, RONALDO, YAMAL, Scored, load_pictures
from slots import COCO_JOINTS, read_from_slots

SMALLEST_OVERLAP = 0.3          # of the model's box with his: the project's rule for who the player is
BIG_MISS = 10.0                 # percent of his height
EXCHANGED_FITS_BETTER = 0.7     # the project's rule
SURE_ENOUGH = 0.5               # of ViTPose, where its toe serves as the other cameras' word
CAMERAS_AGREE = 10.0            # percent of his height; if ViTPose's toes in the other cameras fit worse, no word
FEET = {"toes": ("left_toe", "right_toe"), "ankles": ("left_ankle", "right_ankle")}

Found = dict[str, NDArray[np.float64]]      # {joint: column, row, confidence}, in the picture


# ---- ViTPose, on this machine
def ask_vitpose() -> None:
    """The local service, given the player's box, for every picture without a stored answer."""
    pictures = load_pictures()
    for picture in pictures:
        path = answer_path(VITPOSE, asdict(picture))
        if path.is_file():
            continue
        image = cv2.imread(str(DATA / picture.path))
        person = teacher.look_vitpose(image, picture.box)["people"][0]
        seen = teacher.toes([(image, picture.box, person["turn"])])[0]
        toes, confidence = teacher.own_toes(person["xy"], person["conf"], seen)
        places.write(path, dict(xy=person["xy"].tolist(), conf=person["conf"].tolist(), toes=toes.tolist(),
                                toe_conf=confidence.tolist()))
    print(len(pictures), "stored")


# ---- reading
def found_by(name: str, slots: str | None, picture: Scored) -> Found:
    """The joints of the player, by what they are; empty if the model did not find him."""
    answer = places.read(answer_path(name, asdict(picture)))
    if name == VITPOSE:
        rows = [*zip(COCO_JOINTS, answer["xy"], answer["conf"]), *zip(FEET["toes"], answer["toes"], answer["toe_conf"])]
        return {joint: np.array([place[0] + 0.5, place[1] + 0.5, sure]) for joint, place, sure in rows
                if None not in place and np.isfinite(place).all()}
    people = [person for person in answer["predictions"] if person["keypoints"] and overlap(person, picture.box) >= SMALLEST_OVERLAP]
    if not people:
        return {}
    surest = max(people, key=lambda person: person["confidence"])
    return read_from_slots({one["class"]: np.array([one["x"], one["y"], one["confidence"]], float)
                            for one in surest["keypoints"]}, slots)


def overlap(person: dict[str, Any], box: list[float]) -> float:
    """Shared area over joint area of the model's box and his."""
    half = np.array([person["width"], person["height"]]) / 2
    middle = np.array([person["x"], person["y"]])
    low, high = np.reshape(box, (2, 2))
    shared = np.prod(np.clip(np.minimum(middle + half, high) - np.maximum(middle - half, low), 0, None))
    return float(shared / (np.prod(2 * half) + np.prod(high - low) - shared))


# ---- measuring
def summary(misses: Iterable[float]) -> dict[str, Any]:
    """Middle and 90th percentile of those found; a point that was not found counts as over 10%."""
    values = np.array(list(misses), float)
    found = values[np.isfinite(values)]
    if not len(values):
        return dict(points=0)
    return dict(points=len(values), found=len(found),
                median=round(float(np.median(found)), 1) if len(found) else None,
                p90=round(float(np.percentile(found, 90)), 1) if len(found) else None,
                over_10=round(float(np.mean(~(values <= BIG_MISS))) * 100, 1))


def misses_of_marks(pictures: list[Scored], found: dict[str, Found], joints: Iterable[str]) -> list[float]:
    """Percent of his height for every marked joint; NaN where the model gave none."""
    return [float(np.linalg.norm(found[picture.name][joint][:2] - picture.marks[joint]) / picture.height * 100)
            if joint in found[picture.name] else np.nan
            for picture in pictures for joint in joints if joint in picture.marks]


def count_swaps(pictures: list[Scored], found: dict[str, Found]) -> int:
    """Pictures in which the marks fit clearly better with left and right renamed. Toes are left out:
    a model without them must not be easier to fit."""
    swaps = 0
    for picture in pictures:
        here, pairs = found[picture.name], pairs_to_compare(picture, found[picture.name])
        as_named = sum(np.linalg.norm(here[joint][:2] - picture.marks[joint]) for joint, _ in pairs)
        renamed = sum(np.linalg.norm(here[other][:2] - picture.marks[joint]) for joint, other in pairs)
        swaps += bool(renamed < EXCHANGED_FITS_BETTER * as_named)
    return swaps


def pairs_to_compare(picture: Scored, here: Found) -> list[tuple[str, str]]:
    """(joint, the same joint of the other side), where both are marked and found; no toes."""
    return [(joint, other_side(joint)) for joint in picture.marks
            if not joint.endswith("toe") and joint in here and other_side(joint) in here and other_side(joint) in picture.marks]


def count_comparable(pictures: list[Scored], found: dict[str, Found]) -> int:
    """Pictures in which a swap could be seen at all. In the others count_swaps finds none."""
    return sum(bool(pairs_to_compare(picture, found[picture.name])) for picture in pictures)


def other_side(joint: str) -> str:
    """left_knee for right_knee, and back."""
    side, part = joint.split("_")
    return f"{'right' if side == 'left' else 'left'}_{part}"


def misses_across_cameras(pictures: list[Scored], found: dict[str, Found], word_of_others: dict[str, Found],
                          is_reference: bool) -> dict[str, list[float]]:
    """{"point" or "line": percent of his height}, one entry for each toe of each picture.

    word_of_others: whose toes are believed in the other cameras. NaN: this toe could not be
    measured, because it or the others were not found or, for a reference, do not agree.
    """
    at_instant = defaultdict(list)
    for picture in pictures:
        at_instant[picture.instant].append(picture)
    misses: dict[str, list[float]] = {"point": [], "line": []}
    for together in at_instant.values():
        for picture in together:
            others = [other for other in together if other is not picture]
            kind = "point" if len(others) >= 2 else "line"
            for toe in FEET["toes"] if others else ():
                misses[kind].append(miss_in_left_out(picture, others, toe, found, word_of_others, is_reference))
    return misses


def miss_in_left_out(picture: Scored, others: list[Scored], toe: str, found: dict[str, Found],
                     word_of_others: dict[str, Found], is_reference: bool) -> float:
    """One toe in one picture against what the other cameras say."""
    heard = [(np.array(other.camera), in_frame(other, word_of_others[other.name][toe]), frame_height(other))
             for other in others if toe in word_of_others[other.name]
             and not (is_reference and word_of_others[other.name][toe][2] < SURE_ENOUGH)]
    if toe not in found[picture.name] or len(heard) < min(len(others), 2):
        return np.nan
    camera, place = np.array(picture.camera), in_frame(picture, found[picture.name][toe])
    if len(others) == 1:
        return cameras.distance_to_sight_line(camera, place, *heard[0][:2]) / frame_height(picture) * 100
    views, spots = [view for view, _, _ in heard], np.array([spot for _, spot, _ in heard])
    point = cameras.triangulate(views, spots, np.ones(len(views)))
    if is_reference and any(np.linalg.norm(cameras.project(view, point[None])[0] - spot) / height * 100 > CAMERAS_AGREE
                            for view, spot, height in heard):
        return np.nan
    return float(np.linalg.norm(cameras.project(camera, point[None])[0] - place) / frame_height(picture) * 100)


def in_frame(picture: Scored, place: NDArray[np.float64]) -> NDArray[np.float64]:
    """From the picture to the 1920 x 1080 frame the camera is written for."""
    left, top, scale = picture.to_frame
    return place[:2] / scale + [left, top]


def frame_height(picture: Scored) -> float:
    """His height in that frame's pixels."""
    return picture.height / picture.to_frame[2]


# ---- tables
def table(names: list[str]) -> None:
    """All numbers of all models, as JSON and as Markdown."""
    models, pictures = places.read(HERE / "models.json"), load_pictures()
    groups = defaultdict(list)
    for picture in pictures:
        groups[picture.group].append(picture)
    found = {name: {group: {picture.name: found_by(name, models[name]["slots"], picture) for picture in members}
                    for group, members in groups.items() if was_asked(name, members)} for name in names}
    reference = {group: {picture.name: found_by(VITPOSE, None, picture) for picture in members}
                 for group, members in groups.items()}
    results = {name: {group: measure(group, members, found[name][group], reference[group])
                      for group, members in groups.items() if group in found[name]} for name in names}
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    text = as_markdown(results, groups)
    (HERE / "score_table.md").write_text(text)
    print(text)


def was_asked(name: str, pictures: list[Scored]) -> bool:
    """Whether all answers are stored; v9 is gone from Roboflow and has them for two sets only."""
    return all(answer_path(name, asdict(picture)).is_file() for picture in pictures)


def measure(group: str, pictures: list[Scored], found: dict[str, Found], reference: dict[str, Found]) -> dict[str, Any]:
    """The numbers of one clip and one model."""
    if group.startswith(CAMERAS):
        own = misses_across_cameras(pictures, found, found, is_reference=False)
        against = misses_across_cameras(pictures, found, reference, is_reference=True)
        return dict(own={kind: summary_of_measured(values) for kind, values in own.items() if values},
                    against_vitpose={kind: summary_of_measured(values) for kind, values in against.items() if values})
    return dict(pictures=len(pictures), player_found=sum(bool(one) for one in found.values()),
                swaps=count_swaps(pictures, found), swaps_could_be_seen_in=count_comparable(pictures, found),
                **{part: summary(misses_of_marks(pictures, found, joints)) for part, joints in FEET.items()})


def summary_of_measured(values: list[float]) -> dict[str, Any]:
    """Coverage, and the errors among those that could be measured."""
    measured = [value for value in values if np.isfinite(value)]
    return dict(summary(measured), coverage=f"{len(measured)} of {len(values)}")


def as_markdown(results: dict[str, Any], groups: dict[str, list[Scored]]) -> str:
    """Two tables: marks with swaps, and cameras."""
    lines = ["| Clip | placed by | model | toes: median / p90 / over 10% (n) | ankles: median / p90 / over 10% (n) | swaps |",
             "|---|---|---|---|---|---|"]
    for group in (HAND_MARKED, FRONT, RONALDO, YAMAL):
        who = {groups[group][0].source.get(joint) for joint in groups[group][0].marks if joint.endswith(("toe", "ankle"))}
        placed = ", ".join(sorted(filter(None, who))) or "a person's marks"
        for name, rows in results.items():
            if group not in rows:
                continue
            row, comparable = rows[group], rows[group]["swaps_could_be_seen_in"]
            swaps = f"{row['swaps']} of {comparable}" if comparable else "cannot be seen"
            lines.append(f"| {group} | {placed} | {name} | {cell(row['toes'])} | {cell(row['ankles'])} | {swaps} |")
    lines += ["", "Consistency between cameras, toes only. Not accuracy.", "",
              "| Clip | measured | model | its own toes in the other cameras (coverage) | ViTPose's toes there (coverage) |", "|---|---|---|---|---|"]
    for group in (group for group in groups if group.startswith(CAMERAS)):
        for name, rows in results.items():
            for kind in rows.get(group, {}).get("own", {}):
                if not rows[group]["own"][kind].get("found"):
                    continue    # a model without toes
                own, against = rows[group]["own"][kind], rows[group]["against_vitpose"][kind]
                lines.append(f"| {group.removeprefix(CAMERAS)} | {kind} | {name} | {cell(own, own['coverage'])} | {cell(against, against['coverage'])} |")
    return "\n".join(lines) + "\n"


def cell(numbers: dict[str, Any], count: str | None = None) -> str:
    """median / p90 / share over 10%, and of how many."""
    if not numbers.get("found"):
        return f"none ({count or numbers['points']})"
    return f"{numbers['median']} / {numbers['p90']} / {numbers['over_10']}% ({count or numbers['points']})"


if __name__ == "__main__":
    if sys.argv[1:2] == ["vitpose"]:
        ask_vitpose()
    elif sys.argv[1:2] == ["table"]:
        table(sys.argv[2:] or list(places.read(HERE / "models.json")))
    else:
        raise SystemExit(__doc__)
