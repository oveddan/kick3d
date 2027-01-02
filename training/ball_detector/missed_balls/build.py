"""The pictures to upload, in COCO form: whole frames, crops round a ball, crops with no ball, as in ../crops.py.

    python -B training/ball_detector/missed_balls/build.py          -> work/data/{train,valid}/, manifest.json
    python -B training/ball_detector/missed_balls/build.py match    -> work/data_match/, manifest_match.json
                                                                    both: work/built_*.jpg, contact sheets

A whole frame is used only when every ball in it has a box. Where there are other balls (spares on cones by the
boards, a ball held by a ball boy) only close crops are used, and none that touches a place that was not settled.
No recolored copies: the older set needed them because its balls were nearly all white, and this one has real yellow
and orange balls.

`match` is the set for the match ball only: the same pictures, without the boxes of spare balls and without the pictures that
had no other box. A spare ball that stays in sight without a box teaches the model to leave it alone.
"""
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter
from typing import Any, NamedTuple

import cv2
import numpy as np

from guard import reason_to_leave_out, rules_from
from kinds import SPARE, Kinds, kind_of, round_kinds
from places import FRAMES, HERE, WORK, read, write

DATA_SETS = {"all": (WORK / "data", HERE / "manifest.json"), "match": (WORK / "data_match", HERE / "manifest_match.json")}
VALID_SHARE, APART = 0.12, 5
MOST_CLOSE = 500  # pixels: the widest crop from a picture that has unmarked balls
HARD_KINDS = ("missed", "wrong", "silent")  # these get a second crop

Box = list[float]
Square = tuple[int, int, int]  # left, top, side


class Made(NamedTuple):
    """One picture to upload."""

    kind: str  # whole, ball1, ball1b, ball2 or none
    picture: np.ndarray
    square: Square | None  # none: the whole frame
    boxes: list[Box]  # in the picture's own pixels


def inside(boxes: list[Box], square: Square) -> list[Box] | None:
    """The boxes in the crop's own pixels, or None if its edge cuts through a ball."""
    left, top, side = square
    found = []
    for box in boxes:
        part = [max(box[0], left), max(box[1], top), min(box[2], left + side), min(box[3], top + side)]
        share = max(0, part[2] - part[0]) * max(0, part[3] - part[1]) / ((box[2] - box[0]) * (box[3] - box[1]))
        if share > 0.9:
            found.append([part[0] - left, part[1] - top, part[2] - left, part[3] - top])
        elif share > 0:
            return None
    return found


def touches(boxes: list[Box], square: Square) -> bool:
    left, top, side = square
    return any(box[2] > left and box[0] < left + side and box[3] > top and box[1] < top + side for box in boxes)


def crop_round(label: dict[str, Any], ball: Box, chance: random.Random) -> tuple[Square, list[Box]] | None:
    """A square 12 to 60 balls wide with the ball anywhere in it."""
    width, height = label["size"]
    boxes = [one["box"] for one in label["balls"]]
    size = max(ball[2] - ball[0], ball[3] - ball[1])
    widest = height if label["all_boxed"] else max(160, min(MOST_CLOSE, int(25 * size)))
    for _ in range(300):
        side = int(np.clip(size * math.exp(chance.uniform(math.log(12), math.log(60))), 160, height))
        side = side if side <= widest else chance.randint(160, widest)
        left = int(np.clip((ball[0] + ball[2]) / 2 - side * chance.uniform(0.12, 0.88), 0, width - side))
        top = int(np.clip((ball[1] + ball[3]) / 2 - side * chance.uniform(0.12, 0.88), 0, height - side))
        square = (left, top, side)
        found = inside(boxes, square)
        if found and (label["all_boxed"] or not touches(label["unsure"], square)):
            return square, found
    return None


def crop_without_ball(label: dict[str, Any], chance: random.Random) -> Square | None:
    """A square with no ball. Half the time it holds something that was taken for a ball: a boot, a glove, a cap."""
    width, height = label["size"]
    boxes = [one["box"] for one in label["balls"]]
    mistaken = chance.choice(label["unsure"]) if label["unsure"] and chance.random() < 0.5 else None
    for _ in range(300):
        side = chance.randint(200, min(900, height))
        left, top = chance.randint(0, width - side), chance.randint(0, height - side)
        if mistaken:
            left = int(np.clip(mistaken[0] - side * chance.uniform(0.12, 0.88), 0, width - side))
            top = int(np.clip(mistaken[1] - side * chance.uniform(0.12, 0.88), 0, height - side))
        if not touches(boxes, (left, top, side)):
            return left, top, side
    return None


def split_of(labels: list[dict[str, Any]]) -> dict[str, str]:
    """{picture: train, valid or gap}. Validation is one run of pictures in the middle of every clip."""
    split = {}
    for clip in sorted({label["clip"] for label in labels}):
        run = sorted((label for label in labels if label["clip"] == clip), key=lambda label: label["frame"])
        many = max(1, round(VALID_SHARE * len(run)))
        start = (len(run) - many) // 2
        valid = [label["frame"] for label in run[start:start + many]]
        for label in run:
            near = any(abs(label["frame"] - frame) < APART for frame in valid)
            split[label["id"]] = "valid" if label["frame"] in valid else "gap" if near else "train"
    return split


def pictures_of(label: dict[str, Any]) -> list[Made]:
    """The pictures made from one checked frame."""
    chance = random.Random(label["id"])
    picture = cv2.imread(str(FRAMES / (label["id"] + ".png")))
    boxes = [ball["box"] for ball in label["balls"]]
    made = [Made("whole", picture, None, boxes)] if label["all_boxed"] else []
    rounds = 2 if label["kind"] in HARD_KINDS else 1
    taken: set[Square] = set()  # a big ball gives a crop of the full height more than once
    for number, ball in enumerate(boxes[:2]):
        for turn in range(rounds if number == 0 else 1):
            crop = crop_round(label, ball, chance)
            if crop and crop[0] not in taken:
                taken.add(crop[0])
                square, found = crop
                left, top, side = square
                made.append(Made("ball%d%s" % (number + 1, "b" * turn), picture[top:top + side, left:left + side], square,
                                 found))
    if label["all_boxed"] and (not boxes or chance.random() < 0.5):
        if square := crop_without_ball(label, chance):
            left, top, side = square
            made.append(Made("none", picture[top:top + side, left:left + side], square, []))
    return made


def without_spares(made: Made, label: dict[str, Any], kinds: Kinds) -> tuple[Made | None, int]:
    """(the picture without its spare-ball boxes, how many those were). No picture if it had no other box."""
    wanted = [ball["box"] for ball in label["balls"] if kind_of(kinds, label["id"], ball["box"]) != SPARE]
    kept = wanted if made.square is None else inside(wanted, made.square) or []
    dropped = len(made.boxes) - len(kept)
    return (None if dropped and not kept else made._replace(boxes=kept)), dropped


def sheet(rows: list[tuple[str, list[Box]]]) -> np.ndarray:
    tiles = []
    for file, boxes in rows:
        picture = cv2.imread(file)
        zoom = 200 / max(picture.shape[:2])
        tile = np.zeros((200, 200, 3), np.uint8)
        small = cv2.resize(picture, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)[:200, :200]
        tile[:small.shape[0], :small.shape[1]] = small
        for box in boxes:
            cv2.rectangle(tile, (int(box[0] * zoom) - 3, int(box[1] * zoom) - 3),
                          (int(box[2] * zoom) + 3, int(box[3] * zoom) + 3), (0, 255, 0), 1)
        tiles.append(tile)
    tiles += [np.zeros((200, 200, 3), np.uint8)] * (-len(tiles) % 10)
    return np.vstack([np.hstack(tiles[start:start + 10]) for start in range(0, len(tiles), 10)])


def main(which: str = "all") -> None:
    data_set, manifest_file = DATA_SETS[which]
    kinds = round_kinds() if which == "match" else None
    left_out: list[str] = []  # pictures whose only boxes were spare balls
    boxes_left_out: dict[str, int] = {}  # {picture that stays: how many spare-ball boxes it lost}
    rules = rules_from()
    labels = [label for label in read(WORK / "labels.json") if not label["held_out"]]
    held = [(row["video"], row["frame"]) for row in read(HERE / "held_out.json")]
    shutil.rmtree(data_set, ignore_errors=True)
    split = split_of(labels)
    sets = {name: dict(images=[], annotations=[], categories=[dict(id=0, name="ball", supercategory="none")])
            for name in ("train", "valid")}
    counts, shown = Counter(), []
    for label in labels:
        if split[label["id"]] == "gap":
            counts["left out, next to validation"] += 1
            continue
        if reason := reason_to_leave_out(label["video"], label["frame"], rules):
            raise SystemExit("STOP: %s is held out: %s" % (label["id"], reason))
        if any(video == label["video"] and abs(frame - label["frame"]) < APART for video, frame in held):
            raise SystemExit("STOP: %s is next to this round's test set" % label["id"])
        folder, coco = data_set / split[label["id"]], sets[split[label["id"]]]
        folder.mkdir(parents=True, exist_ok=True)
        for made in pictures_of(label):
            name = "mb_%s__%s.jpg" % (label["id"], made.kind)
            if kinds is not None:
                filtered, dropped = without_spares(made, label, kinds)
                counts["spare-ball boxes left out"] += dropped
                if filtered is None:
                    left_out.append(name)
                    counts["pictures left out", label["clip"]] += 1
                    continue
                made = filtered
                if dropped:
                    boxes_left_out[name] = dropped
            kind, picture, _, boxes = made
            cv2.imwrite(str(folder / name), picture, [cv2.IMWRITE_JPEG_QUALITY, 93])
            image = dict(id=len(coco["images"]), file_name=name, width=picture.shape[1], height=picture.shape[0])
            coco["images"].append(image)
            for box in boxes:
                wide, high = box[2] - box[0], box[3] - box[1]
                coco["annotations"].append(dict(
                    id=len(coco["annotations"]), image_id=image["id"], category_id=0, iscrowd=0, area=wide * high,
                    bbox=[round(float(value), 1) for value in (box[0], box[1], wide, high)]))
            counts[split[label["id"]], kind.rstrip("12b") if kind != "none" else kind] += 1
            shown.append((str(folder / name), boxes))
    manifest: dict[str, Any] = dict(files={}, sha256={})
    if kinds is not None:
        manifest["left_out"] = dict(
            why="the only balls with a box are spare balls (kinds.py)", pictures=sorted(left_out),
            why_boxes="a spare ball; the picture stays, for the match ball in it", boxes=boxes_left_out)
    for name, coco in sets.items():
        file = data_set / name / "_annotations.coco.json"
        write(file, coco)
        manifest["files"][name] = sorted(image["file_name"] for image in coco["images"])
        manifest["sha256"][name] = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest_file.write_text(json.dumps(manifest, indent=1) + "\n")
    random.Random(1).shuffle(shown)
    for number in range(2):
        cv2.imwrite(str(WORK / ("built_%s_%d.jpg" % (which, number))), sheet(shown[number * 80:number * 80 + 80]))
    for key, many in sorted(counts.items(), key=str):
        print(key, many)
    print({name: len(coco["images"]) for name, coco in sets.items()}, "boxes",
          {name: len(coco["annotations"]) for name, coco in sets.items()})


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1:] != ["match"]:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
