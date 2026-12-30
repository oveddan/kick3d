"""The pictures to upload, in COCO form: whole frames, crops round a ball, crops with no ball, as in ../crops.py.

    python -B training/ball_detector/missed_balls/build.py    -> work/data/{train,valid}/, manifest.json, work/built.jpg

A whole frame is used only when every ball in it has a box. Where there are other balls (spares on cones by the
boards, a ball held by a ball boy) only close crops are used, and none that touches a place that was not settled.
No recolored copies: the older set needed them because its balls were nearly all white, and this one has real yellow
and orange balls.
"""
import hashlib
import json
import math
import random
import shutil
from collections import Counter
from typing import Any

import cv2
import numpy as np

from guard import reason_to_leave_out, rules_from
from places import FRAMES, HERE, WORK, read, write

DATA_SET = WORK / "data"
MANIFEST = HERE / "manifest.json"
VALID_SHARE, APART = 0.12, 5
MOST_CLOSE = 500  # pixels: the widest crop from a picture that has unmarked balls
HARD_KINDS = ("missed", "wrong", "silent")  # these get a second crop

Box = list[float]
Square = tuple[int, int, int]  # left, top, side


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


def pictures_of(label: dict[str, Any]) -> list[tuple[str, np.ndarray, list[Box]]]:
    """[(name, picture, boxes)] made from one checked frame."""
    chance = random.Random(label["id"])
    picture = cv2.imread(str(FRAMES / (label["id"] + ".png")))
    boxes = [ball["box"] for ball in label["balls"]]
    made = [("whole", picture, boxes)] if label["all_boxed"] else []
    rounds = 2 if label["kind"] in HARD_KINDS else 1
    taken: set[Square] = set()  # a big ball gives a crop of the full height more than once
    for number, ball in enumerate(boxes[:2]):
        for turn in range(rounds if number == 0 else 1):
            crop = crop_round(label, ball, chance)
            if crop and crop[0] not in taken:
                taken.add(crop[0])
                (left, top, side), found = crop
                made.append(("ball%d%s" % (number + 1, "b" * turn), picture[top:top + side, left:left + side], found))
    if label["all_boxed"] and (not boxes or chance.random() < 0.5):
        if square := crop_without_ball(label, chance):
            left, top, side = square
            made.append(("none", picture[top:top + side, left:left + side], []))
    return made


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


def main() -> None:
    rules = rules_from()
    labels = [label for label in read(WORK / "labels.json") if not label["held_out"]]
    held = [(row["video"], row["frame"]) for row in read(HERE / "held_out.json")]
    shutil.rmtree(DATA_SET, ignore_errors=True)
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
        folder, coco = DATA_SET / split[label["id"]], sets[split[label["id"]]]
        folder.mkdir(parents=True, exist_ok=True)
        for kind, picture, boxes in pictures_of(label):
            name = "mb_%s__%s.jpg" % (label["id"], kind)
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
    manifest = dict(files={}, sha256={})
    for name, coco in sets.items():
        file = DATA_SET / name / "_annotations.coco.json"
        write(file, coco)
        manifest["files"][name] = sorted(image["file_name"] for image in coco["images"])
        manifest["sha256"][name] = hashlib.sha256(file.read_bytes()).hexdigest()
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    random.Random(1).shuffle(shown)
    for number in range(2):
        cv2.imwrite(str(WORK / ("built_%d.jpg" % number)), sheet(shown[number * 80:number * 80 + 80]))
    for key, many in sorted(counts.items(), key=str):
        print(key, many)
    print({name: len(coco["images"]) for name, coco in sets.items()}, "boxes",
          {name: len(coco["annotations"]) for name, coco in sets.items()})


if __name__ == "__main__":
    main()
