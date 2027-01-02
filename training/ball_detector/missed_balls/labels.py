"""Turns the eye check into labels, and leaves out training pictures that show the same moment as a held-out one.

    python -B training/ball_detector/missed_balls/labels.py    -> work/labels.json, held_out.json, label_record.json

Broadcasts show the same replay twice, and slow motion shows nearly the same picture for many frames, so a distance in
frames is not enough: pictures of a clip are also compared with each other.
"""
import json
from collections import Counter
from typing import Any

import cv2
import numpy as np

from guard import reason_to_leave_out, rules_from
from places import CLIPS, DATA, FRAMES, HERE, WORK, picture_name, read, write
from verdicts import Verdict, verdicts

# mean gray difference (of 255) of two small copies below which two pictures count as the same
COPY_OF_HELD_OUT, COPY = 2.5, 0.8
APART = 5  # frames between a training picture and a held-out one, or a second showing of it
# what the older data set calls a clip
OLD_NAME = {"seriea": "seriea", "bellingham": "yfb", "pulisic": "pulisic", "debruyne": "rnvd"}
HELD_OUT = HERE / "held_out.json"
RECORD = HERE / "label_record.json"  # every picture: what the box came from and what the check said


def small(name: str) -> np.ndarray:
    """A small gray copy, for comparing."""
    picture = cv2.imread(str(FRAMES / (name + ".png")), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(picture, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def difference(one: np.ndarray, other: np.ndarray) -> float:
    return float(np.abs(one - other).mean())


def copies(names: list[str], held_out: list[str]) -> dict[str, str]:
    """{a training picture: the held-out or earlier training picture it is a copy of}. A held-out one is never dropped."""
    looks = {name: small(name) for name in names + held_out}
    found: dict[str, str] = {}
    kept: list[str] = []
    for name in names:
        limits = [(other, COPY_OF_HELD_OUT) for other in held_out] + [(other, COPY) for other in kept]
        same = next((other for other, limit in limits if difference(looks[name], looks[other]) < limit), None)
        if same:
            found[name] = same
        else:
            kept.append(name)
    return found


def seen_again(video: str, frames: list[int]) -> dict[int, list[int]]:
    """{a held-out frame: other frames of the video, at least 60 away, that show the same moment}: a replay shown twice."""
    capture = cv2.VideoCapture(str(DATA / "video" / video))
    looks = []
    while True:
        good, picture = capture.read()
        if not good:
            break
        looks.append(cv2.resize(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA))
    stack = np.array(looks, np.int16)
    again = {}
    for frame in frames:
        differences = np.abs(stack - stack[frame]).mean((1, 2))
        differences[max(0, frame - 60):frame + 61] = 255
        again[frame] = [int(other) for other in np.flatnonzero(differences < COPY_OF_HELD_OUT)]
    return again


def balls(name: str, verdict: Verdict, shown: list[dict[str, Any]], hand: dict[str, list[float]]) -> list[dict[str, Any]]:
    """The boxes that passed the check, the one placed by hand first."""
    placed = [dict(box=hand[name], source="placed by hand")] if verdict.by_hand else []
    return placed + [dict(box=shown[number - 1]["box"], source=shown[number - 1]["source"]) for number in verdict.right]


def unsure(name: str, right: list[dict[str, Any]], proposals: list[dict[str, Any]]) -> list[list[float]]:
    """Places SAM 3 or a stored run took for a ball that did not pass, or were too weak to be shown."""
    def is_right(box: list[float]) -> bool:
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return any(one["box"][0] - 6 <= x <= one["box"][2] + 6 and one["box"][1] - 6 <= y <= one["box"][3] + 6
                   for one in right)
    return [one["box"] for one in proposals if not is_right(one["box"]) and one["source"] != "3D ball"]


def main() -> None:
    chosen = sorted(read(WORK / "chosen.json"), key=lambda record: (record["clip"], record["frame"]))
    shown, proposals = read(WORK / "shown.json"), read(WORK / "proposals.json")
    checked, hand, rules = verdicts(), read(HERE / "hand_boxes.json"), rules_from()
    labels, record_rows = [], []
    for record in chosen:
        if reason := reason_to_leave_out(record["video"], record["frame"], rules):
            raise SystemExit("STOP: %s is held out: %s" % (record["id"], reason))
        name, verdict = record["id"], checked[record["id"]]
        right = balls(name, verdict, shown[name], hand)
        size = cv2.imread(str(FRAMES / (name + ".png"))).shape
        if verdict.use:
            labels.append(dict(id=name, clip=record["clip"], video=record["video"], frame=record["frame"],
                               shot=record.get("shot"), kind=record["kind"], held_out=record["held_out"],
                               size=[size[1], size[0]], balls=right, all_boxed=verdict.all_boxed,
                               unsure=unsure(name, right, proposals[name])))
        record_rows.append(dict(id=name, kind=record["kind"], held_out=record["held_out"],
                                verdict="left out" if not verdict.use else "no ball" if not right else "ball",
                                boxes=[dict(box=ball["box"], source=ball["source"]) for ball in right],
                                every_ball_boxed=verdict.all_boxed))
    same: dict[str, str] = {}
    shown_before = {}  # held-out pictures whose moment the version 2 data set has from another showing
    for clip in sorted({label["clip"] for label in labels}):
        training = {label["id"]: label["frame"] for label in labels if label["clip"] == clip and not label["held_out"]}
        held = {label["id"]: label["frame"] for label in labels if label["clip"] == clip and label["held_out"]}
        again = seen_again(CLIPS[clip], list(held.values()))
        for name, frame in training.items():
            twin = next((other for other, others in again.items() if any(abs(frame - one) <= APART for one in others)), None)
            if twin is not None:
                same[name] = picture_name(clip, twin)
        same |= copies([name for name in training if name not in same], list(held))
        old = [picture["frame"] for picture in read(DATA / "training/ball_detector/work/labels.json")
               if picture["clip"] == OLD_NAME.get(clip)]
        for name, frame in held.items():
            if any(abs(one - other) <= APART for one in again[frame] for other in old):
                shown_before[name] = "left out, version 2 was trained on another showing of this moment"
    for row in record_rows:
        if row["id"] in same:
            row["verdict"] = "left out, a copy of " + same[row["id"]]
        row["verdict"] = shown_before.get(row["id"], row["verdict"])
    labels = [label for label in labels if label["id"] not in same and label["id"] not in shown_before]
    write(WORK / "labels.json", labels)
    lines = [json.dumps(row) for row in record_rows]
    RECORD.write_text("[\n" + ",\n".join(lines) + "\n]\n")
    held = [dict(id=label["id"], video=label["video"], frame=label["frame"], kind=label["kind"],
                 balls=[ball["box"] for ball in label["balls"]], every_ball_boxed=label["all_boxed"],
                 ball_like=label["unsure"]) for label in labels if label["held_out"]]
    HELD_OUT.write_text("[\n" + ",\n".join(json.dumps(row) for row in held) + "\n]\n")
    held_ids = {label["id"] for label in labels if label["held_out"]}
    print("held out but known to version 2", len(shown_before))
    print("copies left out", len(same), "of them copies of held-out ones", sum(other in held_ids for other in same.values()))
    print("clip            training: ball, no ball   held out: ball, no ball")
    count = Counter((label["clip"], label["held_out"], bool(label["balls"])) for label in labels)
    for clip in sorted({label["clip"] for label in labels}):
        print("%-18s %4d %4d   %4d %4d" % (clip, *(count[clip, held_out, ball] for held_out in (False, True)
                                                    for ball in (True, False))))
    print("total", len(labels), "training", sum(not label["held_out"] for label in labels), "sources",
          Counter(ball["source"] for label in labels for ball in label["balls"]))


if __name__ == "__main__":
    main()
