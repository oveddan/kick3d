"""Sheets for the eye check: each picture whole, with its numbered proposals, and every proposal enlarged beside it.

    python -B training/ball_detector/missed_balls/review_sheets.py     -> work/review/*.jpg, work/shown.json
"""
import sys
from typing import Any

import cv2
import numpy as np

from places import FRAMES, WORK, read, write

WIDE, HIGH = 480, 270  # the whole picture
CLOSE = 135  # an enlarged proposal
ROWS, COLUMNS = 6, 2
SHOWN = 6  # proposals of a picture
GREEN, ORANGE, YELLOW = (0, 255, 0), (0, 150, 255), (0, 255, 255)


def shown(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ones worth an eye: SAM 3 at 0.4 and up, and every stored place."""
    worth = [one for one in proposals if one["source"] != "sam3" or one["conf"] >= 0.4]
    return sorted(worth, key=lambda one: (one["source"] == "sam3", one["conf"]), reverse=True)[:SHOWN]


def label(picture: np.ndarray, text: str, at: tuple[int, int], color: tuple[int, int, int]) -> None:
    cv2.putText(picture, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
    cv2.putText(picture, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)


def enlarged(picture: np.ndarray, box: list[float], number: int, one: dict[str, Any]) -> np.ndarray:
    """The proposal with four box widths round it. The box is drawn just outside its edge."""
    side = max(48.0, 4 * max(box[2] - box[0], box[3] - box[1]))
    left, top = (box[0] + box[2] - side) / 2, (box[1] + box[3] - side) / 2
    zoom = CLOSE / side
    part = cv2.warpAffine(picture, np.array([[zoom, 0, -left * zoom], [0, zoom, -top * zoom]]), (CLOSE, CLOSE),
                          flags=cv2.INTER_CUBIC if zoom > 1 else cv2.INTER_AREA)
    corner = [int(round((value - start) * zoom)) for value, start in zip(box, (left, top, left, top))]
    color = GREEN if one["source"] == "sam3" else ORANGE
    cv2.rectangle(part, (corner[0] - 2, corner[1] - 2), (corner[2] + 2, corner[3] + 2), color, 1)
    label(part, "%d %.2f" % (number, one["conf"]), (3, 13), color)
    return part


def panel(record: dict[str, Any], proposals: list[dict[str, Any]]) -> np.ndarray:
    picture = cv2.imread(str(FRAMES / (record["id"] + ".png")))
    whole = cv2.resize(picture, (WIDE, HIGH), interpolation=cv2.INTER_AREA)
    zoom = WIDE / picture.shape[1]
    for number, one in enumerate(proposals, 1):
        x, y = int((one["box"][0] + one["box"][2]) / 2 * zoom), int((one["box"][1] + one["box"][3]) / 2 * zoom)
        cv2.circle(whole, (x, y), 10, GREEN if one["source"] == "sam3" else ORANGE, 1)
        label(whole, str(number), (x + 9, y - 7), YELLOW)
    label(whole, "%s %s" % (record["id"], record["kind"]), (4, 14), YELLOW)
    parts = [enlarged(picture, one["box"], number, one) for number, one in enumerate(proposals, 1)]
    parts += [np.zeros((CLOSE, CLOSE, 3), np.uint8)] * (SHOWN - len(parts))
    return np.hstack([whole, np.vstack([np.hstack(parts[:3]), np.hstack(parts[3:6])])])


def main() -> None:
    proposals, chosen = read(WORK / "proposals.json"), read(WORK / "chosen.json")
    chosen.sort(key=lambda record: (record["clip"], record["frame"]))
    keep = {record["id"]: shown(proposals[record["id"]]) for record in chosen}
    write(WORK / "shown.json", keep)
    (WORK / "review").mkdir(exist_ok=True)
    size = ROWS * COLUMNS
    for start in range(0, len(chosen), size):
        panels = [panel(record, keep[record["id"]]) for record in chosen[start:start + size]]
        panels += [np.zeros_like(panels[0])] * (size - len(panels))
        columns = [np.vstack(panels[column * ROWS:(column + 1) * ROWS]) for column in range(COLUMNS)]
        cv2.imwrite(str(WORK / "review" / ("sheet_%02d.jpg" % (start // size))), np.hstack(columns),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("sheets", -(-len(chosen) // size))


if __name__ == "__main__":
    sys.exit(main())
