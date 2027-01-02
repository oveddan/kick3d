"""SAM 3's masks for every chosen picture, as in ../ask.py: "soccer ball", four crops on a sheet to a call.

    KICK3D_KEYHELPER=http://127.0.0.1:8798 python -B training/ball_detector/missed_balls/propose.py    -> work/proposals.json

Each picture is asked in six tiles, so that a second ball is not missed, and once more close up where the detector,
SAM 3 or the 3D ball had a place in the stored runs. The stored places are kept beside the masks for the eye check.
Answers are kept in work/sam3/, so a second run makes no calls.
"""
import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import cv2
import numpy as np

from calls import post
from places import FRAMES, WORK, read, write

URL = "https://serverless.roboflow.com/sam3/concept_segment"
CELL = 504  # pixels: a sheet is two by two of these
TILE, CLOSE_UP = (680, 580), 300  # pixels of the picture
LEAST_CONFIDENCE = 0.15
ANSWERS = WORK / "sam3"


class Crop(NamedTuple):
    """A part of a picture on a sheet. It is scaled to fit the cell, not stretched."""

    picture: str
    left: int
    top: int
    width: int
    height: int

    @property
    def scale(self) -> float:
        return CELL / max(self.width, self.height)


def crops_of(record: dict[str, Any]) -> tuple[list[Crop], list[Crop]]:
    """(the six tiles, the close-up if there is a place to look at)."""
    height, width = cv2.imread(str(FRAMES / (record["id"] + ".png"))).shape[:2]
    tile_width, tile_height = round(TILE[0] * width / 1920), round(TILE[1] * height / 1080)
    tiles = [Crop(record["id"], int(left), int(top), tile_width, tile_height)
             for top in np.linspace(0, height - tile_height, 2) for left in np.linspace(0, width - tile_width, 3)]
    places = record["path"][:1] or [find["xy"] for find in record["sam3"][:1]] or [
        find["xy"] for find in sorted(record["best"], key=lambda find: -find["conf"])[:1]]
    close = [Crop(record["id"], int(np.clip(x - CLOSE_UP / 2, 0, width - CLOSE_UP)),
                  int(np.clip(y - CLOSE_UP / 2, 0, height - CLOSE_UP)), CLOSE_UP, CLOSE_UP) for x, y in places]
    return tiles, close


def ask(crops: list[Crop]) -> list[dict[str, Any]]:
    """One call -> [{picture, box, conf, fill}] in the pictures' own pixels."""
    name = hashlib.sha256(json.dumps(crops).encode()).hexdigest()[:20]
    file = ANSWERS / (name + ".json")
    if not file.exists():
        sheet = np.zeros((2 * CELL, 2 * CELL, 3), np.uint8)
        for index, crop in enumerate(crops):
            part = cv2.imread(str(FRAMES / (crop.picture + ".png")))[
                crop.top:crop.top + crop.height, crop.left:crop.left + crop.width]
            part = cv2.resize(part, None, fx=crop.scale, fy=crop.scale,
                              interpolation=cv2.INTER_CUBIC if crop.scale > 1 else cv2.INTER_AREA)[:CELL, :CELL]
            row, column = index // 2 * CELL, index % 2 * CELL
            sheet[row:row + part.shape[0], column:column + part.shape[1]] = part
        image = base64.b64encode(cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()).decode()
        body = dict(image=dict(type="base64", value=image), model_id="sam3/sam3_final",
                    prompts=[dict(type="text", text="soccer ball")], output_prob_thresh=0.1, format="polygon")
        answer = post("sam3", URL, {"Content-Type": "application/json", "Accept": "application/json"},
                      json.dumps(body).encode())
        write(file, dict(crops=crops, answer=json.loads(answer)))
    return finds_in(read(file)["answer"], crops)


def finds_in(answer: dict[str, Any], crops: list[Crop]) -> list[dict[str, Any]]:
    finds = []
    for prediction in (one for prompt in answer["prompt_results"] for one in prompt["predictions"]):
        rings = [np.array(ring, np.float32) for ring in prediction.get("masks") or [] if len(ring) >= 3]
        if not rings or prediction["confidence"] < LEAST_CONFIDENCE:
            continue
        ring = max(rings, key=cv2.contourArea)
        column, row = (int(min(max(value // CELL, 0), 1)) for value in ring.mean(0))
        if row * 2 + column >= len(crops):
            continue
        crop = crops[row * 2 + column]
        ring = (ring - [column * CELL, row * CELL]) / crop.scale + [crop.left, crop.top]
        short, long = sorted(cv2.minAreaRect(ring.astype(np.float32))[1])
        finds.append(dict(picture=crop.picture, conf=round(float(prediction["confidence"]), 3),
                          box=[round(float(value), 1) for value in (*ring.min(0), *ring.max(0))],
                          fill=round(float(cv2.contourArea(ring.astype(np.float32)) / max(1, short * long)), 2),
                          close_up=crop.width == CLOSE_UP))
    return finds


def middle(box: list[float]) -> np.ndarray:
    return (np.array(box[:2]) + box[2:]) / 2


def proposals_of(record: dict[str, Any], finds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry a ball: SAM 3's box (the close-up's first), then a detector box SAM 3 has nothing for."""
    kept: list[dict[str, Any]] = []
    for find in sorted(finds, key=lambda find: (not find["close_up"], -find["conf"])):
        size = max(find["box"][2] - find["box"][0], find["box"][3] - find["box"][1])
        if all(np.hypot(*(middle(find["box"]) - middle(other["box"]))) > max(8, 0.6 * size) for other in kept):
            kept.append(dict(box=find["box"], conf=find["conf"], fill=find["fill"], source="sam3"))
    for find in sorted(record["best"] + record["sam3"], key=lambda find: -find["conf"]):
        box = find.get("box") or [find["xy"][0] - 8, find["xy"][1] - 8, find["xy"][0] + 8, find["xy"][1] + 8]
        if all(np.hypot(*(middle(box) - middle(other["box"]))) > max(12, 0.6 * (other["box"][2] - other["box"][0]))
               for other in kept):
            kept.append(dict(box=box, conf=round(find["conf"], 3), fill=None,
                             source="stored box" if find.get("box") else "stored place"))
    for place in record["path"][:1]:
        if all(np.hypot(*(middle(other["box"]) - place)) > 40 for other in kept):
            kept.append(dict(box=[place[0] - 8, place[1] - 8, place[0] + 8, place[1] + 8], conf=0,
                             fill=None, source="3D ball"))
    return kept


def main() -> None:
    chosen = read(WORK / "chosen.json")
    with ThreadPoolExecutor(8) as pool:
        both = list(pool.map(crops_of, chosen))
        tiles, close = [crop for pair in both for crop in pair[0]], [crop for pair in both for crop in pair[1]]
        sheets = [group[start:start + 4] for group in (tiles, close) for start in range(0, len(group), 4)]
        print("pictures", len(chosen), "calls for all of them", len(sheets), flush=True)
        finds = [find for answer in pool.map(ask, sheets) for find in answer]
    write(WORK / "proposals.json", {record["id"]: proposals_of(
        record, [find for find in finds if find["picture"] == record["id"]]) for record in chosen})
    proposals = read(WORK / "proposals.json")
    print("with a proposal", sum(map(bool, proposals.values())), "boxes", sum(map(len, proposals.values())))


if __name__ == "__main__":
    main()
