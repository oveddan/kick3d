"""The blocks of kick3d-motion-joints and kick3d-ball-pictures.

build.py puts this text after ../../blocks/picture.py, whose `_only`, `_people`, `run_window`, SCORE
and SIZE are used here, and copies into each definition the functions its block needs.
"""
from typing import Any

import cv2
import numpy as np
import supervision as sv
from numpy.typing import NDArray

Box = list[float]  # left, top, right, bottom in pixels of the whole picture
Outline = NDArray[np.float64]  # shape (corners, 2), x then y, in pixels of the whole picture
ModelAnswer = Any  # a `Batch` or list of sv.Detections, one a crop: what `_only` takes

FEWEST_CORNERS = 3  # of an outline


# ---- everybody the pose model saw
def run_people(
    self, upright: ModelAnswer, turned_90: ModelAnswer, turned_180: ModelAnswer,
    turned_270: ModelAnswer, kicker_box: Box
) -> dict[str, list[dict[str, Any]]]:
    """Everybody the pose model saw in one picture, in pixels of that picture.

    upright ... turned_270: its answers on the crop, turned by so many degrees.
    Who is the kicker is settled later, over the whole window (`kick3d-motion`).
    """
    area = run_window(None, kicker_box)["area"]
    everybody = []
    for degrees, answer in ((0, upright), (90, turned_90), (180, turned_180), (270, turned_270)):
        found = _only(answer)
        if found is None:
            continue
        for xy, confidence, score in _people(found, degrees, area):
            if score >= SCORE:
                everybody.append(_person_as_plain_numbers(xy, confidence, score, degrees))
    return {"people": everybody}


def _person_as_plain_numbers(xy: NDArray[np.float64], confidence: NDArray[np.float64], score: float,
                             degrees: int) -> dict[str, Any]:
    """One person as plain numbers. xy: shape (17, 2), pixels. confidence: shape (17,)."""
    return {"xy": np.round(xy, 2).tolist(), "conf": np.round(confidence, 4).tolist(),
            "score": round(score, 4), "turn": degrees}


# ---- where the ball is looked for
def run_area(self, crop: Box) -> dict[str, sv.Detections]:
    """A given place as a detection, for the stock crop."""
    data = {"class_name": np.array(["area"]), "detection_id": np.array(["area"]),
            "image_dimensions": SIZE}
    area = sv.Detections(xyxy=np.array([crop], float), confidence=np.array([1.0]),
                         class_id=np.array([0]), data=data)
    return {"area": area}


def run_ask(self, detector: ModelAnswer, sam3_rule: str, crop: Box) -> dict[str, sv.Detections]:
    """The same place again if SAM 3 is to look too, else nothing.

    detector: what the ball detector saw. sam3_rule: "never", "always" or "if nothing".
    """
    found = _only(detector)
    saw_nothing = found is None or not len(found)
    if sam3_rule == "always" or (sam3_rule == "if nothing" and saw_nothing):
        return run_area(None, crop)
    return {"area": sv.Detections.empty()}


# ---- what was seen there
def run_outlines(self, found: ModelAnswer, crop: Box) -> dict[str, list[dict[str, Any]] | None]:
    """A box's four corners, or a mask's largest ring, in pixels of the whole picture.

    crop: not read; it only says which picture this is about. None if the model was not asked.
    """
    detections = _only(found)
    if detections is None:
        return {"outlines": None}
    outlines = []
    for number in range(len(detections)):
        outline = _outline_in_whole_picture(detections, number)
        if outline is not None:
            confidence = round(float(detections.confidence[number]), 4)
            outlines.append({"ring": np.round(outline, 2).tolist(), "conf": confidence})
    return {"outlines": outlines}


def _outline_in_whole_picture(detections: sv.Detections, number: int) -> Outline | None:
    """The outline of one detection; None for a mask without any area."""
    if detections.mask is None:
        outline_in_crop = _box_corners(detections, number)
    else:
        outline_in_crop = _largest_ring(detections.mask[number])
    if outline_in_crop is None:
        return None
    corner_of_crop = np.asarray(detections.data["root_parent_coordinates"][number], float)[:2]
    return outline_in_crop + corner_of_crop


def _box_corners(detections: sv.Detections, number: int) -> Outline:
    """The four corners of one detection's box, in pixels of the crop."""
    left, top, right, bottom = (float(edge) for edge in detections.xyxy[number])
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]])


def _largest_ring(mask: NDArray[np.bool_]) -> Outline | None:
    """The outline of the largest part of a mask, shape (height, width), in pixels of the crop."""
    contours = cv2.findContours(np.asarray(mask).astype(np.uint8), cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)[0]
    rings = [contour[:, 0].astype(float) for contour in contours if len(contour) >= FEWEST_CORNERS]
    return max(rings, key=_area_inside, default=None)


def _area_inside(ring: Outline) -> float:
    """The area inside an outline, in square pixels."""
    return cv2.contourArea(ring.astype(np.float32))
