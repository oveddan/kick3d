"""The picture the second judge sees for one box: the place in its surroundings with corner marks, and a close look without marks."""
from typing import NamedTuple

import cv2
import numpy as np

PANEL = 840  # pixels: each half of the picture
CONTEXT_WIDTHS, CLOSE_WIDTHS = 14, 4  # box sizes shown across each half
SMALLEST = 8.0  # pixels: a smaller box is shown as if it were this big
GAP = 16  # pixels between the halves
MARK_COLOR = (255, 0, 255)
MARK_GAP, MARK_THICKNESS = 7, 2
PADDING_COLOR = (90, 90, 90)  # beyond the edge of the frame

Box = list[float]


class Window(NamedTuple):
    """A square of the frame, in its pixels."""

    left: float
    top: float
    side: float


def box_size(box: Box) -> float:
    return max(box[2] - box[0], box[3] - box[1], SMALLEST)


def centered_window(box: Box, widths: float) -> Window:
    side = widths * box_size(box)
    return Window((box[0] + box[2] - side) / 2, (box[1] + box[3] - side) / 2, side)


def context_window(box: Box, frame_width: int, frame_height: int) -> Window:
    """The surroundings of a box, moved inwards at the frame's edge and never larger than the frame is high."""
    left, top, side = centered_window(box, CONTEXT_WIDTHS)
    if side > frame_height:
        left, top, side = left + (side - frame_height) / 2, top + (side - frame_height) / 2, float(frame_height)
    return Window(min(max(left, 0.0), frame_width - side), min(max(top, 0.0), frame_height - side), side)


def box_in_panel(box: Box, window: Window, panel: int = PANEL) -> Box:
    """The box in the pixels of the enlarged window."""
    zoom = panel / window.side
    return [(value - start) * zoom for value, start in zip(box, (window.left, window.top) * 2)]


def enlarge(frame: np.ndarray, window: Window, panel: int = PANEL) -> np.ndarray:
    zoom = panel / window.side
    matrix = np.array([[zoom, 0, -window.left * zoom], [0, zoom, -window.top * zoom]])
    return cv2.warpAffine(frame, matrix, (panel, panel), flags=cv2.INTER_CUBIC if zoom > 1 else cv2.INTER_AREA,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=PADDING_COLOR)


def draw_corner_marks(picture: np.ndarray, box: Box, gap: int = MARK_GAP) -> None:
    """Four corners just outside the box, so nothing of the object is covered."""
    left, top, right, bottom = (int(round(value)) for value in (box[0] - gap, box[1] - gap, box[2] + gap, box[3] + gap))
    arm = max(6, min(right - left, bottom - top) // 4)
    for corner_x, inward_x in ((left, 1), (right, -1)):
        for corner_y, inward_y in ((top, 1), (bottom, -1)):
            for end in ((corner_x + arm * inward_x, corner_y), (corner_x, corner_y + arm * inward_y)):
                cv2.line(picture, (corner_x, corner_y), end, MARK_COLOR, MARK_THICKNESS)


def judge_picture(frame: np.ndarray, box: Box) -> np.ndarray:
    """Left: the surroundings, the box marked. Right: the same place closer, without a mark."""
    window = context_window(box, frame.shape[1], frame.shape[0])
    surroundings = enlarge(frame, window)
    draw_corner_marks(surroundings, box_in_panel(box, window))
    close = enlarge(frame, centered_window(box, CLOSE_WIDTHS))
    return np.hstack([surroundings, np.full((PANEL, GAP, 3), 255, np.uint8), close])
