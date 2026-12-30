"""People boxed and numbered on a picture, for a question to a vision model. Needs no clip.

    numbered_picture(picture, {1: box, 2: box})     the picture, and under it a crop of each number
    draw_boxes(picture, {1: box, 2: box})           only the picture

A box is (left, top, right, bottom) in pixels. A number is whatever the caller gives, so the same man
can keep his number from picture to picture.
"""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
# Colours are blue, green, red. Told apart on grass, and no team's shirt matters: only the frame has it.
COLOURS = [(0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 165, 255), (255, 255, 255), (0, 0, 255),
           (255, 120, 60), (180, 105, 255)]
BOX_MARGIN = 3  # pixels between the man and his frame
CROP_HEIGHT, CROP_WIDTH = 260, 200  # pixels of one crop in the strip
CROP_MARGIN = 0.15  # of the box, round him
LABEL_HEIGHT = 34


def colour_of(number: int) -> tuple[int, int, int]:
    """The colour of a number, the same in every picture."""
    return COLOURS[(number - 1) % len(COLOURS)]


def write_number(picture: np.ndarray, number: int, corner: tuple[int, int], size: float) -> None:
    """The number in its colour on black, its lower left corner at `corner`, kept inside the picture."""
    text = str(number)
    (width, height), _ = cv2.getTextSize(text, FONT, size, 2)
    left = int(np.clip(corner[0], 0, picture.shape[1] - width - 6))
    bottom = int(np.clip(corner[1], height + 6, picture.shape[0] - 1))
    cv2.rectangle(picture, (left, bottom - height - 6), (left + width + 6, bottom), (0, 0, 0), -1)
    cv2.putText(picture, text, (left + 3, bottom - 3), FONT, size, colour_of(number), 2, cv2.LINE_AA)


def draw_boxes(picture: np.ndarray, boxes: dict[int, list[float]], text_size: float = 0.7) -> np.ndarray:
    """A copy of the picture with a frame and a number round each man."""
    drawn = picture.copy()
    for number, (left, top, right, bottom) in boxes.items():
        corners = [round(left) - BOX_MARGIN, round(top) - BOX_MARGIN,
                   round(right) + BOX_MARGIN, round(bottom) + BOX_MARGIN]
        cv2.rectangle(drawn, tuple(corners[:2]), tuple(corners[2:]), colour_of(number), 2)
    for number, (left, top, right, _) in boxes.items():  # after all frames, so that none crosses a number
        half_text = cv2.getTextSize(str(number), FONT, text_size, 2)[0][0] // 2 + BOX_MARGIN
        write_number(drawn, number, (round((left + right) / 2) - half_text, round(top) - 2 * BOX_MARGIN),
                     text_size)
    return drawn


def crop_of(picture: np.ndarray, number: int, box: list[float]) -> np.ndarray:
    """One man enlarged, under his number, in a cell of fixed size."""
    left, top, right, bottom = box
    across, down = CROP_MARGIN * (right - left), CROP_MARGIN * (bottom - top)
    height, width = picture.shape[:2]
    columns = np.clip([left - across, right + across], 0, width).astype(int)
    rows = np.clip([top - down, bottom + down], 0, height).astype(int)
    cell = np.zeros((LABEL_HEIGHT + CROP_HEIGHT, CROP_WIDTH, 3), np.uint8)
    crop = picture[rows[0]:rows[1], columns[0]:columns[1]]
    if crop.size:
        scale = min(CROP_HEIGHT / crop.shape[0], CROP_WIDTH / crop.shape[1])
        size = (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale)))
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        start = (CROP_WIDTH - size[0]) // 2
        cell[LABEL_HEIGHT:LABEL_HEIGHT + size[1], start:start + size[0]] = crop
    write_number(cell, number, (4, LABEL_HEIGHT - 4), 0.8)
    cv2.rectangle(cell, (0, 0), (CROP_WIDTH - 1, cell.shape[0] - 1), (90, 90, 90), 1)
    return cell


def numbered_picture(picture: np.ndarray, boxes: dict[int, list[float]]) -> np.ndarray:
    """The picture with everybody boxed, and rows of enlarged crops below it."""
    drawn = draw_boxes(picture, boxes)
    if not boxes:
        return drawn
    cells = [crop_of(picture, number, box) for number, box in sorted(boxes.items())]
    in_a_row = drawn.shape[1] // CROP_WIDTH
    cells += [np.zeros_like(cells[0])] * (-len(cells) % in_a_row)
    strips = [np.hstack(cells[start:start + in_a_row]) for start in range(0, len(cells), in_a_row)]
    strips = [cv2.copyMakeBorder(strip, 0, 0, 0, drawn.shape[1] - strip.shape[1], cv2.BORDER_CONSTANT)
              for strip in strips]
    return np.vstack([drawn, *strips])
