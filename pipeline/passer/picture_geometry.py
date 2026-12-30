"""The video picture's size, and boxes and pixels in it."""
import numpy as np

from scene_types import Box, PixelPoint

# The video (video/4ow3pfN9g88/source.mp4).
PICTURE_WIDTH = 1920
PICTURE_HEIGHT = 1080


def is_in_picture(pixel: PixelPoint) -> bool:
    """Whether a pixel (x, y) lies inside the full video picture."""
    across, down = pixel
    return bool(0 < across < PICTURE_WIDTH and 0 < down < PICTURE_HEIGHT)


def overlap_area(box: Box, other: Box) -> float:
    """The area two boxes (left, top, right, bottom) have in common, in square pixels."""
    left_top = np.maximum(box[:2], other[:2])
    right_bottom = np.minimum(box[2:], other[2:])
    # A negative side means they do not touch: that counts as no overlap.
    return np.prod(np.clip(right_bottom - left_top, 0, None))


def box_area(box: Box) -> float:
    """The area of a box (left, top, right, bottom), in square pixels."""
    return np.prod(box[2:] - box[:2])
