"""The Python block of batched_stream.py: looks at many frames of a video in one call.

Not imported by the Workflow: batched_stream.py puts this text into the definition, and Roboflow's
sandbox runs it.
"""
import os
import time
from typing import Any

import cv2
import numpy as np


def look_at_batch(self: object, pictures: list[bytes], frame_numbers: list[int]) -> dict[str, dict]:
    """Decodes every picture of the batch and says what came.

    pictures: JPEGs, newest first, as the image_stack step gives them.
    frame_numbers: the number of each picture's frame, newest first; the worker counts from 1.
    Returns {"seen": {frames: the numbers, oldest first, is_consecutive, brightness: the mean of
    each decoded picture (0 to 255), oldest first, picture_size: [height, width], jpeg_bytes: of all
    pictures together, ms: milliseconds this took, region}}. Raises if a picture does not decode or
    the two lists are not equally long.
    """
    start = time.time()
    if len(pictures) != len(frame_numbers):
        raise ValueError("%d pictures but %d numbers" % (len(pictures), len(frame_numbers)))
    decoded = [decode(jpeg) for jpeg in reversed(pictures)]
    numbers = list(reversed(frame_numbers))
    return {"seen": {
        "frames": numbers,
        "is_consecutive": numbers == list(range(numbers[0], numbers[0] + len(numbers))),
        "brightness": [round(float(picture.mean()), 3) for picture in decoded],
        "picture_size": list(decoded[0].shape[:2]),
        "jpeg_bytes": sum(len(jpeg) for jpeg in pictures),
        "ms": round(1000 * (time.time() - start), 2),
        "region": os.environ.get("MODAL_REGION")}}


def decode(jpeg: bytes) -> Any:
    """The picture of a JPEG: an array of height x width x 3, blue-green-red."""
    picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        raise ValueError("a picture of the batch does not decode")
    return picture
