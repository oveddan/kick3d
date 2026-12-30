"""Python blocks that let the contact Workflow ask a question three times and go on with one answer.

build.py copies each run function, with what it uses, into the definitions. The hosted service runs
them, supplies `WorkflowImageData`, and passes the block itself as `self`.
"""
import json
import re

import cv2
import numpy as np

LOWER_JPEG_QUALITY = 70      # of the second look; the chain sends its frames at 60 or 80
SMALLER_SCALE = 0.9          # of the third look: sides of the picture, against the first look
FEWEST_ANSWERS = 2           # of three; with fewer the voted answer is "none"


# ---------------------------------------------------------------- three looks at one picture

def run_three_looks(self, picture):
    """ThreeLooks: a picture three times: as it is, compressed more, and a little smaller.

    The answers count in tiles or in thousandths of the picture, so a smaller picture changes
    nothing in how they are read.
    """
    pixels = picture.numpy_image
    looks = [pixels, compress(pixels, LOWER_JPEG_QUALITY), shrink(pixels, SMALLER_SCALE)]
    return {"look_%d" % number: WorkflowImageData.copy_and_replace(
                origin_image_data=picture, numpy_image=look)
            for number, look in enumerate(looks, start=1)}


def compress(pixels, quality):
    """The picture as it looks after it was saved as JPEG."""
    data = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def shrink(pixels, scale):
    """The picture with both sides multiplied by `scale`."""
    return cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- one answer out of three

def read_answer(text):
    """The JSON object in a model's answer, or {} if there is none."""
    found = re.search(r"\{.*\}", str(text), re.S)
    try:
        return json.loads(found.group(0)) if found else {}
    except ValueError:
        return {}


def is_box(box):
    """Whether this is a box [top, left, bottom, right] with an area."""
    return (isinstance(box, list) and len(box) == 4
            and all(isinstance(side, (int, float)) for side in box)
            and box[2] > box[0] and box[3] > box[1])


def overlap(box, other):
    """Shared area of two boxes over the area they cover together: 0 apart, 1 the same."""
    height = min(box[2], other[2]) - max(box[0], other[0])
    width = min(box[3], other[3]) - max(box[1], other[1])
    shared = max(0, height) * max(0, width)
    areas = [(one[2] - one[0]) * (one[3] - one[1]) for one in (box, other)]
    return shared / (sum(areas) - shared)


def agreement(boxes, others):
    """How well two answers name the same player: the mean overlap over the tiles.

    A tile that only one of them has a box for counts as 0; one that neither has is left out.
    """
    pairs = [pair for pair in zip(boxes, others) if is_box(pair[0]) or is_box(pair[1])]
    overlaps = [overlap(*pair) if is_box(pair[0]) and is_box(pair[1]) else 0 for pair in pairs]
    return sum(overlaps) / len(overlaps) if overlaps else 0


def run_vote_on_boxes(self, answer_1, answer_2, answer_3):
    """VoteOnBoxes: of three answers with the kicker's boxes, the one the other two agree with most.

    A whole answer is taken, not a box a tile, so that all boxes stay on one player.
    """
    answers = [read_answer(answer).get("boxes") or [] for answer in (answer_1, answer_2, answer_3)]
    support = [sum(agreement(boxes, others) for others in answers if others is not boxes)
               for boxes in answers]
    return {"answer": json.dumps({"boxes": answers[support.index(max(support))]})}


def run_vote_on_tile(self, answer_1, answer_2, answer_3):
    """VoteOnTile: the middle one of the tiles that three answers name; none if two name none."""
    answers = [read_answer(answer) for answer in (answer_1, answer_2, answer_3)]
    named = [answer for answer in answers if isinstance(answer.get("contact_tile"), (int, float))]
    if len(named) < FEWEST_ANSWERS:
        return {"answer": json.dumps({"contact_tile": None, "confidence": 0})}
    return {"answer": json.dumps(middle(named, "contact_tile"))}


def middle(rows, key):
    """The row whose `key` is in the middle; of two rows the lower one."""
    return sorted(rows, key=lambda row: row[key])[(len(rows) - 1) // 2]


def run_middle_contact(self, frame_1, frame_2, frame_3, box_1, box_2, box_3):
    """MiddleContact: the middle one of three contact frames, with its own box of the kicker."""
    contacts = [{"frame": frame, "kicker_box": box}
                for frame, box in ((frame_1, box_1), (frame_2, box_2), (frame_3, box_3))
                if frame is not None]
    if len(contacts) < FEWEST_ANSWERS:
        return {"frame": None, "kicker_box": None}
    return middle(contacts, "frame")
