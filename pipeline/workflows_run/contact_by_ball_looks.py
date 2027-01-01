"""The kicker's feet and the balls near him in every picture of a stretch of one shot.

The joints and toes come from the ViTPose service on this machine, the balls from the hosted
definition kick3d-ball-looks as it is: our detector, then SAM 3 in pictures where the detector saw
no ball. No camera is needed. `contact_by_ball.py` reads the contact frame off what is found here.
"""
import base64
import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from numpy.typing import NDArray

PIPELINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PIPELINE / "live"), str(PIPELINE / "workflows_hosted")]
import hosted  # noqa: E402
import joints  # noqa: E402
from video import Video  # noqa: E402

Picture = NDArray[np.uint8]  # shape (height, width, 3), blue-green-red
Box = list[float]  # left, top, right, bottom in pixels of the picture
FrameNumber = int
# Asks a hosted definition: (name, inputs) -> one row a picture.
AskWorkflow = Callable[[str, dict[str, Any]], list[dict[str, Any]]]
Look = dict[str, Any]  # one picture: see `look_at_stretch`

LOOKS = "../workflows_run/hosted/kick3d-ball-looks"
PICTURE_SIZE = (1920, 1080)  # pixels, in which all boxes and places count; other films are resized
PICTURES_READ_AT_ONCE = 60
PICTURES_IN_REQUEST = 12
REQUESTS_AT_ONCE = 6
JPEG_QUALITY = 92

# Following the kicker from picture to picture.
SURE_JOINT = 0.3  # confidence, 0 to 1
LEAST_SURE_JOINTS = 7  # of the 17: with fewer he was not seen in this picture
BOX_MARGIN = 0.12  # of the box of his joints, added on each side
FURTHEST_STEP = 0.35  # of his height between two pictures: more is another player
MOST_CHANGE_OF_SIZE = 1.7  # times, between two pictures
MOST_PICTURES_LOST = 8  # in a row, then he is given up
MOTION_KEPT = 0.6  # of the last step, for where he is in the next picture

# The square looked at for balls.
CROP_IN_HEIGHTS = 1.5  # half its side, in heights of the kicker
SMALLEST_HALF_CROP = 160  # pixels, as the ball steps of the whole move use
LARGEST_CROP_SENT = 720  # pixels: a larger one is made smaller


def open_film(path: Path | str) -> Video:
    """The pipeline's exact reader; the time stamps come from the packets, without decoding."""
    film = Video(path)
    with av.open(film.path) as container:
        film.pts = sorted(packet.pts for packet in container.demux(video=0)
                          if packet.pts is not None)
    return film


def read_pictures(film: Video, frames: list[FrameNumber]) -> dict[FrameNumber, Picture]:
    """The pictures at PICTURE_SIZE."""
    return {frame: picture if picture.shape[1::-1] == PICTURE_SIZE
            else cv2.resize(picture, PICTURE_SIZE, interpolation=cv2.INTER_CUBIC)
            for frame, picture in film.grab(frames).items()}


def ask_hosted(name: str, inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Roboflow's hosted service, through the key helper."""
    return hosted.run(name, inputs)[0]


def look_at_stretch(film: Video, first: FrameNumber, last: FrameNumber, start: FrameNumber,
                    kicker_box: Box, ask: AskWorkflow = ask_hosted) -> list[Look]:
    """What is seen in every picture from `first` to `last`, the kicker followed both ways from
    `start`, where `kicker_box` holds him.

    Each look: frame; box, the kicker's, or None where he was not found; ankles and toes, each
    [left, right] in pixels, None for one not seen; balls, each {xy, short, long, conf, by} with
    the sides of its box in pixels; sam3: whether SAM 3 was asked too.
    """
    looks: dict[FrameNumber, Look] = {}
    ways = [range(start, last + 1), range(start - 1, first - 1, -1)]
    box_at_start, step_at_start = kicker_box, np.zeros(2)
    for way in ways:
        follower = Follower(box_at_start, step_at_start)
        for part_start in range(0, len(way), PICTURES_READ_AT_ONCE):
            frames = list(way[part_start:part_start + PICTURES_READ_AT_ONCE])
            pictures = read_pictures(film, frames)
            found = [follower.look(frame, pictures[frame]) for frame in frames]
            if start in frames and found[0]["box"]:
                box_at_start = found[0]["box"]
            add_toes(found, pictures)
            add_balls(found, pictures, ask)
            looks.update({look["frame"]: look for look in found})
    return [looks[frame] for frame in sorted(looks)]


class Follower:
    """The kicker from one picture to the next: he is looked for where he was, moved on a little."""

    def __init__(self, box: Box, step: NDArray[np.float64]) -> None:
        self.box, self.step, self.lost = np.array(box, float), step, 0

    def look(self, frame: FrameNumber, picture: Picture) -> Look:
        """His joints in this picture, if he is there. Raises joints.PoseError without ViTPose."""
        look: Look = dict(frame=frame, box=None, search_box=None, ankles=[None, None],
                          toes=[None, None], balls=[], sam3=False)
        if self.lost > MOST_PICTURES_LOST:
            return look
        where = self.box + np.tile(self.step, 2)
        height, width = picture.shape[:2]
        if where[2] < 0 or where[3] < 0 or where[0] > width or where[1] > height:
            self.lost = MOST_PICTURES_LOST + 1
            return look
        look["search_box"] = where.round(1).tolist()
        people = joints.look_vitpose(picture, where)["people"]
        person = next((person for person in people if self.can_be_him(person)), None)
        if person is None:
            self.lost += 1
            self.box, self.step = where, self.step * MOTION_KEPT
            return look
        box = box_of_joints(person)
        self.step = MOTION_KEPT * (middle(box) - middle(self.box)) / (self.lost + 1)
        self.box, self.lost = box, 0
        look.update(box=box.round(1).tolist(), turn=person.get("turn", 0),
                    joints=person["xy"].round(1).tolist(), joint_conf=person["conf"].tolist())
        look["ankles"] = [xy.round(1).tolist() if sure >= SURE_JOINT else None
                          for xy, sure in zip(person["xy"][15:17], person["conf"][15:17])]
        return look

    def can_be_him(self, person: dict[str, Any]) -> bool:
        """Whether this person is surely seen, near where he was and of his size."""
        if (person["conf"] >= SURE_JOINT).sum() < LEAST_SURE_JOINTS:
            return False
        box = box_of_joints(person)
        size, size_before = (max(each[2] - each[0], each[3] - each[1]) for each in (box, self.box))
        away = np.linalg.norm(middle(box) - middle(self.box)) / max(size_before, 1.0)
        change = max(size, size_before) / max(min(size, size_before), 1.0)
        return (away <= FURTHEST_STEP * (self.lost + 1)
                and change <= MOST_CHANGE_OF_SIZE * (1 + 0.1 * self.lost))


def box_of_joints(person: dict[str, Any]) -> NDArray[np.float64]:
    """The box round his sure joints, with a margin."""
    seen = person["xy"][person["conf"] >= SURE_JOINT]
    low, high = seen.min(axis=0), seen.max(axis=0)
    margin = BOX_MARGIN * (high - low).max()
    return np.concatenate([low - margin, high + margin])


def middle(box: NDArray[np.float64]) -> NDArray[np.float64]:
    """The middle of a box."""
    return (box[:2] + box[2:]) / 2


def add_toes(looks: list[Look], pictures: dict[FrameNumber, Picture]) -> None:
    """The tips of his boots, each with the ankle it belongs to."""
    seen = [look for look in looks if look["box"]]
    for start in range(0, len(seen), PICTURES_IN_REQUEST):
        part = seen[start:start + PICTURES_IN_REQUEST]
        answers = joints.toes([(pictures[look["frame"]], look["box"], look["turn"])
                               for look in part])
        for look, answer in zip(part, answers):
            toes, _ = joints.own_toes(np.array(look["joints"], float),
                                      np.array(look["joint_conf"], float), answer)
            look["toes"] = [None if np.isnan(toe).any() else toe.round(1).tolist()
                            for toe in toes]


def add_balls(looks: list[Look], pictures: dict[FrameNumber, Picture], ask: AskWorkflow) -> None:
    """Every ball in a square round the kicker."""
    seen = [look for look in looks if look["search_box"]]
    parts = [seen[start:start + PICTURES_IN_REQUEST]
             for start in range(0, len(seen), PICTURES_IN_REQUEST)]

    def ask_about(part: list[Look]) -> None:
        cuts = [cut_square(pictures[look["frame"]], look["box"] or look["search_box"])
                for look in part]
        rows = ask(LOOKS, dict(
            image=[dict(type="base64", value=text) for text, _, _, _ in cuts],
            crop=[[0, 0, *size] for _, _, _, size in cuts],
            sam3_rule=["if nothing"] * len(cuts), corner=[[0, 0]] * len(cuts),
            place=[{}] * len(cuts)))
        for look, row, (_, corner, scale, _) in zip(part, rows, cuts):
            look["balls"] = [ball_of(find, corner, scale) for find in row["found"]["finds"]]
            look["sam3"] = bool(row["asked_sam3"])

    with ThreadPoolExecutor(REQUESTS_AT_ONCE) as pool:
        list(pool.map(ask_about, parts))


def cut_square(picture: Picture, box: Box) -> tuple[str, NDArray[np.float64], float, list[int]]:
    """A square round the kicker as JPEG in base64, its left top corner, how much larger the
    picture is than what is sent, and the size sent."""
    height, width = picture.shape[:2]
    half = max(CROP_IN_HEIGHTS * max(box[2] - box[0], box[3] - box[1]), SMALLEST_HALF_CROP)
    across, down = middle(np.array(box, float))
    left, right = (int(np.clip(edge, 0, width)) for edge in (across - half, across + half))
    top, bottom = (int(np.clip(edge, 0, height)) for edge in (down - half, down + half))
    left, top = min(left, width - 32), min(top, height - 32)
    part = picture[top:max(bottom, top + 32), left:max(right, left + 32)]
    scale = max(1.0, max(part.shape[:2]) / LARGEST_CROP_SENT)
    if scale > 1:
        part = cv2.resize(part, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
    jpeg = cv2.imencode(".jpg", part, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1]
    return (base64.b64encode(jpeg.tobytes()).decode(), np.array([left, top], float), scale,
            [part.shape[1], part.shape[0]])


def ball_of(find: dict[str, Any], corner: NDArray[np.float64], scale: float) -> dict[str, Any]:
    """One ball in pixels of the whole picture."""
    ring = np.array(find["ring"], float) * scale + corner
    sides = sorted(np.ptp(ring, axis=0))
    return dict(xy=((ring.min(axis=0) + ring.max(axis=0)) / 2).round(1).tolist(),
                short=round(float(sides[0]), 1), long=round(float(sides[1]), 1),
                conf=round(float(find["conf"]), 3), by=find["by"])


def write_looks(file: Path, looks: list[Look]) -> None:
    """Keeps what was seen, so that reading the contact off it again is free."""
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(looks))
