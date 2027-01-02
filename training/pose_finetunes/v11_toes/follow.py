"""Follow the kicker of every kick shot and ask the teacher for his joints and toes.

    $PYTHON follow.py [clip ...]        # needs the ViTPose service; answers go to work/followed/

Public clips: outward from the contact frame, each box taken from the joints of the picture before.
Clips with a stored track of the scorer: the boxes of that track. One look every 1/30 s.
"""
import pickle
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

import places
from places import DATA, WORK, Clip
import joints as teacher  # noqa: E402  (pipeline/live, put on the path by places)

RUN_WIDTH = 1920                # pixels; the stored runs count in frames of this width, whatever the video has
SECONDS_EACH_WAY = 1.6          # from contact; farther out he is often another man's neighbor
LEAST_SURE = 0.45               # mean confidence of his 12 body joints, or he counts as lost
LARGEST_STEP = 0.35             # of his box, between two looks; more is a jump to another man
BOX_MARGIN = 0.08               # of the box's longer side, round the joints
SURE_ENOUGH_FOR_BOX = 0.3
SHORTEST_TRACK = 40             # frames; a shorter stored track is not used, he is followed from contact
LONGEST_GAP = 4                 # frames between two stored places that are joined by a line
TOES_PER_REQUEST = 16
LOOKS_AT_ONCE = 3               # the service is shared with the page

Box = list[float]               # left, top, right, bottom
Look = dict[str, Any]           # {"xy": 17 x 2 video pixels, "conf": 17, "box": Box}


def main() -> None:
    """Follow each clip that has no stored answer yet."""
    clips = places.training_clips() | places.HELD_OUT_CLIPS
    for name in sys.argv[1:] or clips:
        target = WORK / "followed" / f"{name}.json"
        if not target.is_file():
            places.write(target, follow_clip(clips[name]))
        print(name, {shot: len(looks) for shot, looks in places.read(target)["shots"].items()}, flush=True)


def follow_clip(clip: Clip) -> dict[str, Any]:
    """{"fps", "step", "size", "shots": {shot: {frame: look with toes}}}."""
    happened = places.events(clip)
    cuts = [event for event in happened if event["step"] == "cuts"][-1]
    step = 2 if cuts["fps"] > 40 else 1
    stored = stored_tracks(clip)
    film = Film(clip)
    shots = {}
    for shot, boxes in stored.items():
        frames = [frame for frame in sorted(boxes) if (frame - min(boxes)) % step == 0]
        shots[shot] = look_along(film, {frame: in_video(boxes[frame], film) for frame in frames})
    for shot, (frame, box) in contacts(happened).items():
        if shot not in stored:
            first, last = cuts["shots"][shot][:2]
            shots[shot] = follow_outward(film, frame, in_video(box, film), first, last, step, cuts["fps"])
    for looks in shots.values():
        add_toes(film, looks)
    return dict(fps=cuts["fps"], step=step, size=film.size, shots=shots)


class Film:
    """A video read from its start, so that frame numbers are exact; the last stretch is kept."""

    def __init__(self, clip: Clip) -> None:
        self.path = str(DATA / clip.video)
        self.capture = cv2.VideoCapture(self.path)
        self.size = (int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.next_frame = 0
        self.kept: dict[int, NDArray[np.uint8]] = {}

    def load(self, frames: list[int]) -> None:
        """Keep these frames and forget the others."""
        self.kept = {frame: picture for frame, picture in self.kept.items() if frame in frames}
        missing = sorted(set(frames) - set(self.kept))
        if missing and missing[0] < self.next_frame:
            self.capture, self.next_frame = cv2.VideoCapture(self.path), 0
        for frame in missing:
            while self.next_frame <= frame:
                if not self.capture.grab():
                    return
                self.next_frame += 1
            self.kept[frame] = self.capture.retrieve()[1]


def stored_tracks(clip: Clip) -> dict[int, dict[int, Box]]:
    """{shot: {frame: box}} of the scorer, where the whole-move step followed him."""
    path = DATA / "pipeline/whole_move/out" / clip.run / "long_joints.pkl"
    if not path.is_file():
        return {}
    tracks = pickle.loads(path.read_bytes())["scorer"]      # written by this project itself
    return {shot: filled_in({frame: box_round(np.array(person[0]), np.array(person[1]))
                             for frame, person in track.items() if person is not None})
            for shot, track in tracks.items() if len(track) >= SHORTEST_TRACK}


def filled_in(boxes: dict[int, Box]) -> dict[int, Box]:
    """The boxes, with those between two near frames put in by a straight line."""
    frames = sorted(boxes)
    filled = dict(boxes)
    for earlier, later in zip(frames, frames[1:]):
        if later - earlier <= LONGEST_GAP:
            for frame in range(earlier + 1, later):
                share = (frame - earlier) / (later - earlier)
                filled[frame] = ((1 - share) * np.array(boxes[earlier])
                                 + share * np.array(boxes[later])).tolist()
    return filled


def contacts(happened: list[dict[str, Any]]) -> dict[int, tuple[int, Box]]:
    """{shot: (contact frame, the box round the kicker's stored joints)}, the last look at each."""
    return {event["shot"]: (event["frame"], box_round(np.array(event["xy"]), np.array(event["conf"])))
            for event in happened if event["step"] == "joints" and event.get("xy")}


def in_video(box: Box, film: Film) -> Box:
    """A box of a stored run in the pixels of the video itself."""
    return [value * film.size[0] / RUN_WIDTH for value in box]


def box_round(places_of_joints: NDArray[np.float64], confidence: NDArray[np.float64]) -> Box:
    """The box round the joints the teacher is fairly sure of, with some room."""
    sure = places_of_joints[confidence >= SURE_ENOUGH_FOR_BOX]
    if len(sure) < 4:
        sure = places_of_joints
    low, high = sure.min(axis=0), sure.max(axis=0)
    room = BOX_MARGIN * (high - low).max()
    return [*(low - room).tolist(), *(high + room).tolist()]


def look_at(picture: NDArray[np.uint8], box: Box) -> Look | None:
    """The teacher's joints for the man in the box; None if he cannot be made out."""
    try:
        person = teacher.look_vitpose(picture, box)["people"][0]
    except (teacher.PoseError, IndexError):
        return None
    if np.mean(person["conf"][5:]) < LEAST_SURE:
        return None
    return dict(xy=person["xy"].tolist(), conf=person["conf"].tolist(),
                box=box_round(person["xy"], person["conf"]))


def look_along(film: Film, boxes: dict[int, Box]) -> dict[int, Look]:
    """A look at each of these frames, in the box that is known already."""
    looks = {}
    for frames in in_stretches(sorted(boxes), 60):
        film.load(frames)
        present = [frame for frame in frames if frame in film.kept]
        with ThreadPoolExecutor(LOOKS_AT_ONCE) as pool:
            answers = pool.map(lambda frame: look_at(film.kept[frame], boxes[frame]), present)
            looks |= {frame: look for frame, look in zip(present, answers) if look}
    return looks


def follow_outward(film: Film, contact: int, box: Box, first: int, last: int, step: int,
                   fps: float) -> dict[int, Look]:
    """From the contact frame to both sides, until he is lost or the shot ends."""
    reach = int(SECONDS_EACH_WAY * fps / step)
    wanted = [contact + step * number for number in range(-reach, reach + 1)
              if first <= contact + step * number <= last]
    film.load(wanted)
    at_contact = look_at(film.kept[contact], box)
    if at_contact is None:
        return {}
    looks = {contact: at_contact}
    for direction in (-step, step):
        frame, here = contact + direction, at_contact
        while frame in film.kept:
            there = look_at(film.kept[frame], here["box"])
            if there is None or has_jumped(here["box"], there["box"]):
                break
            looks[frame] = here = there
            frame += direction
    return looks


def has_jumped(before: Box, after: Box) -> bool:
    """Whether the box moved farther than one man can between two looks."""
    before_corners, after_corners = np.reshape(before, (2, 2)), np.reshape(after, (2, 2))
    size = (before_corners[1] - before_corners[0]).max()
    moved = np.linalg.norm(after_corners.mean(axis=0) - before_corners.mean(axis=0))
    return bool(moved > LARGEST_STEP * size)


def add_toes(film: Film, looks: dict[int, Look]) -> None:
    """Both toes of every look, tied to his own ankles."""
    for frames in in_stretches(sorted(looks), TOES_PER_REQUEST):
        film.load(frames)
        seen = teacher.toes([(film.kept[frame], looks[frame]["box"], None) for frame in frames])
        for frame, answer in zip(frames, seen, strict=True):
            look = looks[frame]
            toes, confidence = teacher.own_toes(np.array(look["xy"]), np.array(look["conf"]), answer)
            look |= dict(toes=toes.tolist(), toe_conf=confidence.tolist())


def in_stretches(frames: list[int], length: int) -> Iterator[list[int]]:
    """The frames in groups of at most this many."""
    for start in range(0, len(frames), length):
        yield frames[start:start + length]


if __name__ == "__main__":
    main()
