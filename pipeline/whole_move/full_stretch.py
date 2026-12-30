"""A player from the first to the last instant that two views have him. Only with KICK3D_WHOLE_FULL_STRETCH=1.

bodies.py makes him round his touch, and stops where too little of him is seen for a few instants. That body stays as
it is, to the millimetre. Here he is looked for further out, both ways, from inside its ends: in every view where his
last places put him, by his shirt. A place counts only where the lines of sight of two views meet, one step from the
last. Then the same motion step makes the bodies of what was found, starting from his own body, so that left stays left.

An instant without two views, or whose limbs or joints do not hold, is left out: a hole in his times, in which a page
draws nothing. A piece that is not at the same place as his body where both are known is another man, and is not used.
"""
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from typing import Any

import clip  # noqa: F401  first: the others read it
import long
import sequence
from shared import cv2, np, video
from clip import CLIP
from goalkeeper_rule import TELLS_APART
from keeper_follow import shirt_colour
from long import Stretch
from others_joints import look_at_place, place_most_agree_on
from players import fill_skipped, stride_of
from scene_types import HIPS, joints_as_array
from views import (
    FRAMES_PER_SECOND, SHOTS, SightLine, distance_to_line, hips_direction, load_cameras, nearest_frame, seconds_from_shot)

OVERLAP = 0.4  # seconds inside the end of his body from which he is looked for
LOOK_EVERY = 0.08  # seconds; the pictures between two looks are filled in, as for the others (players.py)
LONGEST_LOST = 1.0  # seconds without two views that agree, after which he is given up
SAME_PLACE = 0.45  # metres from where he should be to a line of sight that is his; as others_joints.py
FASTEST = 9.0  # metres a second
SLACK = 0.3  # metres that a place may be off besides
LAST_PLACES = 0.4  # seconds of them that say where he goes
SHORTEST_ADDED = 0.1  # seconds beyond his body worth making
SAME_MAN = 0.35  # metres between the hips of both bodies, the middle over the overlap
SHIRT_LOOKS = 9  # instants of his body, spread evenly, at which his shirt is looked at
SHIRT_MISS_CM = 6.0  # a view's joints this near his body are his, so the shirt there is his too
SHIRTS_NEEDED = 2  # looks in a view that say how his shirt is there; with fewer, those of all views
BESIDE = 0.4  # metres to either side, where he is looked for if somebody in another shirt is in front
LONGEST_JOIN = 0.03  # seconds between two instants at the seam that count as one
BODY_THERE = 8  # joints of 12, as sequence.BODY_THERE
MOST_MISS_CM = 8.0  # as verdicts.MOST_BODY_MISS_CM, over WINDOW round an instant
WINDOW = 0.2  # seconds
MOST_LIMB_CHANGE = 0.2  # the middle limb against his usual length
SHORTEST_ISLAND = 0.1  # seconds: less between two holes only flickers
LOOKS_AT_ONCE = 8
READ_AHEAD = 10  # looks
LOADING = 0.3  # seconds that the first job of a program waits, so that both programs are started
LONGEST_SIDE = 40.0  # seconds; then he stays as he is
SIDE_BY_SIDE = ("times", "joints", "rows")
LIMBS = np.array([(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)])


# ---- Where he is, further out

class Way:
    """The way out from one end of his body, in one direction."""

    def __init__(self, made: dict, poses: dict, cameras: dict, direction: int, shirts: dict) -> None:
        self.cameras, self.poses, self.direction = cameras, poses, direction
        self.edge = made["times"][0 if direction < 0 else -1]
        self.known_times = np.array(made["times"])
        self.known_hips = hips_of(made["joints"])
        good = np.isfinite(self.known_hips).all(1)
        self.known_times, self.known_hips = self.known_times[good], self.known_hips[good]
        self.source, self.pictures = video(), {}
        self.guides: list[tuple[float, Any]] = []  # where he was, or where one view alone lets him be
        self.found: dict[int, dict] = {shot: {} for shot in SHOTS}
        self.shirts = shirts
        self.places: dict[float, Any] = {}

    def walk(self, pool: ThreadPoolExecutor) -> None:
        """From inside his body outwards, until he is lost for too long or the window ends."""
        seconds, last_met = self.edge - self.direction * OVERLAP, None
        while CLIP.earliest <= seconds <= CLIP.latest:
            beyond = (seconds - self.edge) * self.direction
            if beyond > 0 and (last_met is None or abs(seconds - last_met) > LONGEST_LOST):
                break
            if self.look(seconds, beyond <= 0, pool):
                last_met = seconds
            seconds += self.direction * LOOK_EVERY

    def expected(self, seconds: float, is_known: bool) -> Any:
        """Where his hips should be."""
        if is_known:
            return np.array([np.interp(seconds, self.known_times, axis) for axis in self.known_hips.T])
        recent = [(when, place) for when, place in self.guides if abs(when - self.guides[-1][0]) <= LAST_PLACES]
        times, places = np.array([when for when, _ in recent]), np.array([place for _, place in recent])
        if len(recent) < 3:
            return places[-1]
        speed = np.polyfit(times - times[-1], places, 1)[0]
        speed = speed * min(1.0, FASTEST / max(1e-6, float(np.linalg.norm(speed))))
        place = places[-1] + speed * (seconds - times[-1])
        place[2] = places[:, 2].mean()
        return place

    def look(self, seconds: float, is_known: bool, pool: ThreadPoolExecutor) -> bool:
        """One instant in all views. Whether two agree on where he is."""
        if not is_known and not self.guides:
            return False
        guess = self.expected(seconds, is_known)
        frames = {shot: frame for shot in SHOTS if (frame := nearest_frame(shot, seconds)) in self.cameras[shot]}
        self.read(seconds, frames, pool)
        seen = {shot: record for shot, record in zip(frames, pool.map(
            lambda shot: self.look_in(shot, frames[shot], guess), frames)) if record is not None}
        lines = {shot: line_of(self.cameras[shot][frames[shot]], record) for shot, record in seen.items()}
        place = place_most_agree_on(list(lines.values()))
        if place is None:
            if len(lines) == 1:  # it says where he is but for how far away
                line = next(iter(lines.values()))
                along = float(np.dot(guess - line.start, line.direction))
                self.guides.append((seconds, line.start + along * line.direction))
            return False
        gone = abs(seconds - self.guides[-1][0]) if self.guides else 0.0
        if np.linalg.norm(place - guess) > SLACK + SAME_PLACE + FASTEST * max(0.0, gone - LOOK_EVERY) / 2:
            return False
        self.guides.append((seconds, place))
        self.places[seconds] = place
        for shot, record in seen.items():
            if distance_to_line(place, lines[shot]) < SAME_PLACE / 2:
                self.found[shot][frames[shot]] = record
        return True

    def read(self, seconds: float, frames: dict, pool: ThreadPoolExecutor) -> None:
        """The pictures of the next looks, some at a time."""
        missing = [shot for shot, frame in frames.items() if (shot, frame) not in self.pictures]
        self.pictures = {key: picture for key, picture in self.pictures.items() if key[0] not in missing}

        def of_view(shot: int) -> dict:
            wanted = {nearest_frame(shot, seconds + self.direction * step * LOOK_EVERY) for step in range(READ_AHEAD)}
            return self.source.grab(sorted(wanted & set(self.cameras[shot])))

        for shot, pictures in zip(missing, pool.map(of_view, missing)):
            self.pictures.update({(shot, frame): picture for frame, picture in pictures.items()})

    @staticmethod
    def stride(shot: int) -> int:
        """Pictures from one look to the next."""
        return max(1, round(LOOK_EVERY * FRAMES_PER_SECOND / CLIP.shot_speed.get(shot, 1.0)))

    def look_in(self, shot: int, frame: int, guess: Any) -> tuple | None:
        """The pose found there before if it fits, else what a new look finds; both only with his shirt."""
        camera, before, picture = self.cameras[shot][frame], self.poses[shot].get(frame), self.pictures.get((shot, frame))
        if picture is None:
            return None
        if before is not None and distance_to_line(guess, line_of(camera, before)) < SAME_PLACE and self.is_his(
                shot, shirt_colour(picture, np.array(before[0]))):
            return (*before[:3], None)
        across = np.cross(guess - np.array(camera.position), [0, 0, 1])
        across = across / np.linalg.norm(across) * BESIDE
        for place in (guess, guess + across, guess - across):
            person = look_at_place(picture, camera, place)
            if person is None:
                return None
            if self.is_his(shot, person.colour):
                near = distance_to_line(guess, person.hips_line) < SAME_PLACE
                return (person.joints, person.confidences, person.score, None) if near else None
        return None

    def is_his(self, shot: int, colour: Any) -> bool:
        """Whether a shirt is his."""
        return self.shirts[shot] is None or np.linalg.norm(lab(colour) - self.shirts[shot]) <= TELLS_APART

    def reach(self) -> float | None:
        """The furthest instant beyond his body at which two views agree, or None if it is not worth it."""
        if not self.places:
            return None
        furthest = max(self.places) if self.direction > 0 else min(self.places)
        return furthest if (furthest - self.edge) * self.direction > SHORTEST_ADDED else None

    def all_poses(self) -> dict:
        """His poses in every picture between the looks: those there were, where they lie on his way, or filled in."""
        times = sorted(self.places)
        way = np.array([self.places[seconds] for seconds in times])
        every = {}
        for shot in SHOTS:
            found = {frame: (*record[:3], None) for frame, record in self.found[shot].items()}
            for frame, record in self.poses[shot].items():
                seconds = seconds_from_shot(shot, frame)
                nearest = min(times, key=lambda each: abs(each - seconds))
                if frame in found or abs(nearest - seconds) > LOOK_EVERY:
                    continue
                place = np.array([np.interp(seconds, times, axis) for axis in way.T])
                if distance_to_line(place, line_of(self.cameras[shot][frame], record)) < SAME_PLACE / 2:
                    found[frame] = (*record[:3], None)
            every[shot] = fill_skipped(found, self.cameras[shot], self.stride(shot))
        return every


def shirts_of(made: dict, kept: dict, cameras: dict) -> dict:
    """{view: his shirt there}, from where the view's joints lie on his body; None if nothing tells."""
    source, colours = video(), {shot: [] for shot in SHOTS}
    for index in np.unique(np.linspace(0, len(made["times"]) - 1, SHIRT_LOOKS).astype(int)):
        row, seconds = made["rows"][index], made["times"][index]
        near = {shot: miss for shot, miss in row["miss_cm"].items() if miss is not None and miss <= SHIRT_MISS_CM}
        if len(near) < 2:
            continue
        for shot in map(int, near):
            frame = nearest_frame(shot, seconds)
            if frame in kept[shot] and frame in cameras[shot]:
                picture = source.grab([frame])[frame]
                colours[shot].append(lab(shirt_colour(picture, np.array(kept[shot][frame][0]))))
    every = [colour for in_shot in colours.values() for colour in in_shot]
    usual = np.median(every, axis=0) if every else None
    return {shot: np.median(in_shot, axis=0) if len(in_shot) >= SHIRTS_NEEDED else usual
            for shot, in_shot in colours.items()}


def lab(colour: Any) -> Any:
    """A colour in blue, green and red as one in CIELAB, where distances are as people see them."""
    return cv2.cvtColor(np.float32([[colour]]) / 255, cv2.COLOR_BGR2LAB)[0, 0]


def line_of(camera: Any, record: tuple) -> SightLine:
    """The line of sight to the hips of a pose."""
    direction = hips_direction(camera, np.array(record[0]))
    return SightLine(np.array(camera.position), direction / np.linalg.norm(direction))


def hips_of(joints: list) -> Any:
    """The middle of the hips at every instant."""
    return np.array([joints_as_array(body)[HIPS].mean(0) for body in joints])


# ---- His bodies there

@contextmanager
def holes_allowed() -> Any:
    """The motion step goes on over holes of any length; what is in them is left out afterwards. Only while this lasts,
    in this program: the live run's own motion of the kick is made in another, by the same code as ever."""
    usual = sequence.LONGEST_HOLE
    sequence.LONGEST_HOLE = 10 ** 6
    try:
        yield
    finally:
        sequence.LONGEST_HOLE = usual


def begin_from(made: dict, edge: float, direction: int) -> int:
    """The instant of his body to start from: in the overlap, with the most joints, away from the end."""
    middle = edge - direction * OVERLAP / 2
    near = [index for index, seconds in enumerate(made["times"]) if abs(seconds - middle) <= OVERLAP / 4 + LONGEST_JOIN]
    near = near or [int(np.argmin(np.abs(np.array(made["times"]) - middle)))]
    return min(near, key=lambda index: (made["joints"][index].count(None), abs(made["times"][index] - middle)))


def holding(piece: dict, usual_limbs: Any) -> Any:
    """Which instants are fit to be drawn: two views, a body, limbs of his length, and joints where the views have them."""
    times, bodies = np.array(piece["times"]), np.array([joints_as_array(body) for body in piece["joints"]])
    known = np.isfinite(bodies[:, 5:, 0]).sum(1) >= BODY_THERE
    seen = np.array([len(row["views"]) >= 2 for row in piece["rows"]])
    change = np.abs(limbs_of(bodies) / usual_limbs - 1)
    fits = []
    for instant in times:
        near = np.flatnonzero(np.abs(times - instant) <= WINDOW / 2 + 1e-6)
        misses = [miss for index in near for miss in piece["rows"][index]["miss_cm"].values() if miss is not None]
        limbs = change[near][np.isfinite(change[near])]
        fits.append(bool(misses) and np.median(misses) <= MOST_MISS_CM
                    and (not len(limbs) or np.median(limbs) <= MOST_LIMB_CHANGE))
    good = known & seen & np.array(fits)
    hips = bodies[:, HIPS].mean(1)
    last = None
    for index in np.flatnonzero(good):
        if last is not None and np.isfinite(hips[[last, index]]).all() and np.linalg.norm(
                hips[index] - hips[last]) > FASTEST * 1.2 * (times[index] - times[last]) + 0.1:
            good[index] = False
        else:
            last = index
    return without_islands(times, good)


def without_islands(times: Any, good: Any) -> Any:
    """The same, without stretches that are too short to be seen."""
    kept, start = good.copy(), None
    for index in range(len(good) + 1):
        if index < len(good) and good[index]:
            start = index if start is None else start
        elif start is not None:
            if times[index - 1] - times[start] < SHORTEST_ISLAND:
                kept[start:index] = False
            start = None
    return kept


def limbs_of(bodies: Any) -> Any:
    """The length of each limb at every instant."""
    return np.linalg.norm(bodies[:, LIMBS[:, 0]] - bodies[:, LIMBS[:, 1]], axis=2)


def piece_of(way: Way, made: dict, cameras: dict, stored: dict, describe: Any) -> tuple[dict | None, dict, str]:
    """The motion out from his body, with what of it can be drawn; the poses it is made of; and what is to be said."""
    reach = way.reach()
    if reach is None:
        return None, {}, "nothing further"
    index = begin_from(made, way.edge, way.direction)
    middle, body = made["times"][index], joints_as_array(made["joints"][index])
    start, end = sorted((reach, way.edge - way.direction * OVERLAP))
    stretch, poses = Stretch("further out", min(start, middle), max(end, middle), middle), way.all_poses()
    with holes_allowed():
        motion = long.make_motion(stretch, poses, cameras, body, stored)
    if motion["verdict"] == "refused" or not motion["times"] or motion["joints"] is None:
        return None, {}, "no motion: %s" % motion["why"]
    piece = describe(motion, stretch, poses, body)
    apart = metres_apart(made, piece)
    if apart is None or apart > SAME_MAN:
        return None, {}, "not joined, %s m from his body where both are known" % apart
    usual = np.nanmedian(limbs_of(np.array([joints_as_array(body) for body in made["joints"]])), axis=0)
    good = holding(piece, usual)
    outside = (np.array(piece["times"]) - way.edge) * way.direction > LONGEST_JOIN / 3
    piece["kept"] = np.flatnonzero(good & outside).tolist()
    return piece, poses, "%.2f m apart in the overlap, %d of %d instants further out hold" % (
        apart, len(piece["kept"]), outside.sum())


def metres_apart(made: dict, piece: dict) -> float | None:
    """Between the hips of the two bodies: the middle over the instants both have."""
    gaps = np.abs(np.array(piece["times"])[:, None] - np.array(made["times"])[None])
    both = np.flatnonzero(gaps.min(1) < LONGEST_JOIN)
    if not len(both):
        return None
    off = np.linalg.norm(hips_of([piece["joints"][index] for index in both])
                         - hips_of([made["joints"][index] for index in gaps.argmin(1)[both]]), axis=1)
    return round(float(np.nanmedian(off)), 3) if np.isfinite(off).any() else None


def joined(made: dict, pieces: list[dict]) -> dict:
    """His motion with the pieces beside it, in order of time. What was there is not changed."""
    def together(names: tuple, of: Any) -> dict:
        whole = of(made)
        rows = [(seconds, whole, index) for index, seconds in enumerate(whole["times"])]
        rows += [(piece["times"][index], of(piece), index) for piece in pieces for index in piece["kept"]]
        rows.sort(key=lambda row: row[0])
        return {name: [part[name][index] for _, part, index in rows] for name in names}

    whole = dict(made, **together(SIDE_BY_SIDE, lambda part: part))
    if made.get("support"):
        whole.update(together(("support",), lambda part: part))
    if made.get("before"):
        # A piece starts from the same instants as what it was before the fit.
        whole["before"] = dict(made["before"], **together(SIDE_BY_SIDE, lambda part: dict(
            part["before"], times=part["times"])))
    return whole


def one_side(role: str, direction: int, made: dict, poses: dict, kept: dict, shirts: dict, stored: dict) -> tuple:
    """The way out in one direction: the piece or None, the poses it is made of, and what is to be said. In a program of
    its own, beside the other direction."""
    from bodies import with_one_body  # it uses this file
    began, cameras = time.time(), load_cameras()
    way = Way(made, poses, cameras, direction, shirts)
    with ThreadPoolExecutor(LOOKS_AT_ONCE) as pool:
        way.walk(pool)
    looked = time.time() - began

    def describe(motion: dict, stretch: Stretch, found: dict, body: Any) -> dict:
        return with_one_body(long.describe_motion(motion, stretch, found, cameras), motion, stretch, found, cameras,
                             body, stored)

    piece, found, said = piece_of(way, made, cameras, stored, describe)
    if piece and piece["kept"] and bool(piece.get("solved")) != bool(made.get("solved")):
        piece, said = None, "not used: only one of the two bodies has fixed limbs"
    said = "%s, %s: met until %s | %s | %.1f s, of it %.1f s of looking" % (
        role, "before" if direction < 0 else "after", way.reach(), said, time.time() - began, looked)
    return piece if piece and piece["kept"] else None, found, said


def helpers() -> ProcessPoolExecutor:
    """The two programs, one for each direction. They start at once, so that they are ready when he is."""
    pool = ProcessPoolExecutor(2, mp_context=get_context("spawn"))
    for _ in range(2):
        pool.submit(time.sleep, LOADING)
    return pool


def extend(pool: ProcessPoolExecutor, role: str, made: dict, poses: dict, kept: dict, cameras: dict,
           stored: dict, directions: tuple[int, ...] = (-1, 1)) -> tuple[dict, dict]:
    """His motion and his poses (`kept`), both as far out as two views have him. poses: all that was found of him.
    Whatever goes wrong here, he stays as he is."""
    try:
        shirts = shirts_of(made, kept, cameras)
        jobs = [(direction, pool.submit(one_side, role, direction, made, poses, kept, shirts, stored))
                for direction in directions]
        pieces, whole_kept = [], {shot: dict(in_shot) for shot, in_shot in kept.items()}
        for direction, job in jobs:
            piece, found, said = job.result(timeout=LONGEST_SIDE)
            print("  " + said, flush=True)
            if piece is None:
                continue
            pieces.append(piece)
            edge = made["times"][0 if direction < 0 else -1]
            for shot, in_shot in found.items():
                whole_kept[shot].update({frame: record for frame, record in in_shot.items()
                                         if (seconds_from_shot(shot, frame) - edge) * direction > 0})
        return (joined(made, pieces), whole_kept) if pieces else (made, kept)
    except Exception as error:  # noqa: BLE001  he was good enough before
        traceback.print_exc()
        print("  %s is not shown for longer: %s" % (role, error), flush=True)
        return made, kept
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
