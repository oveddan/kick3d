"""Step 2: a camera for every picture of every view, from the live run's one camera at contact.

In place of pipeline/passer/window_cameras.py and long_cameras.py, which look at far more pictures and fit
them slowly. The idea is the same: a broadcast camera stands still, so a view has one place and one
lens, and only the turn and zoom change.

1. From contact outwards, one picture every GRID_SECONDS: the background is followed there, and the
   camera is put on the painted lines, the halfway line and the centre circle included.
2. After every few such pictures, one place and lens are fitted to the lines of all of them.
3. Between two grid pictures every FOLLOW_EVERY-th picture is followed and corrected at both ends;
   turn and zoom of the pictures between those are interpolated.

A camera ends where the background is lost or no line was met for LONGEST_WITHOUT_LINES seconds.

Lines that all run one way on the pitch do not hold a camera: it can slide along them, and they are met as well
as before. Such a picture counts as one without lines (`why_not_held`), and the view's event says so.
So does one whose lines cross but would hardly move in the picture if the camera slid: one far away, on the grass.
Writes long_cams.pkl, the file the scripts of pipeline/passer/ read, and cameras.json with the facts.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, NamedTuple

import clip  # noqa: F401  (ours, before any script of passer/ asks for it)
import quick
from refine import cv2, found as find_lines, np, points3, track
from shared import OUT, cameras as stored_cameras, video
import end_with_parent  # pipeline/live/, on the path since `refine` and `shared`
from clip import CLIP
from file_io import write_json, write_pickle
from joint import grey
from pitchcam.ptz import image_kd, ptz_camera
from scipy.optimize import least_squares
from tell import LAPTOP, tell
from views import seconds_from_shot

FINE_GRID = 0.16
GRID_SECONDS = 0.32 if quick.has("cameras") else FINE_GRID  # FINE_GRID from the first miss on
FOLLOW_EVERY = 4  # pictures
SEARCH_REACHES = (24, 10, 6)  # pixels
FEWEST_LINES = 2
WORST_LINE_MISS = 2.5  # pixels, the middle line
CLEARLY_SEEN = 2.0  # pixels that the lines miss by if the camera slides a metre, whichever way: they hold it
FEWEST_PIXELS_A_METRE = 0.5  # the same for a camera near the grass, if its lines do cross: there all lines move little
LEAST_CROSSING = 0.03  # 1 - cos of the angle between two lines on the pitch: 14 degrees
ONE_WAY, HARDLY_MOVE = "one way", "hardly move"  # why lines do not hold a camera
FEWEST_LINES_FOR_PLACE = 4  # that are all met but missed by too much: the place may be wrong, not the lines
SLIDE_METRES = 0.01
MOST_MOVED = 40.0  # pixels that putting a camera on the lines may move the picture
LONGEST_WITHOUT_LINES = 2.5  # seconds: midfield has a stretch of bare grass between its lines
LONGEST_LOOSE_END = 0.3  # seconds: at its two ends a view needs lines more often than between
REFIT_AFTER = 3  # newly held pictures between two fits of place and lens
REFIT_SHARE = 0.5 if quick.has("cameras") else 0.0  # and at least this share of those held before
MOST_IN_FIT = 12  # pictures, spread evenly
ROUNDS = 4  # of looking up the nearest place on each line and fitting
PLACE_PULL = 30.0  # metres that cost as much as one pixel, as in pipeline/passer/joint.py
LENS_PULL = 3.0  # hundredths of the lens term, the same
LINE_POINTS = 500 if quick.has("cameras") else 1500  # along a painted line
SOFT_PIXELS = 1.0
CONTRAST_LIMIT, CONTRAST_TILES = 8, (24, 14)  # as in pipeline/passer/long_cameras.py
FOLLOW = dict(agree=3.0, worst=6.0, share=0.2)  # as in pipeline/passer/long_cameras.py

Lines = dict[str, Any]  # {name of a painted line: pixels found on it}


class OnLines(NamedTuple):
    """Pixels on painted lines, the places on the pitch they are nearest to, and how they count."""

    pixels: np.ndarray
    places: np.ndarray
    across: np.ndarray  # unit vectors across the line in the picture
    weights: np.ndarray


def nearest_on_lines(camera: Any, lines: Lines) -> OnLines:
    """For each pixel found, the nearest point of its line as the camera draws it."""
    parts = []
    for name, pixels in lines.items():
        places = points3(name, LINE_POINTS)
        drawn = camera.project(places)
        good = np.isfinite(drawn).all(1)
        places, drawn = places[good], drawn[good]
        if len(places) < 3:
            continue
        nearest = np.linalg.norm(pixels[:, None] - drawn[None], axis=2).argmin(1)
        nearest = np.clip(nearest, 1, len(drawn) - 2)
        along = drawn[nearest + 1] - drawn[nearest - 1]
        along = along / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
        across = np.stack([-along[:, 1], along[:, 0]], 1)
        parts.append((pixels, places[nearest], across,
                      np.full(len(pixels), 1 / np.sqrt(len(pixels)))))
    return OnLines(*(np.concatenate(columns) for columns in zip(*parts)))


def misses(camera: Any, on_lines: OnLines) -> np.ndarray:
    """How far each pixel is from its line, across it; pixels."""
    off = np.nan_to_num(camera.project(on_lines.places), nan=1e3) - on_lines.pixels
    return np.clip((off * on_lines.across).sum(1), -500, 500)


def middle_miss(camera: Any, lines: Lines) -> float:
    """The middle over the lines of each line's rms miss, pixels."""
    values = []
    for name, pixels in lines.items():
        values.append(np.sqrt(np.mean(misses(camera, nearest_on_lines(camera, {name: pixels})) ** 2)))
    return float(np.median(values))


def why_not_held(camera: Any, lines: Lines) -> str:
    """Empty if the lines hold the camera's place on the pitch, else what is wrong: ONE_WAY or HARDLY_MOVE.

    The camera is moved a little along both sides of the pitch. Each pixel's miss a metre, as a vector on the
    pitch, points straight across its line: its length says how well a slide is seen, its direction which way
    the line runs. Of both, the direction is taken in which all lines together say least.
    """
    lengths, directions = np.zeros((2, 2)), np.zeros((2, 2))
    for name, pixels in lines.items():
        on_lines = nearest_on_lines(camera, {name: pixels})
        rows = []
        for nudge in np.eye(3)[:2] * SLIDE_METRES:
            slid = ptz_camera(camera.position + nudge, camera.rotation, camera.focal, camera.size,
                              image_kd(camera))
            rows.append((misses(slid, on_lines) - misses(camera, on_lines)) / SLIDE_METRES)
        changes = np.array(rows)
        across = changes / np.maximum(np.linalg.norm(changes, axis=0), 1e-9)
        lengths += changes @ changes.T / len(pixels)
        directions += across @ across.T / len(pixels)
    pixels_a_metre = np.sqrt(max(np.linalg.eigvalsh(lengths)[0], 0.0))
    if pixels_a_metre >= CLEARLY_SEEN:
        return ""
    if np.linalg.eigvalsh(directions)[0] < LEAST_CROSSING:
        return ONE_WAY
    return "" if pixels_a_metre >= FEWEST_PIXELS_A_METRE else HARDLY_MOVE


def turned_camera(base: Any, place: np.ndarray, lens: float, change: np.ndarray) -> Any:
    """`base` at another place, with another lens, zoomed and turned; change in thousandths."""
    rotation = cv2.Rodrigues(np.asarray(change[1:4], float) * 1e-3)[0] @ base.rotation
    return ptz_camera(place, rotation, base.focal * np.exp(change[0] * 1e-3), base.size, lens)


def put_on_lines(picture: np.ndarray, camera: Any) -> tuple[Any, Lines]:
    """Turns and zooms the camera until the painted lines are met."""
    lines: Lines = {}
    for reach in SEARCH_REACHES:
        lines = find_lines(picture, camera, reach)
        if len(lines) < FEWEST_LINES:
            return camera, lines
        for _ in range(2):
            on_lines = nearest_on_lines(camera, lines)
            base, place, lens = camera, camera.position, image_kd(camera)
            fitted = least_squares(
                lambda change: misses(turned_camera(base, place, lens, change), on_lines)
                * on_lines.weights, np.zeros(4), loss="soft_l1", max_nfev=20)
            camera = turned_camera(base, place, lens, fitted.x)
    return camera, lines


def fit_shared(cameras: dict[int, Any], lines: dict[int, Lines]) -> dict[int, Any]:
    """One place and lens for all these pictures, and a turn and zoom for each."""
    frames = sorted(lines)
    if len(frames) > MOST_IN_FIT:
        frames = [frames[index] for index in
                  np.unique(np.linspace(0, len(frames) - 1, MOST_IN_FIT).round().astype(int))]
    current = {frame: cameras[frame] for frame in frames}
    for _ in range(ROUNDS):
        first_place = np.mean([camera.position for camera in current.values()], axis=0)
        first_lens = float(np.mean([image_kd(camera) for camera in current.values()]))
        on_lines = {frame: nearest_on_lines(current[frame], lines[frame]) for frame in frames}
        base = dict(current)

        def of_picture(frame: int, shared: np.ndarray, own: np.ndarray) -> np.ndarray:
            camera = turned_camera(
                base[frame], first_place + shared[:3], first_lens + shared[3] * 0.01, own)
            return misses(camera, on_lines[frame]) * on_lines[frame].weights

        def cost(numbers: np.ndarray) -> np.ndarray:
            return np.concatenate([
                *(of_picture(frame, numbers[:4], numbers[4 + 4 * index:8 + 4 * index])
                  for index, frame in enumerate(frames)),
                numbers[:3] / PLACE_PULL, numbers[3:4] / LENS_PULL])

        def slopes(numbers: np.ndarray) -> np.ndarray:
            rows, nudge = [], 1e-3
            for index, frame in enumerate(frames):
                shared, own = numbers[:4], numbers[4 + 4 * index:8 + 4 * index]
                here = of_picture(frame, shared, own)
                block = np.zeros((len(here), len(numbers)))
                for column in range(4):
                    step = np.eye(4)[column] * nudge
                    block[:, column] = (of_picture(frame, shared + step, own) - here) / nudge
                    block[:, 4 + 4 * index + column] = (
                        of_picture(frame, shared, own + step) - here) / nudge
                rows.append(block)
            pull = np.zeros((4, len(numbers)))
            pull[range(4), range(4)] = [1 / PLACE_PULL] * 3 + [1 / LENS_PULL]
            return np.vstack([*rows, pull])

        fitted = least_squares(cost, np.zeros(4 + 4 * len(frames)), jac=slopes, x_scale="jac",
                               loss="soft_l1", f_scale=SOFT_PIXELS, max_nfev=25).x
        place, lens = first_place + fitted[:3], first_lens + fitted[3] * 0.01
        current = {frame: turned_camera(base[frame], place, lens, fitted[4 + 4 * i:8 + 4 * i])
                   for i, frame in enumerate(frames)}
    return current


def raised(picture: np.ndarray) -> np.ndarray:
    """A picture in grey with its local contrast raised."""
    return cv2.createCLAHE(CONTRAST_LIMIT, CONTRAST_TILES).apply(grey(picture))


class View:
    """One view's cameras while they are being made."""

    def __init__(self, shot: int) -> None:
        self.shot = shot
        self.contact = CLIP.kick_frame[shot]
        self.first, self.last = CLIP.shot_range[shot]
        rate = CLIP.frames_per_second / CLIP.shot_speed.get(shot, 1.0)
        self.step, self.fine_step = (
            max(2, round(seconds * rate / FOLLOW_EVERY)) * FOLLOW_EVERY
            for seconds in (GRID_SECONDS, FINE_GRID))
        self.patience = LONGEST_WITHOUT_LINES * rate
        before = range(self.contact, self.first - 1, -FOLLOW_EVERY)
        after = range(self.contact, self.last + 1, FOLLOW_EVERY)
        self.source = video()
        self.pictures = self.source.grab([*before, *after])
        self.greys = {frame: grey(picture) for frame, picture in self.pictures.items()}
        self.cameras = {self.contact: track.from_json(stored_cameras()[shot]["camera"])}
        self.lines: dict[int, Lines] = {}
        self.ends: list[str] = []
        self.held_since_fit = 0
        self.not_held: dict[int, str] = {}  # pictures whose lines do not hold a camera, and why

    def hold(self, frame: int) -> bool:
        """Puts a picture's camera on the lines, if they agree with where it was followed to."""
        camera, lines = put_on_lines(self.pictures[frame], self.cameras[frame])
        self.not_held.pop(frame, None)
        if len(lines) < FEWEST_LINES:
            return False
        if why := why_not_held(camera, lines):
            self.not_held[frame] = why
            return False
        if track.moved(self.cameras[frame], camera) > MOST_MOVED:
            return False
        if middle_miss(camera, lines) > WORST_LINE_MISS:
            return self.hold_from_another_place(frame, camera, lines)
        self.cameras[frame], self.lines[frame] = camera, lines
        self.held_since_fit += 1
        held_before = len(self.lines) - self.held_since_fit
        if self.held_since_fit >= max(REFIT_AFTER, REFIT_SHARE * held_before):
            self.refit()
        return True

    def hold_from_another_place(self, frame: int, camera: Any, lines: Lines) -> bool:
        """Whether the lines are met once place and lens are fitted with this picture too.

        From near the goal alone the place can be metres off. Further out the lines then miss together.
        """
        if len(lines) < FEWEST_LINES_FOR_PLACE or len(self.lines) < REFIT_AFTER:
            return False
        before = dict(self.cameras), dict(self.lines), self.held_since_fit
        self.cameras[frame], self.lines[frame] = camera, lines
        self.refit()
        if all(middle_miss(self.cameras[each], found) <= WORST_LINE_MISS
               for each, found in self.lines.items()):
            return True
        self.cameras, self.lines, self.held_since_fit = before
        return False

    def refit(self) -> None:
        """One place and lens for all; the pictures outside the fit get them and are held again."""
        fitted = fit_shared(self.cameras, self.lines)
        any_camera = next(iter(fitted.values()))
        place, lens = any_camera.position, image_kd(any_camera)
        moved = {frame: turned_camera(camera, place, lens, np.zeros(4))
                 for frame, camera in self.cameras.items()}
        on_paint = dict(fitted)
        for frame in set(self.lines) - set(fitted):
            on_paint[frame] = self.pulled(moved[frame], self.lines[frame])
        # A picture without lines is corrected as much as those with lines on either side of it.
        self.cameras = {**track.correct(moved, on_paint), **on_paint}
        self.held_since_fit = 0

    @staticmethod
    def pulled(camera: Any, lines: Lines) -> Any:
        """The camera turned and zoomed onto lines that were found before."""
        on_lines, place, lens = nearest_on_lines(camera, lines), camera.position, image_kd(camera)
        change = least_squares(
            lambda numbers: misses(turned_camera(camera, place, lens, numbers), on_lines)
            * on_lines.weights, np.zeros(4), loss="soft_l1", max_nfev=20).x
        return turned_camera(camera, place, lens, change)

    def walk(self, direction: int) -> None:
        """Outwards from contact, one grid picture after the other."""
        frame, last_held, step = self.contact, self.contact, self.step
        while True:
            target = frame + direction * step
            reachable = [each for each in range(frame, target + direction, direction * FOLLOW_EVERY)
                         if each in self.greys]
            if len(reachable) < 2:
                return
            target = reachable[-1]
            made, _, why = track.follow(
                [self.greys[frame], self.greys[target]], self.cameras[frame], None, **FOLLOW)
            if why:  # too far in one go: by way of the pictures between
                made, _, why = track.follow(
                    [self.greys[each] for each in reachable], self.cameras[frame], None, **FOLLOW)
            if why:  # a fast pan: every picture, with the contrast of the grass raised
                frames = range(frame, target + direction, direction)
                pictures = self.source.grab(frames)
                made, _, why = track.follow(
                    [raised(pictures[each]) for each in frames], self.cameras[frame], None, **FOLLOW)
            if why:
                self.ends.append("%d: %s" % (target, why))
                return
            self.cameras[target] = made[-1]
            if self.hold(target):
                last_held = target
            elif step > self.fine_step:  # the lines are hard to meet here: again, in smaller steps
                step = self.fine_step
                del self.cameras[target]
                continue
            elif abs(target - last_held) > self.patience:
                self.ends.append("%d: no painted lines that hold it since %d" % (target, last_held))
                return
            frame = target

    def fill_between(self) -> dict[int, Any]:
        """Every picture between the grid pictures: followed, corrected at both ends, interpolated."""
        grid = sorted(self.cameras)
        followed = dict(self.cameras)
        for start, end in zip(grid, grid[1:]):
            frames = [each for each in sorted(self.greys) if start <= each <= end]
            made, _, why = track.follow(
                [self.greys[each] for each in frames], self.cameras[start], None, **FOLLOW)
            if why:
                continue
            followed.update(track.correct(
                dict(zip(frames, made)), {start: self.cameras[start], end: self.cameras[end]}))
        known = sorted(followed)
        every = dict(followed)
        for start, end in zip(known, known[1:]):
            for frame in range(start + 1, end):
                share = (frame - start) / (end - start)
                every[frame] = between(followed[start], followed[end], share)
        return {frame: every[frame] for frame in sorted(every)}


def between(camera: Any, other: Any, share: float) -> Any:
    """The camera a share of the way from one to another at the same place."""
    turn = cv2.Rodrigues(other.rotation @ camera.rotation.T)[0].ravel()
    zoom = np.log(other.focal / camera.focal)
    return track.turned(camera, [zoom * share, *(turn * share)])


def reasons(one_way: int, hardly_move: int, looked_at: int, ends: list[str]) -> list[str]:
    """What the page may say about a view's cameras."""
    unheld = ["in %d of the %d pictures looked at the painted lines found %s, which does not hold a "
              "camera: there it was followed by the background" % (number, looked_at, what)
              for number, what in ((one_way, "run one way only"),
                                   (hardly_move, "would hardly move if the camera slid")) if number]
    return unheld + ["the cameras end early, at picture " + end for end in ends]


def cameras_of(shot: int) -> tuple[int, dict, dict]:
    """All cameras of one view, as JSON, and the facts."""
    started = time.time()
    view = View(shot)
    read = time.time() - started
    stored_place = np.array(view.cameras[view.contact].position)
    view.hold(view.contact)
    view.walk(-1)
    view.walk(1)
    if len(view.lines) >= REFIT_AFTER:
        view.refit()
        for frame in sorted(set(view.cameras) - set(view.lines)):
            view.hold(frame)
        for frame in sorted(view.lines):
            lines = find_lines(view.pictures[frame], view.cameras[frame], SEARCH_REACHES[-1])
            if len(lines) >= FEWEST_LINES and not why_not_held(view.cameras[frame], lines):
                view.lines[frame] = lines
        view.refit()
    cameras = view.fill_between()
    loose = LONGEST_LOOSE_END * view.patience / LONGEST_WITHOUT_LINES
    held = [*view.lines, view.contact]
    cameras = {frame: camera for frame, camera in cameras.items()
               if min(held) - loose <= frame <= max(held) + loose}
    line_misses = [middle_miss(view.cameras[frame], lines) for frame, lines in view.lines.items()]
    place = view.cameras[view.contact].position
    not_held = [why for frame, why in view.not_held.items() if frame in view.cameras]
    facts = dict(
        pictures=[min(cameras), max(cameras), len(cameras)], grid=len(view.cameras),
        held=len(view.lines), one_way=not_held.count(ONE_WAY), hardly_move=not_held.count(HARDLY_MOVE),
        ends=view.ends, place=np.round(place, 2).tolist(),
        moved_m=round(float(np.linalg.norm(place - stored_place)), 2),
        lines_px=[round(float(np.median(line_misses)), 2), round(max(line_misses), 2)]
        if line_misses else None,
        seconds=round(time.time() - started, 1), reading_s=round(read, 1))
    print(shot, facts, flush=True)
    tell("whole_cameras", LAPTOP,
         "Every picture of this view now has a camera, held on the painted lines.", shot=shot,
         **{"from": seconds_from_shot(shot, min(cameras)), "to": seconds_from_shot(shot, max(cameras))},
         pictures=len(cameras), line_miss_px=facts["lines_px"][0] if line_misses else None,
         why=reasons(facts["one_way"], facts["hardly_move"], facts["grid"], view.ends))
    return shot, dict(
        cams={frame: track.to_json(camera) for frame, camera in cameras.items()},
        lines={}, ends=view.ends), facts


def main() -> None:
    """All views side by side."""
    video()  # so that the list of the pictures' times is there once for all workers
    with ProcessPoolExecutor(len(CLIP.shots), initializer=end_with_parent.begin) as pool:
        made = list(pool.map(cameras_of, CLIP.shots))
    write_pickle(OUT / "long_cams.pkl", {shot: entry for shot, entry, _ in made})
    write_json(OUT / "cameras.json", {str(shot): facts for shot, _, facts in made}, indent=1)


if __name__ == "__main__":
    sys.exit("run it with step.py")
