"""Scenarios for the chain's blocks that run on the laptop (pipeline/workflows_run/blocks_local.py), with a
made-up film and stand-ins for the camera workers."""
import contextlib
import hashlib
import sys
import threading
import types
from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

import numpy as np
from numpy.typing import NDArray

import names
from block_code import Picture, source_block
from scenarios import scenario
from stand_ins import PoolThatWorksAtOnce
from stored_kicks import Json, camera_as_json, camera_from_numbers, read_events, read_kick

ColourImage = NDArray[np.uint8]     # shape (height, width, 3), blue-green-red
Look = tuple[ColourImage, list[float], int]     # picture, box in pixels, quarter turns in degrees

FILM_PATH = "a-made-up-film.mp4"
FILM_OF_SHOT = [5, 60, "cut"]       # first and last frame of a shot, and how it starts
DRAWING = "camera_%s.jpg"
CROP_CORNER = (300, 200)            # pixels: where the crops the pose model saw were cut


class SmoothFilm:
    """A film of soft gradients that change with the frame number, in any size."""

    def __init__(self, width: int = 1920, height: int = 1080, fps: float = 25.0) -> None:
        """width and height in pixels, fps in frames a second."""
        self.width, self.height, self.fps = width, height, fps

    def _picture(self, frame: int, width: int) -> ColourImage:
        """One picture, `width` pixels wide."""
        height = round(self.height * width / self.width)
        across, down = np.linspace(0, 200, width), np.linspace(0, 50, height)
        plane = (across[None] + down[:, None] + frame * 7) % 256
        return np.stack([plane, plane[:, ::-1], plane[::-1]], 2).astype(np.uint8)

    def grab(self, frames: list[int], most_wide: int | None = None) -> dict[int, ColourImage]:
        """{frame number: picture}, no wider than asked for."""
        width = min(self.width, most_wide or self.width)
        return {frame: self._picture(frame, width) for frame in frames}

    def pictures_of(self, path: str, frames: list[int]) -> dict[int, ColourImage]:
        """The same for whoever names the film, of which there is one."""
        return self.grab(frames)


class HeldShot:
    """Stands in for pipeline/live/sequence.py `Shot`: one view's stored cameras, and painted pictures."""

    def __init__(self, view: Json, failed: str | None = None) -> None:
        """view: of a stored kick. failed: why its cameras are not to be used, if they are not."""
        self.view, self.failed = view, failed
        track = names.module(names.CAMERA_TRACK)
        self.cams = {int(offset): track.from_json(camera_from_numbers(numbers))
                     for offset, numbers in view["cameras"].items()}
        self.lo, self.hi = min(self.cams) - 1, max(self.cams) + 1
        self.looked: list[list] = []        # what `look` was asked
        self.toes: dict[int, Any] = {}
        self.joints: dict[int, Any] = {}
        self.keep: dict[int, ColourImage | None] = {
            offset: SmoothFilm().grab([offset + 100])[offset + 100]
            for offset in self.cams if offset % 4 == 0}

    def look(self, back: int, ahead: int, wanted: set[int]) -> None:
        """Notes how far the camera is to be followed, and which pictures are wanted."""
        self.looked.append([back, ahead, sorted(wanted)])

    def settled(self) -> tuple[dict[int, Any], dict]:
        """The stored cameras, and no facts."""
        return self.cams, {}

    def clock(self) -> tuple[dict[int, int], set[int]]:
        """New pictures since contact by offset, and the offsets that repeat a picture."""
        clock = {int(offset): count for offset, count in self.view["clock"].items()}
        return clock, set(self.view["repeated"])


def _toes_beside_ankles(looks: list[Look]) -> list[Json]:
    """In place of the toe service: toes at the lower corners of each box."""
    return [{"toes": np.array([[left, bottom], [right, bottom]], float),
             "conf": np.array([0.9, 0.3]),
             "ankles": np.array([[left, bottom - 5], [right, bottom - 5]], float)}
            for _, (left, _, right, bottom), _ in looks]


def _toes_out_of_order(looks: list[Look]) -> list[Json]:
    """In place of the toe service when it does not run."""
    raise RuntimeError("no service")


def _same_picture(picture: ColourImage) -> ColourImage:
    """In place of the enlarging to full size."""
    return picture


def _size_as_markings(picture: ColourImage) -> Json:
    """In place of what is found of the painted lines."""
    return {"size": list(picture.shape)}


def _stand_in_kit(film: SmoothFilm, held: HeldShot | None) -> types.ModuleType:
    """In place of pipeline/workflows_run/kit.py: opens no video and starts no worker."""
    kit = types.ModuleType("kit")
    kit.film, kit.view = mock.Mock(return_value=film), mock.Mock(return_value=held)
    kit.pictures, kit.full, kit.markings = film.pictures_of, _same_picture, _size_as_markings
    kit.cameras = PoolThatWorksAtOnce
    kit.toes_one_at_a_time = threading.Lock()
    return kit


@contextlib.contextmanager
def _laptop(film: SmoothFilm | None = None, held: HeldShot | None = None,
            toes: Callable = _toes_beside_ankles, **modules: Any) -> Iterator[None]:
    """Inside, the blocks find the stand-ins; `modules` are more of them by name."""
    names.module(names.SEQUENCE)        # the blocks import it, and what it imports, by bare name
    kit = _stand_in_kit(film or SmoothFilm(), held)
    with mock.patch.dict(sys.modules, kit=kit, **modules), \
            mock.patch.object(names.module(names.JOINTS), "toes", toes):
        yield


def _digest(picture: str | Json) -> str:
    """A short stand-in for an encoded picture (a text, or a dictionary with one)."""
    text = picture["value"] if isinstance(picture, dict) else picture
    return hashlib.sha1(text.encode()).hexdigest()


# ---- pictures by number
FILMS = {"usual": SmoothFilm(), "small": SmoothFilm(960, 540, 50.0),
         "large": SmoothFilm(4000, 2250)}


@scenario("laptop", *FILMS)
def pictures_by_number(size: str) -> Json:
    """Pictures for the two sheets and round the rough contact, from films of three sizes."""
    shot = [120, 163, "cut"]
    with _laptop(FILMS[size]):
        sheets = source_block("sheet-frames", "SheetFrames")(FILM_PATH, 3, shot)
        contact = source_block("contact-frames", "ContactFrames")(FILM_PATH, shot, 131)
        frame = source_block("contact-to-camera", "OneFrame")(FILM_PATH, 131)
    picture = frame["picture"]
    return {"sheets": [_digest(one) for one in sheets["pictures"]], "row": sheets["row"],
            "contact": [_digest(one) for one in contact["pictures"]],
            "numbers": contact["numbers"], "frame_shape": list(picture.numpy_image.shape),
            "frame_label": picture.parent_metadata, "frame_jpeg": _digest(frame["jpeg"])}


# ---- the camera at contact
def _camera_answer(kind: str, accepted: bool) -> Json:
    """What one way to solve the camera answers."""
    return {"kind": kind, "accepted": accepted, "score": 0.7 if accepted else 0.2,
            "camera": {"position": np.array([1.0, 2.0, np.nan]), "focal": np.float64(3.0)},
            "why": None if accepted else ["%s refused" % kind], "seconds": 1.5,
            "choice": kind + " choice"}


def _stand_in_solvers(winner: str) -> dict[str, types.SimpleNamespace]:
    """In place of pipeline/live/cam/solve.py and elsewhere.py: only `winner` finds an accepted camera."""
    def solve(kind: str, picture: ColourImage, markings: Json, drawing: str) -> Json:
        """One way to solve the camera from the contact picture."""
        return dict(_camera_answer(kind, winner in (kind, "first")), drawing=drawing)

    def find(*arguments: Any) -> Json:
        """The search in other pictures of the shot; its ninth argument asks whether to stop."""
        if winner == "broken":
            raise ValueError("no other picture")
        return dict(_camera_answer("carried", winner == "carried"), place="frame 9", solved_at=9,
                    tried=[{"frame": 9}], why=["none of 4"], stop=arguments[8]())
    return {"solve": types.SimpleNamespace(solve=solve, sketch=lambda *arguments: None),
            "elsewhere": types.SimpleNamespace(find=find, settle=None)}


def _camera_steps(winner: str) -> Json:
    """The four camera blocks one after the other."""
    kinds = ("PitchMarkings", "SolveCamera", "CameraFallbacks", "View")
    markings, solver, fallbacks, view = (source_block("contact-to-camera", kind)
                                         for kind in kinds)
    picture = Picture(np.zeros((9, 16, 3), np.uint8))
    with _laptop(**_stand_in_solvers(winner)):
        marked = markings(picture)
        first = solver(picture, marked, DRAWING)["answer"]
        first = dict(first, accepted=winner == "first")
        found = fallbacks(FILM_PATH, FILM_OF_SHOT, 30, picture, first, DRAWING)["found"]
        return {"markings": marked, "first": first, "found": found,
                "view": view(4, FILM_OF_SHOT, found, [100, 200, 300, 400])}


@scenario("laptop", "first", "classical", "carried", "none")
def camera_fallbacks(winner: str) -> Json:
    """Which camera is taken when the first way was refused."""
    return _camera_steps(winner)


@scenario("laptop", advisory=True)
def camera_search_breaks_off() -> Json:
    """The search in other pictures fails with an error."""
    return _camera_steps("broken")


# ---- one view round contact
def _view_to_pass_on(stored: Json) -> Json:
    """One stored view in the form the laptop's blocks pass on."""
    return {"shot": stored["shot"], "contact": stored["contact"], "range": [0, 9000],
            "camera": camera_as_json(stored["camera"]), "score": stored["score"],
            "box": stored["box"]}


def _seen(stored: Json) -> list[Json]:
    """What the pose model answered, as the chain keeps it: people in pixels of a crop."""
    rows = []
    for offset, people in stored["people"].items():
        moved = [dict(person, xy=(np.array(person["xy"]) - CROP_CORNER).round(2).tolist())
                 for person in people]
        rows.append({"offset": int(offset), "corner": list(CROP_CORNER),
                     "expected": stored["box"], "people": moved})
    return rows


VIEW_KICKS = ("debruyne", "yamal")


@scenario("laptop", *VIEW_KICKS)
def rings_and_crops(kick_name: str) -> Json:
    """Which pictures to ask the pose model about, and the crops cut for them."""
    stored = read_kick(kick_name)["views"][0]
    view, held, seen = _view_to_pass_on(stored), HeldShot(stored), _seen(stored)
    follow = source_block("follow-camera", "FollowCamera")
    crops = source_block("kicker-crops", "KickerCrops")
    near = [row for row in seen if abs(row["offset"]) <= 6]
    with _laptop(SmoothFilm(fps=50.0), held):
        rings = [follow(FILM_PATH, view, reach, asked)
                 for reach, asked in (([], []), ([-30, 9], [0, 4]), (None, None))]
        rows = [crops(FILM_PATH, view, list(held.keep), some)["rows"] for some in ([], near, seen)]
    shortened = [[dict(row, image=_digest(row["image"])) for row in some] for some in rows]
    return {"rings": rings, "looked": held.looked, "crops": shortened}


@scenario("laptop", *VIEW_KICKS)
def view_in_numbers(kick_name: str) -> Json:
    """One view in numbers with all, few and no people, and the toes of the kicker."""
    stored = read_kick(kick_name)["views"][0]
    view, held, seen = _view_to_pass_on(stored), HeldShot(stored), _seen(stored)
    numbers = source_block("view-to-numbers", "ViewNumbers")
    toes = source_block("view-to-numbers", "ViewToes")
    near = [row for row in seen if abs(row["offset"]) <= 6]
    with _laptop(SmoothFilm(fps=50.0), held):
        whole = numbers(FILM_PATH, view, seen, "")
        nobody = numbers(FILM_PATH, view, [], "")
        failed = numbers(FILM_PATH, view, near, "no camera")
        held.keep = {offset: None for offset in held.cams}
        with_toes = toes(FILM_PATH, view, {"shot": 1}, whole["him"])
    return {"whole": whole, "nobody": nobody, "failed": failed, "toes": with_toes}


@scenario("laptop")
def camera_not_followed() -> Json:
    """What the chain is told when the film of a view could not be followed."""
    stored = read_kick("debruyne")["views"][0]
    with _laptop(held=HeldShot(stored, failed="failed: no such file")):
        follow = source_block("follow-camera", "FollowCamera")
        return follow(FILM_PATH, _view_to_pass_on(stored), [], [])


# ---- toes at contact, and crops for the ball
@scenario("laptop")
def toes_at_contact() -> Json:
    """Toes for everybody in the contact picture, with and without the service."""
    stored = read_kick("vinicius")["views"][0]
    view, people = _view_to_pass_on(stored), stored["people"]["0"]
    toes = source_block("contact-toes", "ContactToes")
    with _laptop():
        answer = {"toes": toes(FILM_PATH, view, people), "nobody": toes(FILM_PATH, view, [])}
    with _laptop(toes=_toes_out_of_order):
        answer["no_service"] = toes(FILM_PATH, view, people)
    return answer


@scenario("laptop")
def ball_crops() -> list[Json]:
    """The crops to look for the ball in."""
    looks = read_events("vinicius")["ball_looks"]
    with _laptop():
        rows = source_block("ball-crops", "BallCrops")(FILM_PATH, looks)["rows"]
    return [dict(row, image=_digest(row["image"])) for row in rows]
