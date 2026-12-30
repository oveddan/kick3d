"""Stand-ins for everything `build` in pipeline/live/sequence.py asks about a picture: background following,
the check on painted lines, joints and toes. Each answers from one stored kick, for the pictures of
`painted_film.FlatFilm`, which carry their frame number."""
import contextlib
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple
from unittest import mock

import numpy as np
from numpy.typing import NDArray

import names
import painted_film
from stored_kicks import TOE_CONFIDENCE, Json, camera_from_numbers, toes_beside

Picture = NDArray[np.uint8]         # colour or grey, 1080 rows by 1920 columns
Box = list[float]                   # left, top, right, bottom in pixels
# A camera object of pipeline/live/cam/ptz_track.py, or its dictionary form in `anchor`.
Camera = Any

NEAREST_STORED = 3                  # offsets: a picture this near a stored one gets its people
FARTHEST = 0.6                      # of the box: people further from its middle are not offered
ZOOM_AT_CHECK = 1.001               # the check on painted lines finds the camera this much closer
TOO_FAR_OFF = {"accepted": False, "markings": 9, "line_px": 3.0, "pull_px": 20.0, "camera": None}


class Place(NamedTuple):
    """Where a picture belongs."""

    view: Json
    offset: int                     # frames after that view's contact frame


class StoredModels:
    """Answers for the pictures of one kick."""

    def __init__(self, views: list[Json]) -> None:
        """views: of a stored kick."""
        self.views = views
        self.pose_error = names.module(names.JOINTS).PoseError
        self.camera_from_json = names.module(names.CAMERA_TRACK).from_json

    def _place_of(self, picture: Picture) -> Place:
        """The view with the nearest contact frame."""
        frame = painted_film.read_number(picture)
        view = min(self.views, key=lambda one: abs(one["contact"] - frame))
        return Place(view, frame - view["contact"])

    # ---- cameras
    def follow(self, greys: list[Picture], start: Camera, box: Box | None = None
               ) -> tuple[list[Camera], list[Json | None], str | None]:
        """In place of ptz_track.follow: the stored cameras, until one is missing."""
        cameras: list[Camera] = [start]
        facts: list[Json | None] = [None]
        for grey in greys[1:]:
            view, offset = self._place_of(grey)
            numbers = view["cameras"].get(str(offset))
            if numbers is None:
                return cameras, facts, "too few points agree"
            cameras.append(self.camera_from_json(camera_from_numbers(numbers)))
            facts.append({"followed": len(cameras)})
        return cameras, facts, None

    def anchor(self, picture: Picture, camera: Json) -> Json:
        """In place of ptz_track.anchor: off the lines after contact in the second view, never
        accepted in the last one, else a slightly closer camera."""
        view, offset = self._place_of(picture)
        if view is self.views[1] and offset > 0:
            return dict(TOO_FAR_OFF)
        closer = dict(camera, focal=camera["focal"] * ZOOM_AT_CHECK)
        return {"accepted": view is not self.views[-1], "markings": 6, "line_px": 0.8,
                "pull_px": 1.1, "camera": closer}

    # ---- people
    def _stored_people(self, place: Place) -> list[Json]:
        """The people of the nearest stored picture: not every picture was asked about."""
        nearest = min(place.view["people"], key=lambda stored: abs(int(stored) - place.offset))
        is_near = abs(int(nearest) - place.offset) <= NEAREST_STORED
        return place.view["people"][nearest] if is_near else []

    def _people_near(self, picture: Picture, box: Box) -> list[Json]:
        """Everybody who could be the one in the box, the likeliest first."""
        centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        size = max(box[2] - box[0], box[3] - box[1])

        def distance(person: Json) -> float:
            """Middle of the body to middle of the box, as a share of the box."""
            body = np.median(np.array(person["xy"], float)[5:], 0)
            return float(np.linalg.norm(body - centre) / size)
        stored = self._stored_people(self._place_of(picture))
        likely = [person for person in stored if distance(person) <= FARTHEST]
        likely.sort(key=lambda person: 0.8 * distance(person) - person["score"])
        return [{"xy": np.array(person["xy"], float), "conf": np.array(person["conf"], float),
                 "score": person["score"], "turn": person["turn"]} for person in likely]

    def look(self, picture: Picture, box: Box, asker: Callable | None = None,
             score: float | None = None) -> Json:
        """In place of joints.look. One picture fails, so that the second model is asked."""
        view, offset = self._place_of(picture)
        if view is self.views[0] and offset == 3:
            raise self.pose_error("a made-up failure")
        return {"people": self._people_near(picture, box)}

    def look_vitpose(self, picture: Picture, box: Box) -> Json:
        """In place of joints.look_vitpose, the second model."""
        people = self._people_near(picture, box)
        if not people:
            raise self.pose_error("nobody here")
        return {"people": people}

    def toes(self, looks: list[tuple[Picture, Box, int]], timeout: float = 60) -> list[Json]:
        """In place of joints.toes: made-up toes for the likeliest person of each look."""
        people = [self._people_near(picture, box)[0] for picture, box, _ in looks]
        return [{"toes": toes_beside(person["xy"]), "conf": np.array(TOE_CONFIDENCE),
                 "ankles": person["xy"][[15, 16]]} for person in people]


@contextlib.contextmanager
def stored_models(views: list[Json]) -> Iterator[None]:
    """Inside, pipeline/live/sequence.py gets every answer about a picture from the stored views."""
    models = StoredModels(views)
    joints, track = names.module(names.JOINTS), names.module(names.CAMERA_TRACK)
    with mock.patch.multiple(joints, look=models.look, look_vitpose=models.look_vitpose,
                             toes=models.toes), \
            mock.patch.multiple(track, follow=models.follow, anchor=models.anchor):
        yield
