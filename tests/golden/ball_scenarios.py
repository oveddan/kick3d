"""Scenarios for pipeline/live/ball.py: the ball in 3D."""
import contextlib
import functools
import hashlib
import json
from collections.abc import Callable, Iterator
from typing import Any, NoReturn
from unittest import mock

import numpy as np
from numpy.typing import NDArray

import names
import painted_film
from painted_film import Outline
from scenarios import scenario, without
from stored_kicks import Json, read_events, read_kick, views_for_ball

ColourImage = NDArray[np.uint8]     # shape (height, width, 3), blue-green-red
# The code under test's own objects, or whatever its functions return.
Anything = Any

CLOCK_FIELDS = ("seconds", "spent")
SEARCHES = ("sam3/centroid", "both/circle", "detector/centroid")
SEARCHED_KICKS = [kick + "/" + way for kick in ("pulisic", "seriea") for way in SEARCHES]
ASTRAY = 30.0                       # metres

ball: Callable[[str], Anything] = functools.partial(names.look_up, names.BALL)


# ---- the whole step on painted pictures
def _count_call(finder: Anything) -> None:
    """Both finders count what they ask."""
    with finder.lock:
        finder.calls += 1


def _sam_masks(finder: Anything, picture: ColourImage) -> list[Outline]:
    """In place of SAM 3: the outlines of everything bright."""
    _count_call(finder)
    return painted_film.bright_outlines(picture, painted_film.SAM_SEES_FROM)


def _detector_masks(finder: Anything, picture: ColourImage) -> list[Outline]:
    """In place of the ball detector: boxes round what is very bright."""
    _count_call(finder)
    boxes = []
    for outline, confidence in painted_film.bright_outlines(picture,
                                                            painted_film.DETECTOR_SEES_FROM):
        (left, top), (right, bottom) = np.min(outline, 0).tolist(), np.max(outline, 0).tolist()
        corners = [[left, top], [right, top], [right, bottom], [left, bottom]]
        boxes.append((corners, confidence))
    return boxes


@contextlib.contextmanager
def painted_ball_finders() -> Iterator[None]:
    """Inside, neither finder asks a model."""
    with mock.patch.object(ball("Sam"), "masks", _sam_masks), \
            mock.patch.object(ball("Detector"), "masks", _detector_masks):
        yield


@scenario("ball", *SEARCHED_KICKS)
def place_from_a_film(case: str) -> Json:
    """`place` from pictures to event, with each finder and each way to take the centre."""
    kick_name, finder, centre = case.split("/")
    kick, events = read_kick(kick_name), read_events(kick_name)
    film = painted_film.BallFilm(kick)
    with painted_ball_finders():
        event = ball("place")(film.grab, views_for_ball(kick), events["body"], events["motion"],
                              kick["fps"], finder=finder, centre=centre)
    return dict(without(event, *CLOCK_FIELDS), measured=sorted(event.get("spent", {})))


def _motion_astray(motion: Json) -> Json:
    """The motion with the kicking foot far from the body at every instant."""
    changed = json.loads(json.dumps(motion))
    foot = changed["names"].index(changed["kicking_foot"])
    for joints in changed["joints"]:
        if joints[foot]:
            joints[foot][0] += ASTRAY
    return changed


@scenario("ball")
def place_when_something_is_missing() -> dict[str, Json]:
    """The refusals of `place`, a kick without a motion, and an ankle far from the body."""
    kick, events = read_kick("pulisic"), read_events("pulisic")
    views, body, motion = views_for_ball(kick), events["body"], events["motion"]
    twins = [dict(row, why="the same camera as shot 0") for row in motion["views"][:-1]]
    tries = {"no_body": (views, None, None), "no_motion": (views, body, None),
             "one_view": (views[:1], body, motion),
             "ankle_astray": (views, body, _motion_astray(motion)),
             "twins": (views, body, dict(motion, views=[*twins, motion["views"][-1]]))}
    grab, place = painted_film.BallFilm(kick).grab, ball("place")
    with painted_ball_finders():
        return {name: without(place(grab, *given, kick["fps"]), *CLOCK_FIELDS)
                for name, given in tries.items()}


@scenario("ball", advisory=True)
def place_with_a_broken_film() -> Json:
    """The film cannot be read."""
    kick, events = read_kick("pulisic"), read_events("pulisic")

    def broken(frames: list[int]) -> NoReturn:
        """In place of the film's `grab`."""
        raise OSError("no such picture")
    with painted_ball_finders():
        event = ball("place")(broken, views_for_ball(kick), events["body"], events["motion"],
                              kick["fps"])
    return without(event, *CLOCK_FIELDS)


# ---- the two ball models
SQUARE = [[10, 10], [30, 10], [30, 30], [10, 30]]       # pixels
SAM_REPLY = {"prompt_results": [{"predictions": [
    {"masks": [SQUARE, SQUARE[:3]], "confidence": 0.8}, {"masks": [SQUARE[:2]], "confidence": 0.7},
    {"confidence": 0.2}]}]}


def _small_picture() -> ColourImage:
    """80 by 60 grey pixels."""
    return painted_film.flat_picture(7, 100)[:60, :80]


@scenario("ball")
def sam3_request() -> Json:
    """What SAM 3 is sent, a second try after HTTP 503, and how its answer is read."""
    sent: list[list] = []

    def request(method: str, url: str, headers: Json, body: bytes, timeout: float
                ) -> tuple[int, Json, bytes]:
        """In place of the key helper's client.request."""
        fields = sorted(json.loads(body))
        sent.append([method, url, headers, hashlib.sha1(body).hexdigest(), fields, timeout])
        return (503, {}, b"") if len(sent) == 1 else (200, {}, json.dumps(SAM_REPLY).encode())
    with mock.patch.object(names.module(names.BALL).client, "request", request), \
            mock.patch("time.sleep"):
        sam = ball("Sam")()
        return {"masks": sam.masks(_small_picture()), "calls": sam.calls, "sent": sent}


@scenario("ball", advisory=True)
def sam3_refused() -> str:
    """SAM 3 answers HTTP 400."""
    refusal = mock.patch.object(names.module(names.BALL).client, "request",
                                lambda *_, **__: (400, {}, b""))
    with refusal, mock.patch("time.sleep"):
        try:
            return "answered: %r" % ball("Sam")().masks(_small_picture())
        except RuntimeError as error:
            return str(error)


@scenario("ball")
def detector_answers() -> Json:
    """The detector's boxes as outlines, and a detector that may fail."""
    box = {"x": 20, "y": 30, "width": 10, "height": 12, "confidence": 0.5}
    detector_class = ball("Detector")
    with mock.patch.object(detector_class, "ask", lambda finder, body: [box]):
        outlines = detector_class().masks(_small_picture())

    def fail(finder: Anything, body: bytes) -> NoReturn:
        """In place of a call that is not answered."""
        raise RuntimeError("no answer")
    with mock.patch.object(detector_class, "ask", fail):
        lenient = detector_class(lenient=True)
        return {"outlines": outlines, "lenient": lenient.masks(_small_picture()),
                "failed": lenient.failed}


# ---- numbers only
@scenario("ball")
def speed_shown_or_not() -> list[Anything]:
    """Every reason for which the launch speed is not shown."""
    good, launch = {"n_views": 4}, {"give_ms": 1.0, "speed_ms": 25.0}
    failed = {"ankle to ball centre, m": {"ok": False}, "views at contact": {"ok": True}}
    tries = [("good", None, launch, {}), ("good", {"n_views": 2}, launch, {}),
             ("good", good, dict(launch, give_ms=None), {}),
             ("good", good, dict(launch, give_ms=3.76), {}),
             ("good", good, dict(launch, give_ms=3.75), {}), ("rough", good, launch, failed),
             ("rough", good, launch, {"something else": {"ok": False}}), ("good", good, launch, {})]
    return [ball("speed_use")(*one) for one in tries]


@scenario("ball")
def flight_formulas() -> Json:
    """The free flight, rounding, and a refusal, on plain numbers."""
    start, velocity = np.array([10.0, 2.0, 0.11]), np.array([-20.0, 3.0, 5.0])
    places = [ball("path")(start, velocity, seconds) for seconds in (0.0, 0.04, 0.5, -0.1)]
    rounded = ball("rounded")
    return {"places": places, "refused": ball("refused")("a reason", more=1),
            "rounded": [rounded(None), rounded([1.23456, -2.0]), rounded(places[1], 1)]}
