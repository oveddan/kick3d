"""Scenarios for pipeline/live/sequence.py: the kicker's motion in 3D."""
import functools
from collections.abc import Callable
from typing import Any
from unittest import mock

import numpy as np
from numpy.typing import NDArray

import live_today
import names
import painted_film
from scenarios import scenario, without
from stand_ins import PoolThatWorksAtOnce
from stored_kicks import (Json, camera_from_numbers, read_events, read_kick, read_tracks,
                          scattered_joints, views_to_follow)
from stored_models import stored_models

JointPixels = NDArray[np.float64]       # shape (17, 2), pixels of the 1920 x 1080 frame
# A Track or View of the code under test, or whatever one of its functions returns.
Anything = Any

TRACKED_KICKS = ("vinicius", "debruyne", "seriea_failing")          # 2, 4 and 6 views
BEFORE_CONTACT, AFTER_CONTACT = 0.5, 0.25       # seconds of the window the chain asks for
CLOCK_FIELDS = ("seconds", "spent")

sequence: Callable[[str], Anything] = functools.partial(live_today.look_up, names.SEQUENCE)


# ---- stage by stage, before anything is rounded
def _camera_numbers(view: Anything) -> Json:
    """The camera of a View, by the original names of its attributes."""
    return {name: getattr(view, names.VIEW_ATTRIBUTES[name])
            for name in ("pos", "R", "f", "k1", "score")}


def instants(fps: float) -> NDArray[np.float64]:
    """Seconds from contact of every picture in the window."""
    return np.arange(-round(BEFORE_CONTACT * fps), round(AFTER_CONTACT * fps) + 1) / fps


@scenario("sequence", *TRACKED_KICKS)
def speeds_and_sides(kick: str) -> Json:
    """Speed and shift of each view, the joints named as each view has them, and the names
    settled over the whole window."""
    given = read_tracks(kick)
    tracks, fps, where = given["tracks"], given["fps"], given["where"]
    speeds, facts = sequence("speeds")(tracks, fps, where)
    swapped = [getattr(track, names.TRACK_ATTRIBUTES["swapped"]) for track in tracks]
    joints = sequence("bodies")(tracks, speeds, instants(fps), fps, where)[0]
    settled = names.module("pipeline/live/sides.py").settle(
        tracks, speeds, instants(fps), fps, where, sequence("GROUPS"), sequence("LIMB"),
        sequence("camera_at"), sequence("GAP"))
    return {"speeds": speeds, "facts": facts, "swapped": swapped, "joints": joints,
            "settled": settled}


@scenario("sequence", *TRACKED_KICKS)
def joints_to_event(kick: str) -> Json:
    """3D joints with settled names, their order, the toes, the limb speeds and the event."""
    given = read_tracks(kick)
    tracks, fps, where = given["tracks"], given["fps"], given["where"]
    speeds, facts = sequence("speeds")(tracks, fps, where)
    times, sides = instants(fps), names.module("pipeline/live/sides.py")
    sides.settle(tracks, speeds, times, fps, where, sequence("GROUPS"), sequence("LIMB"),
                 sequence("camera_at"), sequence("GAP"))
    found, used, have, miss, trust = sequence("bodies")(tracks, speeds, times, fps, where,
                                                        sides.FIRM)
    joints, order, says = sequence("name")(tracks, speeds, times, fps, found)
    tips = sequence("toes")(tracks, speeds, times, fps, where, joints, trust)
    limb_speed = sequence("limb_speed")(tracks, speeds, fps)
    event = sequence("report")(tracks, speeds, facts, times, fps, joints, used[:, order], have,
                               miss, trust, says, given["contact_joints"], tips)
    return {"bodies": [found, used, have, miss, trust], "order": order, "says": says,
            "toes": tips, "limb_speed": limb_speed, "event": event}


@scenario("sequence", *TRACKED_KICKS)
def pair_of_views(kick: str) -> Json:
    """How far the lines of sight of two views pass each other, and cameras between pictures."""
    given = read_tracks(kick)
    first, second = given["tracks"][:2]
    ones, zeros = np.ones(3), np.zeros(3)
    speeds, shifts = np.array([0.5, 1.0, 2.0]), np.array([-1.0, 0.0, 1.5])
    readings = sequence("shared")(first, second, ones, zeros, speeds, shifts, given["fps"])
    first_view = getattr(first, names.TRACK_ATTRIBUTES["cam"])[0]
    place = getattr(first_view, names.VIEW_ATTRIBUTES["pos"])
    depth = float(np.linalg.norm(place - given["where"]))
    apart, camera_at = sequence("apart"), sequence("camera_at")
    return {"readings": readings, "apart": apart(first, second, *readings, depth),
            "with_itself": apart(first, first, readings[0], readings[0], depth),
            "cameras": [_camera_numbers(camera_at(first, reading))
                        for reading in (-99.0, -1.5, 0.0, 0.25, 99.0)]}


# ---- the whole step, with pictures and models stood in for
def _known_clocks(kick: Json) -> dict[int, dict[int, tuple[Json, int]]]:
    """The `true` cameras and clock readings `build` can be given instead of measuring."""
    return {view["shot"]: {int(offset): (camera_from_numbers(numbers), int(offset))
                           for offset, numbers in view["cameras"].items()}
            for view in kick["views"]}


BUILDS = {
    "usual_window": {"sides": "window"}, "view_by_view": {"sides": "view"},
    "shorter_window": {"sides": "window", "before": 0.4, "after": 0.2},
    "more_than_there_is": {"sides": "window", "before": 0.9, "after": 0.3},
    "true_cameras_given": {"sides": "view"}}


def comparable(event: Json) -> Json:
    """The event of `build` without what changes from run to run: seconds, and the order of
    `stopped`, which its threads fill as they finish."""
    views = [dict(view, stopped=sorted(view["stopped"])) if "stopped" in view else view
             for view in event["views"]]
    return dict(without(event, *CLOCK_FIELDS), views=views)


@scenario("sequence", *BUILDS)
def build_from_a_film(way: str) -> Json:
    """`build` from pictures to event: De Bruyne's four views, one picture failing."""
    kick, body = read_kick("debruyne"), read_events("debruyne")["body"]
    options = dict(BUILDS[way])
    if way == "true_cameras_given":
        options["true"] = _known_clocks(kick)
    film = painted_film.FlatFilm(kick["views"], kick["fps"])
    with stored_models(kick["views"]):
        event = sequence("build")(film, views_to_follow(kick), body, PoolThatWorksAtOnce(),
                                  motion="ours-c", **options)
    return dict(comparable(event), measured=sorted(event.get("spent", {})))


@scenario("sequence")
def build_refusals() -> dict[str, Json]:
    """Every reason for which `build` gives up before it opens a picture."""
    kick, body = read_kick("debruyne"), read_events("debruyne")["body"]
    views, scattered = views_to_follow(kick), scattered_joints(body["joints"], 9.0)
    tries = {"no_body": (views, None), "no_joints": (views, dict(body, joints=None)),
             "one_view": (views[:1], body), "nobody_left": (views, dict(body, joints=scattered)),
             "one_camera_twice": ([views[0], dict(views[0], shot=77)], body)}
    build = sequence("build")
    return {name: without(build(None, some, given, None, fps=25.0, motion="ours-c"), *CLOCK_FIELDS)
            for name, (some, given) in tries.items()}


# ---- smaller parts
@scenario("sequence")
def clocks_and_offsets() -> Json:
    """Which pictures repeat the one before, and which offsets are looked at."""
    around_contact = range(-10, 9)
    steady = {k: 5.0 + (k % 3) for k in around_contact}
    every_fourth_repeated = {k: 0.1 if k % 4 == 1 else 6.0 + (k % 3) for k in around_contact}
    slowed_to_half = {k: 0.2 if k % 2 else 4.0 for k in range(-6, 13)}
    clock, offsets = sequence("clock"), sequence("offsets")
    changes = (steady, every_fourth_repeated, slowed_to_half)
    windows = ((-30, 15), (-12, 6), (0, 4), (-8, 0), (-10, 10, 2, 4))
    return {"clocks": [clock(change) for change in changes],
            "offsets": [offsets(*window) for window in windows]}


def _changing_people(joints: JointPixels) -> dict[int, list[Json]]:
    """{picture: people} in which the kicker moves, jumps, grows, is unsure or is lost."""
    def person(shift: float, score: float = 0.8, size: float = 1.0) -> Json:
        """The kicker moved right and down by `shift` pixels."""
        return {"xy": joints * size + shift, "conf": np.full(17, 0.9), "score": score,
                "turn": 90 if shift > 20 else 0}
    return {0: [person(0)], 1: [person(300), person(4)], 2: [person(9)], 3: [person(500)],
            4: [person(22, score=0.2)], 5: [person(26), person(27, 0.9)],
            6: [person(30, size=3.0)], 7: [person(700)], 8: [person(900)], 9: [person(40)]}


@scenario("sequence")
def follow_one_person() -> Json:
    """The kicker followed from picture to picture."""
    joints = np.array(read_kick("vinicius")["views"][0]["people"]["0"][0]["xy"])
    pictures, boxes = _changing_people(joints), []

    def asker(people: list[Json], box: list[float]) -> Json:
        """In place of the pose model: these people, whatever the box."""
        boxes.append(box)
        return {"people": people}
    first_box, answers = sequence("around")(joints, np.ones(17)), []
    for order, first in ((list(range(10)), None), ([1, 2, 4, 5], joints), ([], None)):
        turns: dict[int, int] = {}
        chosen: list[Anything] = []
        found = sequence("follow")(pictures, order, first_box, first, asker, turns, chosen)
        answers.append([found, turns, chosen])
    return {"answers": answers, "boxes": boxes}


# ---- the hosted pose model's bookkeeping
@scenario("sequence")
def hosted_model_names() -> Json:
    """The model asked, and the facts about it, for two known names and a full model name."""
    hosted = [sequence("Hosted")(motion) for motion in ("ours", "ours-c", "someone/a-model-3")]
    return {"models": [one.model for one in hosted], "facts": [one.facts() for one in hosted]}


@scenario("sequence")
def hosted_model_failing() -> Json:
    """A call tried twice, nobody found, time run out: when the second model is asked."""
    joints, asked = names.module(names.JOINTS), []

    def ask(crop: Anything, timeout: float, tries: int, model: str, score: float) -> list[str]:
        """In place of joints.ask: only the second call is answered."""
        asked.append([timeout, tries, model, score])
        if len(asked) != 2:
            raise joints.PoseError("busy")
        return ["somebody"]
    answer: Json = {}
    second_model = mock.patch.object(joints, "look_vitpose", lambda *_: {"people": ["second"]})
    with mock.patch.object(joints, "ask", ask), second_model:
        hosted = sequence("Hosted")("ours-c")
        answer["second_try"] = hosted.ask(None)
        for name, people in (("seen", [{"score": 0.4}]), ("nobody", [])):
            answer[name] = _look_when(hosted, lambda *_, found=people: {"people": found})
        answer["failed_twice"] = _look_when(hosted, lambda picture, box, asker, score:
                                            asker(picture))
        hosted.until = 0
        small_picture = np.zeros((90, 160, 3), np.uint8)
        answer["too_late"] = hosted.look(small_picture, [40.0, 20.0, 90.0, 80.0])
    hosted.chosen = [(0, False), (2, False), (1, True)]
    return dict(answer, facts=hosted.facts(), asked=asked)


def _look_when(hosted: Anything, look: Callable) -> Anything:
    """What `hosted.look` answers when joints.look is this function."""
    with mock.patch.object(names.module(names.JOINTS), "look", look):
        return hosted.look(None, None)
