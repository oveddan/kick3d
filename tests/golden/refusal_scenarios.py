"""Scenarios in which a step refuses, and what whoever called it makes of that.

Nearly every step answers with a verdict, and a refused answer lacks values that others have: no
joints, sometimes no times or foot speed. Reading one of those before the verdict is the mistake
these scenarios are there to find."""
import copy
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest import mock

import numpy as np

import live_today
import names
import painted_film
from block_code import source_block
from passer_scenarios import function_of
from scenarios import scenario, without
from stand_ins import PoolThatWorksAtOnce
from stored_kicks import (Json, camera_from_numbers, read_events, read_kick, scattered_joints,
                          views_for_ball, views_to_follow)
from stored_models import stored_models

Anything = Any                      # an answer of the code under test
Poses = dict[int, dict[int, tuple]]     # {shot: {frame: (17 x 2 pixels, 17 confidences, score)}}
Cameras = dict[int, dict[int, Any]]     # {shot: {frame: camera object of pipeline/live/cam}}

HIDDEN_ROUND_CONTACT = 3            # pictures either side in which no joint is sure
FAR_SIDEWAYS = 100.0                # metres: off the pitch
CLOCK_FIELDS = ("seconds", "spent", "seconds_in_block")


# ---- kicks the motion step has to refuse
def _nobody_at_contact(kick: Json) -> None:
    """The model is sure of no joint in the pictures round contact."""
    for view in kick["views"]:
        for offset, people in view["people"].items():
            if abs(int(offset)) <= HIDDEN_ROUND_CONTACT:
                view["people"][offset] = [dict(person, conf=[0.0] * 17) for person in people]


def _nobody_moves(kick: Json) -> None:
    """Every picture shows the people and the camera of the contact picture."""
    for view in kick["views"]:
        view["people"] = {offset: view["people"]["0"] for offset in view["people"]}
        view["cameras"] = {offset: view["cameras"]["0"] for offset in view["cameras"]}


def _too_few_pictures(kick: Json) -> None:
    """Three pictures a view with somebody in them."""
    for view in kick["views"]:
        view["people"] = {offset: people for offset, people in view["people"].items()
                          if abs(int(offset)) <= 1}


def _off_the_pitch(kick: Json) -> None:
    """All cameras moved alike, and the body at contact not given but worked out."""
    kick["body"] = {}
    for view in kick["views"]:
        for camera in (view["camera"], *view["cameras"].values()):
            camera[1] += FAR_SIDEWAYS


FLAWS: dict[str, Callable[[Json], None]] = {
    function.__name__.strip("_"): function
    for function in (_nobody_at_contact, _nobody_moves, _too_few_pictures, _off_the_pitch)}
# The second way to name left and right too, where the report itself refuses.
CASES = [*(flaw + "/window" for flaw in FLAWS), "nobody_at_contact/view"]


def _flawed_kick(flaw: str) -> Json:
    """De Bruyne's kick with one flaw, and the body at contact it is started from."""
    kick = copy.deepcopy(read_kick("debruyne"))
    kick["body"] = read_events("debruyne")["body"]
    FLAWS[flaw](kick)
    return kick


def _shortened(motion: Json) -> Json:
    """Without clock readings and the cameras of each instant, which other scenarios pin."""
    views = [without(view, "cameras", "frames") for view in motion["views"]]
    return dict(without(motion, *CLOCK_FIELDS), views=views)


@scenario("refusal", *CASES)
def hosted_motion(case: str) -> Json:
    """The hosted motion block refuses; then the ball block and the scene with its answer."""
    flaw, sides = case.split("/")
    kick = _flawed_kick(flaw)
    views, fps = kick["views"], kick["fps"]
    found = source_block("kick3d-motion", "Motion3D")(views, fps, sides, kick["body"])
    ball = source_block("kick3d-ball", "Ball3D")(views, found["motion"], found["body"],
                                                 kick["finds"], fps, [])
    placed = [{name: view[name] for name in ("shot", "contact", "camera")} for view in views]
    scene = source_block("kick3d-combine", "CombineKick")(
        found["motion"], found["body"], ball["ball"], placed, fps)["scene"]
    return {"motion": _shortened(found["motion"]), "verdict": found["verdict"],
            "body": [found["body"][name] for name in ("verdict", "why")],
            "looks": len(found["ball_looks"]), "ball": ball["ball"]["verdict"],
            "why_no_ball": ball["ball"]["why"], "in_scene": scene["quality"]}


@scenario("refusal", *(case for case in CASES if case.startswith("nobody")))
def motion_from_a_film(case: str) -> Json:
    """`build` of pipeline/live/sequence.py refuses, with pictures and models stood in for."""
    flaw, sides = case.split("/")
    kick = _flawed_kick(flaw)
    film = painted_film.FlatFilm(kick["views"], kick["fps"])
    build = live_today.look_up(names.SEQUENCE, "build")
    with stored_models(kick["views"]):
        event = build(film, views_to_follow(kick), kick["body"], PoolThatWorksAtOnce(),
                      motion="ours-c", sides=sides)
    short = _shortened(event)
    # The anchors are pinned elsewhere, and these notes come in the order in which threads finish.
    views = [dict(without(view, "camera"), stopped=sorted(view.get("stopped", [])))
             for view in short["views"]]
    return dict(short, views=views)


@scenario("refusal")
def ball_after_refusals() -> dict[str, Json]:
    """`place` of pipeline/live/ball.py after a refused body or motion, and with no ball in any picture."""
    kick, events = read_kick("pulisic"), read_events("pulisic")
    body = names.look_up(names.BODY3D, "refuse")("no body", [])
    motion = names.look_up(names.SEQUENCE, "refuse")("no motion")
    place = names.look_up(names.BALL, "place")
    empty = painted_film.BallFilm(dict(kick, finds=[], streaks=[])).grab
    nothing = mock.Mock(return_value=[])
    finders = [mock.patch.object(names.look_up(names.BALL, finder), "masks", nothing)
               for finder in ("Sam", "Detector")]
    tries = {"both": (body, motion), "motion": (events["body"], motion),
             "body": (body, events["motion"]), "no_ball": (events["body"], events["motion"])}
    with finders[0], finders[1]:
        return {name: without(place(empty, views_for_ball(kick), *given, kick["fps"]),
                              *CLOCK_FIELDS) for name, given in tries.items()}


# ---- the scripts of pipeline/passer/ when a step of the chain refuses
SHOTS_OF_VIEWS = (0, 8, 6, 9)       # what the scripts call the four views
PASS_FRAMES = {0: 113, 8: 3434, 6: 2625, 9: 4141}
PASS_TIME, FRAME_RATE = -3.3694, 50.0
START, END = -3.3, -2.7             # seconds: the stretch in question
MIDDLE = -3.0
TOUCH = 0.231                       # seconds: the keeper's touch
KNOWN = 0.9                         # confidence of every joint


def _frame(shot: int, seconds: float) -> int:
    """The picture of a view at a time, all views being exactly on the shared clock."""
    return round((seconds - PASS_TIME) * FRAME_RATE) + PASS_FRAMES[shot]


@contextmanager
def _views_on_one_clock() -> Iterator[None]:
    """Inside, no view is late. The lateness is otherwise read from a stored run."""
    names.put_import_folders_first()
    import clocks
    rows = [{"shot": shot, "pass_shift": 0.0} for shot in (0, 2, 3, 9)]
    with mock.patch.object(clocks, "views", mock.Mock(return_value=rows)):
        yield


def _still_man(start: float, end: float) -> tuple[Poses, Cameras, dict[int, Json]]:
    """The contact picture of De Bruyne's four views again and again: his pose from `start` to
    `end`, the cameras long enough for every script, and the scores of the cameras."""
    from_json = names.module(names.CAMERA_TRACK).from_json
    poses: Poses = {}
    cameras: Cameras = {}
    stored: dict[int, Json] = {}
    for shot, view in zip(SHOTS_OF_VIEWS, read_kick("debruyne")["views"]):
        person, camera = view["people"]["0"][0], from_json(camera_from_numbers(view["camera"]))
        pose = (np.array(person["xy"], float), np.full(17, KNOWN), person["score"])
        poses[shot] = {frame: pose for frame in range(_frame(shot, start), _frame(shot, end) + 1)}
        cameras[shot] = dict.fromkeys(range(_frame(shot, -3.5), _frame(shot, 5.0)), camera)
        stored[shot] = {"score": view["score"]}
    return poses, cameras, stored


def _spoil(poses: Poses, instants: int) -> None:
    """Poses the model was surer of, but which are no body: x and y exchanged in one view, that is
    another place in each. The likeliest instants to be tried first."""
    for number, by_frame in enumerate(poses.values()):
        for frame in sorted(by_frame)[8:8 + instants]:
            pixels, confidences, _ = by_frame[frame]
            by_frame[frame] = (pixels[:, ::-1] + 50.0 * number, confidences, 0.99)


@scenario("refusal")
def body_to_start_from() -> Json:
    """others.py looks for a body to start from: the first tries are refused, or every one is."""
    start, body_of = function_of("others")("start"), function_of("others")("body")
    answer: Json = {}
    with _views_on_one_clock():
        for name, instants in (("some_refused", 6), ("all_refused", 99)):
            poses, cameras, _ = _still_man(START, END)
            _spoil(poses, instants)
            when, body = start(poses, cameras, START, END)
            answer[name] = [when, None if body is None else body_of(body["joints"])]
    return answer


def _refused_twice(refusal: Json) -> mock.Mock:
    """In place of `body3d.solve`: refuses two times, then answers as always."""
    solve = names.look_up(names.BODY3D, "solve")
    waiting = [refusal, refusal]

    def answer(views: list[Json]) -> Json:
        """The next refusal, or the real answer."""
        return waiting.pop() if waiting else solve(views)
    return mock.Mock(side_effect=answer)


@scenario("refusal")
def body_to_start_from_after_two_refusals() -> list[Anything]:
    """The same with a made-up refusal at the first two instants, whatever the poses."""
    refusal = names.look_up(names.BODY3D, "refuse")("made up", [])
    start, body_of = function_of("others")("start"), function_of("others")("body")
    poses, cameras, _ = _still_man(START, END)
    solve = _refused_twice(refusal)
    with _views_on_one_clock(), mock.patch.object(names.module(names.BODY3D), "solve", solve):
        when, body = start(poses, cameras, START, END)
    return [when, body_of(body["joints"]), solve.call_count]


@scenario("refusal")
def motion_of_another_man() -> Json:
    """The motion others.py and long.py ask for: too few views, a body that is none, few poses."""
    make, one = function_of("others")("make"), function_of("long")("one")
    whole = read_events("debruyne")["body"]["joints"]
    body_of = function_of("others")("body")
    good, scattered = body_of(whole), body_of(scattered_joints(whole, 9.0))
    poses, cameras, stored = _still_man(START, END)
    one_view = {shot: rows if shot == 0 else {} for shot, rows in poses.items()}
    few = {shot: dict(list(rows.items())[13:16]) for shot, rows in poses.items()}
    when = (START, END, MIDDLE)
    with _views_on_one_clock():
        return {"one_view": make("him", {"him": one_view}, cameras, stored, *when, good),
                "scattered": make("him", {"him": poses}, cameras, stored, *when, scattered),
                "few_poses": without(make("him", {"him": few}, cameras, stored, *when, good),
                                     *CLOCK_FIELDS),
                "one": one("him", *when, {"him": poses}, cameras, scattered, stored)}


@scenario("refusal")
def keeper_not_followed() -> Json:
    """keeper.py when the motion is refused: once without times, once with times but no joints."""
    refusal = names.look_up(names.SEQUENCE, "refuse")("made up")
    late_refusal = dict(refusal, times=[-0.02, 0.0], views=[{"shot": 0, "used": True, "why": None}])
    motions = [dict(refusal, joints=[]), refusal, late_refusal, *[refusal] * 5]
    solve = function_of("keeper")("solve")
    poses, cameras, stored = _still_man(TOUCH - 0.03, TOUCH + 0.03)
    make = mock.Mock(side_effect=motions)
    with _views_on_one_clock(), mock.patch.object(names.module(names.SEQUENCE), "make", make):
        return {"answer": solve(poses, cameras, stored, TOUCH, "made up"),
                "shots": [[view["shot"] for view in call.args[1]] for call in make.call_args_list]}
