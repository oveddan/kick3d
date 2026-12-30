"""Scenarios for the hosted motion and ball blocks (pipeline/workflows_hosted/motion) on stored kicks."""
import types
from collections.abc import Callable
from typing import Any

import numpy as np
import supervision
from numpy.typing import NDArray

import codec
import fixture_files
import names
import painted_film
from block_code import Picture, committed_definition, run_function, source_block
from scenarios import scenario, without
from stored_kicks import KICKS, Json, read_events, read_kick, scattered_joints

Box = list[float]                   # left, top, right, bottom in pixels
Boxes = NDArray[np.float64]         # shape (count, 4), the same

MOTION_FILE = "pipeline/workflows_hosted/motion/kick3d-motion.json"
FURTHER_FILE = "pipeline/workflows_run/hosted/kick3d-motion-further.json"
BALL_FILE = "pipeline/workflows_hosted/motion/kick3d-ball.json"
RIGHT_ANKLE = 16                    # joint number
FAR = 40.0                          # metres: no body reaches this far
KICKER_BOX = [800.0, 300.0, 900.0, 500.0]


def _motion_answer(run: Callable, kick: Json) -> Json:
    """The motion block's answer without its own clock."""
    answer = run(kick["views"], kick["fps"], kick.get("sides", "window"), kick.get("body", {}))
    return dict(answer, motion=without(answer["motion"], "seconds_in_block"))


def _ball_answer(run: Callable, kick: Json, events: Json) -> Json:
    """The ball block's answer for one round of finds and streaks."""
    return run(kick["views"], events["motion"], events["body"], kick["finds"], kick["fps"],
               kick["streaks"])


@scenario("blocks", *KICKS)
def motion(kick_name: str) -> Json:
    """The 3D motion block, built from the sources of today."""
    return _motion_answer(source_block("kick3d-motion", "Motion3D"), read_kick(kick_name))


@scenario("blocks", "vinicius", "seriea_failing")
def motion_as_committed(kick_name: str) -> list[Json | str]:
    """The same from the definition files in git: the plain one and the one the chain asks for."""
    as_from_sources = read_events(kick_name)
    kick = read_kick(kick_name)
    definitions = [committed_definition(file) for file in (MOTION_FILE, FURTHER_FILE)]
    answers = [_motion_answer(run_function(definition, "Motion3D"), kick)
               for definition in definitions]
    # Written once: the recorded answer of `motion` holds the numbers.
    is_same = [not codec.differences(codec.through_text(codec.encode(answer, brief=True)),
                                     as_from_sources) for answer in answers]
    return ["the recorded answer of blocks.motion" if same else answer
            for same, answer in zip(is_same, answers)]


@scenario("blocks", *KICKS)
def ball3d(kick_name: str) -> list[Json]:
    """The 3D ball block without streaks and with every round of them."""
    kick, events = read_kick(kick_name), read_events(kick_name)
    run = source_block("kick3d-ball", "Ball3D")
    rounds = sorted({0, len(kick["streaks"])})
    return [_ball_answer(run, dict(kick, streaks=kick["streaks"][:count]), events)
            for count in rounds]


@scenario("blocks", "vinicius", "pulisic")
def ball3d_as_committed(kick_name: str) -> Json | str:
    """The ball block from the definition file in git."""
    run = run_function(committed_definition(BALL_FILE), "Ball3D")
    answer = _ball_answer(run, read_kick(kick_name), read_events(kick_name))
    # Written once here too: the last recorded answer of `ball3d` had every round of streaks.
    recorded = fixture_files.read("answers", "blocks.ball3d-" + kick_name)[-1]
    is_same = not codec.differences(codec.through_text(codec.encode(answer, brief=True)), recorded)
    return "the recorded answer of blocks.ball3d" if is_same else answer


@scenario("blocks", "debruyne", "seriea_failing")
def likeliest_people(kick_name: str) -> list[Any]:
    """Who of everybody seen at contact could be the kicker, with the rank of each."""
    # A block's helpers can only be reached through the names its run function sees.
    names_in_block = source_block("kick3d-motion", "Motion3D").func.__globals__
    block = types.SimpleNamespace(**names_in_block)
    look, joints = names.find_in(block, names.MOTION_BLOCK, "_look"), names.module(names.JOINTS)
    return [look(joints, view["people"]["0"], view["box"]) for view in read_kick(kick_name)["views"]
            if "0" in view["people"]]


def _kicks_with_a_flaw() -> dict[str, Json]:
    """De Bruyne's kick with something missing or wrong, by name of the flaw."""
    kick, body = read_kick("debruyne"), read_events("debruyne")["body"]
    views = kick["views"]
    few_people = dict(list(views[1]["people"].items())[:3])
    twin = dict(views[1], shot=99, people=few_people)
    few_pictures = dict(views[2], cameras=dict(list(views[2]["cameras"].items())[:5]))
    scattered = dict(body, joints=scattered_joints(body["joints"], 9.0))
    far_ankle = [list(joint) if joint else None for joint in body["joints"]]
    far_ankle[RIGHT_ANKLE][0] += FAR
    return {
        "no_views": dict(kick, views=[]), "one_view": dict(kick, views=views[:1]),
        "same_camera": dict(kick, views=[views[1], twin]),
        "with_twin": dict(kick, views=[*views, twin]),
        "few_pictures": dict(kick, views=[*views[:2], few_pictures]),
        "scattered_body": dict(kick, body=scattered),
        "far_ankle": dict(kick, body=dict(body, joints=far_ankle)),
        "view_by_view": dict(kick, sides="view", body=body)}


@scenario("blocks")
def motion_refusals_and_variants() -> dict[str, list[Json]]:
    """The motion and the ball for each flaw, and with left and right named view by view."""
    run_motion = source_block("kick3d-motion", "Motion3D")
    run_ball = source_block("kick3d-ball", "Ball3D")
    answer = {}
    for flaw, kick in _kicks_with_a_flaw().items():
        events = _motion_answer(run_motion, kick)
        ball = _ball_answer(run_ball, dict(kick, finds=[], streaks=[]), events)
        answer[flaw] = [without(events, "body"), ball]
    return answer


@scenario("blocks", "pulisic", "seriea")
def streaks(kick_name: str) -> Json:
    """Blurred balls looked for in painted pictures along the flight the ball block asks about."""
    kick = read_kick(kick_name)
    asked = _ball_answer(source_block("kick3d-ball", "Ball3D"), dict(kick, streaks=[]),
                         read_events(kick_name))
    film, pictures, looks = painted_film.BallFilm(kick), [], []
    for look in asked["streak_looks"]:
        left, top, right, bottom = look["crop"]
        whole = film.grab([look["frame"]])[look["frame"]]
        pictures.append(Picture(whole[top:bottom, left:right]))
        looks.append(dict(look, corner=[left, top]))
    return source_block("kick3d-ball-streaks", "BallStreaks")(pictures, looks, asked["flight"])


# ---- what the models saw, as numbers
def _pose_answer(shift: float) -> supervision.Detections:
    """An answer of the pose model for one enlarged crop, with one person it is not sure of."""
    joint_names = names.module(names.JOINTS).NAMES
    down = np.linspace(50, 700, 17)
    points = np.stack([np.stack([np.linspace(100, 600, 17) + 40 * person + shift, down], 1)
                       for person in range(2)])
    data = {"keypoints_class_name": np.array([joint_names[::-1]] * 2, dtype=object),
            "keypoints_xy": points,
            "keypoints_confidence": np.tile(np.linspace(0.1, 0.99, 17), (2, 1)),
            "root_parent_dimensions": np.array([[1080, 1920]] * 2)}
    return supervision.Detections(xyxy=np.tile([[0.0, 0.0, 10.0, 10.0]], (2, 1)),
                                  confidence=np.array([0.9, 0.04]), class_id=np.zeros(2, int),
                                  data=data)


@scenario("blocks")
def people_from_turned_crops() -> Any:
    """People seen in the crop turned four ways, one of the answers missing."""
    run = source_block("kick3d-motion-joints", "EverybodySeen")
    return run([_pose_answer(0)], [_pose_answer(5)], [_pose_answer(9)], None, KICKER_BOX)


def _ball_boxes() -> dict[str, Any]:
    """Two boxes of the ball detector, in pixels of a crop at 100, 200."""
    return {"xyxy": np.array([[10.0, 5.0, 30.0, 20.0], [1.0, 1.0, 2.0, 2.0]]),
            "confidence": np.array([0.81234567, 0.5]), "class_id": np.zeros(2, int),
            "data": {"root_parent_coordinates": np.array([[100, 200, 0], [100, 200, 0]])}}


def _ball_masks() -> NDArray[np.bool_]:
    """A mask of two parts for the first box, and an empty one."""
    masks = np.zeros((2, 40, 60), bool)
    masks[0, 5:20, 10:30] = True
    masks[0, 30:35, 40:50] = True
    return masks


@scenario("blocks")
def ball_seen_by_the_models() -> Json:
    """The area to look at, whether to ask SAM 3, and outlines from boxes and from masks."""
    area, ask, outlines = (source_block("kick3d-ball-pictures", kind)
                           for kind in ("GivenArea", "AskSam3", "Outlines"))
    boxes = supervision.Detections(**_ball_boxes())
    masks = supervision.Detections(**_ball_boxes(), mask=_ball_masks())
    nothing, crop = supervision.Detections.empty(), [1, 2, 30, 40]
    asked: list[Boxes] = [ask(found, rule, crop)["area"].xyxy
                          for found in (None, [nothing], [boxes])
                          for rule in ("never", "always", "if nothing")]
    return {"area": area(crop)["area"].xyxy, "asked": asked,
            "outlines": [outlines(found, None) for found in (None, [boxes], [masks], [nothing])]}


# ---- the hosted blocks beside them (pipeline/workflows_run/blocks_hosted.py)
@scenario("hosted")
def find_further_join() -> Json:
    """Finds moved to the whole picture, slow views to look at further out, cuts into shots."""
    find = source_block("kick3d-ball-looks", "Find")
    further = source_block("kick3d-motion-further", "Further")
    join = source_block("kick3d-join-cuts", "JoinCuts")
    outline = [{"ring": [[1.234, 2.0], [3.0, 4.567]], "conf": 0.5}]
    place = {"shot": 1, "frame": 2}
    views = [{"shot": 2, "speed": 0.5, "shift": 0.25}, {"shot": 3, "speed": 0.84, "shift": -1.0},
             {"shot": 4, "speed": 0.85, "shift": 0}, {"shot": 5}]
    cuts = [[40, "cut"], [12, "cut"], [43, "fade"], [90, "cut"]]
    return {"find": [find(outline, sam, [100, 200], place) for sam in (None, [], outline)],
            "further": [further({"views": views}, 59.94), further({}, 25.0)],
            "shots": [join(cuts, 25.0, 120), join([], 50.0, 10)]}


@scenario("hosted", "debruyne", "seriea", "seriea_failing")
def combine(kick_name: str) -> Json:
    """The scene of one kick, whole and with parts missing."""
    kick, events = read_kick(kick_name), read_events(kick_name)
    run_ball = source_block("kick3d-ball", "Ball3D")
    ball = _ball_answer(run_ball, kick, events)["ball"]
    views = [{name: view[name] for name in ("shot", "contact", "camera")} for view in kick["views"]]
    run, nothing = source_block("kick3d-combine", "CombineKick"), {"verdict": "refused",
                                                                  "joints": None}
    fps = kick["fps"]
    return {"whole": run(events["motion"], events["body"], ball, views, fps),
            "only_body": run(nothing, events["body"], dict(ball, track=[]), views, fps),
            "nothing": run(nothing, nothing, {}, [], fps)}
