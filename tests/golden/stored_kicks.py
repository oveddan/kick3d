"""The stored kicks of the fixtures, in the forms the functions under test take them."""
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

import codec
import fixture_files

JointPixels = NDArray[np.float64]       # shape (17, 2), x then y, pixels of the 1920 x 1080 frame
# One kick, view, person or event: decoded JSON.
Json = dict[str, Any]

KICKS = ("bellingham", "debruyne", "pulisic", "ronaldo", "seriea", "vinicius", "yamal",
         "seriea_failing")
KNEES, ANKLES = [13, 14], [15, 16]      # joint numbers, left then right
TOE_CONFIDENCE = (0.9, 0.6)             # of the made-up toes, left and right
BOOT_LENGTH = 0.45                      # of the shin, as seen in the picture
MARGIN_OF_RANGE = 2                     # frames a shot goes on beyond the followed pictures


def read_kick(name: str) -> Json:
    """{views, fps, finds, streaks} of one stored kick."""
    return fixture_files.read("inputs", "kick_" + name)


def read_events(name: str) -> Json:
    """What the ORIGINAL motion block answered for a kick: {motion, body, ball_looks}."""
    return fixture_files.read("answers", "blocks.motion-" + name)


def read_tracks(name: str) -> Json:
    """The Tracks of a kick as they were before their speeds were worked out."""
    return codec.decode(fixture_files.read("inputs", "tracks_" + name))


def camera_from_numbers(numbers: list[float]) -> Json:
    """A stored camera (14 numbers) as the dictionary the solvers use."""
    return {"position": numbers[:3], "rotation": np.reshape(numbers[3:12], (3, 3)),
            "focal": numbers[12], "k1": numbers[13]}


def camera_as_json(numbers: list[float]) -> Json:
    """The same with lists only, as a Workflow passes it on."""
    camera = camera_from_numbers(numbers)
    return dict(camera, rotation=camera["rotation"].tolist())


def toes_beside(xy: ArrayLike) -> JointPixels:
    """Made-up tips of both boots, shape (2, 2): at a right angle to each shin."""
    joints = np.array(xy)
    shin = joints[ANKLES] - joints[KNEES]
    return joints[ANKLES] + np.stack([-shin[:, 1], shin[:, 0]], 1) * BOOT_LENGTH


def views_at_contact(kick: Json) -> list[Json]:
    """What the body step is given: the people in each contact picture, with toes."""
    return [{"shot": view["shot"], "camera": camera_from_numbers(view["camera"]),
             "score": view["score"], "people": [_with_toes(person) for person
                                                in view["people"].get("0", [])]}
            for view in kick["views"]]


def _with_toes(person: Json) -> Json:
    """The person with made-up toes."""
    return dict(person, toes=toes_beside(person["xy"]), toe_conf=np.array(TOE_CONFIDENCE))


def views_to_follow(kick: Json) -> list[Json]:
    """What the motion step is given: contact frame, camera and the range of each shot."""
    return [{"shot": view["shot"], "frame": view["contact"], "score": view["score"],
             "camera": camera_as_json(view["camera"]), "range": _range_of(view)}
            for view in kick["views"]]


def _range_of(view: Json) -> list[int]:
    """First and last frame of the shot, a little beyond its followed pictures."""
    offsets = [int(offset) for offset in view["cameras"]]
    return [view["contact"] + min(offsets) - MARGIN_OF_RANGE,
            view["contact"] + max(offsets) + MARGIN_OF_RANGE]


def views_for_ball(kick: Json) -> list[Json]:
    """What the ball step is given: contact frame and camera of each view."""
    return [{"shot": view["shot"], "frame": view["contact"], "score": view["score"],
             "camera": camera_from_numbers(view["camera"])} for view in kick["views"]]


def scattered_joints(joints: list, metres_apart: float) -> list:
    """A body whose every joint lies further out than the one before."""
    return [None if joint is None else [joint[0] + metres_apart * number, *joint[1:]]
            for number, joint in enumerate(joints)]
