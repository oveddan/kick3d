"""Scenarios for pipeline/live/body3d.py: the one 3D body at contact, and what is wrong with a body."""
import functools
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

import names
from scenarios import scenario
from stored_kicks import Json, read_events, read_kick, views_at_contact

Points3D = NDArray[np.float64]      # shape (17, 3), metres in the pitch frame, NaN where missing
# Whatever a function under test returns.
Anything = Any

LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, RIGHT_ANKLE = 11, 13, 15, 16       # joint numbers
LEFT_WRIST, SHOULDERS = 9, [5, 6]
PLACE_ON_PITCH = np.array([20.0, 5.0, 1.0])     # metres

body3d: Callable[[str], Anything] = functools.partial(names.look_up, names.BODY3D)


@scenario("body3d", "debruyne", "vinicius", "pulisic", "seriea_failing")
def solve_in_every_way(kick: str) -> dict[str, Json]:
    """`solve` with the three ways of naming left and right, and with views left out."""
    views, solve = views_at_contact(read_kick(kick)), body3d("solve")
    empty = dict(views[0], people=[])
    mirrored = dict(views[0]["people"][0], xy=np.array(views[0]["people"][0]["xy"])[:, ::-1])
    answers = {naming: solve(views, naming) for naming in ("search", "old", "given")}
    return dict(answers, two_views=solve(views[:2]), one_view=solve(views[:1]),
                nobody=solve([empty, empty]), one_with_people=solve([empty, views[1]]),
                strangers=solve([dict(views[0], people=[mirrored]), views[1]]))


@scenario("body3d", "debruyne", "seriea_failing")
def view_of_one_camera(kick: str) -> list[Json]:
    """Lines of sight, rough places on the grass and pixels, for each camera of a kick."""
    answers = []
    for given in views_at_contact(read_kick(kick)):
        view = body3d("View")(given)
        of_view = {name: getattr(view, attribute)
                   for name, attribute in names.VIEW_ATTRIBUTES.items()}
        of_view["scale"](PLACE_ON_PITCH)
        joints = np.array(given["people"][0]["xy"])
        answers.append({
            "tall": of_view["tall"], "rays": of_view["rays"], "spot": of_view["spot"],
            "ray": of_view["ray"](joints[LEFT_ANKLE]), "ground": of_view["ground"](joints, 0.5),
            "pixels": of_view["px"](_stored_body()),
            "pixels_a_metre": getattr(view, names.VIEW_ATTRIBUTES["ppm"])})
    return answers


def _changed(whole: Points3D, change: Callable[[Points3D], None]) -> Points3D:
    """A copy of the body with something changed."""
    joints = whole.copy()
    change(joints)
    return joints


def _far_ankle(joints: Points3D) -> None:
    """The right ankle 40 m away."""
    joints[RIGHT_ANKLE] += [40.0, 0.0, 0.0]


def _no_hip(joints: Points3D) -> None:
    """The left hip missing and the left wrist 9 m away."""
    joints[LEFT_HIP] = np.nan
    joints[LEFT_WRIST] += [0.0, 9.0, 0.0]


def _scattered(joints: Points3D) -> None:
    """Every joint 3 m further out than the one before."""
    joints += np.arange(17)[:, None] * [3.0, 0.0, 0.0]


def _folded(joints: Points3D) -> None:
    """The left ankle at the left hip."""
    joints[LEFT_ANKLE] = joints[LEFT_HIP] + [0.02, 0.0, 0.0]


def _legs_together(joints: Points3D) -> None:
    """The right leg lying on the left one."""
    joints[[LEFT_KNEE + 1, RIGHT_ANKLE]] = joints[[LEFT_KNEE, LEFT_ANKLE]] + 0.01


def _turned(joints: Points3D) -> None:
    """Left and right shoulder exchanged."""
    joints[SHOULDERS] = joints[SHOULDERS[::-1]]


def _emptied(joints: Points3D) -> None:
    """No joint at all."""
    joints[:] = np.nan


FLAWS = {function.__name__.strip("_"): function for function in
         (_far_ankle, _no_hip, _scattered, _folded, _legs_together, _turned, _emptied)}


def _stored_body() -> Points3D:
    """The Serie A kicker at contact, all 17 joints."""
    return np.array(read_events("seriea")["body"]["joints"], float)


@scenario("body3d")
def bodies_with_odd_joints() -> dict[str, Json]:
    """What each check says about a good body and about bodies with one flaw."""
    whole, answer = _stored_body(), {}
    bodies = {"whole": whole, **{name: _changed(whole, flaw) for name, flaw in FLAWS.items()}}
    for name, joints in bodies.items():
        listed = [None if np.isnan(joint[0]) else joint for joint in joints]
        on_joints = {check: body3d(check)(joints) for check in ("far_off", "own", "nobody_left")}
        on_list = {check: body3d(check)(listed) for check in ("faults", "twist", "doubled")}
        answer[name] = {**on_joints, **on_list, "left_out": body3d("left_out")({"joints": listed})}
    return answer


@scenario("body3d")
def feet_and_refusals() -> Json:
    """Feet of right and wrong length, their direction, uneven limbs, and a refusal."""
    ankle = _stored_body()[LEFT_ANKLE]
    below_grass = [0.1, 0.1, -ankle[2] - 0.15]
    shifts = ([0.2, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.1, -0.05], [0.4, 0.0, 0.0], below_grass)
    tips = [ankle + shift for shift in shifts]
    lengths = ((0.4, 0.31), (0.4, 0.29), (None, 0.3), (0.0, 0.3))
    return {"fits": [body3d("fits")(tip, ankle) for tip in tips],
            "direction": [body3d("direction")(ankle, tip) for tip in tips],
            "uneven": [body3d("uneven")(*pair) for pair in lengths],
            "no_body": [body3d("left_out")(None), body3d("left_out")({"joints": None})],
            "refuse": body3d("refuse")("a reason", [{"shot": 1}], more=2)}
