"""What pipeline/live/ball.py and pipeline/live/sequence.py make of a number that is missing (NaN).

Every comparison with NaN is false, so `not a > b` and `a <= b` part ways there, and `min`, `max`
and `argmax` depend on where the NaN stands. The inputs are recorded calls and stored kicks with one
number taken out. Long answers are kept as a checksum."""
import functools
import hashlib
import json
from collections.abc import Callable
from typing import Any
from unittest import mock

import numpy as np

import codec
import fixture_files
import live_today
import names
import painted_film
from ball_scenarios import CLOCK_FIELDS, painted_ball_finders
from scenarios import scenario, without
from sequence_scenarios import comparable, instants
from stand_ins import PoolThatWorksAtOnce
from stored_kicks import Json, read_events, read_kick, views_for_ball, views_to_follow
from stored_models import stored_models

# Objects of the code under test, or whatever its functions return.
Anything = Any
Candidate = Json                    # one outline that could be the ball
Look = Json                         # one picture and its candidates

NAN = float("nan")
NUMBERS_OF_CANDIDATE = ("xy", "ray", "conf")
LEFT_WRIST, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE = 9, 14, 15, 16      # joint numbers
LYING_AT = (900.0, 700.0)           # pixels
FAR_AWAY = 50.0                     # metres
IN_FLIGHT = [7.81, 0.7, 1.64]       # where the ball of the recorded call is after 0.1 s

ball: Callable[[str], Anything] = functools.partial(names.look_up, names.BALL)
sequence: Callable[[str], Anything] = functools.partial(live_today.look_up, names.SEQUENCE)


def _checksum(value: Anything) -> str:
    """Stands for a long answer: equal only if every number is equal to the last bit."""
    written = json.dumps(codec.encode(value, brief=True), sort_keys=True)
    return hashlib.sha1(written.encode()).hexdigest()


def _call(pinned: str, number: int = 0) -> list[Anything]:
    """The arguments of a recorded call, fresh each time."""
    return codec.decode(fixture_files.read("calls", pinned)[number]["arguments"])


def _with_nan(numbers: Anything, *place: int) -> Anything:
    """A copy of an array, or a number, with NaN at `place` (everywhere without one)."""
    changed = np.array(numbers, float)
    changed[place or ...] = NAN
    return changed if changed.ndim else NAN


# ---- the ball
def _twin_without(candidate: Candidate, field: str) -> Candidate:
    """The same candidate a second time, one of its numbers missing."""
    return dict(candidate, **{field: _with_nan(candidate[field])}, twin=True)


def _looks_with_twins(field: str, place: str) -> tuple[list[Look], list[Anything]]:
    """Recorded pictures and feet, each candidate with a flawed twin before or after it."""
    looks, feet = _call("ball.at_contact")
    for look in looks:
        if place == "first_in_one_view" and look["shot"] != looks[0]["shot"]:
            continue
        twins = [_twin_without(one, field) for one in look["found"]]
        look["found"] = look["found"] + twins if place == "last" else twins + look["found"]
    return looks, feet


def _add_lying_thing(looks: list[Look]) -> None:
    """Something in the first view that stays in one direction while the camera turns."""
    model, here = looks[0]["found"][-1], [k for k in looks if k["shot"] == looks[0]["shot"]]
    direction = looks[0]["view"].ray(np.array(LYING_AT))
    for look in here:
        pixel = look["view"].px(look["view"].pos + FAR_AWAY * direction)
        look["found"].append(dict(model, xy=pixel, ray=direction, look=look, still=False))


def _which(candidates: list[Candidate]) -> list[list[Anything]]:
    """Which candidates were taken: shot, instant, and whether it is the flawed twin."""
    return [[one["look"]["shot"], one["look"]["n"], "twin" in one] for one in candidates]


def _marks(looks: list[Look]) -> str:
    """One letter a candidate: s for one marked as lying still."""
    return "".join("s" if one["still"] else "-" for look in looks for one in look["found"])


def _motion_at(places: list[list[float]]) -> Json:
    """Just enough of a motion for `mark_boots`: both ankles at these places at two instants."""
    return {"names": ["left_ankle", "right_ankle"], "times": [0.0, 0.1],
            "joints": [places, places]}


TWINS = ["%s/%s" % (field, place) for field in NUMBERS_OF_CANDIDATE
         for place in ("first", "last", "first_in_one_view")]


@scenario("missing_number", *TWINS)
def ball_beside_a_flawed_twin(case: str) -> Json:
    """The steps of the ball that choose among candidates, when some lack a number."""
    looks, feet = _looks_with_twins(*case.split("/"))
    point, used = ball("at_contact")(looks, feet)
    start, velocity, chosen = ball("flight")(looks, feet[0])
    looks_again, _ = _looks_with_twins(*case.split("/"))
    _add_lying_thing(looks_again)
    ball("mark_still")(looks_again)
    still = _marks(looks_again)
    ball("mark_boots")(looks_again, _motion_at([IN_FLIGHT, [NAN, *IN_FLIGHT[1:]]]))
    return {"at_contact": [point, _which(used)], "still": still, "boots": _marks(looks_again),
            "flight": [start, velocity, _which(chosen)],
            "solve": _solved(*_looks_with_twins(*case.split("/")))}


def _solved(looks: list[Look], feet: list[Anything]) -> Json:
    """The ball's event from these candidates, shortened. The pictures are plain black."""
    black = np.zeros((1080, 1920), np.uint8)
    for look in looks:
        look["grey"] = black
    views = _call("ball.looks")[0]
    event = ball("solve")(looks, views, "right_ankle", feet, None)
    return {"verdict": event["verdict"], "why": event["why"], "event": _checksum(event)}


@scenario("missing_number")
def ball_numbers() -> Json:
    """Single functions of the ball, one number of each call missing."""
    foot = _call("ball.window")[1]
    late, unplaced = _call("ball.window"), _call("ball.window")
    late[0]["t"] = NAN
    views, motion, frame_rate = _call("ball.looks")
    motion["views"][0]["speed"] = NAN
    found = _call("ball.together")[0]
    launch = {"give_ms": 1.0, "speed_ms": 25.0}
    return {"window": [ball("window")(*late),
                       ball("window")(unplaced[0], _with_nan(foot, 0), unplaced[2])],
            "looks": [[one["shot"], one["frame"], one["t"], one["n"]]
                      for one in ball("looks")(views, motion, frame_rate)],
            "together": [_together_without(found, field) for field in NUMBERS_OF_CANDIDATE],
            "foot": _solved(_call("ball.at_contact")[0], [_with_nan(foot, 2)]),
            "off": ball("off")(_twin_without(found[0], "xy"), foot),
            "speed_use": [ball("speed_use")("good", {"n_views": views_there}, one, {})
                          for views_there, one in ((4, dict(launch, give_ms=NAN)), (NAN, launch),
                                                   (4, dict(launch, speed_ms=NAN)))]}


def _together_without(found: list[Candidate], field: str) -> list[Anything]:
    """`together` when the first candidate lacks a number."""
    point, used = ball("together")([_twin_without(found[0], field), *found[1:]])
    return [point, _which(used)]


@scenario("missing_number")
def ball_ankles() -> Json:
    """Whose ankles are used: as recorded, and with a number of the kicking ankle missing."""
    answer: Json = {}
    for name, place in (("as_recorded", None), ("no_x", 0), ("no_height", 2)):
        body, motion = _call("ball.feet_of")
        at_contact = int(np.argmin(np.abs(motion["times"])))
        for event, joints in ((body, body["joints"]), (motion, motion["joints"][at_contact])):
            if place is not None:
                joints[event["names"].index(motion["kicking_foot"])][place] = NAN
        answer[name] = [ball("feet_of")(body, motion), ball("ankles_left_out")(body, motion),
                        ball("feet_of")(body, None)]
    return answer


@scenario("missing_number", "none", "empty")
def ball_without_a_contact_row(row: str) -> Json:
    """`place` when the motion has no joints at the instant of contact: None, or an empty list;
    once with a kicking foot to look up in that row, once without."""
    kick, events = read_kick("pulisic"), read_events("pulisic")
    motion = events["motion"]
    motion["joints"][int(np.argmin(np.abs(motion["times"])))] = None if row == "none" else []
    grab, answer = painted_film.BallFilm(kick).grab, {}
    for name, given in (("foot", motion), ("no_foot", dict(motion, kicking_foot=None))):
        with painted_ball_finders():
            event = ball("place")(grab, views_for_ball(kick), events["body"], given, kick["fps"])
        # Of a failure only that it was one: the rest is Python's own wording.
        event["why"] = [reason.split(":")[0] for reason in event["why"]]
        shown = {key: event[key] for key in ("verdict", "why", "contact", "joints_left_out")}
        answer[name] = dict(shown, event=_checksum(without(event, *CLOCK_FIELDS)))
    return dict(answer, left_out=ball("ankles_left_out")(events["body"], motion))


# ---- the motion, function by function
def _rows_without(pinned: str, position: int) -> list[tuple[str, list[Anything]]]:
    """A recorded call again and again. Its argument at `position` is the list of the views at one
    instant: (number, camera, pixels, lines of sight, weights). In turn each kind of number is
    missing for one joint of the first or the last view."""
    tries = []
    for view in (0, -1):
        for part, kind in ((2, "pixels"), (3, "line"), (4, "weight")):
            for joint in (LEFT_ANKLE, RIGHT_ANKLE, 5, 6):
                arguments = _call(pinned)
                row = list(arguments[position][view])
                row[part] = _with_nan(row[part], joint)
                arguments[position][view] = tuple(row)
                tries.append(("%s of joint %d, view %d" % (kind, joint, view), arguments))
    return tries


@scenario("missing_number")
def motion_candidates() -> Json:
    """The points where two views' joints could be one, in their order."""
    return {name: _checksum(sequence("candidates")(*arguments))
            for name, arguments in _rows_without("sequence.candidates", 0)}


@scenario("missing_number")
def motion_settled_points() -> Json:
    """The two points of a pair moved to where the lines of sight meet."""
    answer = {}
    for name, arguments in _rows_without("sequence.settle", 2):
        sequence("settle")(*arguments)
        answer[name] = _checksum(arguments[:2])
    return answer


# Which number of a moving leg is missing: (joints or toes, instant, joint or side, axis).
STRUCK_PLACES = [(None, 0, 0, 0), ("toes", 2, 1, 0), ("toes", 2, 1, 2), ("toes", 0, 1, 1),
                 ("joints", 2, RIGHT_ANKLE, 1), ("joints", 0, RIGHT_ANKLE, 2),
                 ("joints", 2, RIGHT_KNEE, 0), ("joints", 2, RIGHT_KNEE, 2)]


def _struck_without(part: str | None, *place: int) -> Json | None:
    """`struck` for a right leg that swings forwards, one number of it missing."""
    times = np.array([-0.04, -0.02, 0.0, 0.02])
    joints, toes = np.zeros((4, 17, 3)), np.zeros((4, 2, 3))
    ahead = times[:, None] * [15.0, 3.0, 1.0]
    joints[:, RIGHT_KNEE], joints[:, RIGHT_ANKLE] = ahead + [0.1, 0.0, 0.7], ahead + [0, 0, 0.3]
    toes[:, 1] = ahead + [0.2, 0.05, 0.2]
    if part:
        {"joints": joints, "toes": toes}[part][place] = NAN
    return sequence("struck")(joints, toes, times, RIGHT_ANKLE)


@scenario("missing_number")
def motion_numbers() -> Json:
    """Single functions of the motion, one number of each call missing."""
    pixels, confidences = _call("sequence.around")[:2]
    joints, guess, size = _call("sequence.differ")
    rows = _call("sequence.smooth")[0]
    middle = len(rows) // 2
    steady = {offset: 5.0 + offset % 3 for offset in range(-10, 9)}
    return {
        "around": [sequence("around")(_with_nan(pixels, 0, 0), confidences),
                   sequence("around")(pixels, _with_nan(confidences, 0)),
                   sequence("around")(pixels, _with_nan(confidences))],
        "differ": [sequence("differ")(_with_nan(joints, joint, 0), guess, size)
                   for joint in (0, 5, LEFT_ANKLE)],
        "smooth": [_checksum(sequence("smooth")(_with_nan(rows, middle, joint, axis)))
                   for joint in (0, LEFT_ANKLE) for axis in (0, 1)],
        "struck": [_struck_without(*place) for place in STRUCK_PLACES],
        "clock": [sequence("clock")({**steady, offset: NAN}) for offset in (-3, 0, 4)]}


@scenario("missing_number")
def person_to_follow() -> list[Anything]:
    """The kicker followed when a person near him lacks a number."""
    joints = np.array(read_kick("vinicius")["views"][0]["people"]["0"][0]["xy"])
    good = {"xy": joints, "conf": np.full(17, 0.9), "score": 0.8, "turn": 0}
    flawed = [dict(good, turn=90, xy=_with_nan(joints, LEFT_WRIST, 0)),
              dict(good, turn=90, score=NAN), dict(good, turn=90, conf=_with_nan(good["conf"], 5))]
    answers = []
    for person in flawed:
        for people in ([person, good], [good, person], [person]):
            pictures = {0: [good], 1: people, 2: [good], 3: people}
            turns: dict[int, int] = {}
            chosen: list[Anything] = []
            box = sequence("around")(joints, good["conf"])
            _, why = sequence("follow")(pictures, list(pictures), box, None,
                                        lambda found, _: {"people": found}, turns, chosen)
            answers.append([why, turns, chosen])
    return answers


# ---- the motion, stage by stage
FLAWS = ("pixel", "confidence", "camera")


def _tracks_without(kick: str, flaw: str) -> Json:
    """A kick's Tracks, a number of the last view missing in its middle picture."""
    written = fixture_files.read("inputs", "tracks_" + kick)
    track = written["tracks"][-1]["$track"]
    picture = len(track["k"]) // 2
    if flaw == "camera":
        track["cam"][picture]["$view"]["camera"][0]["values"][0] = NAN
    elif flaw == "pixel":
        track["xy"]["values"][(picture * 17 + LEFT_WRIST) * 2] = NAN
    else:
        track["conf"]["values"][picture * 17 + LEFT_WRIST] = NAN
    return codec.decode(written)


@scenario("missing_number", *["%s/%s" % (kick, flaw) for kick in ("vinicius", "debruyne")
                              for flaw in FLAWS])
def motion_stages(case: str) -> Json:
    """Speeds, 3D joints, names, toes and event of a kick whose last view lacks a number."""
    given = _tracks_without(*case.split("/"))
    tracks, fps, where = given["tracks"], given["fps"], given["where"]
    times = instants(fps)
    speeds, facts = sequence("speeds")(tracks, fps, where)
    found, used, have, miss, trust = sequence("bodies")(tracks, speeds, times, fps, where)
    joints, order, says = sequence("name")(tracks, speeds, times, fps, found)
    tips = sequence("toes")(tracks, speeds, times, fps, where, joints, trust)
    event = sequence("report")(tracks, speeds, facts, times, fps, joints, used[:, order], have,
                               miss, trust, says, given["contact_joints"], tips)
    return {"speeds": speeds, "facts": facts, "trust": trust, "says": says,
            "joints": _checksum([found, used, have, miss]), "toes": _checksum(tips),
            "limb_speed": sequence("limb_speed")(tracks, speeds, fps),
            "verdict": [event["verdict"], event["why"]], "event": _checksum(event)}


# ---- the view that fits the others worst
def _miss_replaced(answer: tuple, view: int, miss: float) -> tuple:
    """The answer of `bodies` with another miss, in metres, for every joint of one view."""
    misses = [[miss] * len(row) if number == view else row for number, row in enumerate(answer[3])]
    changed = (*answer[:3], misses, *answer[4:])
    return type(answer)(*changed) if hasattr(answer, "_fields") else changed


@scenario("missing_number", "nan", "too_far_off")
def worst_view(case: str) -> Json:
    """`build` when the second view has a middle miss of NaN, by which it is kept, and when it has
    one of 9 m, by which it is dropped."""
    kick, body = read_kick("debruyne"), read_events("debruyne")["body"]
    bodies, miss = sequence("bodies"), NAN if case == "nan" else 9.0
    numbers_of_views = []

    def bodies_with_a_bad_view(tracks: list[Anything], *others: Anything) -> tuple:
        """In place of `bodies`: the real answer, spoilt while no view is dropped."""
        numbers_of_views.append(len(tracks))
        answer = bodies(tracks, *others)
        return _miss_replaced(answer, 1, miss) if len(tracks) == numbers_of_views[0] else answer
    film = painted_film.FlatFilm(kick["views"], kick["fps"])
    module = names.module(names.SEQUENCE)
    with stored_models(kick["views"]), mock.patch.object(module, "bodies", bodies_with_a_bad_view):
        event = sequence("build")(film, views_to_follow(kick), body, PoolThatWorksAtOnce(),
                                  motion="ours-c", sides="window")
    return {"verdict": event["verdict"], "calls": numbers_of_views,
            "event": _checksum(comparable(event)),
            "views": [[view["shot"], view["used"], view["why"]] for view in event["views"]]}
