"""Scenarios for the maths of the analysis scripts in pipeline/passer/ and of pipeline/workflows_run/blocks_track.py.

Inputs are the stored numbers of one Serie A goal, and people made up round four stored cameras."""
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

import fixture_files
import names
import passer_today
from block_code import committed_definition, source_block
from scenarios import scenario

Point3D = NDArray[np.float64]       # shape (3,), metres in the pitch frame
Points3D = NDArray[np.float64]      # shape (count, 3), metres in the pitch frame
# Whatever a function under test takes or returns: this file only passes it on.
Anything = Any

KEEPER_TOUCH = 0.2243               # seconds after the shot, as in pipeline/passer/resync.py
CAMERA_PLACES = {                   # metres: roughly the places of the four stored cameras
    0: np.array([52.26, -69.67, 14.97]), 6: np.array([-48.12, 1.98, 32.9]),
    8: np.array([17.64, -70.25, 15.22]), 9: np.array([87.12, -67.96, 14.78])}
SCAN_STEP = 8                       # every eighth row of the scan is kept, to save space
TOUCH_SETTINGS = {"usual": (0.12, 3.5, 0.5), "short": (0.08, 2.5, 0.15), "long": (0.2, 5.0, 0.8)}


def function_of(file_name: str) -> Callable[[str], Callable]:
    """A look-up for the functions of one file: `function_of("touches")("side")`."""
    def look_up(name: str) -> Callable:
        """The function that had this name in the original file."""
        adapter = passer_today.adapted(file_name, name) if _is_refactored() else None
        return adapter or names.look_up("pipeline/passer/%s.py" % file_name, name)
    return look_up


def _is_refactored() -> bool:
    """Whether the source tree has the refactored scripts, which import this shared file."""
    if not (names.SOURCE / "pipeline/passer/views.py").is_file():
        return False
    names.put_import_folders_first()
    return True


def _ball_arrays(ball: list[dict]) -> tuple[NDArray[np.float64], Points3D]:
    """Times (seconds) and places of a stored ball track."""
    return np.array([one["t"] for one in ball]), np.array([one["xyz"] for one in ball])


# ---- the touch rule
@scenario("passer", *TOUCH_SETTINGS)
def touches_of_the_scene(settings: str) -> dict[str, Anything]:
    """Every step of the rule on the whole ball track, with three sets of thresholds."""
    touches = function_of("touches")
    window, change, reach = TOUCH_SETTINGS[settings]
    scene = fixture_files.read("inputs", "passer_scene")
    times, places = _ball_arrays(scene["ball"])
    rows = touches("scan")(times, places, window)
    strongest = touches("pick")(rows, window, change)
    found = touches("find")(scene, window, change, reach)
    return {"scan": rows[::SCAN_STEP], "picked": [row["t"] for row in strongest], "found": found,
            "bounces": [touches("is_bounce")(row, places[row["i"]][2]) for row in strongest],
            "compared": touches("compare")(found, scene)}


@scenario("passer")
def touch_details() -> dict[str, Anything]:
    """The first point of the track, one free flight, the error of the method, and ankles."""
    touches, scene = function_of("touches"), fixture_files.read("inputs", "passer_scene")
    times, places = _ball_arrays(scene["ball"])
    few = slice(20, 27)
    moments = (-9.0, -3.3694, 0.0, 0.013, 99.0)
    return {"start": touches("start")(scene),
            "side": touches("side")(times[few], places[few], float(times[23])),
            "noise": [touches("noise")(step, window) for step in (0.02, 0.04)
                      for window in (0.08, 0.12)],
            "ankles": [[touches("ankles")(player, scene["joint_names"], at, places[30])
                        for at in moments] for player in scene["players"]]}


# ---- clocks from kinks
def _kinks() -> dict[str, dict[int, dict]]:
    """The stored kinks with shot numbers as numbers again."""
    stored = fixture_files.read("inputs", "passer_kinks")
    return {event: {int(shot): row for shot, row in rows.items()} for event, rows in stored.items()}


def _ball_near_the_touch() -> dict[float, Point3D]:
    """{seconds after the shot: place} from the shot to half a second later."""
    ball = fixture_files.read("inputs", "passer_goal_ball")["ball"]
    return {one["t"]: np.array(one["xyz"]) for one in ball if 0 <= one["t"] <= 0.5}


def _bent_track() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Frame numbers, and pixels (count, 2) of a made-up track with a kink at frame 105.7."""
    frames = np.arange(100.0, 112.0)
    bend = np.where(frames < 105.7, 3.0 * (frames - 105.7), -4.0 * (frames - 105.7))
    wobble = 0.3 * np.sin(frames * 7)
    return frames, np.stack([500 + bend + wobble, 300 + 0.5 * bend - wobble], 1)


@scenario("passer")
def clocks_of_the_views() -> dict[str, Anything]:
    """Kink fits on a made-up bent track, clock offsets, and the flights round a touch."""
    resync = function_of("resync")
    frames, track = _bent_track()
    points = _ball_near_the_touch()
    path_at, curves = resync("sides")(points, KEEPER_TOUCH)
    kinks = _kinks()
    misfits, _, cost, _ = resync("broken")(frames, track, 105.5)
    return {"broken": [misfits, cost],
            "kink": resync("kink")(frames, track, 105.0),
            "offsets": resync("offsets")(kinks)[0],
            "offsets_of_two": resync("offsets")(kinks, ("shot", "bounce"))[0],
            "curves": curves, "path": [path_at(time) for time in (0.1, 0.22, 0.23, 0.4)],
            "flight": resync("flight_check")(points)[:3],
            "meeting": resync("meeting")(points, KEEPER_TOUCH),
            "shared_time": [resync("shared_time")(shot, 3000) for shot in (0, 8, 6, 9)]}


# ---- the ball met from lines of sight
def _sightings() -> dict[int, dict[int, dict]]:
    """Stored lines of sight in the form the scripts use: whole-number keys, arrays."""
    stored = fixture_files.read("inputs", "passer_sightings")
    return {int(instant): {int(shot): _with_arrays(row) for shot, row in rows.items()}
            for instant, rows in stored.items()}


def _with_arrays(row: dict) -> dict:
    """One view's look with places and directions as arrays."""
    found = [{name: np.array(value) for name, value in one.items()} for one in row["found"]]
    return dict(row, found=found)


@scenario("passer")
def ball_after_the_shot() -> dict[str, Anything]:
    """The whole of goal_ball.py's calculation: points, clock shifts, flight and facts."""
    goal_ball, seen = function_of("goal_ball"), _sightings()
    points, shifts, misses, flight = goal_ball("solve")(seen)
    without_a_view = goal_ball("solve")(seen, 6, shifts)[0]
    velocity_at = goal_ball("mover")(points)
    return {"points": {instant: [place, {shot: miss for shot, (_, miss) in used.items()}, unsure]
                       for instant, (place, used, unsure) in points.items()},
            "shifts": shifts, "misses": misses, "flight": flight,
            "facts": goal_ball("facts")(points),
            "facts_without_a_view": goal_ball("facts")(without_a_view),
            "velocity": [velocity_at(time) for time in (-0.5, 0.05, 0.23, 0.9, 2.0)]}


@scenario("passer")
def lines_that_meet() -> dict[str, Anything]:
    """The nearest point of lines of sight, in the scripts that each have their own copy."""
    target = np.array([12.0, 7.0, 0.3])
    lines = [_line_to(target + 0.02 * number, place)
             for number, place in enumerate(CAMERA_PLACES.values())]
    goal_look, ball3d, fill = (function_of(name) for name in ("goal_look", "ball3d", "long_fill"))
    seen = {shot: [_line_as_row(target + shift, place) for shift in (0.0, 0.5)]
            for shot, place in CAMERA_PLACES.items()}
    agree = goal_look("agree")
    return {"meet": [look_up("meet")(lines) for look_up in (goal_look, ball3d, fill)],
            "off": [look_up("off")(target, lines[3]) for look_up in (goal_look, ball3d)],
            "place": [fill("place")(lines[:count]) for count in (1, 2, 4)],
            "agree": agree(seen, target, 0.4, 0.12), "none_near": agree(seen, target + 9, 1, 0.12),
            "carried": agree(seen, target, 2.0, 0.6, lambda shot: np.array([0.01, 0, 0]) * shot),
            "flight": function_of("flight")("path")([1, 2, 3, 9, -4, 5, 0.007, 0.1, 0, 0],
                                                    np.array([0.0, 0.4, 1.0]))}


def _line_to(point: Point3D, camera_place: Point3D) -> tuple[Point3D, Point3D]:
    """The line of sight from a camera to a point: (from, unit direction)."""
    direction = point - camera_place
    return camera_place, direction / np.linalg.norm(direction)


def _line_as_row(point: Point3D, camera_place: Point3D) -> dict[str, Point3D]:
    """The same as a sighting, the way goal_look.py keeps it."""
    start, direction = _line_to(point, camera_place)
    return {"pos": start, "ray": direction}


# ---- people
def _two_people() -> list[Points3D]:
    """Joints of the stored scorer body, and a second man made by moving it."""
    joints = fixture_files.read("inputs", "passer_bodies")["scorer"]["whole"]["joints"]
    whole = next(body for body in joints if all(joint is not None for joint in body))
    first = np.array(whole)
    return [first, first + [1.7, 0.6, 0.0]]


def _seen_from(place: Point3D, people: list[Points3D], turned: bool) -> list[dict]:
    """The people as back_touch.py and others_follow.py keep what one view saw."""
    rows = []
    for person in people:
        joints = person[[*range(15), 16, 15]] if turned else person     # ankles exchanged
        rays = joints - place
        rays = rays / np.linalg.norm(rays, axis=1)[:, None]
        hips = rays[[11, 12]].mean(0)
        rows.append({"pos": place, "rays": rays, "hip": hips / np.linalg.norm(hips),
                     "foot": person[16, :2] + 0.001 * place[:2]})
    return rows


@scenario("passer")
def people_across_views() -> dict[str, Anything]:
    """The same man found in several views, his ankles, and spots linked over time."""
    people = _two_people()
    seen = {shot: _seen_from(place, people if shot != 9 else people[:1], turned=shot == 8)
            for shot, place in CAMERA_PLACES.items()}
    back_touch, follow = function_of("back_touch"), function_of("others_follow")
    matched, alone = back_touch("together")(seen)
    ankles = [back_touch("ankles")(seen, who) for _, _, who in matched]
    spots, used = follow("together")(seen)
    rows = [{"t": round(0.2 * step, 1), "hips": spot[0] + [0.1 * step, 0, 0]}
            for step in range(4) for spot in spots if step != 2 or spot is spots[0]]
    scene = fixture_files.read("inputs", "passer_scene")
    hips = np.array([12.0, 7.0, 0.9])
    return {"matched": matched, "alone": alone, "ankles": ankles, "spots": spots, "used": used,
            "linked": follow("link")(rows),
            "known": [follow("known")(scene, time) for time in (-3.0, 0.0, 0.3)],
            "chosen": [back_touch("chosen")(scene, time, hips) for time in (-3.0, 0.0, 9.0)]}


@scenario("passer")
def keeper_and_players() -> dict[str, Anything]:
    """What the ball met on the keeper, distances to limbs, and the players of the scene."""
    keeper, others = function_of("keeper"), function_of("others")
    stored = fixture_files.read("inputs", "passer_bodies")
    ball = fixture_files.read("inputs", "passer_goal_ball")["ball"]
    start, end = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.3, 1.0])
    offsets = ([0.1, 0.1, 1.0], [0.1, -0.4, 1.0], [0.0, 0.9, 1.2])
    times = np.array(stored["keeper"]["times"])
    joints = [others("body")(body) for body in stored["keeper"]["joints"]]
    return {"met": keeper("met")({"whole": stored["keeper"]}, ball, KEEPER_TOUCH),
            "to_limb": [keeper("to_limb")(np.array(offset), start, end) for offset in offsets],
            "body": keeper("body")([None, [1, 2, 3.5]]),
            "near": [others("near")((times, joints), time) for time in (0.2, 0.231, 5.0)],
            "near_nobody": others("near")((np.array([]), []), 0.2),
            "players": [function_of("long_scene")("player")(who, stored)
                        for who in ("passer", "scorer")]}


@scenario("passer")
def body_against_a_picture() -> list[Anything]:
    """How well a body fits the joints seen in one view, with names exchanged and joints lost."""
    kick = fixture_files.read("inputs", "kick_debruyne")
    body = fixture_files.read("answers", "blocks.motion-debruyne")["body"]["joints"]
    whole = np.array([[np.nan] * 3 if joint is None else joint for joint in body])
    few = whole.copy()
    few[5:13] = np.nan
    track, answers = names.module("pipeline/live/cam/ptz_track.py"), []
    for view in kick["views"]:
        numbers = view["camera"]
        camera = track.from_json({"position": numbers[:3], "focal": numbers[12], "k1": numbers[13],
                                  "rotation": np.reshape(numbers[3:12], (3, 3))})
        seen = np.array(view["people"]["0"][0]["xy"])
        answers += [function_of("others")("fit")(camera, seen, joints) for joints in (whole, few)]
    return answers


@scenario("passer")
def scene_put_together() -> dict[str, Anything]:
    """combine_block.py on a small made-up pass of two views."""
    body = [None] * 11 + [[1.0, 2.0, 0.9], [1.2, 2.1, 0.9], None, None, [1, 2, 0.1], [1.3, 2, 0.1]]
    views = [{"shot": 0, "pass_frame": 113, "pass_shift": 0.2, "shot_frame": 282,
              "shot_shift": 0.26, "speed": 1.0},
             {"shot": 2, "pass_frame": 1329, "pass_shift": -0.1, "shot_frame": 1498,
              "shot_shift": -0.63, "speed": 1.0}]
    clocks = {"fps": 50.0, "views": views, "trap_frame": 252, "trap_shot_frame": 282}
    passer = {"names": ["a name"], "times": [0.0, 0.04], "joints": [body, None],
              "track": [[1, 2], None]}
    scorer = {"times": [-0.62, -0.6, 0.0], "joints": [body, body, None]}
    passed = [{"t": time, "xyz": [1.0 + time, 2.0, 0.2], "kind": "measured"}
              for time in (0.0, 0.5, 2.76)]
    shot = [{"t": 0.0, "xyz": [3, 4, 0.2], "kind": "measured", "more": 1}]
    combine = function_of("combine_block")("combine")
    module = names.module("pipeline/passer/combine_block.py")
    module.np = np                      # the Workflow engine gives the block this name
    return combine(None, clocks, passer, scorer, passed, shot, {"at_shot": []}, {"note": "made up"})


# ---- the hosted ball track
TRACKS = {
    "as_in_the_definition": {}, "strict": {"limit": 0.04, "fill": 0, "change": 2.5},
    "loose": {"rough_limit": 0.5, "gate": 1.5, "carry": 0.012}}


def _default_settings() -> dict[str, float]:
    """The default settings of the ball track's definition in git."""
    definition = committed_definition("pipeline/workflows_run/hosted/kick3d-ball-track.json")
    return {one["name"]: one["default_value"] for one in definition["inputs"]
            if one["name"] not in ("sightings", "instants")}


@scenario("track", *TRACKS)
def ball_track(case: str) -> dict[str, Anything]:
    """Track, flights and touches of the ball from the stored sightings of one goal."""
    settings = dict(_default_settings(), **TRACKS[case])
    given = fixture_files.read("inputs", "ball_track")
    track = source_block("kick3d-ball-track", "BallTrack")(**given, **settings)
    touch_settings = {name: settings[name] for name in ("window", "change", "friction", "low")}
    touch = source_block("kick3d-ball-track", "BallTouches")(track["ball"], **touch_settings)
    return {"settings": settings, "track": track, "touches": touch}


@scenario("track")
def ball_track_with_little_to_see() -> dict[str, Anything]:
    """No sightings at all, one view only, and only a few instants asked for."""
    settings, given = _default_settings(), fixture_files.read("inputs", "ball_track")
    one_view = [row for row in given["sightings"] if row["shot"] == 0]
    run = source_block("kick3d-ball-track", "BallTrack")
    return {"nothing": run([], [], **settings), "one_view": run(one_view, [], **settings),
            "three_instants": run(given["sightings"], [0.0, 0.02, 0.5], **settings)}
