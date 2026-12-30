"""The blocks that work out the kicker's 3D motion and the ball's flight, from numbers only.

build.py puts this file whole into three Workflow definitions, after `FILES`: {name: text} of files
of the live chain (live/*.py). Their maths is used as it is; what they would have read from pictures
or asked models is given to the blocks as numbers.

Words used here:
  offset        a picture of one shot, counted from its contact frame: 0 is contact, -3 three before
  view          one shot with a camera, as a dict of numbers (`View`)
  track         live/sequence.py's `Track`: one view as the solver sees it
"""
import itertools
import time
from collections.abc import Callable
from typing import Any, NamedTuple, TypedDict

import cv2
import numpy as np
from numpy.typing import NDArray

# ---- types
Offset = int

Joints3d = NDArray[np.float64]  # shape (17, 3), metres on the pitch; nan for a joint nobody saw
Point3d = NDArray[np.float64]  # shape (3,), metres on the pitch
Box = Any  # left, top, right, bottom in pixels of 1920 x 1080: a list from JSON, or an array

PackedCamera = list[float]  # position 3, rotation by rows 9, focal length, lens bend k1
Camera = dict[str, Any]  # the live form: {position, rotation, focal, k1}, of mixed values
Report = dict[str, Any]  # an event as live/ makes it and the page reads it: nested, of mixed values
BallLook = dict[str, Any]  # a place in one picture, as live/ball.py `looks` makes it; mixed values

Track = Any  # live/sequence.py `Track`, a class that exists only once that text has been run


class Person(TypedDict):
    """Somebody the pose model saw."""

    xy: list[list[float]]  # 17 joints, x then y, in pixels of a 1920 x 1080 picture
    conf: list[float]
    score: float
    turn: int  # degrees the picture was turned


class View(TypedDict, total=False):
    """One camera's pictures of the kick, numbers only. Keys of the inner dicts: offsets as text."""

    shot: int
    contact: int  # frame number in the video
    score: float  # of the camera at contact
    camera: PackedCamera  # at contact
    cameras: dict[str, PackedCamera]
    clock: dict[str, int]  # new pictures since contact: the film shows some twice
    repeated: list[Offset]
    box: list[float]  # the kicker's at contact
    people: dict[str, list[Person]]  # everybody the pose model saw
    joints: dict[str, list[Any]]  # instead of people: [the kicker's 17 joints, 17 confidences]
    toes: dict[str, list[Any]]  # [2 toe tips, 2 confidences]; a tip nobody saw is [None, None]
    looked: dict[str, int]  # {asked, had_people}: counts before pictures without camera were cut


# ---- constants
FULL_SIZE = (1920, 1080)  # pixels: cameras and joints count in a picture of this size

# Who of the people seen can be the kicker: the numbers of `look` in live/joints.py.
FIRST_BODY_JOINT = 5  # joints 0 to 4 are the face
FURTHEST_FROM_BOX = 0.6  # longer sides of the box
SMALLEST_BODY, LARGEST_BODY = 0.45, 1.9  # longer sides of the box
DISTANCE_COST = 0.8  # score lost per longer side of the box
# longer sides of the box: joints all nearer than this are one person seen twice
SAME_PERSON_DISTANCE = 0.03
FAR_OUTSIDE = -1e4  # pixels: where the joints of nobody are put

MARGIN_ROUND_BODY = 0.2  # round the body at contact, as in live/sequence.py `Shot`

# The numbers of `make` in live/sequence.py.
FEWEST_PICTURES = 8  # with a camera and joints, for a view to be used
MISS_PERCENT_IF_UNKNOWN = 99  # for a view the body at contact does not mention
FASTEST_VIEW = 1.3  # times real time: above this all views are slowed so that the fastest is 1
MISS_IF_NOT_COMPARED = 1.0  # metres: the middle miss of a view that nothing was compared with

# The numbers of `streaks` in live/ball.py.
FIRST_STREAK_PICTURE = 2  # pictures from contact: nearer to it the ball is at the boot
# a streak is what differs from the pictures this many before and after
STREAK_NEIGHBOUR_DISTANCE = 3
# metres and metres a second round the rough flight
SEARCH_RADIUS_AT_CONTACT, SEARCH_RADIUS_GROWTH = 0.5, 5
SMALLEST_SEARCH_SIDE = 20  # pixels: narrower places are not searched
STREAK_CONFIDENCE = 0.4  # ours, not a model's

RAY_LENGTH = 50  # metres: any length does, only the direction is used
CROP_SPARE = 6  # pixels more on each side


# ---- the files of the live chain
class _NamedValues:
    """A bundle of named values."""

    def __init__(self, **values: Any) -> None:  # Any: modules, functions and numbers alike
        """values: become the attributes."""
        self.__dict__.update(values)


class _LiveModules(NamedTuple):
    """The files of the live chain, each as a bundle of its functions and constants."""

    pose: _NamedValues
    body3d: _NamedValues
    sides: _NamedValues  # live/sides.py
    sequence: _NamedValues  # live/sequence.py
    ball: _NamedValues


def _run_live_file(name: str, **imported_values: Any) -> _NamedValues:
    """Runs the text of a live file.

    imported_values: what it would import, or what build.py left out of it.
    `namespace` in the bundle returned is the file's own: a value put there replaces one.
    """
    namespace = dict(np=np, cv2=cv2, itertools=itertools, __name__=name, **imported_values)
    exec(compile(FILES[name], name + ".py", "exec"), namespace)  # noqa: S102  (our own files)
    public = {
        key: value
        for key, value in namespace.items()
        if not key.startswith("__") and key != "namespace"
    }
    return _NamedValues(namespace=namespace, **public)


def _live() -> _LiveModules:
    """All files of the live chain, each given the ones it imports."""
    pose_module = _run_live_file("joints")
    body3d_module = _run_live_file("body3d", NAMES=pose_module.NAMES,
                                   TOE_NAMES=pose_module.TOE_NAMES)
    sides_module = _run_live_file("sides", body3d=body3d_module)
    sequence_module = _run_live_file("sequence", body3d=body3d_module, pose=pose_module,
                                     window=sides_module, NAMES=pose_module.NAMES)
    sequence_module.namespace["track"] = _NamedValues(to_json=_same_camera_form)
    ball_module = _run_live_file("ball", body3d=body3d_module)
    return _LiveModules(pose_module, body3d_module, sides_module, sequence_module, ball_module)


def _same_camera_form(camera: Camera) -> Camera:
    """Stands in for ptz_track's `to_json`: the cameras given here are in that form already."""
    return camera


# ---- numbers in and out
def _as_plain_values(value: Any) -> Any:
    """Any value with numpy arrays and numbers made plain, and keys made text."""
    if isinstance(value, dict):
        return {str(key): _as_plain_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_as_plain_values(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _as_plain_values(value.tolist())
    return value


def _camera(packed: PackedCamera) -> Camera:
    """A camera in the live form."""
    rotation = np.reshape(np.array(packed[3:12], float), (3, 3))
    return dict(position=packed[:3], rotation=rotation, focal=packed[12], k1=packed[13])


def _points_3d(points: list[list[float] | None]) -> NDArray[np.float64]:
    """Points from JSON, where one that is not known is None, as an array with nan."""
    return np.array([[np.nan] * 3 if point is None else point for point in points], float)


def _points_2d(points: list[list[float | None]]) -> NDArray[np.float64]:
    """Points from JSON, where a number that is not known is None, as an array with nan."""
    return np.array([[np.nan if number is None else number for number in point]
                     for point in points], float)


class _Shot:
    """Stands in for live/sequence.py's `Shot`: what that reads from pictures is given as numbers.

    cams, joints, toes: by offset. stops: why the kicker was lost, by side. jobs: always empty here.
    """

    def __init__(self, view: View) -> None:
        """view: with either `joints` or `people`; joints are found from people later."""
        self.view, self.shot, self.contact = view, view["shot"], view["contact"]
        self.cams = {
            int(offset): _NamedValues(**_camera(packed))
            for offset, packed in view["cameras"].items()
        }
        self.new_pictures = {int(offset): count for offset, count in view["clock"].items()}
        self.repeated = {int(offset) for offset in view.get("repeated") or []}
        self.joints = {int(offset): (np.array(xy, float), np.array(confidence, float))
                       for offset, (xy, confidence) in (view.get("joints") or {}).items()}
        self.toes = {int(offset): (_points_2d(tips), np.array(confidence, float))
                     for offset, (tips, confidence) in (view.get("toes") or {}).items()}
        self.jobs, self.stops = {}, {}

    def settled(self) -> tuple[dict[Offset, _NamedValues], dict[Offset, Any]]:
        """The cameras by offset, and the checks on painted lines: none here."""
        return self.cams, {}

    def clock(self) -> tuple[dict[Offset, int], set[Offset]]:
        """New pictures since contact by offset, and the offsets of pictures shown twice."""
        return self.new_pictures, self.repeated


# ---- the kicker in one picture, and from picture to picture
def _possible_kickers(pose_module: _NamedValues, everybody: list[Person],
                      box: Box) -> list[dict[str, Any]]:
    """Who of everybody seen could be the kicker, given the box he should be in; best first.

    The second half of `look` in live/joints.py. Each comes back as that gives him, of mixed values.
    """
    longer_side = max(box[2] - box[0], box[3] - box[1])
    ranked = [_rank_as_kicker(pose_module, person, box, longer_side) for person in everybody]
    possible = [person for person in ranked if person is not None]
    kept = []
    for person in sorted(possible, key=lambda person: -person["rank"]):
        if not any(_are_same_person(person, better, longer_side) for better in kept):
            kept.append(person)
    return kept[:pose_module.KEEP]


def _rank_as_kicker(pose_module: _NamedValues, person: Person, box: Box,
                    longer_side: float) -> dict[str, Any] | None:
    """The person in the live form with his rank, or None if he cannot be the kicker.

    longer_side: the longer side of the box.
    """
    xy = np.array(person["xy"], float)
    body_joints = xy[FIRST_BODY_JOINT:]
    middle = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    distance = np.linalg.norm(np.median(body_joints, 0) - middle) / longer_side
    size = np.linalg.norm(np.ptp(body_joints, axis=0)) / longer_side
    is_unsure = person["score"] < pose_module.SCORE_OURS
    if is_unsure or distance > FURTHEST_FROM_BOX or not SMALLEST_BODY < size < LARGEST_BODY:
        return None
    is_upright = person["turn"] == 0
    rank = person["score"] - DISTANCE_COST * distance + pose_module.UPRIGHT_BONUS * is_upright
    return dict(xy=xy, conf=np.array(person["conf"], float), score=person["score"],
                turn=person["turn"], least=pose_module.SCORE_OURS, rank=rank)


def _are_same_person(one: dict[str, Any], other: dict[str, Any], longer_side: float) -> bool:
    """Whether two finds of the pose model are one person: every joint in nearly the same place."""
    distances = np.abs(one["xy"][FIRST_BODY_JOINT:] - other["xy"][FIRST_BODY_JOINT:])
    return distances.max() < SAME_PERSON_DISTANCE * longer_side


def _person_nobody_accepts(pose_module: _NamedValues) -> dict[str, Any]:
    """A person live/sequence.py `follow` turns down: it takes a picture with nobody for a hole."""
    joints = np.zeros((17, 2)) + FAR_OUTSIDE
    return dict(xy=joints, conf=np.zeros(17), score=0.0, turn=0, least=pose_module.SCORE_OURS)


def _follow(sequence_module: _NamedValues, pose_module: _NamedValues, body3d_module: _NamedValues,
            shots: list[_Shot], joints_at_contact: Joints3d,
            accepted_counts: dict[int, int]) -> None:
    """Finds the kicker in every picture of every shot, and puts his joints into the shots.

    accepted_counts: gets, for each shot, the number of pictures he was accepted in.
    """
    for shot in shots:
        box = _box_at_contact(sequence_module, body3d_module, shot, joints_at_contact)
        _follow_kicker_in_shot(sequence_module, pose_module, shot, box)
        accepted_counts[shot.shot] = len(shot.joints)


def _box_at_contact(sequence_module: _NamedValues, body3d_module: _NamedValues, shot: _Shot,
                    joints_at_contact: Joints3d) -> Box:
    """The box round the 3D body as this shot's camera sees it at contact."""
    camera = _camera(shot.view["camera"])
    view = body3d_module.View(
        dict(shot=shot.shot, people=[], camera=camera, score=shot.view["score"]))
    in_picture = view.px(joints_at_contact[body3d_module.own(joints_at_contact)])
    return sequence_module.around(in_picture, np.ones(len(in_picture)), MARGIN_ROUND_BODY)


def _follow_kicker_in_shot(sequence_module: _NamedValues, pose_module: _NamedValues, shot: _Shot,
                           box: Box) -> None:
    """The kicker from picture to picture, both ways from contact, by the rule of the live chain.

    box: where he is at contact. Puts his joints and why he was lost into the shot.
    """
    people = {int(offset): seen for offset, seen in shot.view["people"].items()}
    offsets = sorted((offset for offset in people if offset in shot.cams), key=abs)
    pictures = {offset: offset for offset in offsets}  # `follow` hands these to the function below
    answer_for_picture = _answers_from_people_seen(pose_module, people)
    contact_only = [offset for offset in offsets if offset == 0]
    at_contact, _ = sequence_module.follow(pictures, contact_only, box, None, answer_for_picture)
    start_joints, start_box = None, box
    if 0 in at_contact:
        start_joints, start_box = at_contact[0][0], sequence_module.around(*at_contact[0])
    for side in (-1, 1):
        outwards = [offset for offset in offsets if offset * side > 0]
        found, lost_because = sequence_module.follow(pictures, outwards, start_box, start_joints,
                                                     answer_for_picture)
        shot.joints.update(found)
        if lost_because:
            shot.stops["him %+d" % side] = lost_because
    shot.joints.update(at_contact)


def _answers_from_people_seen(
        pose_module: _NamedValues,
        people: dict[Offset, list[Person]]) -> Callable[[Offset, Box], dict[str, list[Report]]]:
    """The function that `follow` asks in place of a pose model, with these answers."""

    def answer_for_picture(offset: Offset, expected_box: Box) -> dict[str, list[Report]]:
        """Who could be the kicker in this picture, given the box he should be in."""
        possible = _possible_kickers(pose_module, people[offset], expected_box)
        return {"people": possible or [_person_nobody_accepts(pose_module)]}

    return answer_for_picture


def _solve_body_at_contact(pose_module: _NamedValues, body3d_module: _NamedValues,
                           shots: list[_Shot]) -> Report:
    """The one 3D body at contact, from the people seen at contact (live/body3d.py)."""
    contact_views = [
        dict(
            shot=shot.shot, camera=_camera(shot.view["camera"]), score=shot.view["score"],
            people=_possible_kickers(pose_module, shot.view["people"].get("0") or [],
                                     shot.view["box"])) for shot in shots
    ]
    return body3d_module.solve(contact_views)


# ---- which views to use
def _choose_one_view_per_camera(sequence_module: _NamedValues, views: list[View],
                                body: Report) -> tuple[list[View], dict[int, str]]:
    """The views of different cameras, best first; and why each other one is left out, by shot.

    Of two copies of one camera, never the one with too few pictures: the live step can fetch more,
    this cannot. After that, the one that fits the body at contact better.
    """
    miss_percent_by_shot = {
        row["shot"]: row.get("miss_pct") or MISS_PERCENT_IF_UNKNOWN
        for row in body["views"]
    }

    def few_pictures_then_miss(view: View) -> tuple[bool, float]:
        """The order of choosing: enough pictures first, then the smaller miss at contact."""
        has_few = len(view["cameras"]) < FEWEST_PICTURES
        return has_few, miss_percent_by_shot.get(view["shot"], MISS_PERCENT_IF_UNKNOWN)

    chosen_views, why_left_out = [], {}
    for view in sorted(views, key=few_pictures_then_miss):
        same_camera_view = next((other for other in chosen_views
                                 if _are_from_same_camera(sequence_module, other, view)), None)
        if same_camera_view:
            why_left_out[view["shot"]] = "the same camera as shot %s" % same_camera_view["shot"]
        else:
            chosen_views.append(view)
    return chosen_views, why_left_out


def _are_from_same_camera(sequence_module: _NamedValues, one: View, other: View) -> bool:
    """Whether two views are from one place: such a pair gives no depth."""
    way_between = np.subtract(one["camera"][:3], other["camera"][:3])
    return np.linalg.norm(way_between) < sequence_module.SAME_PLACE


def _make_tracks_from_shots(sequence_module: _NamedValues,
                            shots: list[_Shot]) -> tuple[list[Track], dict[int, str]]:
    """The shots as the solver takes them; and why the others are left out, by shot."""
    tracks, why_left_out = [], {}
    for shot in shots:
        track = _make_track(sequence_module, shot)
        if len(track.k) < FEWEST_PICTURES:
            why_left_out[shot.shot] = "only %d pictures with a camera and joints" % len(track.k)
            continue
        track.steady()
        tracks.append(track)
    return tracks, why_left_out


def _make_track(sequence_module: _NamedValues, shot: _Shot) -> Track:
    """One shot as the solver takes it, before its left and right are made steady."""
    new_pictures, repeated = shot.clock()
    cameras = {offset: vars(camera) for offset, camera in shot.cams.items()}
    track = sequence_module.Track(
        dict(shot=shot.shot, score=shot.view["score"], joints=shot.joints, cameras=cameras,
             clock=new_pictures))
    track.owner, track.same = shot, repeated  # live/sequence.py reads both
    return track


def _has_two_directions(sequence_module: _NamedValues, tracks: list[Track]) -> bool:
    """Whether at least two of the tracks are seen from different places: fewer give no body."""
    pairs = itertools.combinations(tracks, 2)
    return any(
        np.linalg.norm(one.pos - other.pos) > sequence_module.SAME_PLACE for one, other in pairs)


# ---- the bodies of the whole window
class _SolvedMotion(NamedTuple):
    """What the solver made of the tracks. The last five are from live/sequence.py `bodies`."""

    speeds: list[tuple[float, float]]  # of each track: times real time, and its shift in pictures
    speed_facts: Any  # facts on how the speeds were found, for the report: of mixed values
    times: NDArray[np.float64]  # shape (instants,), seconds from contact
    settled_sides: Report  # what live/sides.py settled of left and right; {} if it was not asked
    joints: NDArray[np.float64]  # shape (instants, 17, 3), metres on the pitch
    view_counts: NDArray[np.int64]  # shape (instants, 17): how many views each joint is from
    # for each instant, the numbers of the tracks with a picture there
    tracks_by_instant: list[list[int]]
    misses_by_track: list[list[float]]  # of each track: how far its joints are off the bodies
    trust_by_track: list[float]  # of each track: its weight, 0.2 to 1


class _AskedWindow(NamedTuple):
    """What the solver is asked for."""

    fps: float
    times: NDArray[np.float64]  # shape (instants,), seconds from contact
    body_middle: Point3d  # the middle of the body at contact
    sides: str  # "window": left and right are settled over the whole window; else view by view


def _usual_window(sequence_module: _NamedValues, joints_at_contact: Joints3d, fps: float,
                  sides: str) -> _AskedWindow:
    """The usual window round contact, one instant a picture."""
    first, last = -round(sequence_module.BEFORE * fps), round(sequence_module.AFTER * fps)
    times = np.arange(first, last + 1) / fps
    return _AskedWindow(fps, times, np.nanmean(joints_at_contact[FIRST_BODY_JOINT:], 0), sides)


def _solve_bodies(live_modules: _LiveModules, tracks: list[Track],
                  asked_window: _AskedWindow) -> _SolvedMotion:
    """Speeds of the views, left and right, and the bodies at every instant."""
    sequence_module, sides_module = live_modules.sequence, live_modules.sides
    speeds, speed_facts = sequence_module.speeds(tracks, asked_window.fps, asked_window.body_middle,
                                                 None)
    speeds = _slow_down_to_real_time(speeds)
    # without a third word `bodies` trusts the names of sides as usual
    settled_sides, weight_of_names = {}, ()
    if asked_window.sides == "window":
        settled_sides = sides_module.settle(tracks, speeds, asked_window.times, asked_window.fps,
                                            asked_window.body_middle, sequence_module.GROUPS,
                                            sequence_module.LIMB, sequence_module.camera_at,
                                            sequence_module.GAP)
        weight_of_names = (sides_module.FIRM,)  # they have been settled
    bodies = sequence_module.bodies(tracks, speeds, asked_window.times, asked_window.fps,
                                    asked_window.body_middle, *weight_of_names)
    return _SolvedMotion(speeds, speed_facts, asked_window.times, settled_sides, *bodies)


def _slow_down_to_real_time(speeds: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The speeds, all divided by the fastest if that is far above real time. Shifts stay."""
    fastest = max(speed for speed, _ in speeds)
    if fastest > FASTEST_VIEW:
        return [(speed / fastest, shift) for speed, shift in speeds]
    return speeds


def _find_worst_fitting_track(solved: _SolvedMotion) -> tuple[int, float]:
    """The number of the track that fits the others worst, and its middle miss."""
    middle_misses = [
        float(np.median(misses)) if len(misses) else MISS_IF_NOT_COMPARED
        for misses in solved.misses_by_track
    ]
    worst_track = int(np.argmax(middle_misses))
    return worst_track, middle_misses[worst_track]


def _solve_without_misfitting_views(
        live_modules: _LiveModules, shots: list[_Shot],
        asked_window: _AskedWindow) -> tuple[list[Track], _SolvedMotion | None, dict[int, str]]:
    """Solves; as long as one view does not fit the others, leaves it out and solves again.

    Never below two directions. Returns the tracks used, what the solver made of them (None if there
    were no two directions to begin with), and why the other shots are left out.
    """
    sequence_module = live_modules.sequence
    tracks, why_left_out = _make_tracks_from_shots(sequence_module, shots)
    while _has_two_directions(sequence_module, tracks):
        solved = _solve_bodies(live_modules, tracks, asked_window)
        worst_track, distance_from_other_views = _find_worst_fitting_track(solved)
        other_tracks = tracks[:worst_track] + tracks[worst_track + 1:]
        if not (distance_from_other_views > sequence_module.WORST_VIEW
                and _has_two_directions(sequence_module, other_tracks)):
            return tracks, solved, why_left_out
        centimetres = 100 * distance_from_other_views
        why_left_out[tracks[worst_track].shot] = (
            "does not fit the other views (%.0f cm off)" % centimetres)
        tracks, too_short = _make_tracks_from_shots(sequence_module,
                                                    [track.owner for track in other_tracks])
        why_left_out.update(too_short)
    return tracks, None, why_left_out


def _make_motion(live_modules: _LiveModules, views: list[View], body: Report, fps: float,
                 sides: str, accepted_counts: dict[int, int]) -> Report:
    """The motion of the whole window: `make` in live/sequence.py, from where it needs no pictures.

    The same calls in the same order. Nothing is fetched further out: the given pictures reach
    there. accepted_counts: gets, by shot, in how many pictures the kicker was accepted.
    Returns the `body3d_seq` event; its verdict is "refused" where there is no motion.
    """
    sequence_module, body3d_module = live_modules.sequence, live_modules.body3d
    if not body or not body.get("joints"):
        return sequence_module.refuse("no 3D body at contact to start from")
    if len(views) < 2:
        return sequence_module.refuse(
            "only %d view with a camera; at least 2 are needed" % len(views))
    joints_at_contact = _points_3d(body["joints"])
    chosen_views, why_copies_left_out = _choose_one_view_per_camera(sequence_module, views, body)
    if len(chosen_views) < 2:
        return sequence_module.refuse("all views are from one camera",
                                      _rows_of_unused_views(views, why_copies_left_out))
    nobody_left = body3d_module.nobody_left(joints_at_contact)
    if nobody_left:
        return sequence_module.refuse(nobody_left,
                                      _rows_of_unused_views(views, why_copies_left_out))
    shots = [_Shot(view) for view in sorted(chosen_views, key=lambda view: view["shot"])]
    if any(shot.view.get("people") for shot in shots):
        _follow(sequence_module, live_modules.pose, body3d_module, shots, joints_at_contact,
                accepted_counts)
    asked_window = _usual_window(sequence_module, joints_at_contact, fps, sides)
    return _solve_and_report(live_modules, shots, asked_window, joints_at_contact,
                             why_copies_left_out)


def _solve_and_report(live_modules: _LiveModules, shots: list[_Shot], asked_window: _AskedWindow,
                      joints_at_contact: Joints3d, why_copies_left_out: dict[int, str]) -> Report:
    """The motion from the shots with the kicker's joints, with a row for every view given."""
    sequence_module = live_modules.sequence
    tracks, solved, why_misfits_left_out = _solve_without_misfitting_views(
        live_modules, shots, asked_window)
    why_left_out = {**why_copies_left_out, **why_misfits_left_out}
    copy_rows = [dict(shot=shot, used=False, why=why) for shot, why in why_copies_left_out.items()]
    if solved is None:
        rows = sequence_module.describe(shots, None, why_left_out, {}) + copy_rows
        return sequence_module.refuse("fewer than 2 directions left", rows)
    report = _make_motion_report(live_modules, tracks, solved, asked_window, joints_at_contact)
    trust_by_shot = dict(zip([track.shot for track in tracks], solved.trust_by_track))
    rows = sequence_module.describe(shots, report.pop("rows"), why_left_out,
                                    trust_by_shot) + copy_rows
    return dict(report, views=rows, fps=asked_window.fps)


def _rows_of_unused_views(views: list[View], why_left_out: dict[int, str]) -> list[Report]:
    """The report's rows of views where none is used."""
    return [
        dict(shot=view["shot"], used=False, why=why_left_out.get(view["shot"])) for view in views
    ]


# ---- the report of the motion
def _make_motion_report(live_modules: _LiveModules, tracks: list[Track], solved: _SolvedMotion,
                        asked_window: _AskedWindow, joints_at_contact: Joints3d) -> Report:
    """The report of live/sequence.py on the bodies, with what is known of left and right."""
    sequence_module, speeds, times = live_modules.sequence, solved.speeds, solved.times
    joints, joint_order, evidence_for_sides = sequence_module.name(tracks, speeds, times,
                                                                   asked_window.fps, solved.joints)
    toes = sequence_module.toes(tracks, speeds, times, asked_window.fps, asked_window.body_middle,
                                joints, solved.trust_by_track)
    report = sequence_module.report(
        tracks, speeds, solved.speed_facts, times, asked_window.fps, joints,
        solved.view_counts[:, joint_order], solved.tracks_by_instant, solved.misses_by_track,
        solved.trust_by_track, evidence_for_sides, joints_at_contact, toes)
    if asked_window.sides != "window":
        return report
    doubtful_stretches = {
        group: live_modules.sides.stretches(tracks, speeds, times, asked_window.fps, joints, pairs,
                                            group)
        for group, pairs in sequence_module.GROUPS.items()
    }
    lost_stretches = _find_stretches_without_joints(live_modules, report, solved.settled_sides)
    report = _add_doubts_about_sides(report, solved.settled_sides, doubtful_stretches,
                                     lost_stretches)
    return _refuse_if_foot_is_still(live_modules, report)


def _find_stretches_without_joints(live_modules: _LiveModules, report: Report,
                                   settled_sides: Report) -> Report:
    """By group, arms or legs: from when to when joints are missing where left and right change."""
    points_by_instant = [_points_3d(points) for points in report["joints"] or []]
    joints = np.array(points_by_instant, float).reshape(-1, 17, 3)
    times = np.array(report["times"][:len(joints)])
    return {
        group: live_modules.sides.holes(times, joints, live_modules.sequence.GROUPS[group],
                                        settled_sides[group]["turns"])
        for group in settled_sides
    }


def _add_doubts_about_sides(report: Report, settled_sides: Report, doubtful_stretches: Report,
                            lost_stretches: Report) -> Report:
    """The report with what was settled of left and right. Any doubt makes a good one "rough"."""
    reasons = []
    if any(doubtful_stretches.values()):
        groups = {group: stretches for group, stretches in doubtful_stretches.items() if stretches}
        reasons.append("left and right may be exchanged for a stretch: %s" % groups)
    if lost_stretches.get("legs"):
        reasons.append("knees or ankles are lost where a view changes left and right, "
                       "the legs may change places there: %s" % lost_stretches["legs"])
    is_doubtful = bool(reasons) and report["verdict"] == "good"
    return dict(
        report, why=report["why"] + reasons, verdict="rough" if is_doubtful else report["verdict"],
        sides=dict(how="window", **settled_sides, doubtful=doubtful_stretches, lost=lost_stretches))


def _refuse_if_foot_is_still(live_modules: _LiveModules, report: Report) -> Report:
    """The report; refused, and without joints, if the kicking foot hardly moves near contact.

    A report that is refused already comes back as it is: it may have no speed.
    """
    if report["verdict"] == "refused":
        return report
    peak_foot_speed = report["peak_foot_speed"]
    is_still = peak_foot_speed < live_modules.sides.STILL
    if not is_still:
        return report
    why = "the kicking foot was not followed near contact: %.1f m/s at most" % peak_foot_speed
    no_toes = {toe: [None] * len(report["times"]) for toe in live_modules.pose.TOE_NAMES}
    return dict(report, joints=None, kicking_foot_at_contact=None, **no_toes, verdict="refused",
                why=[why] + report["why"])


def _count_pictures(view: View, accepted: int | None) -> dict[str, int | None]:
    """How far the pictures of one view got, by step.

    accepted: pictures with a person taken for the kicker; None where nobody was looked for.
    view-to-numbers leaves out pictures without a camera, and says in `looked` how many there were.
    """
    people = view.get("people") or {}
    counted = dict(asked=len(people), had_people=sum(bool(seen) for seen in people.values()))
    had_camera = len(set(people) & set(view["cameras"]))
    return dict(counted, **(view.get("looked") or {}), had_camera=had_camera, accepted=accepted)


# ---- the ball: where to look for it
def _contact_views_for_ball(views: list[View], motion: Report | None) -> list[dict[str, Any]]:
    """The contact pictures as live/ball.py takes them. A second view of one camera is left out."""
    copied_shots = {
        row["shot"]
        for row in (motion or {}).get("views", [])
        if str(row.get("why")).startswith("the same camera")
    }
    return [
        dict(shot=view["shot"], frame=view["contact"], camera=_camera(view["camera"]),
             score=view["score"])
        for view in sorted(views, key=lambda view: view["shot"])
        if view["shot"] not in copied_shots
    ]


def _motion_with_joints(motion: Report) -> Report | None:
    """The motion if it has joints, else None: live/ball.py wants none then."""
    return motion if motion.get("joints") else None


def _choose_ball_looks(ball_module: _NamedValues, views: list[View], motion: Report, body: Report,
                       fps: float) -> list[BallLook]:
    """The places of the pictures in which the ball is to be looked for; none without a 3D foot."""
    _, feet = ball_module.feet_of(body, motion)
    contact_views = _contact_views_for_ball(views, motion)
    if not feet or len(contact_views) < 2:
        return []
    foot_middle = np.mean(feet, 0)
    looks = []
    for look in ball_module.looks(contact_views, _motion_with_joints(motion), fps):
        crop = ball_module.window(look, foot_middle, FULL_SIZE)
        if crop:
            place = {key: look[key] for key in ("shot", "frame", "n", "t")}
            looks.append(dict(place, crop=crop))
    return looks


def run_motion(
    self, views: list[View], fps: float, sides: str, body: Report | None
) -> dict[str, Any]:
    """The kicker's 3D motion through the kick, and where to look for the ball.

    views: one a camera, with either `joints` and `toes` of the kicker or `people`, everybody seen.
    sides: "window" settles left and right over the whole window. body: a body3d event; without one
    it is worked out from the people at contact.
    """
    started = time.time()
    live_modules = _live()
    if not body:
        body = _solve_body_at_contact(live_modules.pose, live_modules.body3d,
                                      [_Shot(view) for view in views])
    accepted_counts, view_by_shot = {}, {view["shot"]: view for view in views}
    motion = _make_motion(live_modules, views, body, fps, sides, accepted_counts)
    for row in motion["views"]:
        row["pictures"] = _count_pictures(view_by_shot[row["shot"]],
                                          accepted_counts.get(row["shot"]))
    motion = _as_plain_values(dict(motion, **live_modules.body3d.left_out(body)))
    motion["seconds_in_block"] = round(time.time() - started, 2)
    looks = _choose_ball_looks(live_modules.ball, views, motion, body, fps)
    return {
        "motion": motion,
        "body": _as_plain_values(body),
        "ball_looks": _as_plain_values(looks),
        "verdict": motion["verdict"]
    }


# ---- the ball: its place at contact and its flight
class _GivenBallMasks:
    """Stands in for the model live/ball.py `ask` asks: its masks are given."""

    side = None  # `ask` reads it: the pictures are not to be made larger

    def __init__(self, finds: list[dict[str, Any]], corner: NDArray[np.int64]) -> None:
        """finds: [{ring, conf, by}], outlines in the whole picture. corner: of the crop."""
        self.finds, self.corner = finds, corner

    def masks(self, _part: Any) -> list[tuple[NDArray[np.float64], float]]:  # the part is not read
        """The outlines in pixels of the part, with their confidences."""
        return [(np.array(find["ring"], float) - self.corner, find["conf"]) for find in self.finds]


class _StreakRounds:
    """Stands in for `flight` and `streaks` of live/ball.py while `solve` runs.

    `solve` fits a flight, looks for blurred balls along it and fits again, twice. Here each round
    of blurred balls has to be fetched by a request of its own (`run_streaks`), made from the flight
    of the round before. So `solve` gets as many rounds as there are answers, and the last flight
    it fitted is kept: the next request starts from that.
    """

    def __init__(self, ball_module: _NamedValues,
                 found_in_rounds: list[list[dict[str, Any]]]) -> None:
        """found_in_rounds: for each round, what `run_streaks` gave: [{shot, frame, found}]."""
        self.fit_flight = ball_module.namespace["flight"]
        self.found_in_rounds = []  # for each round: {(shot, frame): blurred balls}
        for answer in found_in_rounds:
            self.found_in_rounds.append({
                (row["shot"], row["frame"]): row["found"]
                for row in answer
            })
        self.fitted_flights = []

    def replace_in_module(self, ball_module: _NamedValues) -> None:
        """Makes `solve` use these."""
        # KNOWN ISSUE (2026-12-28): this goes by names inside live/ball.py. It breaks if `solve` no
        # longer calls `flight(looks, start)` and `streaks(look, others, start, velocity)` by these
        # names and in this order, or if anything it runs uses `range` for more than the number of
        # rounds: every `range` of that file is cut to the rounds there are answers for.
        ball_module.namespace.update(flight=self.flight, streaks=self.streaks,
                                     range=self.limited_range)

    def limited_range(self, wanted: int) -> range:
        """As many rounds as `solve` wants, but no more than there are answers for."""
        return range(min(wanted, len(self.found_in_rounds)))

    def flight(self, looks: list[BallLook], start: Point3d) -> tuple[Any, Any, Any]:
        """The flight as live/ball.py fits it: start, velocity, balls used; None for all if none."""
        self.fitted_flights.append(self.fit_flight(looks, start))
        return self.fitted_flights[-1]

    def streaks(self, look: BallLook, _others: list[BallLook], _start: Point3d,
                _velocity: Point3d) -> list[dict[str, Any]]:
        """The blurred balls of this round in one picture, as live/ball.py gives them."""
        found = self.found_in_rounds[len(self.fitted_flights) - 1].get(
            (look["shot"], look["frame"]), [])
        return [self._as_seen(look, streak) for streak in found]

    @staticmethod
    def _as_seen(look: BallLook, streak: dict[str, Any]) -> dict[str, Any]:
        """One blurred ball in the form of a mask."""
        xy = np.array(streak["xy"])
        return dict(xy=xy, ray=look["view"].ray(xy), conf=STREAK_CONFIDENCE, short=streak["short"],
                    long=streak["long"], still=False, streak=True, look=look)

    def last_flight(self) -> tuple[Point3d | None, Point3d | None]:
        """Start (metres) and velocity (m/s) of the last flight fitted, or None for both."""
        return self.fitted_flights[-1][:2] if self.fitted_flights else (None, None)

    def needs_another_round(self) -> bool:
        """Whether `solve` has a flight that no round of blurred balls was fetched for."""
        return len(self.fitted_flights) > len(self.found_in_rounds)


def run_ball3d(
    self, views: list[View], motion: Report, body: Report, finds: list[dict[str, Any]],
    fps: float, streaks: list[list[dict[str, Any]]] | None
) -> dict[str, Any]:
    """The ball at contact, its flight and launch speed (live/ball.py).

    finds: [{shot, frame, finds: [{ring, conf, by}]}], outlines in pixels of a 1920 x 1080 picture.
    streaks: the rounds of answers of kick3d-ball-streaks so far, or None. Returns the `ball` event,
    the rough `flight` and, if there is another round to fetch, its pictures as `streak_looks`.
    """
    live_modules = _live()
    ball_module = live_modules.ball
    foot_name, feet = ball_module.feet_of(body, motion)
    contact_views = _contact_views_for_ball(views, motion)
    ankles_left_out = ball_module.ankles_left_out(body, motion)
    if not feet or len(contact_views) < 2:
        why = "no 3D foot to look round" if not feet else "fewer than 2 views with a camera"
        return {
            "ball": _as_plain_values(ball_module.refused(why, **ankles_left_out)),
            "flight": {},
            "streak_looks": []
        }
    motion_with_joints = _motion_with_joints(motion)
    looks = _looks_with_finds(ball_module, contact_views, motion_with_joints, fps, np.mean(feet, 0),
                              finds)
    streak_rounds = _StreakRounds(ball_module, streaks or [])
    streak_rounds.replace_in_module(ball_module)
    event = ball_module.solve(looks, contact_views, foot_name, feet, motion_with_joints)
    finish_module = _run_live_file("finish", joints=live_modules.pose)
    event = finish_module.beside_foot(event, body, motion_with_joints)  # adds ball to toe
    start, velocity = streak_rounds.last_flight()
    flight, streak_looks = {}, []
    if velocity is not None:
        flight = {"start": _as_plain_values(start), "velocity": _as_plain_values(velocity)}
        if streak_rounds.needs_another_round():
            streak_looks = _choose_streak_looks(ball_module, looks, start, velocity)
    return {
        "ball": dict(_as_plain_values(event), **ankles_left_out),
        "flight": flight,
        "streak_looks": _as_plain_values(streak_looks)
    }


def _looks_with_finds(ball_module: _NamedValues, contact_views: list[dict[str, Any]],
                      motion_with_joints: Report | None, fps: float, foot_middle: Point3d,
                      finds: list[dict[str, Any]]) -> list[BallLook]:
    """The places live/ball.py looks in, each with what the models saw there.

    foot_middle: the middle between the places the kicking foot may be in at contact.
    """
    finds_by_place = {(row["shot"], row["frame"]): row["finds"] for row in finds}
    looks = ball_module.looks(contact_views, motion_with_joints, fps)
    for look in looks:
        found_here = finds_by_place.get((look["shot"], look["frame"])) or []
        crop = ball_module.window(look, foot_middle, FULL_SIZE)
        # `ask` reads no pixels here, but takes a look without a `part` for one outside the picture
        part = None if crop is None else np.zeros((1, 1))
        look.update(crop=crop, scale=(1, 1), part=part)
        corner = np.array([int(edge) for edge in (crop or [0, 0])[:2]])
        look["found"], look["seen"] = ball_module.ask(look, _GivenBallMasks(found_here, corner))
        used_sam3 = any(find["by"] == "sam3" for find in found_here)
        look["by"] = "the detector and SAM 3" if used_sam3 else "the detector"
    return looks


# ---- the ball: blurred along its flight
def _are_streak_neighbours(one: BallLook, other: BallLook) -> bool:
    """Whether two pictures are of one shot and three apart: what is still in both is no ball."""
    pictures_apart = abs(one["frame"] - other["frame"])
    return one["shot"] == other["shot"] and pictures_apart == STREAK_NEIGHBOUR_DISTANCE


def _choose_streak_looks(ball_module: _NamedValues, looks: list[BallLook], start: Point3d,
                         velocity: Point3d) -> list[BallLook]:
    """Which part of which picture `run_streaks` needs for this flight.

    The places it searches, and the same directions in the pictures three before and after.
    """
    look_by_place, boxes_by_place = {}, {}  # by (shot, frame)
    for look in looks:
        box = _streak_search_box(ball_module, look, start, velocity)
        if box is None:
            continue
        rays = look["view"].ray(box[[[0, 1], [2, 1], [2, 3], [0, 3]]])  # through its corners
        for other in looks:
            if other is look or _are_streak_neighbours(other, look):
                place = (other["shot"], other["frame"])
                look_by_place.setdefault(place, other)
                boxes_by_place.setdefault(place, []).append(_box_round_rays(other["view"], rays))
    crops = {place: _crop_around_boxes(np.array(boxes)) for place, boxes in boxes_by_place.items()}
    return [
        _describe_streak_look(look_by_place[place], crop)
        for place, crop in crops.items()
        if crop[2] - crop[0] > SMALLEST_SEARCH_SIDE and crop[3] - crop[1] > SMALLEST_SEARCH_SIDE
    ]


def _streak_search_box(ball_module: _NamedValues, look: BallLook, start: Point3d,
                       velocity: Point3d) -> NDArray[np.float64] | None:
    """The box live/ball.py `streaks` searches in this picture; None if it does not look there."""
    if look["n"] < FIRST_STREAK_PICTURE:
        return None
    view = look["view"]
    ball_there = ball_module.path(start, velocity, look["t"])
    view.scale(ball_there)  # sets the view's `ppm`, pixels a metre at that place
    middle = view.px(ball_there)
    metres = SEARCH_RADIUS_AT_CONTACT + SEARCH_RADIUS_GROWTH * look["t"]
    search_radius = metres * view.ppm + view.ppm  # pixels
    box = np.array(
        [*np.maximum(0, middle - search_radius), *np.minimum(FULL_SIZE, middle + search_radius)])
    is_too_small = box[2] - box[0] < SMALLEST_SEARCH_SIDE or box[3] - box[1] < SMALLEST_SEARCH_SIDE
    return None if is_too_small else box


def _box_round_rays(view: Any, rays: NDArray[np.float64]) -> NDArray[np.float64]:
    """The box in a view's picture round where these directions, shape (4, 3), point to.

    view: live/body3d.py's `View`, a class that exists only once that text has been run.
    """
    points = view.px(view.pos + RAY_LENGTH * rays)
    return np.array([*(points.min(0) - CROP_SPARE), *(points.max(0) + CROP_SPARE)])


def _crop_around_boxes(boxes: NDArray[np.float64]) -> NDArray[np.int64]:
    """The crop that holds all these boxes, shape (any, 4), as far as the picture goes."""
    around_all = [*boxes[:, :2].min(0), *boxes[:, 2:].max(0)]
    return np.clip(around_all, 0, FULL_SIZE * 2).round().astype(int)


def _describe_streak_look(look: BallLook, crop: NDArray[np.int64]) -> BallLook:
    """One picture for `run_streaks`: its place, the part needed and its camera."""
    view = look["view"]
    camera = [*view.pos, *np.ravel(view.R), view.f, view.k1]
    place = {key: look[key] for key in ("shot", "frame", "n", "t")}
    return dict(place, crop=crop, camera=camera)


def run_streaks(
    self, image: list[Any], look: list[BallLook], flight: dict[str, list[float]]
) -> dict[str, Any]:
    """Blurred balls along a rough flight (live/ball.py `streaks`, no model).

    image, look: the crops, each a `WorkflowImageData` that was JPEG once more, and for each what
    `_choose_streak_looks` said, with the `corner` it was cut at.
    flight: {start in metres, velocity in m/s}.
    Returns `streaks`: [{shot, frame, found}], only the pictures with a blurred ball.
    """
    ball_module = _live().ball
    start, velocity = np.array(flight["start"]), np.array(flight["velocity"])
    looks = [
        dict(place, grey=_paste_crop_into_picture(crop.numpy_image, place["corner"]),
             view=ball_module.camera_view(place["shot"], place["camera"], 1.0))
        for crop, place in zip(image, look)
    ]
    rows = []
    for searched in looks:
        if searched["n"] < FIRST_STREAK_PICTURE:
            continue
        neighbours = [other for other in looks if _are_streak_neighbours(other, searched)]
        streaks = ball_module.streaks(searched, neighbours, start, velocity)
        if streaks:
            found = [dict(xy=streak["xy"], short=streak["short"], long=streak["long"])
                     for streak in streaks]
            rows.append(dict(shot=searched["shot"], frame=searched["frame"], found=found))
    return {"streaks": _as_plain_values(rows)}


def _paste_crop_into_picture(crop: NDArray[np.uint8], corner: list[float]) -> NDArray[np.uint8]:
    """A crop, shape (height, width, 3), back at its place in a black grey picture of full size."""
    width, height = FULL_SIZE
    picture = np.zeros((height, width), np.uint8)
    left, top = (int(edge) for edge in corner)
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    picture[top:top + grey.shape[0], left:left + grey.shape[1]] = grey
    return picture
