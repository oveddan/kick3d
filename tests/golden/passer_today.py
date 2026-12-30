"""The functions the original pipeline/passer/ scripts had, in terms of the refactored ones.

A refactored function is found by its name, first in the script it came from, then in the scripts
with the same first word (`resync` was divided into several), then in the shared ones. So a move of
a function needs no change here.

Only imported when the source tree has the refactored scripts (see `function_of` in
passer_scenarios.py). Each function here repacks arguments and answers and calculates nothing.
Where the original also returned values that no caller used, and the refactor dropped, None stands
in their place; those are compared in an advisory scenario only."""
import importlib
import re
import types
from collections.abc import Callable
from typing import Any
from unittest import mock

import numpy as np
from numpy.typing import NDArray

import names

Point3D = NDArray[np.float64]           # shape (3,), metres in the pitch frame
Points3D = NDArray[np.float64]          # shape (count, 3), the same
Numbers = NDArray[np.float64]           # shape (count,): times in seconds, or frame numbers
LinePair = tuple[Point3D, Point3D]      # camera place and unit direction, as the original had it
Rows = dict[int, list[dict[str, Any]]]  # {shot: people seen in it}
# A result row of the original scripts, whose shape differs from script to script.
Row = dict[str, Any]
Anything = Any                          # a function or class of the refactored scripts

SHARED_FILES = ("views", "scene_types", "picture_geometry", "file_io", "matching")


# ---- finding the refactored functions
class Script:
    """What was one script in the original, wherever its parts are now."""

    def __init__(self, stem: str) -> None:
        """stem: the original file name without .py."""
        self.stem = stem

    def home_of(self, name: str) -> types.ModuleType:
        """The module that defines a name today."""
        defined = re.compile(r"^(?:(?:def|class) %s\b|%s\s*[=:])" % (name, name), re.MULTILINE)
        for file in self._files():
            path = names.SOURCE / "pipeline/passer" / (file + ".py")
            if path.is_file() and defined.search(path.read_text()):
                return importlib.import_module(file)
        raise names.NameNotFound("NAME LOOKUP: pipeline/passer/%s.py and its parts have no `%s`"
                                 % (self.stem, name))

    def _files(self) -> list[str]:
        """Where to look, in order."""
        family = (names.SOURCE / "pipeline/passer").glob(self.stem.split("_")[0] + "*.py")
        return [self.stem, *sorted(path.stem for path in family), *SHARED_FILES]

    def __getattr__(self, name: str) -> Anything:
        """The function, class or constant itself."""
        return getattr(self.home_of(name), name)


back_touch, goal_ball, goal_look = Script("back_touch"), Script("goal_ball"), Script("goal_look")
keeper, long_fill, long_scene = Script("keeper"), Script("long_fill"), Script("long_scene")
others, others_follow, long = Script("others"), Script("others_who"), Script("long")
resync, touches, views = Script("resync"), Script("touches"), Script("views")


def _nearest_point(pairs: list[LinePair]) -> Point3D:
    """goal_look.meet and long_fill.meet."""
    return views.nearest_point_to_lines([views.SightLine(*pair) for pair in pairs])


def _distance_to_line(point: Point3D, pair: LinePair) -> float:
    """goal_look.off."""
    return views.distance_to_line(point, views.SightLine(*pair))


# ---- touches
def _as_row(change: Anything) -> Row:
    """A change of speed as the dictionary the original kept."""
    return {"i": change.index, "t": change.time, "before": change.velocity_before,
            "after": change.velocity_after, "change": change.size, "miss": change.miss}


def _as_change(row: Row) -> Anything:
    """The way back."""
    return touches.SpeedChange(*(row[key] for key in ("i", "t", "before", "after", "change",
                                                      "miss")))


def _scan(times: Numbers, places: Points3D, window: float) -> list[Row]:
    """touches.scan."""
    return [_as_row(change) for change in touches.speed_changes(times, places, window)]


def _pick(rows: list[Row], window: float, change: float) -> list[Row]:
    """touches.pick."""
    changes = [_as_change(row) for row in rows]
    return [_as_row(one) for one in touches.strongest_changes(changes, window, change)]


def _is_bounce(row: Row, height: float) -> bool:
    """touches.is_bounce."""
    return touches.is_bounce(_as_change(row), height)


def _ankles(player: Row, joint_names: list[str], instant: float, ball: Point3D) -> float | None:
    """touches.ankles; the names of the joints are no longer asked for."""
    return touches.nearer_ankle_distance(player, instant, ball)


# ---- resync
def _broken(frames: Numbers, pixels: NDArray[np.float64], kink: float) -> tuple:
    """resync.broken: misfits, (coefficients), cost, (the matrix)."""
    fit = resync.fit_broken_curve(resync.Track(frames, pixels), kink)
    return fit.misfits, None, fit.cost, None


def _kink(frames: Numbers, pixels: NDArray[np.float64], middle: float) -> tuple:
    """resync.kink; its last three values were put together in the caller since."""
    track = resync.Track(frames, pixels)
    moment = resync.find_kink(track, middle)
    fit = resync.fit_broken_curve(track, moment)
    middle_misfit = float(np.sqrt(np.median((fit.misfits ** 2).sum(1))))
    return (moment, resync.kink_error(track, fit, middle), middle_misfit, np.float64(fit.turn),
            len(frames))


def _offsets(kinks: dict[str, dict[int, Row]],
             events: tuple[str, ...] = ("pass", "trap", "shot", "bounce")) -> tuple:
    """resync.offsets: lateness of each view, (time of each event)."""
    with mock.patch.object(resync.home_of("CLOCK_EVENTS"), "CLOCK_EVENTS", events):
        return resync.clocks_from_kinks(kinks), None


def _sides(points: dict[float, Point3D], touch: float) -> tuple[Callable, list]:
    """resync.sides."""
    curves = resync.fit_curves(points, touch, is_near_only=True)

    def place_at(seconds: float) -> Point3D:
        """The place on the curve before or after the touch."""
        return resync.place_on_curves(curves, seconds)
    return place_at, [curves.before, curves.after]


def _flight_check(points: dict[float, Point3D]) -> tuple:
    """resync.flight_check: off the flight, scatter, how sure, (start and speed)."""
    check = resync.flight_check(points)
    return check.off, check.scatter, check.sure, None


# ---- goal_ball, keeper, others
def _mover(points: Row) -> Callable:
    """goal_ball.mover."""
    path = goal_ball.ball_path(points)

    def velocity(seconds: float) -> Point3D:
        """The ball's velocity."""
        return goal_ball.velocity_at(path, seconds)
    return velocity


def _met(motion: Row, ball: list[Row], touch: float) -> Row:
    """keeper.met."""
    return keeper.describe_deflection(motion["whole"], ball, touch)


def _fit(camera: Any, joints: NDArray[np.float64], body: Points3D) -> tuple[float, float]:
    """others.fit; `camera` is an object of pipeline/live/cam."""
    return (others.distance_from_body(camera, joints, body),
            views.pixels_per_metre(camera, np.nanmean(body, 0)))


def _near(bodies: tuple[Numbers, list], seconds: float) -> Points3D | None:
    """others.near."""
    return others.body_at(others.Bodies(*bodies), seconds)


# ---- the motion step for other men
def _start(poses: Row, cameras: Row, start: float, end: float) -> tuple[float | None, Row | None]:
    """others.start, of whose second value only the joints were read."""
    found = others.find_start_body(poses, cameras, start, end)
    return (None, None) if found is None else (found.time, {"joints": found.body})


def _one(man: str, start: float, end: float, middle: float, poses: Row, cameras: Row,
         body: Points3D, stored: Row, shots: tuple[int, ...] = (0, 8, 6, 9)) -> Row:
    """long.one."""
    stretch = long.Stretch("a stretch", start, end, middle, shots)
    return long.make_motion(stretch, poses[man], cameras, body, stored)


def _make(man: str, poses: Row, cameras: Row, stored: Row, start: float, end: float, middle: float,
          body: Points3D) -> Row | None:
    """others.make."""
    planned = others.Planned(long.Stretch("a stretch", start, end, middle), body)
    return others.BodyMaker(cameras, stored).make(poses[man], planned)


def _solve_keeper(poses: Row, cameras: Row, stored: Row, touch: float, title: str) -> Row:
    """keeper.solve."""
    return keeper.make_keeper(title, poses, cameras, stored, touch)


# ---- people in several views
def _unmatched(seen: Rows, matches: list) -> dict[int, list[int]]:
    """{shot: people no match uses}"""
    used = {sighting for match in matches for sighting in match.group.items()}
    return {shot: [place for place in range(len(rows)) if (shot, place) not in used]
            for shot, rows in seen.items()}


def _person_at_ball(row: Row) -> Anything:
    """One row as back_touch.py keeps it now."""
    return back_touch.Person([], views.SightLine(row["pos"], row["hip"]), row["rays"])


def _together_at_ball(seen: Rows) -> tuple:
    """back_touch.together."""
    people = {shot: [_person_at_ball(row) for row in rows] for shot, rows in seen.items()}
    matches = back_touch.match_people(people)
    return ([(match.hips, match.miss, match.group) for match in matches],
            _unmatched(seen, matches))


def _ankles_at_ball(seen: Rows, who: dict[int, int]) -> list[Row]:
    """back_touch.ankles."""
    members = {shot: _person_at_ball(seen[shot][place]) for shot, place in who.items()}
    return [{"xyz": ankle.place, "miss": ankle.miss, "views": ankle.views}
            for ankle in back_touch.ankles_in_3d(members)]


def _person_followed(row: Row) -> Anything:
    """One row as others_follow.py keeps it now."""
    line = views.SightLine(row["pos"], row["hip"])
    return others_follow.Person(None, None, 0, line, row["foot"], None, [])


def _together_followed(seen: Rows) -> tuple:
    """others_follow.together."""
    people = {shot: [_person_followed(row) for row in rows] for shot, rows in seen.items()}
    matches = others_follow.match_people(people)
    used = {sighting for match in matches for sighting in match.group.items()}
    return [(match.hips, match.group, match.feet_apart, match.hips_miss)
            for match in matches], used


def _place(pairs: list[LinePair]) -> Point3D:
    """long_fill.place."""
    return long_fill.place_of_hips([views.SightLine(*pair) for pair in pairs])


# {(original file, original name): function with the original arguments and answer}
REPACKED: dict[tuple[str, str], Callable] = {
    ("touches", "scan"): _scan, ("touches", "pick"): _pick, ("touches", "is_bounce"): _is_bounce,
    ("touches", "ankles"): _ankles, ("resync", "broken"): _broken, ("resync", "kink"): _kink,
    ("resync", "offsets"): _offsets, ("resync", "sides"): _sides,
    ("resync", "flight_check"): _flight_check, ("goal_look", "meet"): _nearest_point,
    ("goal_look", "off"): _distance_to_line, ("goal_ball", "mover"): _mover,
    ("others", "start"): _start, ("others", "make"): _make, ("long", "one"): _one,
    ("keeper", "solve"): _solve_keeper, ("keeper", "met"): _met, ("others", "fit"): _fit,
    ("others", "near"): _near,
    ("others_follow", "together"): _together_followed,
    ("back_touch", "together"): _together_at_ball, ("back_touch", "ankles"): _ankles_at_ball,
    ("long_fill", "meet"): _nearest_point, ("long_fill", "place"): _place}
# Only renamed or moved: {(original file, original name): (script, name today)}.
RENAMED: dict[tuple[str, str], tuple[Script, str]] = {
    ("touches", "side"): (touches, "fit_free_flight"),
    ("touches", "noise"): (touches, "speed_change_error"),
    ("touches", "find"): (touches, "find_touches"),
    ("touches", "compare"): (touches, "compare_with_known"),
    ("touches", "start"): (touches, "describe_first_point"),
    ("resync", "meeting"): (resync, "meet_at_touch"), ("goal_look", "agree"): (goal_look, "agree"),
    ("goal_ball", "facts"): (goal_ball, "path_facts"),
    ("keeper", "body"): (views, "joints_as_array"),
    ("keeper", "to_limb"): (keeper, "distance_to_limb"),
    ("others", "body"): (views, "joints_as_array"),
    ("others_follow", "known"): (others_follow, "hips_of_players"),
    ("others_follow", "link"): (others_follow, "link_spots"),
    ("back_touch", "chosen"): (back_touch, "distances_to_scene_players"),
    ("long_scene", "player"): (long_scene, "player_from_motion"),
    ("resync", "shared_time"): (resync, "shared_time")}


def adapted(stem: str, original_name: str) -> Callable | None:
    """The function of the original pipeline/passer/<stem>.py, or None if nothing about it changed."""
    if (stem, original_name) in RENAMED:
        script, name = RENAMED[stem, original_name]
        return getattr(script, name)
    return REPACKED.get((stem, original_name))
