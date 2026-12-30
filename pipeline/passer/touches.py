"""Who touched the ball, and when, from the stored 3D ball and players alone? A feasibility check.

At each instant the ball's points in a short window before it, and in one after it, are each fitted
with free flight (gravity and drag known; place and speed free). The two velocities at that instant
should be equal. Where they differ by more than SPEED_CHANGE_LIMIT, something touched the ball.
Low down, with the ball turning from falling to rising and no more sideways change than grass
friction can give, it is a bounce. The toucher is the tracked player whose nearer ankle is within
ANKLE_REACH of the ball. The hand-made events are read only to compare at the end.

Offline, no paid calls. Ball and players are put together here from the files long_scene.py merges,
as back_touch.py does for the ball, so the long scene need not have been built.
Writes out/touches.json.

    pipeline/workflow/.venv/bin/python -B pipeline/passer/touches.py
"""
from pathlib import Path
from typing import NamedTuple

import numpy as np

from long_scene import player_from_motion
from file_io import read_json, rounded, write_json
from scene_types import (
    ANKLES, BALL_RADIUS, GRAVITY, BallPoint, Body3D, JsonDict, Metres, Point3D, Points3D, Scene,
    ScenePlayer, Seconds, Times, Vector3D, joints_as_array)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "passer/out"

# ---- The rule's settings: fixed from physics and point error before the first run.
# Seconds of ball points used on each side of an instant. That is 4 points where the ball was
# measured every 0.04 s and 7 where every 0.02 s; short enough that two touches 0.15 s apart stay
# apart.
WINDOW = 0.12
# Metres per second: a larger jump in velocity than this is a touch. Points are good to about 4 cm.
# If that is per axis, the change of speed is off by about 1.1 m/s (0.6 if it is in all, as in
# speed_change_error). This is three times 1.1, plus a little for spin, which is not modelled
# (at most about 5 m/s2, so 0.3 m/s over half a window).
SPEED_CHANGE_LIMIT = 3.5
# Metres from the ball to an ankle. Ankle to toe is about 0.2, the ball's radius 0.11, and the
# errors of ball and ankle together 0.1 to 0.2.
ANKLE_REACH = 0.5
# The most a bounce on grass can change the sideways speed, as a share of the upward change.
GRASS_FRICTION = 0.7
# Metres: the ball's centre must be this low for a bounce. Chosen by hand on this clip.
BOUNCE_HEIGHT = 0.2
# Metres: how far off a ball point is, in all (see SPEED_CHANGE_LIMIT).
POINT_ERROR = 0.04

# ---- Free flight.
GRAVITY_VECTOR = np.array([0, 0, -GRAVITY])
AIR_DENSITY = 1.2  # kg per cubic metre
DRAG_NUMBER = 0.25  # of a football in flight, no unit
BALL_MASS = 0.43  # kg
# Slowing by air, per metre: multiply by speed squared to get metres per second squared.
DRAG = 0.5 * AIR_DENSITY * DRAG_NUMBER * np.pi * BALL_RADIUS ** 2 / BALL_MASS
# Drag depends on the speed that is being fitted, so the fit is repeated; four rounds settle it.
FLIGHT_FIT_ROUNDS = 4

# ---- Choosing the points on each side of an instant.
# Seconds: rounding in the stored times must not push a point out of the window ...
WINDOW_SLACK = 1e-3
# ... nor push the point at the instant itself out of either side.
INSTANT_SLACK = 1e-6
FEWEST_POINTS = 3  # on a side: two always fit a straight line, so they say nothing
SMALLEST_SHARE_OF_WINDOW = 0.6  # the points must reach over this much of it; chosen by hand

# Seconds: a player's body is used only if one was made this near the instant.
NEAREST_BODY = 0.05

# ---- The comparison with what is known.
# Seconds: how near a known event a found one must be to count as it.
MATCH_TIME = 0.08
# (name, seconds from the shot, who touched it). A time of None is read from the scene's events.
# The other times were read off the ball's points and looked at in the pictures (goal_ball.py).
KNOWN_EVENTS = [
    ("trap", None, "scorer"),
    ("shot", None, "scorer"),
    ("keeper", 0.23, None),
    ("bounce", 1.165, "ground"),
    ("side net", 1.50, None),
]
# How this script words the known touchers that are not tracked players.
WORDS_FOR_OTHERS = {"ground": "the ground", None: "nobody we track"}

# ---- Other settings tried, to see how much the answer depends on the choice.
OTHER_WINDOWS = (0.08, 0.12, 0.20)  # seconds
OTHER_SPEED_CHANGES = (2.5, 3.5, 5.0)  # metres per second
OTHER_REACHES = (0.15, 0.3, 0.5, 0.8)  # metres
POINT_SPACINGS = (0.02, 0.04)  # seconds between ball points, as stored after and before the shot

# Seconds round the first ball point at which the players' ankles are listed: -0.4 to +0.2.
FIRST_POINT_OFFSETS = np.arange(-0.4, 0.21, 0.1)


class Flight(NamedTuple):
    """A free flight at one instant."""

    place: Point3D
    velocity: Vector3D
    miss: Metres  # how far the points it was fitted to are from it, rms


class SpeedChange(NamedTuple):
    """The jump in the ball's velocity at one of its points."""

    index: int  # of the point in the ball's path
    time: Seconds
    velocity_before: Vector3D
    velocity_after: Vector3D
    size: float  # of the change, m/s
    miss: Metres  # the worse miss of the two flights fitted


def fit_free_flight(times: Times, positions: Points3D, instant: Seconds) -> Flight:
    """The free flight nearest some ball points, given at `instant`."""
    seconds = times - instant
    # Start from a straight line; its slope is the first guess of the velocity.
    velocity = np.polyfit(seconds, positions, 1)[0]
    line_terms = np.c_[np.ones_like(seconds), seconds]
    for _ in range(FLIGHT_FIT_ROUNDS):
        acceleration = GRAVITY_VECTOR - DRAG * np.linalg.norm(velocity) * velocity
        # With the bend from gravity and drag taken out, what is left is a straight line.
        bend = 0.5 * acceleration * seconds[:, None] ** 2
        place_and_velocity, *_ = np.linalg.lstsq(line_terms, positions - bend, rcond=None)
        velocity = place_and_velocity[1]
    misses = line_terms @ place_and_velocity + bend - positions
    miss = float(np.sqrt(np.mean(np.sum(misses ** 2, 1))))
    return Flight(place_and_velocity[0], velocity, miss)


def speed_change_error(spacing: Seconds, window: Seconds) -> float:
    """How wrong the change of speed can be (one standard deviation, all axes together, m/s).

    spacing: seconds between ball points, each off by POINT_ERROR; window: seconds on each side.
    """
    seconds = np.arange(0, window + INSTANT_SLACK, spacing)
    return POINT_ERROR * np.sqrt(2 / np.sum((seconds - seconds.mean()) ** 2))


def speed_changes(times: Times, positions: Points3D, window: Seconds) -> list[SpeedChange]:
    """The jump in the ball's velocity at every instant that has enough points on both sides.

    window: how far the points used reach on each side.
    """
    changes = []
    for index, instant in enumerate(times):
        is_before = (times >= instant - window - WINDOW_SLACK) & (times <= instant + INSTANT_SLACK)
        is_after = (times <= instant + window + WINDOW_SLACK) & (times >= instant - INSTANT_SLACK)
        if not has_both_sides(times[is_before], times[is_after], instant, window):
            continue
        before = fit_free_flight(times[is_before], positions[is_before], instant)
        after = fit_free_flight(times[is_after], positions[is_after], instant)
        changes.append(SpeedChange(
            index=index,
            time=float(instant),
            velocity_before=before.velocity,
            velocity_after=after.velocity,
            size=float(np.linalg.norm(after.velocity - before.velocity)),
            miss=max(before.miss, after.miss),
        ))
    return changes


def has_both_sides(
        times_before: Times, times_after: Times, instant: Seconds, window: Seconds) -> bool:
    """Whether there are enough points, reaching far enough, on both sides of an instant.

    False near the ends of the track, where there is no before or no after.
    """
    if min(len(times_before), len(times_after)) < FEWEST_POINTS:
        return False
    shorter_reach = min(instant - times_before[0], times_after[-1] - instant)
    return shorter_reach >= SMALLEST_SHARE_OF_WINDOW * window


def strongest_changes(
        changes: list[SpeedChange], window: Seconds, limit: float) -> list[SpeedChange]:
    """The changes of at least `limit` m/s, none within `window` seconds of a stronger one."""
    kept = []
    for candidate in sorted(changes, key=lambda change: -change.size):
        is_apart = all(abs(candidate.time - other.time) > window for other in kept)
        if candidate.size >= limit and is_apart:
            kept.append(candidate)
    return sorted(kept, key=lambda change: change.time)


def is_bounce(change: SpeedChange, ball_height: Metres) -> bool:
    """Whether a change of velocity can be the grass alone. ball_height: of its centre."""
    velocity_change = change.velocity_after - change.velocity_before
    turns_upwards = change.velocity_before[2] < 0 < change.velocity_after[2]
    sideways_change = np.linalg.norm(velocity_change[:2])
    most_from_friction = GRASS_FRICTION * abs(velocity_change[2])
    return bool(
        ball_height <= BOUNCE_HEIGHT and turns_upwards and sideways_change <= most_from_friction)


def nearer_ankle_distance(player: ScenePlayer, instant: Seconds, ball: Point3D) -> Metres | None:
    """From the ball to a player's nearer ankle, or None where he or his ankles are not known."""
    return nearest_joint_distance(player, instant, ball, ANKLES)


def nearest_joint_distance(
        player: ScenePlayer, instant: Seconds, ball: Point3D,
        joints: list[int]) -> Metres | None:
    """From the ball to the nearest of a player's `joints`, or None where none is known."""
    body = body_at(player, instant)
    if body is None:
        return None
    distances = np.linalg.norm(body[joints] - ball, axis=1)
    if np.isnan(distances).all():
        return None
    return float(np.nanmin(distances))


def body_at(player: ScenePlayer, instant: Seconds) -> Body3D | None:
    """A player's body at an instant, taken in proportion between the two bodies either side.

    If only one of them is within NEAREST_BODY, that one; None if neither is.
    """
    body_times = np.array(player["times"])
    index_after = int(np.searchsorted(body_times, instant))
    nearby = [
        index for index in (index_after - 1, index_after)
        if 0 <= index < len(body_times) and abs(body_times[index] - instant) <= NEAREST_BODY
    ]
    bodies = [joints_as_array(player["joints"][index]) for index in nearby]
    if len(bodies) < 2:
        return bodies[0] if bodies else None
    time_before, time_after = body_times[nearby]
    share_after = (instant - time_before) / (time_after - time_before)
    return bodies[0] * (1 - share_after) + bodies[1] * share_after


def ball_arrays(ball: list[BallPoint]) -> tuple[Times, Points3D]:
    """The ball's points as two arrays."""
    times = np.array([point["t"] for point in ball])
    positions = np.array([point["xyz"] for point in ball])
    return times, positions


def find_touches(
        scene: Scene, window: Seconds = WINDOW, limit: float = SPEED_CHANGE_LIMIT,
        reach: Metres = ANKLE_REACH) -> list[JsonDict]:
    """Every touch and bounce the rule finds in a scene, in order of time, with who made it.

    limit: m/s. Returns dictionaries ready for the JSON file.
    """
    times, positions = ball_arrays(scene["ball"])
    changes = speed_changes(times, positions, window)
    return [
        describe_touch(change, positions[change.index], scene, reach)
        for change in strongest_changes(changes, window, limit)
    ]


def describe_touch(
        change: SpeedChange, ball: Point3D, scene: Scene, reach: Metres) -> JsonDict:
    """One touch for the JSON file: when, how strong, and who was near enough to have made it."""
    ankle_distances = {
        player["role"]: nearer_ankle_distance(player, change.time, ball)
        for player in scene["players"]
    }
    bounce = is_bounce(change, ball[2])
    return dict(
        t=round(change.time, 3),
        kind="bounce" if bounce else "touch",
        change_ms=round(change.size, 1),
        before_ms=rounded(change.velocity_before, 1),
        after_ms=rounded(change.velocity_after, 1),
        ball_height_m=round(float(ball[2]), 2),
        flight_miss_cm=round(100 * change.miss, 1),
        ankle_m={
            role: "not tracked then" if distance is None else round(distance, 2)
            for role, distance in ankle_distances.items()
        },
        who="the ground" if bounce else name_toucher(ankle_distances, reach),
    )


def name_toucher(ankle_distances: dict[str, Metres | None], reach: Metres) -> str:
    """The role of the player with the nearest ankle, or words for nobody within `reach`."""
    tracked = {role: metres for role, metres in ankle_distances.items() if metres is not None}
    if not tracked:
        return "nobody we track"
    nearest = min(tracked, key=tracked.get)
    return nearest if tracked[nearest] <= reach else "nobody we track"


def compare_with_known(found: list[JsonDict], scene: Scene) -> JsonDict:
    """Holds the touches found against KNOWN_EVENTS; each found touch can match one event only."""
    event_times = {event["name"]: event["t"] for event in scene["events"]}
    unmatched = list(found)
    hits = {}
    missed = []
    for name, listed_time, toucher in KNOWN_EVENTS:
        known_time = event_times.get(name, listed_time)
        touch = nearest_touch(unmatched, known_time)
        if touch is None:
            missed.append(name)
            continue
        unmatched.remove(touch)
        hits[name] = dict(
            t=touch["t"],
            known_t=known_time,
            who=touch["who"],
            right=touch["who"] == WORDS_FOR_OTHERS.get(toucher, toucher),
        )
    return dict(hits=hits, missed=missed, no_known_event=[touch["t"] for touch in unmatched])


def nearest_touch(found: list[JsonDict], known_time: Seconds) -> JsonDict | None:
    """The touch nearest a known time, or None if none is within MATCH_TIME."""
    nearby = [touch for touch in found if abs(touch["t"] - known_time) <= MATCH_TIME]
    return min(nearby, key=lambda touch: abs(touch["t"] - known_time), default=None)


def describe_first_point(scene: Scene) -> JsonDict:
    """What can be said of the first ball point, where there is no before: speed and ankles."""
    times, positions = ball_arrays(scene["ball"])
    first_time, first_place = times[0], positions[0]
    in_window = times <= first_time + WINDOW + WINDOW_SLACK
    flight = fit_free_flight(times[in_window], positions[in_window], first_time)
    ankles = {}
    for player in scene["players"]:
        distances = {}
        for instant in first_time + FIRST_POINT_OFFSETS:
            metres = nearer_ankle_distance(player, instant, first_place)
            distances[f"{instant:.2f}"] = None if metres is None else round(metres, 2)
        ankles[player["role"]] = distances
    return dict(
        t=round(float(first_time), 3),
        ball=rounded(first_place, 3),
        speed_after_ms=round(float(np.linalg.norm(flight.velocity)), 1),
        ankle_m=ankles,
    )


def scene_before_merge() -> Scene:
    """Ball, players, joint names and events as in the long scene, from long_scene.py's inputs."""
    scene = read_json(ROOT / "live/out/scenes/seriea-pass.json")
    before_pass = read_json(OUT / "back_ball.json")["points"]
    after_trap = read_json(OUT / "ball_goal.json")["ball"]
    motion = read_json(OUT / "long_motion.json")

    pass_to_trap = [point for point in scene["ball"] if point["t"] < after_trap[0]["t"]]
    scene["ball"] = before_pass + pass_to_trap + after_trap
    times, _ = ball_arrays(scene["ball"])
    assert (np.diff(times) > 0).all()

    scene["players"] = [
        player_from_motion(role, motion).player for role in ("passer", "scorer")]
    return scene


def try_other_settings(scene: Scene) -> list[JsonDict]:
    """The rule again with every pair of OTHER_WINDOWS and OTHER_SPEED_CHANGES."""
    results = []
    for window in OTHER_WINDOWS:
        for limit in OTHER_SPEED_CHANGES:
            found = find_touches(scene, window, limit)
            compared = compare_with_known(found, scene)
            wrong = [name for name, hit in compared["hits"].items() if not hit["right"]]
            results.append(dict(
                window_s=window,
                change_ms=limit,
                found=len(found),
                bounces=sum(touch["kind"] == "bounce" for touch in found),
                hits=list(compared["hits"]),
                missed=compared["missed"],
                no_known_event=compared["no_known_event"],
                wrong_name=wrong,
            ))
    return results


def names_at_other_reaches(scene: Scene) -> dict[str, list[str]]:
    """{ankle reach in metres: who is named for each touch}."""
    return {
        str(reach): [touch["who"] for touch in find_touches(scene, reach=reach)]
        for reach in OTHER_REACHES
    }


def error_table() -> dict[str, dict[str, float]]:
    """The expected error of the change of speed for each point spacing and window."""
    table = {}
    for spacing in POINT_SPACINGS:
        table[f"{spacing} s apart"] = {
            str(window): round(float(speed_change_error(spacing, window)), 2)
            for window in OTHER_WINDOWS
        }
    return table


def print_result(result: JsonDict, changes: list[SpeedChange]) -> None:
    """The result in the terminal, with the change of speed at every instant."""
    for touch in result["touches"]:
        print(touch)
    print(result["compared"])
    print(result["first_point"])
    print(result["error_of_change_ms"], result["testable"])
    for attempt in result["other_settings"]:
        print(attempt)
    print(result["other_reach"])
    every_change = [(round(change.time, 2), round(change.size, 1)) for change in changes]
    print("change of speed at every instant:", every_change)


def main() -> None:
    """Finds the touches, compares them with the known events and writes out/touches.json."""
    scene = scene_before_merge()
    found = find_touches(scene)
    changes = speed_changes(*ball_arrays(scene["ball"]), WINDOW)
    result = dict(
        settings=dict(
            window_s=WINDOW,
            change_ms=SPEED_CHANGE_LIMIT,
            reach_m=ANKLE_REACH,
            friction=GRASS_FRICTION,
            low_m=BOUNCE_HEIGHT,
            drag_per_m=round(DRAG, 4),
        ),
        error_of_change_ms=error_table(),
        testable=[round(changes[0].time, 3), round(changes[-1].time, 3)],
        touches=found,
        compared=compare_with_known(found, scene),
        first_point=describe_first_point(scene),
        other_settings=try_other_settings(scene),
        other_reach=names_at_other_reaches(scene),
    )
    write_json(OUT / "touches.json", result, indent=1)
    print_result(result, changes)


if __name__ == "__main__":
    main()
