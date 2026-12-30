"""The goalkeeper, step 2: one 3D body per instant, and what the ball met.

The bodies are made with the scorer's machinery (long.py, `make_motion`) from the joints of
keeper_follow.py. The body to start from is solved by the chain's own step (pipeline/live/body3d.py) from the
views at the touch. Run on the upright and on the turned crops, to compare.
Writes out/keeper.json.
"""
from typing import NamedTuple

from shared import OUT, cameras as stored_cameras, np
import body3d
from clip import CLIP, SERIE_A
from file_io import read_json, read_pickle, rounded, write_json
from keeper_follow import find_keeper_touch
from long import (
    ANOTHER_MAN_CM, Stretch, compare_with_views, count_missing_joints, joint_misses_cm,
    make_motion, moments_of_other_men, pick_keys, part_stretch, view_for_body)
from scene_types import (
    HALF_GRAVITY, BallPoint, Body3D, JsonDict, Metres, Point3D, Points3D, PosesByShot, Seconds,
    Shot, Times, Vector3D, joints_as_array)
from views import SHOTS, CamerasByShot, load_cameras, nearest_frame

# Every number below was chosen by hand on this clip.

# Seconds from the shot on goal: the stretch with everything that two views see of him, and its
# parts, which are also made by themselves.
WHOLE_START, WHOLE_END = CLIP.keeper_stretch
PARTS = CLIP.keeper_parts
# In Serie A, shot 9 has ended by the parts that start after this.
SHOT_9_END, SHOTS_WITHOUT_9 = CLIP.keeper_late_views

# {name: the joints at its two ends}
LIMBS = {
    "left forearm": (7, 9),
    "right forearm": (8, 10),
    "left upper arm": (5, 7),
    "right upper arm": (6, 8),
    "left thigh": (11, 13),
    "right thigh": (12, 14),
    "left shin": (13, 15),
    "right shin": (14, 16),
}

# ---- The ball round his touch, seconds.
# The ball points held against his body: four steps of 0.02 s to each side.
LISTED_POINTS = 0.081
# The path before the touch: from just after the shot to just before the touch.
PATH_BEFORE_FROM = 0.02
BEFORE_TOUCH = 0.01
# The path after it, from and to, after the touch.
PATH_AFTER_FROM = 0.02
PATH_AFTER_TO = 0.25
# The two paths are followed over this stretch round the touch to find where they meet.
MEETING_FROM = -0.04
MEETING_TO = 0.06
MEETING_STEPS = 501
# How many of the nearest joints and limbs are written.
JOINTS_LISTED = 4
LIMBS_LISTED = 3
LIMBS_LISTED_AT_MEETING = 4


class BallPath(NamedTuple):
    """The ball's path on one side of the touch: a straight line with gravity's fall added."""

    times: Times  # of the points it was fitted to
    velocity: Vector3D  # at the touch
    place: Point3D  # at the touch
    miss: Metres  # the middle distance of the points from it


def main() -> None:
    """Makes his motion from both sets of joints; writes out/keeper.json."""
    cameras = load_cameras()
    stored = stored_cameras()
    touch_time, _ = find_keeper_touch()
    # In a clip in which he does not touch the ball there is nothing to say about a touch.
    ball = read_json(OUT / "ball_goal.json")["ball"] if CLIP is SERIE_A else None
    result = {}
    for name in ("keeper_joints_upright", "keeper_joints"):
        poses = read_pickle(OUT / (name + ".pkl"))
        motion = make_keeper(name, poses, cameras, stored, touch_time)
        if ball is not None:
            motion["deflection"] = describe_deflection(motion["whole"], ball, touch_time)
            print_deflection(motion["deflection"])
        result[name] = motion
    write_json(OUT / "keeper.json", result)


# ---- His motion

def make_keeper(
        title: str, poses: PosesByShot, cameras: CamerasByShot, stored: dict[Shot, JsonDict],
        touch_time: Seconds) -> JsonDict:
    """His motion, whole and in parts: {label of the stretch: motion}, and what was left out."""
    whole = Stretch("whole", WHOLE_START, WHOLE_END, touch_time)
    start_body = solve_start_body(title, poses, cameras, touch_time)
    motion = make_motion(whole, poses, cameras, start_body, stored)
    own_poses, left_out = without_other_men(motion, whole, poses, cameras)
    print("  left out, over %d cm from the others' body:" % ANOTHER_MAN_CM, left_out)

    result = {"left_out": left_out}
    for stretch in [whole, *part_stretches()]:
        motion = make_motion(stretch, own_poses, cameras, start_body, stored)
        made = describe_motion(motion, stretch, own_poses, cameras)
        print_motion(stretch.label, made)
        result[stretch.label] = made
    return result


def part_stretches() -> list[Stretch]:
    """The parts, each with the views that have pictures then."""
    return [
        part_stretch(start, end, SHOTS if start < SHOT_9_END else SHOTS_WITHOUT_9)
        for start, end in PARTS
    ]


def solve_start_body(
        title: str, poses: PosesByShot, cameras: CamerasByShot, touch_time: Seconds) -> Body3D:
    """His body at the touch, from the views that have a pose of him then."""
    frames = {shot: nearest_frame(shot, touch_time) for shot in SHOTS}
    views = [
        view_for_body(shot, frame, poses, cameras)
        for shot, frame in frames.items() if frame in poses[shot]
    ]
    body = body3d.solve(views)
    print(title, "body at the touch:", body["verdict"], str(body["why"])[:300])
    return joints_as_array(body["joints"])


def without_other_men(
        motion: JsonDict, stretch: Stretch, poses: PosesByShot,
        cameras: CamerasByShot) -> tuple[PosesByShot, dict[str, list[Seconds]]]:
    """His poses without the pictures whose pose is another man's, and the times of those.

    Unlike long.py's `drop_other_men`, this leaves the pictures on both sides in.
    """
    own_poses = {shot: dict(shot_poses) for shot, shot_poses in poses.items()}
    times = [time + stretch.middle for time in motion["times"]]
    rows = compare_with_views(motion["joints"], times, poses, cameras)
    left_out = {}
    for shot, seconds in moments_of_other_men(rows):
        frame = nearest_frame(shot, seconds)
        if frame in own_poses[shot]:
            del own_poses[shot][frame]
            left_out.setdefault(str(shot), []).append(round(seconds, 2))
    return own_poses, left_out


def describe_motion(
        motion: JsonDict, stretch: Stretch, poses: PosesByShot,
        cameras: CamerasByShot) -> JsonDict:
    """A stretch's motion for the JSON file, its times now seconds from the shot on goal."""
    times = [round(time + stretch.middle, 4) for time in motion["times"]]
    if not times:
        return dict(verdict=motion["verdict"], why=motion["why"], times=[], checks={})
    bodies = motion["joints"]
    return dict(
        verdict=motion["verdict"],
        why=motion["why"],
        times=times,
        joints=bodies,
        checks=motion["checks"],
        rows=compare_with_views(bodies, times, poses, cameras) if bodies else [],
        views=[pick_keys(view, ("shot", "used", "why", "miss_cm")) for view in motion["views"]],
    )


def print_motion(label: str, made: JsonDict) -> None:
    """One stretch in the terminal, with the checks it failed."""
    times = made["times"]
    if not times:
        print("  ", label, made["verdict"], made["why"])
        return
    misses = joint_misses_cm(made["rows"])
    failed = {
        name: str(check["value"])[:260] for name, check in made["checks"].items()
        if check["ok"] is False and name != "views at each instant"
    }
    print("  ", label, made["verdict"], times[0], times[-1], len(times),
          "miss %.1f / %.1f" % (np.median(misses), max(misses)) if misses else "",
          "missing", count_missing_joints(made["joints"] or []),
          [(view["shot"], view.get("miss_cm"), view["why"]) for view in made["views"]],
          "\n       failed:", failed)


# ---- What the ball met

def describe_deflection(whole: JsonDict, ball: list[BallPoint], touch_time: Seconds) -> JsonDict:
    """The ball's path before and after his touch, and what of his body is where they meet."""
    points = {point["t"]: np.array(point["xyz"]) for point in ball}
    before = fit_path(points, PATH_BEFORE_FROM, touch_time - BEFORE_TOUCH, touch_time)
    after = fit_path(
        points, touch_time + PATH_AFTER_FROM, touch_time + PATH_AFTER_TO, touch_time)
    before_facts = describe_path(before)
    after_facts = describe_path(after)
    return dict(
        where_the_paths_meet=describe_meeting(before, after, whole, touch_time),
        nearest=[
            describe_ball_at_body(points[time], time, whole)
            for time in sorted(points) if abs(time - touch_time) <= LISTED_POINTS
        ],
        before=before_facts,
        after=after_facts,
        turned_by_deg=angle_between(before_facts["ms"], after_facts["ms"]),
    )


def fit_path(
        points: dict[Seconds, Point3D], start: Seconds, end: Seconds,
        touch_time: Seconds) -> BallPath:
    """The path through the ball points from `start` to `end`, given at the touch."""
    times = np.array([time for time in sorted(points) if start <= time <= end])
    since_touch = times - touch_time
    # With gravity's fall taken out, what is left is a straight line.
    places = np.array([points[time] for time in times])
    places[:, 2] += HALF_GRAVITY * since_touch ** 2
    line = np.polyfit(since_touch, places, 1)
    velocity, place = line
    misses = places - np.polyval(line, 0) - np.outer(since_touch, velocity)
    return BallPath(times, velocity, place, float(np.median(np.linalg.norm(misses, axis=1))))


def places_on_path(path: BallPath, times: Times, touch_time: Seconds) -> Points3D:
    """Where the ball is on a path at some times, gravity's fall included."""
    fall = np.array([0, 0, -HALF_GRAVITY])
    return np.array([
        path.place + path.velocity * (time - touch_time) + fall * (time - touch_time) ** 2
        for time in times
    ])


def describe_path(path: BallPath) -> JsonDict:
    """One path for the JSON file: its velocity, and that as speed, climb and heading."""
    along_x, along_y, upwards = path.velocity
    ground_speed = np.linalg.norm(path.velocity[:2])
    return dict(
        from_s=float(path.times[0]),
        to_s=float(path.times[-1]),
        points=len(path.times),
        ms=rounded(path.velocity, 1),
        speed_ms=round(float(np.linalg.norm(path.velocity)), 1),
        rise_deg=round(float(np.degrees(np.arctan2(upwards, ground_speed))), 1),
        heading_deg=round(float(np.degrees(np.arctan2(along_y, along_x))), 1),
        off_line_cm=round(100 * path.miss, 1),
    )


def angle_between(first: list[float], second: list[float]) -> float:
    """The angle between two velocities, degrees."""
    cosine = float(np.dot(first, second) / np.linalg.norm(first) / np.linalg.norm(second))
    return round(float(np.degrees(np.arccos(cosine))), 1)


def describe_meeting(
        before: BallPath, after: BallPath, whole: JsonDict, touch_time: Seconds) -> JsonDict:
    """Where the two paths come nearest each other, and what of his body is there.

    Between two pictures the ball moves 0.3 m, so the points alone say too little.
    """
    times = np.linspace(touch_time + MEETING_FROM, touch_time + MEETING_TO, MEETING_STEPS)
    places_before = places_on_path(before, times, touch_time)
    places_after = places_on_path(after, times, touch_time)
    gaps = np.linalg.norm(places_before - places_after, axis=1)
    nearest = int(np.argmin(gaps))
    ball = (places_before[nearest] + places_after[nearest]) / 2
    body = body_between(whole, times[nearest])
    # KNOWN ISSUE (2026-12-28): missing joints and limbs are not taken out here, as they are in
    # `describe_ball_at_body`. Their distance is NaN, and sorting numbers with NaN among them gives
    # no fixed order, so a joint or limb that is not the nearest can be listed as if it were.
    return dict(
        t=round(float(times[nearest]), 3),
        paths_apart_cm=round(100 * float(gaps[nearest]), 1),
        ball=rounded(ball, 2),
        joints=nearest_first(joint_distances(body, ball), JOINTS_LISTED),
        limbs=nearest_first(limb_distances(body, ball), LIMBS_LISTED_AT_MEETING),
    )


def body_between(whole: JsonDict, time: Seconds) -> Body3D:
    """His body at a time, taken in proportion between the two bodies either side."""
    times = np.array(whole["times"])
    index_after = int(np.clip(np.searchsorted(times, time), 1, len(times) - 1))
    time_before, time_after = times[index_after - 1], times[index_after]
    share_after = (time - time_before) / (time_after - time_before)
    body_before = joints_as_array(whole["joints"][index_after - 1])
    body_after = joints_as_array(whole["joints"][index_after])
    return body_before * (1 - share_after) + body_after * share_after


def describe_ball_at_body(ball: Point3D, time: Seconds, whole: JsonDict) -> JsonDict:
    """One ball point, and the joints and limbs nearest it in the body made nearest that time."""
    times = np.array(whole["times"])
    nearest = int(np.argmin(np.abs(times - time)))
    body = joints_as_array(whole["joints"][nearest])
    return dict(
        t=time,
        body_t=float(times[nearest]),
        ball=rounded(ball, 2),
        joints=nearest_first(known_only(joint_distances(body, ball)), JOINTS_LISTED),
        limbs=nearest_first(known_only(limb_distances(body, ball)), LIMBS_LISTED),
    )


def joint_distances(body: Body3D, ball: Point3D) -> dict[str, Metres]:
    """How far the ball is from each joint; NaN where the joint is missing."""
    return {
        name: float(np.linalg.norm(joint - ball)) for name, joint in zip(body3d.NAMES, body)}


def limb_distances(body: Body3D, ball: Point3D) -> dict[str, Metres]:
    """How far the ball is from each limb; NaN where one of its ends is missing."""
    return {
        name: distance_to_limb(ball, body[start], body[end])
        for name, (start, end) in LIMBS.items()
    }


def known_only(distances: dict[str, Metres]) -> dict[str, Metres]:
    """The distances without those that are NaN."""
    return {name: distance for name, distance in distances.items() if not np.isnan(distance)}


def distance_to_limb(point: Point3D, start: Point3D, end: Point3D) -> Metres:
    """From a point to the nearest place on the straight line between two joints."""
    along = end - start
    share = np.clip(np.dot(point - start, along) / np.dot(along, along), 0, 1)
    return float(np.linalg.norm(point - start - share * along))


def nearest_first(distances: dict[str, Metres], count: int) -> list[list[str | float]]:
    """The `count` smallest distances as [name, metres], nearest first."""
    names = sorted(distances, key=distances.get)[:count]
    return [[name, round(distances[name], 2)] for name in names]


def print_deflection(deflection: JsonDict) -> None:
    """The ball against his body in the terminal: point by point, then the paths."""
    for point in deflection["nearest"]:
        print("  ", point)
    print("  ", {name: value for name, value in deflection.items() if name != "nearest"})


if __name__ == "__main__":
    main()
