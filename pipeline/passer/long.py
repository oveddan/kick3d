"""Both players through the pass, step 4: one 3D body per instant for each man.

Everything that two or more views see is used, with the chain's own motion step (pipeline/live/sequence.py,
`make`), called unchanged as motion.py does: cameras and clocks from outside. Only its class Shot is
replaced, by one that hands over the joints of long_fill.py. One set of cameras throughout
(long_cameras.py: refitted), one clock per view throughout (clocks.py, set at the pass).
Also run on each stretch by itself, for its own verdict. Writes out/long_motion.json.

keeper.py and others.py make their bodies with the functions of this file.
"""
from typing import Any, NamedTuple

from shared import OUT, cameras as stored_cameras, events, np
import ptz_track as track
import sequence
from clip import CLIP, SERIE_A
from file_io import read_json, read_pickle, write_json
from limb_sides import take_sides_of_legs, undo_trades
from ptz_track import Camera
from scene_types import (
    LEFT_RIGHT_PAIRS, Body3D, ExactFrame, FrameIndex, Joints2D, JsonDict, Metres, Point3D,
    PosesByShot, PosesInShot, Seconds, Shot, StoredBody, joints_as_array)
from views import (
    FRAMES_PER_SECOND, PASS_TIME, SHOTS, CamerasByShot, CamerasInShot, SightLine, distance_to_line,
    exact_frame, frames_either_side, frames_from_pass, hips_line, load_cameras, nearest_frame,
    nearest_point_to_lines, seconds_from_shot)

# Centimetres: a pose whose joints are this far from the body of the other views is another man's.
# It is about a body's width; chosen by hand on this clip.
ANOTHER_MAN_CM = 25
# Seconds: cameras are handed over for this much more than the stretch at both ends.
CAMERA_MARGIN = 0.1
# Metres: a joint further off than this counts as this far when the two ways of naming a left and
# right pair are compared, so that one wild joint does not decide.
MOST_COUNTED = 0.2
# Metres a second: with the left and right rule "window", `make` throws a body away if no foot of
# his moves faster near the middle, as a kicker's must. Most men here do not kick, so none is.
SLOWEST_FOOT_ALLOWED = 0.0
BODIES_PER_SECOND = FRAMES_PER_SECOND * CLIP.bodies_per_picture
# {`left_right_rule` of clip.py: the rules of `make` that a stretch is made with}
SIDES_OF_RULE = {"view": ("view",), "window": ("window",), "both": ("view", "window")}


class Stretch(NamedTuple):
    """A stretch of time a man's motion is made for; seconds from the shot on goal."""

    label: str
    start: Seconds
    end: Seconds
    middle: Seconds  # the instant the motion step counts from
    shots: tuple[Shot, ...] = SHOTS  # the views used


# {player: the stretch with everything that two views see of him}. The middles are the contacts.
WHOLE = {
    player: Stretch("whole", *start_end_middle)
    for player, start_end_middle in CLIP.whole_stretches.items()
}
# {player: further stretches}: his whole motion goes on in these, each from a body of its own.
MORE = {
    player: [
        Stretch("more, %.2f to %.2f" % (start, end), start, end, middle)
        for start, end, middle in CLIP.more_stretches.get(player, [])]
    for player in WHOLE
}
# {player: the parts that are also made by themselves, (start, end)}.
PARTS = CLIP.parts
# Serie A only: the scorer behind the goal, two views only, and a hole before it.
BEHIND_GOAL = Stretch("2.90 to 4.10", 2.90, 4.10, 3.50, (0, 8))


def main() -> None:
    """Makes both players' motion, whole and in parts; writes out/long_motion.json."""
    poses = read_pickle(OUT / "long_joints2.pkl")
    cameras = load_cameras()
    stored = stored_cameras()
    start_bodies = load_start_bodies()

    his_poses = {}
    left_out = {}
    for player in WHOLE:
        motion = make_motion(WHOLE[player], poses[player], cameras, start_bodies[player], stored)
        his_poses[player], dropped = drop_other_men(
            motion, WHOLE[player], poses[player], cameras)
        left_out.update({"%s, shot %d" % (player, shot): dropped[shot] for shot in dropped})
        for stretch in MORE[player]:
            body = solve_body(his_poses[player], cameras, stretch.middle)
            # It says which side is his left; which way he leans matters little.
            body = start_bodies[player] if body is None else body
            start_bodies[player, stretch.label] = body
            motion = make_motion(stretch, his_poses[player], cameras, body, stored)
            his_poses[player], dropped = drop_other_men(
                motion, stretch, his_poses[player], cameras)
            for shot, frames in dropped.items():
                left_out.setdefault("%s, shot %d" % (player, shot), []).extend(frames)
    print("pictures left out as another man:", left_out)

    result = {"left_out": left_out}
    for player in WHOLE:
        result[player] = {}
        for stretch in stretches_of(player):
            start_body = start_bodies.get((player, stretch.label), start_bodies[player])
            motion = make_motion(stretch, his_poses[player], cameras, start_body, stored)
            made = describe_motion(motion, stretch, his_poses[player], cameras)
            print_motion(player, stretch.label, made)
            if stretch in MORE[player]:
                made["start_body"] = body_for_json(start_body)  # show_support.py makes it again
            result[player][stretch.label] = made
    write_json(OUT / "long_motion.json", result)


def load_start_bodies() -> dict[str, Body3D]:
    """The body each player's motion starts from: at the pass (body.py), and at the shot."""
    at_shot = next(event for event in events() if event["step"] == "body3d")
    bodies = {"scorer": joints_as_array(at_shot["joints"])}
    if CLIP.passer_body_stored:
        at_pass = read_json(OUT / "body.json")["bodies"]["the repeats instead"]
        bodies["passer"] = joints_as_array(at_pass["joints"])
    elif "passer" in WHOLE:
        poses = read_pickle(OUT / "long_joints2.pkl")["passer"]
        bodies["passer"] = solve_body(poses, load_cameras(), WHOLE["passer"].middle)
    return bodies


def solve_body(poses: PosesByShot, cameras: CamerasByShot, seconds: Seconds) -> Body3D | None:
    """A man's body at one instant by the chain's own step, from the views that have him then.

    None if the step refuses it.
    """
    import body3d
    frames = {shot: nearest_frame(shot, seconds) for shot in SHOTS}
    solved = body3d.solve([
        view_for_body(shot, frame, poses, cameras)
        for shot, frame in frames.items() if frame in poses[shot]])
    if solved["verdict"] == "refused":
        print("no body at %.2f s: %s" % (seconds, solved["why"]))
        return None
    return joints_as_array(solved["joints"])


def stretches_of(player: str) -> list[Stretch]:
    """The whole, what goes on from it, the parts and, for the scorer, the one behind the goal."""
    parts = [part_stretch(start, end) for start, end in PARTS[player]]
    behind_goal = [BEHIND_GOAL] if player == "scorer" and CLIP is SERIE_A else []
    return [WHOLE[player], *MORE[player], *parts, *behind_goal]


def part_stretch(start: Seconds, end: Seconds, shots: tuple[Shot, ...] = SHOTS) -> Stretch:
    """A part, counted from its middle."""
    return Stretch("%.2f to %.2f" % (start, end), start, end, (start + end) / 2, shots)


# ---- The chain's motion step, with our cameras and joints

def make_motion(
        stretch: Stretch, poses: PosesByShot, cameras: CamerasByShot, start_body: Body3D,
        stored: dict[Shot, JsonDict]) -> JsonDict:
    """One 3D body per instant for one man: the answer of pipeline/live/sequence.py's `make`.

    poses: his; start_body: near his body at stretch.middle; stored: the camera events of the
    stored run, for their scores. Its times are seconds from stretch.middle.
    """
    middle_clock = (stretch.middle - PASS_TIME) * FRAMES_PER_SECOND
    # A view that has no picture at the middle, having begun later, is left out.
    middle_frames = {
        shot: frame for shot in stretch.shots
        if (frame := nearest_frame(shot, stretch.middle)) in cameras[shot]}
    views = [
        dict(
            shot=shot,
            frame=frame,
            range=[min(cameras[shot]), max(cameras[shot])],
            camera=track.to_json(cameras[shot][frame]),
            score=stored[shot]["score"],
        )
        for shot, frame in middle_frames.items()
    ]
    given_cameras = {
        shot: cameras_in_stretch(stretch, shot, cameras[shot], frame, middle_clock)
        for shot, frame in middle_frames.items()
    }
    body = dict(joints=body_for_json(start_body), views=[dict(shot=shot) for shot in middle_frames])

    original_class, original_slowest = sequence.Shot, sequence.window.STILL
    original_hole = sequence.LONGEST_HOLE
    sequence.Shot = shot_class_with(poses, cameras)
    sequence.window.STILL = SLOWEST_FOOT_ALLOWED
    sequence.LONGEST_HOLE = original_hole * CLIP.bodies_per_picture
    try:
        motion, *of_window = [
            sequence.make(
                None, views, body, None, BODIES_PER_SECOND, given_cameras,
                sides=sides,
                before=stretch.middle - stretch.start, after=stretch.end - stretch.middle)
            for sides in SIDES_OF_RULE[CLIP.left_right_rule]]
    finally:
        sequence.Shot, sequence.window.STILL = original_class, original_slowest
        sequence.LONGEST_HOLE = original_hole
    if of_window:
        return take_sides_of_legs(motion, of_window[0])
    return undo_trades(motion) if CLIP.left_right_rule == "window" else motion


def cameras_in_stretch(
        stretch: Stretch, shot: Shot, cameras: CamerasInShot, middle_frame: FrameIndex,
        middle_clock: float) -> dict[int, tuple[JsonDict, float]]:
    """One view's cameras for `make`: {frames from the middle: (camera, its time)}.

    middle_clock: the middle on the shared clock, frames from the pass. The times are in frames
    from the middle, with the lateness of the view in them, or in parts of a frame if the clip has
    more than one body for each (CLIP.bodies_per_picture).
    """
    earliest = stretch.start - CAMERA_MARGIN
    latest = stretch.end + CAMERA_MARGIN
    return {
        frame - middle_frame: (
            track.to_json(camera),
            (frames_from_pass(shot, frame) - middle_clock) * CLIP.bodies_per_picture)
        for frame, camera in cameras.items()
        if earliest <= seconds_from_shot(shot, frame) <= latest
    }


def body_for_json(body: Body3D) -> StoredBody:
    """A body as files keep it: None for a missing joint."""
    return [None if np.isnan(joint[0]) else list(joint) for joint in body]


def shot_class_with(poses: PosesByShot, cameras: CamerasByShot) -> type:
    """A stand-in for sequence.Shot that has its cameras and joints already and looks at nothing."""

    class ReadyShot:
        """Has the parts of sequence.Shot that `make` uses, under the same names."""

        # Any: `make` hands over its own objects, which are only kept or ignored here. `v` is the
        # name sequence.Shot and its users have for the view.
        def __init__(self, _video: Any, v: JsonDict, _body: Any, _fps: Any, _pool: Any,
                     hosted: Any = None, legs: Any = None) -> None:
            self.v = v
            self.shot = v["shot"]
            self.contact = v["frame"]
            self.cams = {
                frame - self.contact: camera for frame, camera in cameras[self.shot].items()}
            self.joints = {
                frame - self.contact: (np.array(record[0]), np.array(record[1]))
                for frame, record in poses[self.shot].items()
            }
            self.lo = min(self.cams)
            self.hi = max(self.cams)
            self.stops, self.keep, self.jobs, self.facts = {}, {}, {}, {}

        def look(self, *_: Any) -> None:
            """Nothing to look at: the joints are there."""

        outwards = look

        def settled(self) -> tuple[dict[int, Camera], dict]:
            """The cameras, and no facts about them."""
            return self.cams, {}

        def clock(self) -> tuple[dict[int, int], set]:
            """Every picture at its own number, and no repeated pictures."""
            return {frame: frame for frame in self.cams}, set()

    return ReadyShot


def view_for_body(
        shot: Shot, frame: FrameIndex, poses: PosesByShot, cameras: CamerasByShot) -> JsonDict:
    """One view of a man as pipeline/live/body3d.py's `solve` wants it."""
    joints, confidences, score = poses[shot][frame][:3]
    person = dict(xy=joints, conf=confidences, score=score, turn=0)
    camera = track.to_json(cameras[shot][frame])
    return dict(shot=shot, camera=camera, score=score, people=[person])


# ---- How far each view's joints are from the final body

def compare_with_views(
        bodies: list[StoredBody], times: list[Seconds], poses: PosesByShot,
        cameras: CamerasByShot) -> list[JsonDict]:
    """How well the views agree with the bodies and with each other, one row an instant.

    A row has the time, the views that see him, how far each one's joints are from the body
    (middle, cm), where their lines to his hips meet (metres, None with one view) and how far each
    line passes from there (cm).
    """
    rows = []
    for time, stored_body in zip(times, bodies):
        body = joints_as_array(stored_body)
        lines = {}
        joint_misses = {}
        for shot in SHOTS:
            moment = exact_frame(shot, time)
            line = hips_line(cameras[shot], poses[shot], moment)
            if line is not None:
                lines[shot] = line
                joint_misses[shot] = view_miss_cm(
                    body, shot, moment, cameras[shot], poses[shot])
        hips = nearest_point_to_lines(list(lines.values())) if len(lines) >= 2 else None
        rows.append(dict(
            t=round(float(time), 4),
            views=sorted(lines),
            miss_cm=joint_misses,
            hips=None if hips is None else np.round(hips, 3).tolist(),
            hips_miss_cm=line_misses_cm(hips, lines),
        ))
    return rows


def line_misses_cm(hips: Point3D | None, lines: dict[Shot, SightLine]) -> dict[Shot, float]:
    """How far each view's line passes from the hips; empty where the hips are not known."""
    if hips is None:
        return {}
    return {shot: round(100 * distance_to_line(hips, line), 1) for shot, line in lines.items()}


def view_miss_cm(
        body: Body3D, shot: Shot, moment: ExactFrame, cameras: CamerasInShot,
        poses: PosesInShot) -> float | None:
    """The middle distance of one view's joints from the body, or None if the body has no pairs.

    moment: a frame with a fraction; he must have been found in the pictures on both sides of it.
    """
    import body3d
    camera = cameras[int(round(moment))]
    seen = joints_at_moment(camera, moment, cameras, poses)
    view = body3d.View(dict(shot=shot, people=[], camera=track.to_json(camera), score=1))
    view.scale(np.nanmean(body, 0))
    distances = []
    for left, right in LEFT_RIGHT_PAIRS:
        distances += better_pairing([
            distances_in_view(view, body, seen, ((left, left), (right, right))),
            distances_in_view(view, body, seen, ((left, right), (right, left))),
        ])
    return round(100 * float(np.median(distances)), 1) if distances else None


def joints_at_moment(
        camera: Camera, moment: ExactFrame, cameras: CamerasInShot,
        poses: PosesInShot) -> Joints2D:
    """His joints as `camera` would see them at a moment between two pictures.

    The lines of sight are taken in proportion, not the pixels: the camera turns in between.
    """
    frame_before, frame_after = frames_either_side(moment)
    share_after = moment - frame_before
    rays_before = cameras[frame_before].rays(poses[frame_before][0])
    rays_after = cameras[frame_after].rays(poses[frame_after][0])
    rays = rays_before * (1 - share_after) + rays_after * share_after
    return camera.project(camera.position + rays)


def distances_in_view(
        view: Any, body: Body3D, seen: Joints2D,
        pairs: tuple[tuple[int, int], ...]) -> list[Metres]:
    """How far joints of the body are from seen joints, at the body's distance from the camera.

    view: a body3d.View (a class without types) that has been given its scale;
    pairs: (joint of the body, seen joint it is held against). Missing joints are left out.
    """
    return [
        np.linalg.norm(view.px(body[[joint]])[0] - seen[seen_joint]) / view.ppm
        for joint, seen_joint in pairs if not np.isnan(body[joint, 0])
    ]


def better_pairing(pairings: list[list[Metres]]) -> list[Metres]:
    """The distances of the pairing that fits better.

    pairings: the distances with left held against left, and with left held against right, as a
    view may have the two swapped.
    """
    return min(pairings, key=lambda distances: sum(np.minimum(distances, MOST_COUNTED)))


def moments_of_other_men(rows: list[JsonDict]) -> list[tuple[Shot, Seconds]]:
    """The views and times at which the pose seen is too far from the body to be his."""
    return [
        (shot, row["t"])
        for row in rows
        for shot, miss in row["miss_cm"].items()
        if miss and miss > ANOTHER_MAN_CM
    ]


def drop_other_men(
        motion: JsonDict, stretch: Stretch, poses: PosesByShot,
        cameras: CamerasByShot) -> tuple[PosesByShot, dict[Shot, list[FrameIndex]]]:
    """His poses without those that are another man's (a defender in front of him).

    The pictures on both sides go as well. Returns the poses left, and the frames removed, by shot.
    """
    remaining = {shot: dict(in_shot) for shot, in_shot in poses.items()}
    times = [time + stretch.middle for time in motion["times"]]
    rows = compare_with_views(motion["joints"], times, poses, cameras)
    dropped = {}
    for shot, seconds in moments_of_other_men(rows):
        for frame in drop_with_neighbours(remaining[shot], nearest_frame(shot, seconds)):
            dropped.setdefault(shot, []).append(frame)
    return remaining, dropped


def drop_with_neighbours(poses: PosesInShot, frame: FrameIndex) -> list[FrameIndex]:
    """Removes a picture and the one on each side from `poses`; returns those that were there."""
    present = [each for each in (frame - 1, frame, frame + 1) if each in poses]
    for each in present:
        del poses[each]
    return present


# ---- The result

def describe_motion(
        motion: JsonDict, stretch: Stretch, poses: PosesByShot,
        cameras: CamerasByShot) -> JsonDict:
    """A stretch's motion for the JSON file, its times now seconds from the shot on goal."""
    if not motion["times"]:
        return dict(verdict=motion["verdict"], why=motion["why"], times=[])
    times = [round(time + stretch.middle, 4) for time in motion["times"]]
    return dict(
        verdict=motion["verdict"],
        why=motion["why"],
        times=times,
        joints=motion["joints"],
        checks=motion["checks"],
        names=motion["names"],
        rows=compare_with_views(motion["joints"], times, poses, cameras),
        views=[
            pick_keys(view, ("shot", "used", "why", "miss_cm", "trust"))
            for view in motion["views"]
        ],
        taken_out=motion["taken_out"],
    )


def pick_keys(values: JsonDict, wanted: tuple[str, ...]) -> JsonDict:
    """A dictionary with only the wanted keys, in its own order."""
    return {key: value for key, value in values.items() if key in wanted}


def joint_misses_cm(rows: list[JsonDict]) -> list[float]:
    """Every view's miss at every instant, from the rows of `compare_with_views`."""
    return [miss for row in rows for miss in row["miss_cm"].values() if miss is not None]


def count_missing_joints(bodies: list[StoredBody]) -> int:
    """How many joints are missing in all these bodies together."""
    return sum(joint is None for body in bodies for joint in body)


def print_motion(player: str, label: str, made: JsonDict) -> None:
    """One stretch in the terminal, with the checks it failed."""
    times = made["times"]
    if not times:
        print(player, label, made["verdict"], made["why"])
        return
    misses = joint_misses_cm(made["rows"])
    print(player, label, made["verdict"],
          "%.2f to %.2f, %d instants" % (times[0], times[-1], len(times)),
          "joints miss, cm: middle %.1f worst %.1f" % (np.median(misses), max(misses)),
          "joints missing", count_missing_joints(made["joints"]),
          [(view["shot"], view.get("miss_cm"), view["why"]) for view in made["views"]])
    for name, check in made["checks"].items():
        if check["ok"] is False:
            print("     failed:", name, str(check["value"])[:230])


if __name__ == "__main__":
    main()
