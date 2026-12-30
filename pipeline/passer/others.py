"""The other players near the play, step 3: one 3D body per instant for each of them.

They are the men others_follow.py found.

The bodies are made with the scorer's machinery (long.py). Where men overlap in a view, the pose
drawn in the box may be the other man's, so:

1. A first body is made for every man (`make_first_bodies`).
2. Every picture's joints are held against everybody's 3D body at that instant: these men, the
   scorer, the passer and the keeper. A pose that fits another man better than its own is left out,
   with the pictures either side (`find_other_mens_poses`).
3. As for the scorer, what is too far from his own body goes too.
4. The bodies are made again, whole and in parts.

Writes out/others.json and, with the poses that are left, out/others_joints2.pkl.
"""
from collections.abc import Iterator
from typing import NamedTuple

from shared import OUT, cameras as stored_cameras, np
import body3d
from clip import CLIP
from file_io import read_json, read_pickle, write_json, write_pickle
from long import (
    ANOTHER_MAN_CM, Stretch, compare_with_views, count_missing_joints, drop_with_neighbours,
    joint_misses_cm, make_motion, moments_of_other_men, view_for_body)
from long_follow import without_hidden
from long_scene import CHECKS_ABOUT_A_KICK, describe_views, middle_and_worst
from ptz_track import Camera
from scene_types import (
    HIPS, LEFT_RIGHT_PAIRS, Body3D, Colour, FrameIndex, Joints2D, JsonDict, Metres, PixelPoint,
    Pixels, PosesByShot, Seconds, Shot, Times, joints_as_array)
from views import (
    FRAMES_PER_SECOND, PASS_TIME, SHOTS, CamerasByShot, frames_from_pass, load_cameras,
    nearest_frame, pixels_per_metre, seconds_from_shot)

# Every number below was chosen by hand on this clip.

# ---- The stretches bodies are made for, seconds.
LONGEST_GAP = 0.3  # a longer hole starts a new stretch
SHORTEST_STRETCH = 0.35  # the shortest one tried
PART_LENGTH = 1.2  # about; a stretch is cut into equal parts

# ---- The body to start from.
# Frames left out at the start and the end of a stretch, where fewest pictures support a body.
OFF_THE_ENDS = 5
# Of the best instants, every fourth of the first forty is tried: ten that are not all neighbours.
INSTANTS_LISTED = 40
INSTANT_STEP = 4
FEWEST_JOINTS = 14  # of 17

# ---- Whose pose it is.
OVERLAP = 1.5  # metres, at his distance: men closer than this in the picture may be mixed up
NEAREST_BODY = 0.03  # seconds: a body must be this near the picture to be compared
FEWEST_PAIRED_JOINTS = 6  # joints needed to say how well a pose fits a body
# Metres: a pose this near its own man's body is his, however well it fits another man.
SURELY_HIS_OWN = 0.08


# ---- Two tracks that are one man: linked as two men, and both followed through the whole window.
SAME_HIPS = 8.0  # pixels between the middles of the hips of two tracks in one picture
SAME_IN_PICTURES = 0.9  # of the pictures the shorter track has

# ---- Whose shirt it is (`leaves_out_other_shirts`). Chosen by hand on the Bellingham clip.
# Between the strongest and the weakest of a shirt's blue, green and red, 0 to 255: white has less.
WHITE_SPREAD = 50
OTHER_SHIRT_RUN = 6  # pictures in a row: a man's own number can look white for a few


class StartBody(NamedTuple):
    """A body that a stretch's motion can start from."""

    time: Seconds
    body: Body3D


class Planned(NamedTuple):
    """A stretch with the body its motion starts from."""

    stretch: Stretch
    start_body: Body3D


class Bodies(NamedTuple):
    """A man's bodies, side by side with their times."""

    times: Times
    bodies: list[Body3D]


class MixUp(NamedTuple):
    """A picture whose pose fits another man better than the one it was taken for."""

    frame: FrameIndex
    seconds: Seconds
    other_man: str
    miss: Metres  # from the man it was taken for
    miss_of_other: Metres


def without_twins(poses: dict[str, PosesByShot]) -> dict[str, PosesByShot]:
    """The men without those whose poses are nearly all those of a man before them in the list."""
    kept = {}
    for man, own_poses in poses.items():
        twin = next((other for other in kept if are_twins(own_poses, kept[other])), None)
        if twin is None:
            kept[man] = own_poses
        else:
            print(man, "is", twin)
    return kept


def are_twins(own_poses: PosesByShot, poses_of_other: PosesByShot) -> bool:
    """Whether two tracks are of one man: in most pictures both have his hips at one place."""
    pictures = [
        (shot, frame) for shot, in_shot in own_poses.items() for frame in in_shot
        if frame in poses_of_other.get(shot, {})]
    same = sum(
        np.linalg.norm(
            middle_of_hips(own_poses[shot][frame][0])
            - middle_of_hips(poses_of_other[shot][frame][0])) < SAME_HIPS
        for shot, frame in pictures)
    fewest = min(count_pictures(own_poses), count_pictures(poses_of_other))
    return same > SAME_IN_PICTURES * fewest


def join_same_men(poses: dict[str, PosesByShot]) -> dict[str, PosesByShot]:
    """The men with the later track of a man, seen by eye to be one of them, added to his first."""
    joined = {man: own_poses for man, own_poses in poses.items() if man not in CLIP.same_men}
    for later, first in CLIP.same_men.items():
        joined[first] = {
            shot: {**poses[later].get(shot, {}), **in_shot}
            for shot, in_shot in joined[first].items()}
    return joined


def without_other_shirts(man: str, poses: PosesByShot) -> PosesByShot:
    """One man's poses without the stretches in which the shirt is not of his own team's kind.

    His team is that of most of his pictures.
    """
    colourful = {
        shot: {frame: is_colourful(record[3]) for frame, record in in_shot.items()}
        for shot, in_shot in poses.items()}
    every_picture = [one for in_shot in colourful.values() for one in in_shot.values()]
    wears_colour = np.mean(every_picture) > 0.5
    kept = {}
    for shot, in_shot in poses.items():
        wrong = other_shirt_frames(colourful[shot], wears_colour)
        kept[shot] = {frame: record for frame, record in in_shot.items() if frame not in wrong}
        if wrong:
            print(man, "shot", shot, "other shirt in", len(wrong), "pictures,",
                  min(wrong), "to", max(wrong))
    return kept


def is_colourful(shirt: Colour) -> bool:
    """Whether a shirt is of a strong colour, and not white."""
    return max(shirt) - min(shirt) > WHITE_SPREAD


def other_shirt_frames(
        colourful: dict[FrameIndex, bool], wears_colour: bool) -> set[FrameIndex]:
    """The pictures in long runs of the wrong shirt. A short run may be his number."""
    wrong = set()
    run = []
    for frame in sorted(colourful):
        if colourful[frame] != wears_colour:
            run.append(frame)
            continue
        if len(run) >= OTHER_SHIRT_RUN:
            wrong.update(run)
        run = []
    return wrong | set(run) if len(run) >= OTHER_SHIRT_RUN else wrong


def middle_of_hips(joints: Joints2D) -> PixelPoint:
    """The place between his hips in a picture."""
    return np.asarray(joints)[HIPS].mean(axis=0)


def count_pictures(poses: PosesByShot) -> int:
    """In how many pictures, of all shots, he has a pose."""
    return sum(len(in_shot) for in_shot in poses.values())


def main() -> None:
    """Makes the bodies of all the men; writes the two files."""
    poses = join_same_men(without_twins(read_pickle(OUT / "others_joints.pkl")))
    poses = {
        man: {shot: without_hidden(man, shot, in_shot) for shot, in_shot in by_shot.items()}
        for man, by_shot in poses.items()}
    if CLIP.leaves_out_other_shirts:
        poses = {man: without_other_shirts(man, own_poses) for man, own_poses in poses.items()}
    cameras = load_cameras()
    stored = stored_cameras()
    maker = BodyMaker(cameras, stored)

    plans = {}
    first_bodies = {}
    for man in poses:
        plans[man], first_bodies[man] = make_first_bodies(maker, man, poses[man])

    mix_ups, overlaps = find_other_mens_poses(poses, first_bodies, load_tracked_bodies(), cameras)
    for man, by_shot in mix_ups.items():
        for shot, in_shot in by_shot.items():
            for mix_up in in_shot:
                drop_with_neighbours(poses[man][shot], mix_up.frame)
    print("overlaps, pictures:", overlaps)
    print("another man's pose:", {
        man: {shot: summarize_mix_ups(in_shot) for shot, in_shot in by_shot.items()}
        for man, by_shot in mix_ups.items()
    })

    result = {}
    for man in poses:
        too_far = drop_too_far(maker, plans[man], poses[man])
        print(man, "over %d cm:" % ANOTHER_MAN_CM, {
            shot: (len(times), times[0], times[-1]) for shot, times in too_far.items()})
        result[man] = dict(
            overlap_pictures=overlaps.get(man, {}),
            another_man={
                shot: [mix_up[1:] for mix_up in in_shot]
                for shot, in_shot in mix_ups.get(man, {}).items()
            },
            over_wrong=too_far,
            **make_final_bodies(maker, man, poses[man]),
        )
    write_json(OUT / "others.json", result)
    write_pickle(OUT / "others_joints2.pkl", poses)


def load_tracked_bodies() -> dict[str, Bodies]:
    """The bodies of the passer, the scorer and the keeper, from the long scene."""
    scene = read_json(CLIP.base_scene)
    return {
        player["role"]: Bodies(
            np.array(player["times"]), [joints_as_array(body) for body in player["joints"]])
        for player in scene["players"]
    }


# ---- Stretches, and the bodies to start from

def seen_stretches(poses: PosesByShot) -> list[tuple[Seconds, Seconds]]:
    """The stretches of time in which two or more views have him, short holes included."""
    clocks = [int(round(frames_from_pass(shot, frame))) for shot in SHOTS for frame in poses[shot]]
    stretches = []
    for clock in sorted(clock for clock in set(clocks) if clocks.count(clock) >= 2):
        if stretches and clock - stretches[-1][1] <= LONGEST_GAP * FRAMES_PER_SECOND:
            stretches[-1][1] = clock
        else:
            stretches.append([clock, clock])
    return [
        (first / FRAMES_PER_SECOND + PASS_TIME, last / FRAMES_PER_SECOND + PASS_TIME)
        for first, last in stretches
        if (last - first) / FRAMES_PER_SECOND >= SHORTEST_STRETCH
    ]


def find_start_body(
        poses: PosesByShot, cameras: CamerasByShot, start: Seconds,
        end: Seconds) -> StartBody | None:
    """The body to start a stretch from: solved by the chain's own step at one of the best instants.

    Best are the instants with the most views, then with the best poses. Returns None if no body
    made at the instants tried is good enough.
    """
    for clock, frames in best_instants(poses, start, end):
        views = [view_for_body(shot, frame, poses, cameras) for shot, frame in frames.items()]
        body = body3d.solve(views)
        # A refused body has no joints at all, not even missing ones.
        if body["verdict"] == "refused":
            continue
        known_joints = sum(joint is not None for joint in body["joints"])
        if known_joints >= FEWEST_JOINTS:
            return StartBody(
                clock / FRAMES_PER_SECOND + PASS_TIME, joints_as_array(body["joints"]))
    return None


def best_instants(
        poses: PosesByShot, start: Seconds,
        end: Seconds) -> list[tuple[int, dict[Shot, FrameIndex]]]:
    """The instants to try, best first, each with the frames that have a pose of him.

    An instant is a number of frames from the pass on the shared clock.
    """
    first = int((start - PASS_TIME) * FRAMES_PER_SECOND) + OFF_THE_ENDS
    last = int((end - PASS_TIME) * FRAMES_PER_SECOND) - OFF_THE_ENDS
    ranked = []
    for clock in range(first, last + 1):
        frames = frames_with_pose(poses, clock / FRAMES_PER_SECOND + PASS_TIME)
        if len(frames) >= 2:
            total_score = sum(poses[shot][frame][2] for shot, frame in frames.items())
            ranked.append((len(frames), total_score, clock, frames))
    ranked.sort(key=lambda instant: instant[:3], reverse=True)
    return [(clock, frames) for _, _, clock, frames in ranked[:INSTANTS_LISTED:INSTANT_STEP]]


def frames_with_pose(poses: PosesByShot, seconds: Seconds) -> dict[Shot, FrameIndex]:
    """{shot: the frame nearest a time} for the views that have a pose of him there."""
    frames = {shot: nearest_frame(shot, seconds) for shot in SHOTS}
    return {shot: frame for shot, frame in frames.items() if frame in poses[shot]}


class BodyMaker:
    """long.py's motion step with the cameras it needs, for a man that not every view sees."""

    def __init__(self, cameras: CamerasByShot, stored: dict[Shot, JsonDict]) -> None:
        """stored: the camera events of the stored run, for their scores."""
        self.cameras = cameras
        self.stored = stored

    def make(self, poses: PosesByShot, planned: Planned) -> JsonDict | None:
        """A man's motion over a stretch, from the views that see him in it.

        Returns the answer of `make_motion` with `t`, its times in seconds from the shot on goal,
        or None if fewer than two views can be used.
        """
        stretch = planned.stretch
        shots = tuple(shot for shot in SHOTS if self.can_use(shot, stretch, poses))
        if len(shots) < 2:
            return None
        motion = make_motion(
            stretch._replace(shots=shots), poses, self.cameras, planned.start_body, self.stored)
        # A refused motion can have times but no bodies.
        times = motion["times"] if motion["joints"] else []
        return dict(motion, t=[round(time + stretch.middle, 4) for time in times])

    def can_use(self, shot: Shot, stretch: Stretch, poses: PosesByShot) -> bool:
        """Whether a view has a camera in the middle of a stretch and a pose of him within it."""
        return nearest_frame(shot, stretch.middle) in self.cameras[shot] and any(
            stretch.start <= seconds_from_shot(shot, frame) <= stretch.end
            for frame in poses[shot])


def make_first_bodies(
        maker: BodyMaker, man: str, poses: PosesByShot) -> tuple[list[Planned], Bodies]:
    """A man's bodies before anything is left out, and the stretches they were made for."""
    plan = []
    times = []
    bodies = []
    for planned, motion in whole_motions(maker, poses):
        stretch = planned.stretch
        print(man, "first, %.2f to %.2f" % (stretch.start, stretch.end),
              "from %.2f" % stretch.middle,
              motion and (motion["verdict"], len(motion["t"])), flush=True)
        if motion and motion["t"]:
            plan.append(planned)
            times += motion["t"]
            bodies += [joints_as_array(body) for body in motion["joints"]]
    return plan, Bodies(np.array(times), bodies)


def whole_motions(
        maker: BodyMaker, poses: PosesByShot) -> list[tuple[Planned, JsonDict | None]]:
    """A man's motion in each stretch that has a body to start from, in order of time."""
    made = []
    stretches = seen_stretches(poses)
    for start, end in stretches:  # grows as it goes: see pieces_not_reached
        start_body = find_start_body(poses, maker.cameras, start, end)
        if start_body is None:
            continue
        planned = Planned(Stretch("stretches", start, end, start_body.time), start_body.body)
        motion = maker.make(poses, planned)
        made.append((planned, motion))
        if motion:
            stretches += pieces_not_reached(start, end, motion["t"])
    return sorted(made, key=lambda each: first_time(*each))


def first_time(planned: Planned, motion: JsonDict | None) -> Seconds:
    """When a motion begins; when its stretch does if there is no motion."""
    return motion["t"][0] if motion and motion["t"] else planned.stretch.start


# ---- Whose pose it is

def find_other_mens_poses(
        poses: dict[str, PosesByShot], first_bodies: dict[str, Bodies],
        tracked_bodies: dict[str, Bodies], cameras: CamerasByShot,
) -> tuple[dict[str, dict[Shot, list[MixUp]]], dict[str, dict[Shot, int]]]:
    """The pictures whose pose fits another man better than its own, by man and shot.

    Also returns in how many pictures another man was near enough to be mixed up at all.
    """
    everybody = {**first_bodies, **tracked_bodies}
    mix_ups = {}
    overlaps = {}
    for man, shot, frame in every_pose(poses):
        seconds = seconds_from_shot(shot, frame)
        own_body = body_at(first_bodies[man], seconds)
        if own_body is None:
            continue
        others = {name: body_at(bodies, seconds) for name, bodies in everybody.items()
                  if name != man}
        near = near_in_picture(cameras[shot][frame], own_body, others)
        if near:
            in_shot = overlaps.setdefault(man, {})
            in_shot[shot] = in_shot.get(shot, 0) + 1
        joints = np.array(poses[man][shot][frame][0])
        found = compare_men(cameras[shot][frame], joints, own_body, near, frame, seconds)
        if found:
            mix_ups.setdefault(man, {}).setdefault(shot, []).extend(found)
    return mix_ups, overlaps


def every_pose(poses: dict[str, PosesByShot]) -> Iterator[tuple[str, Shot, FrameIndex]]:
    """Every man, shot and frame that has a pose, frames in order."""
    for man, by_shot in poses.items():
        for shot in SHOTS:
            for frame in sorted(by_shot[shot]):
                yield man, shot, frame


def body_at(bodies: Bodies, seconds: Seconds) -> Body3D | None:
    """A man's body made nearest a time, or None if that is not near enough."""
    if not len(bodies.times):
        return None
    nearest = int(np.argmin(np.abs(bodies.times - seconds)))
    is_near = abs(bodies.times[nearest] - seconds) <= NEAREST_BODY
    return bodies.bodies[nearest] if is_near else None


def near_in_picture(
        camera: Camera, own_body: Body3D, others: dict[str, Body3D | None]) -> dict[str, Body3D]:
    """The other men who are close enough to a man in the picture to be mixed up with him.

    A distance that is not known, because a body has no joints, counts as close.
    """
    own_middle = middle_in_picture(camera, own_body)
    furthest = OVERLAP * pixels_per_metre(camera, np.nanmean(own_body, 0))
    near = {}
    for name, body in others.items():
        if body is None:
            continue
        distance = np.linalg.norm(middle_in_picture(camera, body) - own_middle)
        if not distance > furthest:  # also true where the distance is NaN
            near[name] = body
    return near


def middle_in_picture(camera: Camera, body: Body3D) -> PixelPoint:
    """Where the middle of a body's known joints is in a picture."""
    return camera.project(np.nanmean(body, 0)[None])[0]


def compare_men(
        camera: Camera, joints: Joints2D, own_body: Body3D, others: dict[str, Body3D],
        frame: FrameIndex, seconds: Seconds) -> list[MixUp]:
    """The other men that a pose fits better than the man it was taken for."""
    miss = distance_from_body(camera, joints, own_body)
    if not miss > SURELY_HIS_OWN:
        return []
    misses = {name: distance_from_body(camera, joints, body) for name, body in others.items()}
    return [
        MixUp(frame, round(seconds, 2), name, round(miss, 2), round(miss_of_other, 2))
        for name, miss_of_other in misses.items() if miss_of_other < miss
    ]


def distance_from_body(camera: Camera, joints: Joints2D, body: Body3D) -> Metres:
    """The middle distance of the joints seen from a body seen through the camera.

    Left and right may be swapped in each pair. NaN if the body has too few joints.
    """
    metre = pixels_per_metre(camera, np.nanmean(body, 0))
    body_pixels = camera.project(np.nan_to_num(body))
    distances = []
    for left, right in LEFT_RIGHT_PAIRS:
        if not np.isnan(body[[left, right]]).any():
            as_named = pair_distances(body_pixels[[left, right]], joints[[left, right]], metre)
            swapped = pair_distances(body_pixels[[left, right]], joints[[right, left]], metre)
            distances += min(as_named, swapped, key=sum)
    return float(np.median(distances)) if len(distances) >= FEWEST_PAIRED_JOINTS else np.nan


def pair_distances(pixels: Joints2D, joints: Joints2D, metre: Pixels) -> list[Metres]:
    """The distances between two joints of a body and the two they are held against."""
    return [np.linalg.norm(pixel - joint) / metre for pixel, joint in zip(pixels, joints)]


def summarize_mix_ups(mix_ups: list[MixUp]) -> tuple[int, list[str], Seconds, Seconds]:
    """How many there are, with whom, and the first and last time, for printing."""
    other_men = sorted({mix_up.other_man for mix_up in mix_ups})
    return len(mix_ups), other_men, mix_ups[0].seconds, mix_ups[-1].seconds


def drop_too_far(
        maker: BodyMaker, plan: list[Planned], poses: PosesByShot) -> dict[Shot, list[Seconds]]:
    """Removes the poses that are too far from his own body, with the pictures either side.

    Returns the times of the pictures removed.
    """
    dropped = {}
    for planned in plan:
        motion = maker.make(poses, planned)
        if not motion or not motion["t"]:
            continue
        rows = compare_with_views(motion["joints"], motion["t"], poses, maker.cameras)
        for shot, seconds in moments_of_other_men(rows):
            for frame in drop_with_neighbours(poses[shot], nearest_frame(shot, seconds)):
                dropped.setdefault(shot, []).append(round(seconds_from_shot(shot, frame), 2))
    return dropped


# ---- The final bodies

def make_final_bodies(
        maker: BodyMaker, man: str, poses: PosesByShot) -> dict[str, list[JsonDict]]:
    """A man's bodies from the poses that are left, for whole stretches and for their parts."""
    made = {"stretches": [], "parts": []}
    for planned, whole_motion in whole_motions(maker, poses):
        whole = planned.stretch
        motions = [(whole, whole_motion)]
        for part in equal_parts(whole.start, whole.end):
            motions.append((part, maker.make(poses, planned._replace(stretch=part))))
        for stretch, motion in motions:
            described = describe_motion(motion, stretch, poses, maker.cameras)
            print_motion(man, stretch, motion, described)
            made[stretch.label].append(described)
    return made


def pieces_not_reached(
        start: Seconds, end: Seconds, times: list[Seconds]) -> list[tuple[Seconds, Seconds]]:
    """What a stretch's motion left out before and after a break, to be made from bodies there.

    The motion goes on from one body and ends where too little of him is seen for a while.
    """
    if not CLIP.goes_on_after_break or not times:
        return []
    step = 1 / FRAMES_PER_SECOND
    pieces = [(start, times[0] - step), (times[-1] + step, end)]
    return [piece for piece in pieces if piece[1] - piece[0] >= SHORTEST_STRETCH]


def equal_parts(start: Seconds, end: Seconds) -> list[Stretch]:
    """A stretch cut into equal parts of about PART_LENGTH, each counted from its middle."""
    count = max(1, int(round((end - start) / PART_LENGTH)))
    parts = []
    for number in range(count):
        part_start = start + number * (end - start) / count
        part_end = start + (number + 1) * (end - start) / count
        parts.append(Stretch("parts", part_start, part_end, (part_start + part_end) / 2))
    return parts


def describe_motion(
        motion: JsonDict | None, stretch: Stretch, poses: PosesByShot,
        cameras: CamerasByShot) -> JsonDict:
    """A stretch's motion for the JSON file. motion: None if fewer than two views saw him."""
    if not motion or not motion["t"]:
        why = motion and motion["why"]
        return dict(a=stretch.start, b=stretch.end, verdict="refused", why=why, times=[])
    rows = compare_with_views(motion["joints"], motion["t"], poses, cameras)
    return dict(
        a=stretch.start,
        b=stretch.end,
        verdict=motion["verdict"],
        why=motion["why"],
        times=motion["t"],
        joints=motion["joints"],
        rows=rows,
        checks=motion["checks"],
        miss_cm=middle_and_worst(joint_misses_cm(rows)),
        views=describe_views(rows)["views"],
        by_view={view["shot"]: view.get("miss_cm") for view in motion["views"]},
    )


def print_motion(
        man: str, stretch: Stretch, motion: JsonDict | None, described: JsonDict) -> None:
    """One stretch in the terminal, with the checks it failed."""
    if not described["times"]:
        print("  ", man, stretch.label, "%.2f to %.2f" % (stretch.start, stretch.end),
              motion and (motion["verdict"], motion["why"]))
        return
    times = described["times"]
    failed = {
        name: str(check["value"])[:150] for name, check in described["checks"].items()
        if check["ok"] is False and name not in CHECKS_ABOUT_A_KICK
    }
    print("  ", man, stretch.label, described["verdict"], "%.2f to %.2f" % (times[0], times[-1]),
          len(times), "miss %.1f / %.1f" % middle_and_worst_exact(described["rows"]),
          "views", describe_views(described["rows"])["instants_by_views"],
          "missing", count_missing_joints(described["joints"]),
          described["by_view"], "failed:", failed, flush=True)


def middle_and_worst_exact(rows: list[JsonDict]) -> tuple[float, float]:
    """The middle and the largest miss of the joints, cm, not rounded yet."""
    misses = joint_misses_cm(rows)
    return np.median(misses), max(misses)


if __name__ == "__main__":
    main()
