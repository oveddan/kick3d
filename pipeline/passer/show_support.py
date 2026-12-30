"""How well each instant of the players of a finished scene was seen, as JSON for app/scene_format/.

    KICK3D_CLIP=seriea pipeline/workflow/.venv/bin/python -B pipeline/passer/show_support.py

Prints {role: {"support", "score", "miss_cm"}}, one entry an instant of the player in the scene.
app/scene_format/fields.py says what they are.

The scripts kept each view's pose and its distance from the body, but not how many views the motion
step used for each joint. So that step is run once more on the stored poses and cameras. It is
arithmetic: no picture is read and no model is asked. Its count is only taken if it gives the
stored body again, number for number; if not, `support` is null. About a minute a clip.
"""
import contextlib
import json
import sys

from shared import OUT, cameras as stored_cameras, np
from clip import CLIP
from file_io import read_json, read_pickle, rounded
from keeper import WHOLE_END, WHOLE_START, solve_start_body
from keeper_follow import find_keeper_touch
from long import (
    BEHIND_GOAL, MORE, WHOLE, Stretch, joints_at_moment, load_start_bodies, make_motion,
    stretches_of)
from long_scene import player_from_stretches
from others import BodyMaker, whole_motions
from scene_types import (
    LEFT_RIGHT_PAIRS, Body3D, JsonDict, PosesByShot, Seconds, Shot, joints_as_array)
from show_views import (
    keeper_seen_again, other_men, poses_of_followed, poses_of_keeper, poses_of_man,
    poses_of_others)
from views import CamerasByShot, exact_frame, frames_either_side, load_cameras

SCORE_PLACES = 2
MISS_PLACES = 1

Confidences = np.ndarray  # shape (17,), the pose model's, 0 to 1
# A stretch as the scripts stored it, and the same made again; the poses it was made from.
MadeAgain = tuple[JsonDict, JsonDict, PosesByShot]


def main() -> None:
    """Prints it all. What the scripts print on the way goes to the error output."""
    cameras = load_cameras()
    with contextlib.redirect_stdout(sys.stderr):
        made_again = all_again(cameras)
    players = {player["role"]: player for player in read_json(CLIP.all_scene)["players"]}
    print(json.dumps({
        role: describe_support(player, made_again[role], cameras)
        for role, player in players.items()}))


# ---- The motion step once more

def all_again(cameras: CamerasByShot) -> dict[str, list[MadeAgain]]:
    """{role: his stretches that are in the scene, in order of time} of every player."""
    made = {
        **followed_again(cameras),
        "keeper": [keeper_again(cameras), *keeper_later_again(cameras)],
        **others_again(cameras)}
    return {role: sorted(stretches, key=start_of) for role, stretches in made.items()}


def start_of(stretch: MadeAgain) -> Seconds:
    """The time of its first body."""
    stored, _, _ = stretch
    return stored["times"][0]


def followed_again(cameras: CamerasByShot) -> dict[str, list[MadeAgain]]:
    """The passer's and scorer's stretches that are in the scene, as long.py made them."""
    stored = read_json(OUT / "long_motion.json")
    start_bodies, poses = load_start_bodies(), poses_of_followed()
    return {
        role: [
            (stored[role][stretch.label],
             make_motion(
                 stretch, poses[role], cameras,
                 start_body_of(stored[role][stretch.label], start_bodies[role]),
                 stored_cameras()),
             poses[role])
            for stretch in stretches_of(role)
            if stretch in (WHOLE[role], BEHIND_GOAL, *MORE[role])
        ]
        for role in WHOLE
    }


def start_body_of(stored: JsonDict, usual: Body3D) -> Body3D:
    """The body long.py started a stretch from: kept with the stretch, or his usual one."""
    return joints_as_array(stored["start_body"]) if "start_body" in stored else usual


def keeper_again(cameras: CamerasByShot) -> MadeAgain:
    """The keeper's whole stretch, as keeper.py made it."""
    touch_time, _ = find_keeper_touch()
    # He starts from the body of all his poses; the motion is made without those left out.
    all_poses = read_pickle(OUT / "keeper_joints_upright.pkl")
    start_body = solve_start_body("keeper", all_poses, cameras, touch_time)
    whole = Stretch("whole", WHOLE_START, WHOLE_END, touch_time)
    poses = poses_of_keeper()
    motion = make_motion(whole, poses, cameras, start_body, stored_cameras())
    return read_json(OUT / "keeper.json")["keeper_joints_upright"]["whole"], motion, poses


def keeper_later_again(cameras: CamerasByShot) -> list[MadeAgain]:
    """The keeper's stretches before or after his own track, where others.py made them."""
    later = keeper_seen_again()
    if later is None:
        return []
    maker = BodyMaker(cameras, stored_cameras())
    return man_again(maker, later, poses_of_man(later["man"]))


def others_again(cameras: CamerasByShot) -> dict[str, list[MadeAgain]]:
    """The stretches of the men that others.py made, in the order of its file."""
    maker = BodyMaker(cameras, stored_cameras())
    poses = poses_of_others()
    return {role: man_again(maker, man, poses[role]) for role, man in other_men().items()}


def man_again(maker: BodyMaker, man: JsonDict, poses: PosesByShot) -> list[MadeAgain]:
    """The stretches of one man that have bodies. man: his entry in out/others.json."""
    return [
        (stored, motion, poses)
        for stored, (_, motion) in zip(
            man["stretches"], whole_motions(maker, poses), strict=True)
        if stored["times"]
    ]


# ---- What is said of each instant

def describe_support(
        player: JsonDict, stretches: list[MadeAgain], cameras: CamerasByShot) -> JsonDict:
    """The three lists of one player of the scene."""
    noted = [with_notes(*stretch, cameras) for stretch in stretches]
    # The function that chose the scene's instants also returns the row of each.
    made = player_from_stretches(player["role"], noted)
    if made.player["times"] != player["times"] or made.player["joints"] != player["joints"]:
        raise SystemExit("%s: the scene is not made from the files in %s" % (player["role"], OUT))
    support = [row["support"] for row in made.rows]
    return dict(
        support=None if None in support else support,
        score=[row["score"] for row in made.rows],
        miss_cm=[row["miss"] for row in made.rows],
    )


def with_notes(
        stored: JsonDict, again: JsonDict | None, poses: PosesByShot,
        cameras: CamerasByShot) -> JsonDict:
    """A stored stretch with `support`, `score` and `miss` in its rows."""
    is_same = again is not None and again["joints"] == stored["joints"]
    counts = again["joint_views"] if is_same else [None] * len(stored["times"])
    rows = [
        dict(row, support=count, score=middle_scores(row, body, poses, cameras),
             miss=middle_miss(row))
        for row, body, count in zip(stored["rows"], stored["joints"], counts, strict=True)
    ]
    return dict(stored, rows=rows)


def middle_miss(row: JsonDict) -> float | None:
    """The middle of the views' distances from the body, in centimetres."""
    misses = [miss for miss in row["miss_cm"].values() if miss is not None]
    return round(float(np.median(misses)), MISS_PLACES) if misses else None


def middle_scores(
        row: JsonDict, body: list, poses: PosesByShot,
        cameras: CamerasByShot) -> list[float | None]:
    """For each joint, the middle of the pose model's scores in the views that see him."""
    if not row["views"]:
        return [None] * len(body)
    by_view = [
        scores_in_view(joints_as_array(body), shot, row["t"], poses, cameras)
        for shot in row["views"]]
    return rounded(np.median(by_view, axis=0), SCORE_PLACES)


def scores_in_view(
        body: Body3D, shot: Shot, time: Seconds, poses: PosesByShot,
        cameras: CamerasByShot) -> Confidences:
    """The scores in one view at a time between two pictures, in proportion.

    Of a pair, each joint gets the score of the joint it is nearer to, as the motion step also
    allows a picture to have left and right the wrong way round.
    """
    moment = exact_frame(shot, time)
    frame_before, frame_after = frames_either_side(moment)
    share_after = moment - frame_before
    scores = (
        np.array(poses[shot][frame_before][1]) * (1 - share_after)
        + np.array(poses[shot][frame_after][1]) * share_after)
    camera = cameras[shot][int(round(moment))]
    seen = joints_at_moment(camera, moment, cameras[shot], poses[shot])
    drawn = camera.project(body)
    for left, right in LEFT_RIGHT_PAIRS:
        as_named = np.linalg.norm(drawn[[left, right]] - seen[[left, right]], axis=1)
        exchanged = np.linalg.norm(drawn[[left, right]] - seen[[right, left]], axis=1)
        if np.nansum(exchanged) < np.nansum(as_named):
            scores[[left, right]] = scores[[right, left]]
    return scores


if __name__ == "__main__":
    main()
