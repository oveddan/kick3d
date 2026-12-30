"""What a finished scene file lacks to be drawn on the video, printed as JSON for app/scene_format/.

    KICK3D_CLIP=seriea pipeline/workflow/.venv/bin/python -B pipeline/passer/show_views.py views
    KICK3D_CLIP=seriea pipeline/workflow/.venv/bin/python -B pipeline/passer/show_views.py sightings

show_support.py prints the third part, how well each instant of a player was seen.

`views`: the video, a camera for every picture, and what else is known of the players.
`sightings`: the joints and the ball as found in the pictures, to check those cameras with.

Only stored numbers are put together here: no picture is read, nothing is solved or asked for. The
cameras are those of long_cameras.py, which all players were made with, and the times come from the
clocks the players were made with (views.py). Works for any clip of clip.py.
"""
import json
import sys

from shared import OUT, events
from clip import CLIP, ROOT
from file_io import read_json, read_pickle, rounded
from picture_geometry import PICTURE_HEIGHT, PICTURE_WIDTH
from scene_types import (
    FrameIndex, JsonDict, PosesByShot, PosesInShot, Scene, Seconds, Shot)
from sequence import pack
from views import CamerasInShot, load_cameras, nearest_frame, seconds_from_shot, speed_of

TIME_PLACES = 4  # decimals of a second, as in the scene file
PIXEL_PLACES = 2

SeenJoints = dict[Shot, dict[FrameIndex, list[list[float]]]]  # 17 joints a picture, x then y
SeenBall = dict[Shot, dict[FrameIndex, list[list[float]]]]  # every candidate in a picture


def main() -> None:
    """Prints the part that was asked for."""
    parts = {"views": describe_clip, "sightings": collect_sightings}
    print(json.dumps(parts[sys.argv[1]]()))


# ---- The views

def describe_clip() -> JsonDict:
    """The video, the views, and what the scene file does not say about its players."""
    cuts = last_event("cuts")
    return dict(
        video=dict(
            path=str(CLIP.video.relative_to(ROOT.parent)), fps=CLIP.frames_per_second,
            width=PICTURE_WIDTH, height=PICTURE_HEIGHT, frames=cuts["frames_read"]),
        views=describe_views(read_json(CLIP.all_scene), cuts["shots"]),
        # The scorer's motion starts from the body of this run, which found his kicking foot.
        scorer_kicking_ankle=last_event("body3d_seq")["kicking_foot"],
        why={role: first_body(motion)["why"] for role, motion in other_men().items()},
    )


def last_event(step: str) -> JsonDict:
    """The last event of a step in the stored run that the scene was built from."""
    return [event for event in events() if event["step"] == step][-1]


def describe_views(scene: Scene, cuts: list[list]) -> list[JsonDict]:
    """Every shot that has cameras, in the order of the video. cuts: [first, last, ...] a shot."""
    start, end = span_of(scene)
    in_order = sorted(load_cameras().items())
    return [
        dict(
            shot=shot,
            title="Angle %d" % number,
            first_frame=first_and_last(shot, cuts)[0],
            last_frame=first_and_last(shot, cuts)[1],
            contact_frame=nearest_frame(shot, 0),
            speed=speed_of(shot),
            used=True,
            why=[],
            **pictures_between(shot, cameras, start, end),
        )
        for number, (shot, cameras) in enumerate(in_order, 1)
    ]


def first_and_last(shot: Shot, cuts: list[list]) -> tuple[FrameIndex, FrameIndex]:
    """A shot's first and last picture: by the stored run, or by hand where it missed a cut."""
    return CLIP.cuts_by_hand[shot] if shot in CLIP.cuts_by_hand else tuple(cuts[shot][:2])


def span_of(scene: Scene) -> tuple[Seconds, Seconds]:
    """The first and last time at which there is a player or a ball."""
    times = [point["t"] for point in scene["ball"]]
    for player in scene["players"]:
        times += player["times"]
    return min(times), max(times)


def pictures_between(
        shot: Shot, cameras: CamerasInShot, start: Seconds, end: Seconds) -> JsonDict:
    """The pictures of a shot between two times, each at its own exact time, with its camera."""
    first = max(min(cameras), nearest_frame(shot, start))
    last = min(max(cameras), nearest_frame(shot, end))
    # A repeated picture has the time of the one before it, which stands for both.
    repeats = CLIP.repeated_frames.get(shot, ())
    frames = [frame for frame in range(first, last + 1) if frame not in repeats]
    return dict(
        times=[round(seconds_from_shot(shot, frame), TIME_PLACES) for frame in frames],
        frames=frames,
        cameras=[pack(cameras[frame]) if frame in cameras else None for frame in frames],
    )


def other_men() -> dict[str, JsonDict]:
    """{role in the scene: his entry in out/others.json, with his name there as "man"}.

    all_scene.py added those with a body in the order of the file, and the scene lists their roles.
    The keeper seen again is not among them.
    """
    motions = read_json(OUT / "others.json")
    with_body = [
        dict(motion, man=man) for man, motion in motions.items()
        if first_body(motion) is not None and CLIP.roles_by_eye.get(man) != "keeper"]
    roles = read_json(CLIP.all_scene)["quality"]["others"]["men"]
    return dict(zip(roles, with_body, strict=True))


def keeper_seen_again() -> JsonDict | None:
    """The keeper's entry in out/others.json where he is seen again after his own track, or None."""
    for man, role in CLIP.roles_by_eye.items():
        if role == "keeper":
            return dict(read_json(OUT / "others.json")[man], man=man)
    return None


def first_body(motion: JsonDict) -> JsonDict | None:
    """The first stretch in which a man has bodies, or None."""
    return next((made for made in motion["stretches"] if made["times"]), None)


# ---- The sightings

def collect_sightings() -> JsonDict:
    """{"joints": {role: SeenJoints}, "ball": SeenBall}, in pixels of the full picture."""
    poses = {**poses_of_followed(), "keeper": poses_of_keeper(), **poses_of_others()}
    later = keeper_seen_again()
    if later:
        poses["keeper"] = with_later_poses(poses["keeper"], poses_of_man(later["man"]))
    return dict(
        joints={role: seen_joints(by_shot) for role, by_shot in poses.items()},
        ball=seen_ball(),
    )


def seen_joints(poses: PosesByShot) -> SeenJoints:
    """Only the joints of a player's poses."""
    return {
        shot: {frame: rounded(pose[0], PIXEL_PLACES) for frame, pose in in_shot.items()}
        for shot, in_shot in poses.items()
    }


def poses_of_followed() -> dict[str, PosesByShot]:
    """{role: poses} of the passer and scorer, as their final bodies were made from them."""
    left_out = read_json(OUT / "long_motion.json")["left_out"]
    return {
        role: {
            shot: without(in_shot, left_out.get("%s, shot %d" % (role, shot), []))
            for shot, in_shot in poses.items()
        }
        for role, poses in read_pickle(OUT / "long_joints2.pkl").items()
    }


def poses_of_keeper() -> PosesByShot:
    """The keeper's poses, as his final body was made from them."""
    motion = read_json(OUT / "keeper.json")["keeper_joints_upright"]
    poses = read_pickle(OUT / "keeper_joints_upright.pkl")
    return {
        shot: without(in_shot, frames_left_out(motion, shot)) for shot, in_shot in poses.items()}


def frames_left_out(keeper: JsonDict, shot: Shot) -> list[FrameIndex]:
    """The pictures of a shot that keeper.py left out as another man's.

    It wrote their times to two decimals: each belongs to the instant of his motion nearest to it.
    """
    instants = keeper["whole"]["times"]
    return [
        nearest_frame(shot, min(instants, key=lambda instant: abs(instant - time)))
        for time in keeper["left_out"].get(str(shot), [])
    ]


def with_later_poses(poses: PosesByShot, later: PosesByShot) -> PosesByShot:
    """The keeper's poses in the time of his own track, and those of him seen again after it."""
    return {
        shot: {
            **{frame: pose for frame, pose in in_shot.items()
               if seconds_from_shot(shot, frame) <= CLIP.keeper_stretch[1]},
            **later.get(shot, {})}
        for shot, in_shot in poses.items()}


def poses_of_man(man: str) -> PosesByShot:
    """The poses others.py made a man's bodies from. man: his name in out/others.json."""
    return read_pickle(OUT / "others_joints2.pkl")[man]


def poses_of_others() -> dict[str, PosesByShot]:
    """{role: poses} of the men that others.py made; what is another man's is not in its file."""
    others = read_pickle(OUT / "others_joints2.pkl")
    return {role: others[motion["man"]] for role, motion in other_men().items()}


def without(poses: PosesInShot, left_out: list[FrameIndex]) -> PosesInShot:
    """The poses of a shot, but for some pictures."""
    return {frame: pose for frame, pose in poses.items() if frame not in left_out}


def seen_ball() -> SeenBall:
    """Every candidate for the ball in every picture that was searched.

    With a long pass resync_sightings.py gathered them; without one they are window_ball.py's.
    """
    gathered = OUT / "resync_seen.pkl"
    if gathered.exists():
        return {
            shot: {frame: places_of(found) for frame, found in in_shot.items()}
            for shot, in_shot in read_pickle(gathered)["seen"].items()
        }
    by_shot = {}
    for looks in read_pickle(OUT / "window_ball_seen.pkl")["seen"].values():
        for shot, look in looks.items():
            by_shot.setdefault(shot, {})[look["frame"]] = places_of(look["found"])
    return by_shot


def places_of(found: list[JsonDict]) -> list[list[float]]:
    """Only the places of some sightings."""
    return [rounded(sighting["xy"], PIXEL_PLACES) for sighting in found]


if __name__ == "__main__":
    main()
