"""Both players through the pass, step 2: their joints in every picture of the four shots.

The joints come from the ViTPose service on this machine, the cameras from long_cameras.py.
Each man is followed outwards (following.py) from a picture where he is known: the passer from the
pass picture (person.py, box by eye), the scorer from the shot on goal (the stored 3D body seen
through the camera). A picture is not used when the pose is weak, jumps, or the shirt is white
(both men wear dark red, the other team white).

Writes out/long_joints.pkl:
{player: {shot: {frame: (17 x 2 joints in pixels, confidence of each, score, shirt brightness)}}}.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from shared import OUT, events, np, video
import joints as pose
from cameras import PASS as PASS_FRAME
from clip import CLIP
from file_io import write_pickle
from following import (
    LOWEST_SCORE, Finding, Followed, NobodyFound, fits_guess, follow_man, shirt_pixels)
from keeper_follow import find_poses, most_like_him
from person import BOX as PASSER_BOX
from ptz_track import Camera
from scene_types import (
    Body3D, Box, ColourImage, FrameIndex, Joints2D, PosesInShot, Shot, joints_as_array)
from sequence import around
from views import (
    FRAMES_PER_SECOND, KICK_FRAME, SHOTS, CamerasInShot, load_cameras, speed_of)

# {player: {shot: [(frame, box round him), ...]}}: where he is followed from, by eye. Without an
# entry in clip.py it is the pass for the passer, and the shot on goal for the scorer.
# An empty list: that view does not have him.
START_BOXES = CLIP.start_boxes or {
    "passer": {shot: [(PASS_FRAME[shot], PASSER_BOX[shot])] for shot in PASSER_BOX}}

# Every number below was chosen by hand on this clip.

# 0 to 255: a shirt whose middle brightness (darkest colour channel) is above this is the other
# team's: they wear white.
WHITE_SHIRT = 120
# How far down the shirt is looked at: 0 at the shoulders, 1 at the hips.
SHIRT_DOWN = np.linspace(0.1, 0.7, 8)
# The box round the scorer's stored body reaches this much beyond it, in box sizes.
SCORER_BOX_MARGIN = 0.2
# Seconds between used pictures above which a gap is printed: more than three pictures.
PRINTED_GAP = 0.07
# Characters of an error message that are printed.
MESSAGE_LENGTH = 80


def main() -> None:
    """Follows both players in all four shots; writes out/long_joints.pkl."""
    cameras = load_cameras()
    scorer_body = load_scorer_body()

    def follow(job: tuple[str, Shot]) -> PosesInShot:
        player, shot = job
        return follow_both_ways(player, shot, cameras[shot], scorer_body)

    poses = {player: {} for player in CLIP.followed_players}
    jobs = [(player, shot) for player in poses for shot in SHOTS]
    with ThreadPoolExecutor(4) as pool:
        for (player, shot), found in zip(jobs, pool.map(follow, jobs)):
            poses[player][shot] = found
    write_pickle(OUT / "long_joints.pkl", poses)


def load_scorer_body() -> Body3D:
    """The scorer's 3D body in the stored run at the shot on goal."""
    motion = next(event for event in events() if event["step"] == "body3d_seq")
    at_shot = int(np.argmin(np.abs(motion["times"])))
    return joints_as_array(motion["joints"][at_shot])


def follow_both_ways(
        player: str, shot: Shot, cameras: CamerasInShot, scorer_body: Body3D) -> PosesInShot:
    """One player in one shot, followed forwards and backwards from where he is known."""
    source = video()
    starts = START_BOXES.get(player, {}).get(shot)
    if starts is None:
        start = KICK_FRAME[shot]
        starts = [(start, box_round_scorer(cameras[start], scorer_body))]
    if not starts:
        return {}
    on_his_side = CLIP.scorer_on_his_side and player == "scorer"
    find = partial(find_player, on_his_side=on_his_side)
    start, box = starts[0]
    found, why_back = follow_man(source, cameras, start, box, -1, find)
    ends = ["back: " + why_back]
    # A later start is after somebody hid him: back from there is that somebody, so only ahead.
    for start, box in starts:
        found_ahead, why_ahead = follow_man(source, cameras, start, box, 1, find)
        found.update(found_ahead)
        ends.append("ahead: " + why_ahead)
    found = without_hidden(player, shot, found)
    print_player(player, shot, found, "; ".join(ends))
    return found


def without_hidden(player: str, shot: Shot, poses: PosesInShot) -> PosesInShot:
    """The poses in one shot without those of CLIP.hidden_in_view."""
    stretches = CLIP.hidden_in_view.get(player, {}).get(shot, ())
    return {
        frame: pose for frame, pose in poses.items()
        if not any(first <= frame <= last for first, last in stretches)}


def box_round_scorer(camera: Camera, scorer_body: Body3D) -> Box:
    """The box round the scorer in the picture of the shot on goal, from his body there."""
    known_joints = scorer_body[~np.isnan(scorer_body[:, 0])]
    pixels = camera.project(known_joints)
    return around(pixels, np.ones(len(pixels)), SCORER_BOX_MARGIN)


def find_player(
        picture: ColourImage, box: Box, followed: Followed, on_his_side: bool) -> Finding:
    """Looks for a man in a box: anybody in the other team's shirt is not him.

    on_his_side: also look with the picture turned, both ways, and take the pose nearest the guess.
    Raises NobodyFound if the pose service gives no pose.
    """
    try:
        poses = find_poses(picture, box, on_his_side)
        person = most_like_him(poses, followed) if on_his_side else poses[0]
    except (pose.PoseError, IndexError) as error:
        raise NobodyFound(str(error)[:MESSAGE_LENGTH]) from error
    joints = person["xy"]
    brightness = shirt_brightness(picture, joints)
    is_good = person["score"] >= LOWEST_SCORE and not is_other_team(brightness)
    is_him = is_good and fits_guess(joints, followed)
    return Finding(joints, is_him, (joints, person["conf"], person["score"], brightness))


def shirt_brightness(picture: ColourImage, joints: Joints2D) -> float:
    """Middle brightness (darkest colour channel) of the shirt, 0 to 255: 255 is white."""
    return float(np.median(shirt_pixels(picture, joints, SHIRT_DOWN).min(1)))


def is_other_team(brightness: float) -> bool:
    """Whether a shirt of this brightness is the other team's, and not the scorer's."""
    is_white = brightness > WHITE_SHIRT
    return is_white != CLIP.scorer_wears_white


def print_player(player: str, shot: Shot, found: PosesInShot, ends: str) -> None:
    """How far one player was followed in one shot. ends: why it stopped at both ends."""
    def seconds_from_kick(frame: FrameIndex) -> float:
        return (frame - KICK_FRAME[shot]) * speed_of(shot) / FRAMES_PER_SECOND

    times = sorted(seconds_from_kick(frame) for frame in found)
    gaps = [(end, start) for end, start in zip(times, times[1:]) if start - end > PRINTED_GAP]
    scores = [score for _, _, score, _ in found.values()]
    brightness = [value for _, _, _, value in found.values()]
    print(player, shot,
          "%d pictures, %.2f to %.2f s; %s" % (len(found), times[0], times[-1], ends),
          "gaps", gaps,
          "score, middle %.2f, shirt middle %.0f worst %.0f" % (
              np.median(scores), np.median(brightness), max(brightness)), flush=True)


if __name__ == "__main__":
    main()
