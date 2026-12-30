"""The other players near the play, steps 1 and 2: who they are, and their joints in every picture.

Nobody is picked by hand.

Who (others_who.py): every 0.2 s round the shot, RF-DETR's stock pose model (key helper, answers
kept in out/others_people) finds everybody in a crop that holds the ball and the scorer with some
metres about them, in each view; the ViTPose service on this machine draws each. The sightings of
the three men already tracked are taken out first. The rest are matched across views by where they
stand: feet put on the grass through each view's camera close to each other, and lines of sight to
the hips that meet.

Linking (others_linking.py): a spot belongs to the man whose place, carried on by his speed, is
nearest.
A man counts if he came near the ball or the scorer and was met at several instants. About 6 m was
asked for, which gives one man; the limit is wider, but the crop is only sure to hold everybody
within CROP_REACH, so further out somebody can be missing.

Joints (others_joints.py): in every picture between, the pose service is asked at the place on the
straight line between his spots (a place to look, never a measurement). Beyond his first and last
spot he is looked for where his last measured places say. Which man a pose really belongs to is
judged later, against the 3D bodies (others.py).

Writes out/others_who.json and out/others_joints.pkl:
{man: {shot: {frame: (17 x 2 joints in pixels, confidence of each, score, shirt colour BGR)}}}.

    export KICK3D_KEYHELPER=http://127.0.0.1:8796
    pipeline/workflow/.venv/bin/python -B pipeline/passer/others_follow.py [who]

With `who` it stops before the joints.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from shared import OUT, np, video
from clip import CLIP
from file_io import read_json, write_pickle
from others_joints import HipsPath, PictureStore, Search, follow_spots, time_of_clock
from others_linking import is_counted, link_spots, nearest_to_play
from others_who import Spot, find_spots
from people_finder import PeopleFinder
from scene_types import PosesByShot
from views import SHOTS, CamerasByShot, load_cameras

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

# Chosen by hand on this clip.
MOST_CALLS = CLIP.most_people_calls  # paid calls allowed in one run
TIME_SLACK = 0.01  # seconds: the instants are TIME_STEP apart
TOO_MANY_TO_LIST = 200  # men: from here on only their number is printed


def main() -> None:
    """Finds the other men and follows them; writes the two files."""
    source = video()
    cameras = load_cameras()
    scene = read_json(CLIP.base_scene)
    finder = PeopleFinder(OUT / "others_people", MOST_CALLS)
    linked = link_spots(find_spots(source, cameras, finder, scene))
    counted = sorted([spots for spots in linked if is_counted(spots)], key=nearest_to_play)
    not_counted = [spots for spots in linked if not is_counted(spots)]
    men = {"p%d" % number: spots for number, spots in enumerate(counted, 1)}
    unnamed = {"u%d" % number: spots for number, spots in enumerate(not_counted, 1)}
    men = put_together(men, {**men, **unnamed})

    for man, spots in men.items():
        print_man(man, spots)
    left_over = [
        (len(spots), spots[0]["t"], round(nearest_to_play(spots), 1)) for spots in not_counted]
    print("left over:", left_over if len(linked) < TOO_MANY_TO_LIST else len(linked))
    write_who(finder.paid_calls, men, not_counted)
    if "who" in sys.argv:
        return
    follow_men(source, cameras, men)


def put_together(
        men: dict[str, list[Spot]], tracks: dict[str, list[Spot]]) -> dict[str, list[Spot]]:
    """The men, with those of CLIP.tracks_by_eye made from the pieces named there."""
    remade = {
        man: [
            spot for track, first, last in pieces for spot in tracks[track]
            if first - TIME_SLACK <= spot["t"] <= last + TIME_SLACK]
        for man, pieces in CLIP.tracks_by_eye.items()}
    return {man: spots for man, spots in {**men, **remade}.items() if spots}


def follow_men(source: "Video", cameras: CamerasByShot, men: dict[str, list[Spot]]) -> None:
    """Every man's joints; out/others_joints.pkl is written after each man."""
    pictures = PictureStore(source, cameras)
    poses = {}
    with ThreadPoolExecutor(3) as pool:
        for man, spots in men.items():
            search = Search(cameras, pictures, pool)
            path = follow_spots(search, spots)
            poses[man] = search.poses
            print_followed(man, search.poses, path)
            write_pickle(OUT / "others_joints.pkl", poses)


# ---- The result

def write_who(paid_calls: int, men: dict[str, list[Spot]], not_counted: list[list[Spot]]) -> None:
    """Writes out/others_who.json: every spot of the men, and a little of those who do not count."""
    result = dict(
        calls=paid_calls,
        men=men,
        not_counted=[
            [dict(t=spot["t"], hips=spot["hips"], near=spot["near"]) for spot in spots]
            for spots in not_counted
        ],
    )
    text = json.dumps(result, default=lambda array: array.tolist())
    (OUT / "others_who.json").write_text(text)


def print_man(man: str, spots: list[Spot]) -> None:
    """One man's spots in the terminal: when, how near, how well the views agree, his shirt."""
    apart = [spot["apart"] for spot in spots]
    next_man = [spot["next"] for spot in spots]
    colours = {}
    for shot in SHOTS:
        in_shot = [spot["views"][shot]["bgr"] for spot in spots if shot in spot["views"]]
        if in_shot:
            colours[shot] = np.median(in_shot, 0).tolist()
    print(man, "%.1f to %.1f" % (spots[0]["t"], spots[-1]["t"]), len(spots),
          "nearest %.1f m" % nearest_to_play(spots),
          "feet apart %.2f/%.2f" % (np.median(apart), max(apart)),
          "next man %.2f/%.2f" % (np.median(next_man), min(next_man)),
          "step off %.2f" % max(spot.get("step_off", 0) for spot in spots),
          "from", np.round(spots[0]["hips"], 1), "to", np.round(spots[-1]["hips"], 1),
          "BGR", colours)


def print_followed(man: str, poses: PosesByShot, path: HipsPath) -> None:
    """How many pictures one man was found in, and over what time two views met."""
    span = ""
    if path:
        span = "%.2f to %.2f" % (time_of_clock(min(path)), time_of_clock(max(path)))
    print(man, "pictures", {shot: len(found) for shot, found in poses.items()},
          "hips met %d" % len(path), span, flush=True)


if __name__ == "__main__":
    main()
