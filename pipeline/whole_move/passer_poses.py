"""One man's poses in every view: the passer followed both ways from the pass, the scorer as he was
followed before; then both looked for again. Used by man.py.

The second look is pipeline/passer/long_fill.py's, at every look of players.py instead of every picture.
Writes long_joints2_ROLE.pkl.
"""
from concurrent.futures import ThreadPoolExecutor

import clip
import long_fill
from shared import OUT, np, video
from file_io import read_json, read_pickle, write_pickle
import quick
from players import SPARSE, fill_skipped, follow_everywhere, stride_of
from views import SHOTS, load_cameras, nearest_frame, seconds_from_shot

ROUND_THE_PASS = 1.2  # seconds each way: with the cut "short"


def passer_starts(state: dict, cameras: dict) -> dict:
    """His box in every view: seen where he was matched, else round a man standing there."""
    starts = {}
    for shot in SHOTS:
        if str(shot) in state["passer_boxes"]:
            frame, box = state["passer_boxes"][str(shot)]
        else:
            frame = nearest_frame(shot, state["pass_time"])
            if frame not in cameras[shot]:
                continue
            box, _ = long_fill.box_of_standing_man(
                cameras[shot][frame], np.array(state["passer_hips"]))
        starts[shot] = (frame, [float(corner) for corner in box])
    return starts


def round_the_pass(cameras: dict, pass_time: float) -> dict:
    """The cameras between which he is followed: all, or only those shortly round the pass."""
    if not quick.has("short"):
        return cameras
    return {shot: {frame: camera for frame, camera in of_shot.items()
                   if abs(seconds_from_shot(shot, frame) - pass_time) <= ROUND_THE_PASS}
            for shot, of_shot in cameras.items() if shot in SHOTS}


def look_again(source: object, cameras: dict, poses: dict, looked: dict) -> dict:
    """One round: where he is missing and another view has him, every stride-th picture."""
    def one(shot: int) -> tuple[dict, int]:
        stride = stride_of(shot) * SPARSE
        anchor = looked[shot][0] if looked[shot] else 0
        places = [place for place in long_fill.places_to_look(cameras, poses, shot)
                  if (place.frame - anchor) % stride == 0]
        found = long_fill.look_again(source, cameras[shot], places)
        return {frame: record[:4] for frame, record in found.items()}, len(places)

    with ThreadPoolExecutor(len(SHOTS)) as pool:
        answers = dict(zip(SHOTS, pool.map(one, SHOTS)))
    print("   again:", {shot: "%d of %d" % (len(found), asked)
                        for shot, (found, asked) in answers.items()}, flush=True)
    return {shot: fill_skipped({**poses[shot], **found}, cameras[shot], stride_of(shot) * SPARSE)
            for shot, (found, _) in answers.items()}


def poses_of(role: str) -> None:
    """Follows the passer, or takes the scorer as he was followed; then fills him in."""
    cameras, state = load_cameras(), read_json(clip.STATE_FILE)
    if role == "passer":
        poses, looked = follow_everywhere(
            passer_starts(state, cameras), round_the_pass(cameras, state["pass_time"]),
            "whole_passer_track", "The passer is followed both ways from the pass in this view.")
    else:
        poses = read_pickle(OUT / "long_joints.pkl")[role]
        looked = read_pickle(OUT / "looked.pkl")[role]
    source = video()
    for _ in range(1 if quick.has("short") else long_fill.ROUNDS):
        poses = look_again(source, cameras, poses, looked)
    write_pickle(OUT / ("long_joints2_%s.pkl" % role), poses)
