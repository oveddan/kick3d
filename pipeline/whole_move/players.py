"""Following a player with every STRIDE-th picture instead of all of them.

pipeline/passer/following.py goes from picture to picture. Here it is given a film with only every
STRIDE-th picture in it (`ThinnedView`), so it runs unchanged; the joints in the pictures left out
are put in between, through the camera's own turn and zoom.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import clip
import following
from shared import events, np, video
import long_follow
from clip import CLIP
from following import follow_man
from live_run import final_event
import quick
from ptz_track import transfer
from sequence import around
from tell import LAPTOP, tell
from views import KICK_FRAME, seconds_from_shot

LOOKS_PER_SECOND = 25  # of real action
SPARSE = 2 if quick.has("looks") else 1  # only every second of these looks is made, except
DENSE_SECONDS = 0.8  # this near where he starts: the touch and the shot are quick, and set the clocks
LONGEST_INTERPOLATED = 2  # looks: a longer hole stays a hole
START_MARGIN = long_follow.SCORER_BOX_MARGIN
AT_ONCE = 6  # followed side by side
if SPARSE > 1:  # he moves further from one look to the next
    following.LONGEST_LOST = 18  # looks without him; there 25
    following.LARGEST_JUMP, following.LARGEST_STEP = 0.55, 0.4  # body sizes; there 0.35 and 0.2


def stride_of(shot: int) -> int:
    """Pictures from one look to the next."""
    rate = CLIP.frames_per_second / CLIP.shot_speed.get(shot, 1.0)
    return max(1, round(rate / LOOKS_PER_SECOND))


class ThinnedView:
    """One view as if it had only every `stride`-th picture, counted from `start`.

    Further than DENSE_SECONDS from the start, only every SPARSE-th of those.
    """

    def __init__(self, source: Any, cameras: dict, start: int, stride: int) -> None:
        self.source, self.start, self.stride = source, start, stride
        self.dense = round(DENSE_SECONDS * LOOKS_PER_SECOND)
        most = (max(cameras) - min(cameras)) // stride + 1
        self.cameras = {number: cameras[self.frame(number)] for number in range(-most, most + 1)
                        if self.frame(number) in cameras}

    def frame(self, number: int) -> int:
        """The picture of the video behind a number of the thinned film."""
        far = max(0, abs(number) - self.dense)
        looks = abs(number) + far * (SPARSE - 1)
        return self.start + (looks if number > 0 else -looks) * self.stride

    def grab(self, numbers: Any) -> dict[int, Any]:
        """As Video.grab, in the thinned film's numbers."""
        pictures = self.source.grab([self.frame(number) for number in numbers])
        return {number: pictures[self.frame(number)] for number in numbers}


def follow(shot: int, cameras: dict, frame: int, box: Any) -> tuple[dict, str]:
    """A man's poses in one view both ways from a picture in which his box is known."""
    view = ThinnedView(video(), cameras, frame, stride_of(shot))
    find = partial(long_follow.find_player, on_his_side=False)
    back, why_back = follow_man(view, view.cameras, 0, box, -1, find)
    ahead, why_ahead = follow_man(view, view.cameras, 0, box, 1, find)
    poses = {view.frame(number): record for number, record in {**back, **ahead}.items()}
    return poses, "back: %s; ahead: %s" % (why_back, why_ahead)


def fill_skipped(poses: dict, cameras: dict, stride: int) -> dict:
    """The poses with those of the pictures between two looks put in proportion."""
    every = dict(poses)
    known = sorted(poses)
    for start, end in zip(known, known[1:]):
        if not 1 < end - start <= stride * LONGEST_INTERPOLATED:
            continue
        for frame in range(start + 1, end):
            if frame not in cameras:
                continue
            share = (frame - start) / (end - start)
            joints = ((1 - share) * transfer(cameras[start], cameras[frame], np.array(poses[start][0]))
                      + share * transfer(cameras[end], cameras[frame], np.array(poses[end][0])))
            sureness = np.minimum(poses[start][1], poses[end][1])
            every[frame] = (joints, sureness, min(poses[start][2], poses[end][2]), poses[start][3])
    return every


def follow_everywhere(starts: dict[int, tuple[int, Any]], cameras: dict, event: str,
                      what: str) -> tuple[dict, dict]:
    """{shot: poses in every picture}, and {shot: the pictures looked at}. starts: frame, box.

    Tells an event of this name, with these words, for each view as it is finished.
    """
    def one(shot: int) -> tuple[dict, str]:
        found, ends = follow(shot, cameras[shot], *starts[shot])
        first, last = (min(found), max(found)) if found else (starts[shot][0],) * 2
        tell(event, LAPTOP, what, shot=shot, pictures=len(found),
             **{"from": seconds_from_shot(shot, first), "to": seconds_from_shot(shot, last)})
        return found, ends

    poses, looked = {shot: {} for shot in CLIP.shots}, {shot: [] for shot in CLIP.shots}
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for shot, (found, ends) in zip(starts, pool.map(one, starts)):
            looked[shot] = sorted(found)
            poses[shot] = fill_skipped(found, cameras[shot], stride_of(shot) * SPARSE)
            seconds = [(frame - KICK_FRAME[shot]) / CLIP.frames_per_second for frame in looked[shot]]
            print("  shot", shot, len(found), "poses",
                  "%.2f to %.2f" % (seconds[0], seconds[-1]) if seconds else "", ends, flush=True)
    return poses, looked


def joints_at_shot() -> dict[int, tuple[int, Any]]:
    """{shot: (picture, his 17 joints there)}, as the live run has them so far.

    What its 3D body was made of, once that is there; before that, what it found in the view alone.
    """
    last = {}
    for event in events():
        if event["step"] == "joints" and event["shot"] in CLIP.shots and event.get("xy"):
            last[event["shot"]] = (event["frame"], np.array(event["xy"], float))
    body = final_event(events(), "body3d")
    if body:
        last.update({view["shot"]: (last[view["shot"]][0], np.array(view["xy"], float))
                     for view in body["views"] if view.get("used") and view["shot"] in last})
    return last


def scorer_starts(cameras: dict) -> dict[int, tuple[int, Any]]:
    """Where he is at the shot, in each view."""
    return {shot: (KICK_FRAME[shot], around(joints, np.ones(len(joints)), START_MARGIN))
            for shot, (frame, joints) in joints_at_shot().items()
            if frame == KICK_FRAME[shot] and frame in cameras[shot]}
