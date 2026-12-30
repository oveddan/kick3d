"""The goalkeeper followed by the functions of pipeline/passer/keeper_follow.py, but as fast as the other two men.

Two things differ from its own `follow_keeper`:
- As in players.py he is looked at 25 times a second, with the cut "looks" half as often away from where he
  starts, and the pictures between are filled in.
- What does not depend on each other is asked at the same time, for a pose service that answers waiting
  questions together: a crop upright and on both its sides, the way back and the way ahead, the pictures
  looked at again.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import keeper_follow
from clip import CLIP
from following import LOWEST_SCORE, Finding, Followed, fits_guess, follow_man
from players import SPARSE, ThinnedView, fill_skipped, stride_of
from shared import video

CROPS = ThreadPoolExecutor(32)  # never waits for one of its own
PICTURES = ThreadPoolExecutor(12)


def find_poses(picture: Any, box: Any, with_turned: bool) -> list[dict]:
    """As in keeper_follow.py: upright first, then on each side."""
    turned = [CROPS.submit(keeper_follow.poses_in_turned_box, picture, box, turns)
              for turns in (keeper_follow.QUARTER_TURNS if with_turned else ())]
    found = keeper_follow.poses_in_box(picture, box)
    return found + [person for each in turned for person in each.result()]


def follow_both_ways(view: ThinnedView, start: keeper_follow.Start) -> tuple[dict, str]:
    """His poses in the looks of one view, {picture: record}, and why following stopped."""
    def find_keeper(picture: Any, box: Any, followed: Followed) -> Finding:
        person = keeper_follow.most_like_him(find_poses(picture, box, with_turned=True), followed)
        record = keeper_follow.describe_pose(picture, person, start.colour)
        good = person["score"] >= LOWEST_SCORE and record[3] <= keeper_follow.SHIRT_COLOUR_LIMIT
        return Finding(person["xy"], good and fits_guess(person["xy"], followed), record)

    with ThreadPoolExecutor(2) as pool:
        (ahead, why_ahead), (back, why_back) = pool.map(
            lambda direction: follow_man(view, view.cameras, 0, start.box, direction, find_keeper), (1, -1))
    poses = {view.frame(number): record for number, record in {**ahead, **back}.items()}
    return poses, "back: %s; ahead: %s" % (why_back, why_ahead)


def look_again(cameras: dict, places: list, colour: Any) -> dict:
    """keeper_follow.py's second look, where the other views put him, many pictures at a time."""
    found: dict = {}
    for first in range(0, len(places), keeper_follow.PICTURES_AT_ONCE):
        part = places[first:first + keeper_follow.PICTURES_AT_ONCE]
        pictures = video().grab([place.frame for place in part])
        records = PICTURES.map(lambda place: keeper_follow.look_at_place(
            pictures[place.frame], cameras[place.frame], place.hips, colour, with_turned=True), part)
        found.update({place.frame: record for place, record in zip(part, records) if record is not None})
    return found


def follow_keeper(cameras: dict, seconds: float, man: dict) -> dict:
    """{shot: {picture: record}}, from the instant at which he is known in some views."""
    keeper_follow.find_poses = find_poses  # its second look asks through it too
    starts = keeper_follow.find_starts(video(), cameras, seconds, man)
    views = {shot: ThinnedView(video(), cameras[shot], starts[shot].frame, stride_of(shot))
             for shot in CLIP.shots}

    def fill(shot: int, poses: dict) -> dict:
        return fill_skipped(poses, cameras[shot], stride_of(shot) * SPARSE)

    looked, every = {}, {}
    with ThreadPoolExecutor(len(CLIP.shots)) as pool:
        for shot, (poses, ends) in zip(CLIP.shots, pool.map(
                lambda shot: follow_both_ways(views[shot], starts[shot]), CLIP.shots)):
            looked[shot], every[shot] = poses, fill(shot, poses)
            print("  view", shot, len(poses), "poses;", ends, flush=True)
    # One view after the other, so that what is found in one helps the next.
    for shot in CLIP.shots:
        looks = set(map(views[shot].frame, views[shot].cameras))
        places = [place for place in keeper_follow.places_to_look(cameras, every, shot) if place.frame in looks]
        found = look_again(cameras[shot], places, starts[shot].colour)
        every[shot] = fill(shot, {**looked[shot], **found})
        print("  again, view", shot, "asked", len(places), "found", len(found), flush=True)
    return every
