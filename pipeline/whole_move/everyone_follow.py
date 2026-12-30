"""Everybody near the play, step 2: their joints in every view, between the places where they were met. EVERYONE.md.

    step.py everyone_follow

As pipeline/passer/others_joints.py does it, with its `look_at_place`: he is looked for where the straight line
between his places puts his hips, never carried along from picture to picture, so that nobody is followed onto another
man for longer than one hole. Looked at as often as the scorer and the passer away from their touch (players.py), the
pictures between filled in the same way.

Writes men/MAN/long_joints2_MAN.pkl for every man, and everyone_men.json, their names.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import clip
from shared import np, video
from clip import CLIP
from everyone_teams import shirts_in_views
from everyone_who import lab
from file_io import read_json, write_json, write_pickle
from goalkeeper_rule import TELLS_APART
from others_joints import look_at_place
from players import SPARSE, fill_skipped, stride_of
from scene_types import place_between
from views import SHOTS, load_cameras, seconds_from_shot

BEYOND = 0.2  # seconds past his first and last place: the next instant that was looked at
PICTURES_AT_ONCE = 40  # read from the video
LOOKS_AT_ONCE = 32


def place_of(track: list[dict], seconds: float) -> Any:
    """Where his hips should be: on the straight line between two places, or carried on at either end."""
    times, hips = [place["t"] for place in track], np.array([place["hips"] for place in track])
    for ends, outside in (((0, 1), seconds < times[0]), ((-1, -2), seconds > times[-1])):
        if outside:
            last, before = ends
            speed = (hips[last] - hips[before]) / (times[last] - times[before])
            return hips[last] + speed * [1, 1, 0] * (seconds - times[last])
    return place_between(np.array(times), hips, seconds)


def looks_in(shot: int, cameras: dict, men: dict) -> dict[int, dict]:
    """{picture: {man: where his hips should be}} for one view."""
    wanted: dict[int, dict] = {}
    for frame in range(min(cameras), max(cameras) + 1, stride_of(shot) * SPARSE):
        seconds = seconds_from_shot(shot, frame)
        if frame in cameras:
            wanted[frame] = {
                man: place_of(each["track"], seconds) for man, each in men.items()
                if each["first"] - BEYOND <= seconds <= each["last"] + BEYOND}
    return {frame: places for frame, places in wanted.items() if places}


def follow_in(shot: int, cameras: dict, men: dict, pool: ThreadPoolExecutor) -> dict[str, dict]:
    """{man: his poses in the pictures of one view}."""
    wanted, found = looks_in(shot, cameras, men), {man: {} for man in men}
    shirts = {man: shirts_in_views(each["track"]).get(str(shot)) for man, each in men.items()}
    frames, source = sorted(wanted), video()
    for start in range(0, len(frames), PICTURES_AT_ONCE):
        part = frames[start:start + PICTURES_AT_ONCE]
        pictures = source.grab(part)
        jobs = [(frame, man) for frame in part for man in wanted[frame]]
        people = pool.map(lambda job: look_at_place(
            pictures[job[0]], cameras[job[0]], wanted[job[0]][job[1]]), jobs)
        for (frame, man), person in zip(jobs, people):
            if person is None or (shirts[man] is not None and np.linalg.norm(
                    np.array(lab(person.colour)) - shirts[man]) > TELLS_APART):
                continue
            found[man][frame] = (person.joints, person.confidences, person.score, person.colour)
    return {man: fill_skipped(poses, cameras, stride_of(shot) * SPARSE) for man, poses in found.items()}


def main() -> None:
    """Follows everybody who counts, all views side by side."""
    tracks = read_json(clip.FOLDER / "everyone_who.json")["tracks"]
    men = {"m%d" % number: each for number, each in enumerate(
        [each for each in tracks if each["left_out"] is None], 1)}
    cameras = load_cameras()
    with ThreadPoolExecutor(LOOKS_AT_ONCE) as looks, ThreadPoolExecutor(len(SHOTS)) as views:
        by_shot = dict(zip(SHOTS, views.map(
            lambda shot: follow_in(shot, cameras[shot], men, looks), SHOTS)))
    for man, each in men.items():
        poses = {shot: by_shot[shot][man] for shot in CLIP.shots}
        folder = clip.FOLDER / "men" / man
        folder.mkdir(parents=True, exist_ok=True)
        write_pickle(folder / ("long_joints2_%s.pkl" % man), poses)
        print(man, each["side"], each["first"], each["last"], {shot: len(poses[shot]) for shot in poses})
    write_json(clip.FOLDER / "everyone_men.json", {man: {key: value for key, value in each.items() if key != "track"}
                                                   for man, each in men.items()})


if __name__ == "__main__":
    main()
