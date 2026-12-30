"""Who the goalkeeper is, for a clip in which he does not touch the ball.

In Serie A he is the man nearest the ball at the first touch after the shot (keeper_follow.py).
Without such a touch he is the man nearest the middle of the goal at the shot, met in two or more
views (others_who.py's finding and matching), if that is not the scorer. If he has come out of his
goal (CLIP.keeper_came_out), the search goes on up to the scorer.

Paid calls through the key helper; answers are kept in out/others_people.
Writes out/keeper_start.json {"t": the time, "man": {"hips": place, "views": {shot: his box}}}.

    KICK3D_CLIP=yamal KICK3D_KEYHELPER=http://127.0.0.1:8796 \\
        pipeline/workflow/.venv/bin/python -B pipeline/passer/window_keeper.py
"""
import json

from shared import OUT, np, video
from clip import CLIP
from file_io import read_json, write_json
from others_who import ground_distance, match_people, people_in_views
from people_finder import PeopleFinder
from scene_types import HIPS, joints_as_array
from views import load_cameras

SHOT_TIME = 0.0  # seconds
MIDDLE_OF_GOAL = np.array([0.0, 0.0, 1.0])  # metres, about as high as his hips
SAME_AS_SCORER = 1.0  # metres between hips, as in keeper_follow.py


def main() -> None:
    """Finds everybody round the goal at the shot and writes the one nearest its middle."""
    finder = PeopleFinder(OUT / "others_people", CLIP.most_people_calls)
    centres = [MIDDLE_OF_GOAL, *([scorer_hips()] if CLIP.keeper_came_out else [])]
    people = people_in_views(video(), load_cameras(), finder, SHOT_TIME, centres)
    matches = match_people({shot: found for shot, found in people.items() if found})
    matches.sort(key=lambda match: ground_distance(match.hips, MIDDLE_OF_GOAL))
    for match in matches:
        print(np.round(match.hips, 2), "from the middle of the goal %.1f m" % ground_distance(
            match.hips, MIDDLE_OF_GOAL), "views", sorted(match.group))

    keeper = matches[0]
    if ground_distance(keeper.hips, scorer_hips()) < SAME_AS_SCORER:
        raise SystemExit("the nearest man is the scorer")
    views = {str(shot): people[shot][place].box for shot, place in keeper.group.items()}
    write_json(OUT / "keeper_start.json", dict(
        t=SHOT_TIME, man=dict(hips=keeper.hips.tolist(), views=views)))
    print("calls", finder.paid_calls, json.dumps(views))


def scorer_hips() -> np.ndarray:
    """The middle of the scorer's hips at the shot, from long.py."""
    whole = read_json(OUT / "long_motion.json")["scorer"]["whole"]
    nearest = int(np.argmin(np.abs(np.array(whole["times"]) - SHOT_TIME)))
    return joints_as_array(whole["joints"][nearest])[HIPS].mean(0)


if __name__ == "__main__":
    main()
