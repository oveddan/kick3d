"""Everybody near the play: poses that are another man's, taken out before the bodies are made again. EVERYONE.md.

    step.py everyone_mixed

pipeline/passer/others.py's own test, unchanged: where two men are close in a picture, a pose that fits the other's 3D body
better than his own is left out with the pictures either side. Held against all these men and those in the scene.
"""
import clip
from shared import np
from clip import CLIP
from file_io import read_json, read_pickle, write_json, write_pickle
from long import drop_with_neighbours
from others import Bodies, find_other_mens_poses, load_tracked_bodies
from scene_types import joints_as_array
from views import load_cameras


def main() -> None:
    """Rewrites every man's poses."""
    poses, bodies = {}, {}
    for man in read_json(clip.FOLDER / "everyone_men.json"):
        folder = clip.FOLDER / "men" / man
        poses[man] = read_pickle(folder / ("long_joints2_%s.pkl" % man))
        file = folder / "body.json"
        made = read_json(file)["whole"] if file.exists() else dict(times=[])
        bodies[man] = Bodies(np.array(made["times"]), [joints_as_array(body) for body in made.get("joints") or []])
    known = {role: each for role, each in load_tracked_bodies().items() if len(each.times)}
    mixed, near = find_other_mens_poses(poses, bodies, known, load_cameras())
    said = {}
    for man, by_shot in mixed.items():
        for shot, found in by_shot.items():
            for each in found:
                drop_with_neighbours(poses[man][shot], each.frame)
            said.setdefault(man, {})[shot] = dict(
                pictures=len({each.frame for each in found}), of=sorted({each.other_man for each in found}))
        write_pickle(clip.FOLDER / "men" / man / ("long_joints2_%s.pkl" % man), poses[man])
    write_json(clip.FOLDER / "everyone_mixed.json", dict(mixed=said, near=near, again=sorted(said)))
    print("near another man:", near, "another man's pose:", said, CLIP.shots)


if __name__ == "__main__":
    main()
