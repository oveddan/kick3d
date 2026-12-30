"""After the scene is published: every player once more, from the first to the last instant that two views have him.

    step.py longer_players ROLE     looks for him further out: longer_ROLE.json and longer_kept_ROLE.pkl, if there is more
    step.py longer_players scene    the published scene written again with them, under another name, and the event for it

Only with KICK3D_WHOLE_FULL_STRETCH=1 (run.py). The scene that is there stays as it is, and so does every body in it: a
player only gets more instants before and after. Whatever goes wrong here, the published scene is what is shown.
"""
from __future__ import annotations

import json
import os
import sys

NAME = "-full"  # after the name of the scene written again: a page loads each name once
SWITCH = "KICK3D_WHOLE_FULL_STRETCH"
KEEPER = "keeper"


def is_wanted() -> bool:
    """Whether the players are to be followed on, after the scene is published."""
    return os.environ.get(SWITCH) == "1"


def look_for(role: str) -> None:
    """One player, in the folder his body is in."""
    import full_stretch
    from file_io import read_json, read_pickle, write_json, write_pickle
    from goalkeeper_side import FILE_NAME
    from shared import OUT, cameras as stored_cameras
    from views import load_cameras
    helpers, directions = full_stretch.helpers(), (-1, 1)
    if role == KEEPER:
        said = read_json(OUT / FILE_NAME)
        made = said["body"]
        if (said.get("limbs") or {}).get("cut_at") is not None:
            directions = (-1,)  # his end was cut on purpose: nothing is put there again
    else:
        made = read_json(OUT / ("bodies_%s.json" % role))
    kept = read_pickle(OUT / ("kept_%s.pkl" % role))
    longer, poses = full_stretch.extend(helpers, role, made, read_pickle(OUT / ("long_joints2_%s.pkl" % role)), kept,
                                        load_cameras(), stored_cameras(), directions)
    if longer is not made:
        write_pickle(OUT / ("longer_kept_%s.pkl" % role), poses)
        write_json(OUT / ("longer_%s.json" % role), longer)


def with_longer(scene: dict, role: str, made: dict, poses: dict) -> dict:
    """The scene with this player for longer; the scene as it is if that is not where the pictures have him."""
    import numpy as np
    import scene as scene_step
    new = json.loads(json.dumps(scene))
    place = next(index for index, player in enumerate(new["players"]) if player["id"] == role)
    before, longer = new["players"][place], scene_step.players({role: made}, {})[0]
    before.update({key: longer[key] for key in ("times", "joints", "support", "miss_cm")})
    before["why"] = [*before["why"], "shown from %.2f to %.2f s: as far as two views have him" % (
        made["times"][0], made["times"][-1])]
    seen = scene_step.joints_in_pictures({role: poses})
    size = np.array([new["video"]["width"], new["video"]["height"]])
    for view in new["views"]:
        view["fit_px"].update(scene_step.check.fits_in_view(view, [before], seen, size))
    new["quality"].setdefault("before_body_solver", {}).update(scene_step.before_solver({role: made}))
    rows = scene_step.check.compare_with_pictures(
        dict(new, players=[before], ball=dict(new["ball"], points=[])), dict(joints=seen, ball={}))
    problems = scene_step.check.problems_with(new) + scene_step.check.far_off(rows, wrong_only=True)
    if problems:
        print("%s stays as he is: %s" % (role, "; ".join(problems[:3])), flush=True)
    return scene if problems else new


def write_scene() -> None:
    """The scene that was published last, with every player who has more."""
    import clip
    import scene as scene_step
    from file_io import read_json, read_pickle, write_json
    from goalkeeper_side import folder_of
    name = "auto-" + clip.FOLDER.name
    late = clip.SCENES / (name + scene_step.LATE_NAME + ".json")
    published = read_json(late if late.exists() else clip.SCENES / (name + ".json"))
    scene = published
    for role in [player["id"] for player in published["players"]]:
        folder = folder_of(clip.FOLDER) if role == KEEPER else clip.FOLDER
        file = folder / ("longer_%s.json" % role)
        if file.exists():
            scene = with_longer(scene, role, read_json(file), read_pickle(folder / ("longer_kept_%s.pkl" % role)))
    if scene is published:
        print("nobody is shown for longer", flush=True)
        return
    scene["name"] = name + NAME
    write_json(clip.SCENES / (scene["name"] + ".json"), scene)
    scene_step.tell_scene(scene, "The scene is written again, now with every player for as long as two views have him.")


def main() -> None:
    """The scene, or one player."""
    write_scene() if sys.argv[1] == "scene" else look_for(sys.argv[1])


if __name__ == "__main__":
    main()
