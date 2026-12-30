"""Everybody near the play, the last step: the new scene, how it went, and pictures to judge it by. EVERYONE.md.

    step.py everyone_scene [--against HAND_SCENE]

The new scene is the stored one with a player more for every man whose body was not refused, through the same format
check and the same comparison with the pictures as the goalkeeper. A man who fails either is left out, not the scene.
Never writes over a scene that this program did not make.
"""
import argparse
import datetime
import json
from pathlib import Path

import clip
from shared import OUT, cv2, np, video
import scene as scene_step
from clip import CLIP, SCENES
from everyone_teams import ATTACKING, DEFENDING
from file_io import read_json, read_pickle, write_json
from goalkeeper import LIMBS, as_array, summary
from numbered_people import colour_of
from views import SHOTS, load_cameras, nearest_frame

MADE_BY = "whole_move/everyone.py"
SAME_MAN_CM = 60.0  # middle distance between hips: further apart they are two men, not one measured badly
AT_THE_SAME_TIME = 0.03  # seconds
PICTURES = 5  # instants in the picture to judge by
BONES = [*LIMBS, (5, 6), (11, 12), (5, 11), (6, 12)]


def as_player(role: str, made: dict, verdict: dict) -> dict:
    """One man as the scene has him."""
    man = scene_step.players({role.replace(" ", "-"): made}, {})[0]
    return dict(man, role=role, verdict=verdict["verdict"], why=verdict["why"])


def wrong_with(scene: dict, man: dict, seen: dict) -> tuple[list[str], dict]:
    """What speaks against him, by the format and the pictures; and how far he is from them, cm by view."""
    alone = dict(scene, players=[man], ball=dict(scene["ball"], points=[]))
    rows = scene_step.check.compare_with_pictures(alone, dict(joints=seen, ball={}))
    problems = scene_step.check.problems_with_player(man)
    return problems + scene_step.check.far_off(rows, wrong_only=True), {
        str(shot): round(float(np.median(np.concatenate(each)[:, 1])), 1) for (shot, _), each in rows.items()}


def add_men(scene: dict, men: dict) -> dict:
    """Puts them in; what became of each, by the name he was followed under."""
    size = np.array([scene["video"]["width"], scene["video"]["height"]])
    counts, told = {DEFENDING: 0, ATTACKING: 0}, {}
    for man, facts in men.items():
        folder = clip.FOLDER / "men" / man
        file = folder / "body.json"
        if not file.exists():
            told[man] = dict(facts, role=None, verdict="refused", why=["his body's program failed"])
            continue
        body = read_json(file)
        said = dict(facts, role=None, verdict=body["verdict"], why=body["why"])
        told[man] = said
        if body["verdict"] == "refused":
            continue
        role = "%s %d" % (facts["side"], counts[facts["side"]] + 1)
        player = as_player(role, body["made"], body)
        seen = scene_step.joints_in_pictures({player["id"]: read_pickle(folder / ("kept_%s.pkl" % man))})
        problems, misses = wrong_with(scene, player, seen)
        times, views = player["times"], [len(row["views"]) for row in body["made"]["rows"]]
        said.update(body_from=times[0], body_to=times[-1], bodies=len(times), off_pictures_cm=misses,
                    views_at_an_instant={str(count): views.count(count) for count in sorted(set(views))})
        if problems:
            said.update(verdict="refused", why=problems[:3])
            continue
        counts[facts["side"]] += 1
        said["role"] = role
        scene["players"].append(player)
        for view in scene["views"]:
            view["fit_px"].update(scene_step.check.fits_in_view(view, [player], seen, size))
        scene["quality"].setdefault("verdicts", {})[role] = dict(verdict=said["verdict"], why=said["why"])
    return told


def hips_of(player: dict) -> np.ndarray:
    """His hips at every instant."""
    return as_array(player["joints"])[:, 11:13].mean(1)


def apart_cm(ours: dict, theirs: dict) -> np.ndarray:
    """Centimetres between two men's hips at the instants both have."""
    times, their_times, hips = np.array(ours["times"]), np.array(theirs["times"]), hips_of(theirs)
    both = np.abs(times[:, None] - their_times[None]).min(1) < AT_THE_SAME_TIME
    there = np.stack([np.interp(times, their_times, hips[:, axis]) for axis in range(3)], 1)
    off = 100 * np.linalg.norm(hips_of(ours) - there, axis=1)[both]
    return off[np.isfinite(off)]


def hold_against(scene: dict, other: dict) -> dict:
    """For every man of a hand-made scene, who of ours he is, and how far apart they are."""
    said = {}
    for theirs in other["players"]:
        if not theirs["times"]:
            continue
        found = [(float(np.median(off)), ours, off) for ours in scene["players"]
                 if len(off := apart_cm(ours, theirs))]
        near = [each for each in found if each[0] <= SAME_MAN_CM]
        said[theirs["role"]] = [dict(
            ours=ours["role"], hips_cm=summary(off), instants_both=len(off), of_theirs=len(theirs["times"]))
            for _, ours, off in sorted(near, key=lambda each: -len(each[2]))]
    said["not in the hand-made scene"] = [
        ours["role"] for ours in scene["players"]
        if not any(ours["role"] == each["ours"] for rows in said.values() for each in rows)]
    return said


def draw_everybody(scene: dict, cameras: dict) -> None:
    """everybody.jpg: every body of the scene over the pictures, one row a view, some instants across."""
    source, rows = video(), []
    times = [player["times"] for player in scene["players"] if player["times"]]
    instants = np.linspace(min(each[0] for each in times), max(each[-1] for each in times), PICTURES + 2)[1:-1]
    for shot in SHOTS:
        cells = []
        for seconds in instants:
            frame = nearest_frame(shot, seconds)
            if frame not in cameras[shot]:
                cells.append(np.zeros((540, 960, 3), np.uint8))
                continue
            picture = source.grab([frame])[frame].copy()
            for number, player in enumerate(scene["players"], 1):
                known = np.array(player["times"] or [np.inf])
                nearest = int(np.argmin(np.abs(known - seconds)))
                if abs(known[nearest] - seconds) > AT_THE_SAME_TIME:
                    continue
                drawn = cameras[shot][frame].project(as_array(player["joints"])[nearest])
                for start, end in BONES:
                    if np.abs(drawn[[start, end]]).max() < 5000:  # not NaN either
                        cv2.line(picture, tuple(np.int32(drawn[start]).tolist()),
                                 tuple(np.int32(drawn[end]).tolist()), colour_of(number), 2, cv2.LINE_AA)
                top = np.nanmin(drawn, axis=0)
                if np.isfinite(top).all() and np.abs(top).max() < 5000:
                    cv2.putText(picture, player["role"], (int(top[0]) - 20, int(top[1]) - 12), 0, 0.8,
                                colour_of(number), 2, cv2.LINE_AA)
            cv2.putText(picture, "view %d  %.2f s" % (shot, seconds), (12, 40), 0, 1.2, (255, 255, 255), 3)
            cells.append(cv2.resize(picture, (960, 540), interpolation=cv2.INTER_AREA))
        rows.append(np.hstack(cells))
    cv2.imwrite(str(OUT / "everybody.jpg"), np.vstack(rows))


def main() -> None:
    """Writes the scene, everyone.json and the picture."""
    options = argparse.ArgumentParser()
    options.add_argument("--against", type=Path)
    against = options.parse_args().against
    scene, result = read_json(CLIP.base_scene), read_json(clip.FOLDER / "everyone.json")
    who = read_json(clip.FOLDER / "everyone_who.json")
    base = scene["name"]
    result["men"] = add_men(scene, read_json(clip.FOLDER / "everyone_men.json"))
    result["left_out"] = [{key: value for key, value in each.items() if key != "track"} for each in who["tracks"]
                          if each["left_out"] and each["left_out"] != "already in the scene"]
    result.update(goalkeeper=who["goalkeeper"], people_met=len(who["tracks"]))
    result["sightings_in_one_view_only"] = who["sightings_in_one_view_only"]
    scene.update(name="auto-" + clip.FOLDER.name, title=scene["title"] + ", with everyone near the play")
    scene["made"] = dict(how="built offline", date=str(datetime.date.today()), by_hand=[],
                         source="%s from %s" % (MADE_BY, base))
    problems = scene_step.check.problems_with(scene)
    folder = SCENES if result["base_is_shown"] and not problems else clip.FOLDER
    file = folder / (scene["name"] + ".json")
    if file.exists() and not json.loads(file.read_text())["made"]["source"].startswith(MADE_BY):
        raise SystemExit("%s was made by something else" % file)
    write_json(file, scene)
    result.update(scene=str(file), problems=problems,
                  players={player["role"]: player["verdict"] for player in scene["players"]})
    if against:
        result["against"] = hold_against(scene, read_json(against))
    write_json(clip.FOLDER / "everyone.json", result, indent=1)
    draw_everybody(scene, load_cameras())
    print(json.dumps({key: result.get(key) for key in ("players", "problems", "against", "scene")}, indent=1))


if __name__ == "__main__":
    main()
