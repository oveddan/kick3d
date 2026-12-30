"""The goalkeeper added to a stored whole move: an experiment, not part of the live run. GOALKEEPER.md.

    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B pipeline/whole_move/goalkeeper.py \\
        EVENTS_OR_RUN_FOLDER VIDEO NAME [--against SCENE]

1. Views, clocks and cameras come from the stored scene auto-NAME.json (stored_setup.py).
2. He is chosen twice from the same people: by kick3d-who-goalkeeper (goalkeeper_ask.py) and by a plain
   rule (goalkeeper_rule.py). Both name one man: "found". Only one names anybody: his, "unchecked".
   Two men: refused.
3. Whoever it is must stand in or near the penalty area of the attacked goal.
4. pipeline/passer/keeper_follow.py follows him, bodies.py makes his 3D, verdicts.py judges it.
5. pipeline/live/out/scenes/auto-NAME-goalkeeper.json is the stored scene with him in it.

Works in pipeline/whole_move/out/NAME-goalkeeper; goalkeeper.json there says how it went. --against holds him
against the keeper of a hand-made scene.
"""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "passer")]  # as step.py does: `clip` must be ours

import numpy as np  # noqa: E402

import stored_setup  # noqa: E402

ROLE = "keeper"  # what the hand-made scenes and the page call him
ASKED_AT = (0.0, 0.6)  # seconds from the shot; the second only if the first does not say who he is
BEST_FIRST = ("found", "unchecked", "refused", "nobody")
PENALTY_AREA = (16.5, 20.16)  # metres from the goal line, and to each side of the goal's middle
NEAR_AREA = 5.0  # metres outside it that still count as near
VIEWS_FOR_GOOD = 3
ONE_INSTANT = 0.05  # seconds
SECONDS_A_ROW = 0.25  # of the table of how well he is known
LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]


class Refused(Exception):
    """Why there is no goalkeeper."""


class NotAsked(Exception):
    """Why nobody could be looked for: Roboflow did not answer. It says nothing about the clip."""


def distance_outside_area(hips: Any) -> float:
    """Metres from the penalty area of the attacked goal, seen from above; 0 inside it or in the goal."""
    length, half_width = PENALTY_AREA
    return float(np.hypot(max(0.0, hips[0] - length), max(0.0, abs(hips[1]) - half_width)))


def man_of(picks: list) -> dict:
    """The one man that several views' picks are, or why there is none."""
    from goalkeeper_ask import same_man
    said = dict(views=[pick.shot for pick in picks], hips=None, agree=None)
    if len(picks) >= 2:
        hips, apart, agree = same_man(picks)
        said.update(hips=np.round(hips, 3).tolist(), agree=agree,
                    apart_m={str(shot): round(away, 2) for shot, away in apart.items()})
    return said


def decide(gemini: list, rule: list) -> dict:
    """The two answers put together: how sure, which picks, and why."""
    from goalkeeper_ask import same_man
    named = dict(gemini=gemini, rule=rule)
    answers = {name: man_of(picks) for name, picks in named.items()}
    # Views that mean different men are no answer: nobody knows which of them is right.
    split = [name for name in named if answers[name]["agree"] is False]
    named = {name: picks for name, picks in named.items() if name not in split}
    note = "".join("; %s means different men in different views" % name for name in split)
    whole = [name for name, picks in named.items() if len(picks) >= 2]
    decision = dict(answers=answers, same=None, state="nobody", picks=[],
                    why="neither names one man in two views" + note)
    if not whole:
        return decision
    if all(named.get(name) for name in answers):
        # Every view's pick, of either, must be of one man.
        _, _, same = same_man([*gemini, *rule])
        if not same:
            return dict(decision, state="refused", same=False, why="Gemini names a man at %s, the rule one "
                        "at %s" % (answers["gemini"]["hips"], answers["rule"]["hips"]))
        merged = {pick.shot: pick for pick in [*rule, *gemini]}
        return dict(decision, state="found", same=True, picks=list(merged.values()),
                    why="Gemini and the rule name the same man")
    return dict(decision, state="unchecked", picks=named[whole[0]],
                why="only %s names him%s" % (whole[0], note))


def scorer_hips(scene: dict | None, seconds: float) -> Any:
    """The scorer's hips at an instant: from the scene; without one the live run's body, at the shot only."""
    from shared import events
    from live_run import final_event
    if scene is not None:
        scorer = next(player for player in scene["players"] if player["role"] == "scorer")
        times = np.array(scorer["times"])
        nearest = int(np.argmin(np.abs(times - seconds)))
        known = abs(times[nearest] - seconds) < ONE_INSTANT
        joints = scorer["joints"][nearest] if known else None
    else:
        joints = final_event(events(), "body3d")["joints"] if seconds == 0 else None
    if joints is None or None in joints[11:13]:
        return None
    return np.mean(joints[11:13], axis=0)


def choose(cameras: dict, scene: dict | None, result: dict) -> tuple[float, dict]:
    """The instant and the man, in the form keeper_follow.py starts from. Raises Refused."""
    from shared import OUT
    from goalkeeper_ask import (
        MOST_FINDER_CALLS, NOT_ASKED, PeopleFinder, ask_gemini, crowds_at, note_paid, same_man)
    from goalkeeper_rule import by_rule
    from joints import PoseError
    finder, tried = PeopleFinder(OUT / "people", MOST_FINDER_CALLS), []
    result["asked"] = {}
    try:
        for seconds in ASKED_AT:
            try:
                crowds = crowds_at(seconds, cameras, finder)
            except PoseError as error:
                result["people_not_asked"] = "at %.1f s: %s" % (seconds, error)
                break
            gemini, gemini_said = ask_gemini(seconds, crowds)
            rule, rule_said = by_rule(crowds, cameras, scorer_hips(scene, seconds))
            decision = decide(gemini, rule)
            if any(answer["reason"] == NOT_ASKED for answer in gemini_said.values()):
                result["gemini_not_asked"] = True
                decision["why"] += "; Gemini could not be asked"
            tried.append((seconds, decision))
            result["asked"]["%.1f" % seconds] = dict(
                gemini=gemini_said, rule=rule_said,
                **{key: decision[key] for key in ("answers", "same", "state", "why")})
            print(json.dumps(result["asked"]["%.1f" % seconds], indent=1), flush=True)
            if decision["state"] == "found" or "gemini_not_asked" in result:
                break
    finally:
        note_paid(finder)
    if not tried:
        raise NotAsked(result["people_not_asked"])
    seconds, decision = min(tried, key=lambda each: BEST_FIRST.index(each[1]["state"]))
    result.update(at=seconds, choice=decision["state"], choice_why=decision["why"])
    if not decision["picks"]:
        raise Refused(decision["why"])
    hips, _, _ = same_man(decision["picks"])
    outside = distance_outside_area(hips)
    result.update(hips=np.round(hips, 2).tolist(), outside_area_m=round(outside, 1),
                  near_goal=outside <= NEAR_AREA)
    if outside > NEAR_AREA:
        raise Refused("the man named stands %.0f m outside the penalty area" % outside)
    return seconds, dict(
        hips=hips.tolist(), views={str(pick.shot): pick.person.box for pick in decision["picks"]})


def follow(cameras: dict, seconds: float, man: dict) -> dict:
    """His joints in every view, by the hand-made scenes' own follower."""
    from goalkeeper_follow import follow_keeper
    from shared import OUT
    from file_io import write_pickle
    import joints
    if joints.SERVICE != os.environ.get(stored_setup.POSE_SERVICE):  # read when joints.py is imported
        raise SystemExit("this would ask the live page's pose service, not our own")
    poses = follow_keeper(cameras, seconds, man)
    write_pickle(OUT / ("long_joints2_%s.pkl" % ROLE), poses)
    return poses


def make_body(seconds: float) -> dict:
    """One body an instant, with the passer's step: it takes the time of the pass for where to begin."""
    import clip
    import bodies
    from file_io import read_json, write_json
    write_json(clip.STATE_FILE, dict(read_json(clip.STATE_FILE), pass_time=seconds), indent=1)
    made = bodies.make(ROLE)
    write_json(clip.FOLDER / ("bodies_%s.json" % ROLE), made)
    return made


def judge(made: dict, seconds: float, choice: str, why: str) -> dict:
    """The passer's rules; and good only if two ways chose him and three views see him most of the time."""
    import verdicts
    verdicts.judge_man(ROLE, made, seconds)
    counts = [len(row["views"]) for row in made.get("rows", [])]
    if counts and np.median(counts) < VIEWS_FOR_GOOD:
        verdicts.say(ROLE, "rough", "mostly only two views see him, so nothing checks them")
    if choice == "unchecked":
        verdicts.say(ROLE, "rough", "who he is, is unchecked: " + why)
    verdicts.show_what_there_is({ROLE} if made["times"] else set())
    said = verdicts.read()[ROLE]
    # left out: no body, or one that is not where the views have him
    return dict(verdict="refused" if said.get("left_out") else said["verdict"], why=said["why"])


def as_array(joints: list) -> np.ndarray:
    """Bodies as numbers, NaN for a joint that is not known."""
    return np.array([[joint or [np.nan] * 3 for joint in body] for body in joints], float)


def how_well(made: dict) -> list[dict]:
    """How well he is known, SECONDS_A_ROW at a time."""
    if not made["times"]:
        return []
    times, bodies = np.array(made["times"]), as_array(made["joints"])
    lengths = np.stack([np.linalg.norm(bodies[:, start] - bodies[:, end], axis=1)
                        for start, end in LIMBS], 1)
    usual, hips = np.nanmedian(lengths, 0), bodies[:, 11:13].mean(1)
    table = []
    for start in np.arange(np.floor(times[0] / SECONDS_A_ROW) * SECONDS_A_ROW, times[-1], SECONDS_A_ROW):
        here = np.flatnonzero((times >= start) & (times < start + SECONDS_A_ROW))
        if not len(here):
            table.append(dict(start=round(float(start), 2), bodies=0))
            continue
        misses = [miss for index in here for miss in made["rows"][index]["miss_cm"].values()
                  if miss is not None]
        off, heights = np.abs(lengths[here] / usual - 1), hips[here, 2]
        table.append(dict(
            start=round(float(start), 2), bodies=len(here),
            views=float(np.median([len(made["rows"][index]["views"]) for index in here])),
            miss_cm=round(float(np.median(misses)), 1) if misses else None,
            worst_miss_cm=max(misses, default=None),
            joints_missing=round(float(np.mean([made["joints"][index].count(None) for index in here])), 1),
            limb_off_percent=None if np.isnan(off).all() else round(100 * float(np.nanmax(off))),
            hips_height_m=None if np.isnan(heights).all() else round(float(np.nanmedian(heights)), 2)))
    return table


def limbs_give_way(made: dict) -> dict | None:
    """From when he is not to be drawn any more, or None in `cut_at`. A body with fixed limbs: `off_pictures`.
    Else from when his limbs no longer hold their length and never do again; and the share of instants
    before it that are beyond the limits too. The chain's own check and limits (pipeline/live/sequence.py), over
    its shortest window round each instant; both limits must be broken, at every instant to the end."""
    from sequence import GOOD_LIMB_CHANGE, SHORTEST_WINDOW, USUAL_INSTANTS
    if not made["times"]:
        return None
    if made.get("solved"):
        return off_pictures(made)
    times, bodies = np.array(made["times"]), as_array(made["joints"])
    lengths = np.stack([np.linalg.norm(bodies[:, start] - bodies[:, end], axis=1)
                        for start, end in LIMBS], 1)
    off = np.abs(lengths / np.nanmedian(lengths, 0) - 1)
    broken = []
    for instant in times:
        near = off[np.abs(times - instant) <= SHORTEST_WINDOW / 2 + 1e-6]
        change = [np.percentile(limb[np.isfinite(limb)], USUAL_INSTANTS)
                  for limb in near.T if np.isfinite(limb).any()]
        # No limb known at all: nothing holds.
        broken.append(not change or (np.median(change) > GOOD_LIMB_CHANGE[0]
                                     and max(change) > GOOD_LIMB_CHANGE[1]))
    holds = np.flatnonzero(~np.array(broken))
    end = int(holds[-1]) + 1 if len(holds) else 0
    return dict(cut_at=float(times[end]) if end < len(times) else None, instants_kept=end,
                kept_beyond_limits_percent=round(100 * float(np.mean(broken[:end]))) if end else None)


def off_pictures(made: dict) -> dict:
    """The same for a body with fixed limbs, which cannot fail that check: it stays smooth where it is wrong,
    as in a dive. He is drawn until the views' joints are too far from him, by the limit of verdicts.py
    over the same window; never cut before the shot."""
    import verdicts
    from sequence import SHORTEST_WINDOW
    times = np.array(made["times"])
    for instant in np.flatnonzero(times > 0):
        near = [made["rows"][index] for index in
                np.flatnonzero(np.abs(times - times[instant]) <= SHORTEST_WINDOW / 2 + 1e-6)]
        seen = any(miss is not None for row in near for miss in row["miss_cm"].values())
        if seen and verdicts.middle_miss(near) > verdicts.MOST_BODY_MISS_CM:
            return dict(cut_at=float(times[instant]), instants_kept=int(instant), kept_beyond_limits_percent=None)
    return dict(cut_at=None, instants_kept=len(times), kept_beyond_limits_percent=None)


def cut_after(made: dict, instants: int) -> dict:
    """The motion with only its first instants, and so what it was `before` one body was fitted."""
    count = len(made["times"])
    cut = {name: value[:instants] if isinstance(value, list) and len(value) == count else value
           for name, value in made.items()}
    return dict(cut, before=cut_after(made["before"], instants)) if "before" in made else cut


def body_and_verdict(seconds: float, result: dict) -> tuple[dict, dict, dict]:
    """After `follow`: his whole body, what of it is drawn, and the verdict on that. Notes in `result`
    from when his limbs do not hold."""
    whole = make_body(seconds)
    made, limbs = whole, limbs_give_way(whole)
    result.update(limbs=limbs, whole_body=[whole["times"][0], whole["times"][-1]] if whole["times"] else None)
    if limbs and limbs["cut_at"] is not None:
        import verdicts
        made = cut_after(whole, limbs["instants_kept"])
        verdicts.say(ROLE, "rough", "%s from %.2f s: not drawn after that" % (
            "his body does not fit the pictures" if whole.get("solved") else "limbs not holding",
            limbs["cut_at"]))
    return whole, made, judge(made, seconds, result["choice"], result["choice_why"])


def add_player(scene: dict, made: dict, verdict: dict, poses: dict) -> tuple[list[str], dict[str, float]]:
    """Puts him into a scene as one more player. What is wrong with that, by the format and by the
    pictures his `poses` were found in; and how far he is from them in each view, in cm."""
    import scene as scene_step
    man = scene_step.players({ROLE: made}, {})[0]
    man["verdict"], man["why"] = verdict["verdict"], verdict["why"]
    scene["players"].append(man)
    seen = scene_step.joints_in_pictures({ROLE: poses})
    size = np.array([scene["video"]["width"], scene["video"]["height"]])
    for view in scene["views"]:
        view["fit_px"].update(scene_step.check.fits_in_view(view, [man], seen, size))
    scene["quality"].setdefault("verdicts", {})[ROLE] = verdict
    scene["quality"].setdefault("before_body_solver", {}).update(scene_step.before_solver({ROLE: made}))
    rows = scene_step.check.compare_with_pictures(
        dict(scene, players=[man], ball=dict(scene["ball"], points=[])), dict(joints=seen, ball={}))
    problems = scene_step.check.problems_with(scene) + scene_step.check.far_off(rows, wrong_only=True)
    return problems, {str(shot): round(float(np.median(np.concatenate(each)[:, 1])), 1)
                      for (shot, _), each in rows.items()}


def write_scene(scene: dict, shown: bool, folder: Path, made: dict, verdict: dict) -> dict:
    """The stored scene with him as one more player, in a file of its own, checked against the format
    and the pictures. A scene with a refused part stays in the folder, as run.py keeps it."""
    from file_io import read_pickle, write_json
    from shared import OUT
    new = json.loads(json.dumps(scene))
    new["name"] = "auto-" + folder.name
    new["title"] += ", with the goalkeeper"
    new["made"] = dict(how="built offline", date=str(datetime.date.today()), by_hand=[],
                       source="whole_move/goalkeeper.py from %s" % scene["name"])
    problems, misses = add_player(new, made, verdict, read_pickle(OUT / ("kept_%s.pkl" % ROLE)))
    file = (stored_setup.SCENES if shown and not problems else folder) / (new["name"] + ".json")
    write_json(file, new)
    return dict(file=str(file), shown=shown and not problems, problems=problems, off_pictures_cm=misses)


def draw_check(cameras: dict, poses: dict, made: dict, seconds: float) -> None:
    """check.jpg: his 3D body (yellow) and the joints found (red) in every view, at some instants."""
    from shared import OUT, cv2, video
    from views import SHOTS, nearest_frame
    bones = [*LIMBS, (5, 6), (11, 12), (5, 11), (6, 12)]
    source, rows, bodies = video(), [], as_array(made["joints"])
    wanted = [each for each in seconds + np.array([-2.0, -1.0, -0.5, 0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.2])
              if made["times"][0] - 0.05 <= each <= made["times"][-1] + 0.05] or [made["times"][0]]
    for shot in SHOTS:
        cells = []
        for instant in wanted:
            cell = np.zeros((260, 200, 3), np.uint8)
            index = int(np.argmin(np.abs(np.array(made["times"]) - instant)))
            frame = nearest_frame(shot, made["times"][index])
            if frame in cameras[shot] and np.isfinite(bodies[index]).any():
                picture = source.grab([frame])[frame].copy()
                drawn = cameras[shot][frame].project(bodies[index])
                found = poses[shot][frame][0] if frame in poses[shot] else np.full((17, 2), np.nan)
                for points, colour in ((found, (0, 0, 255)), (drawn, (0, 255, 255))):
                    for start, end in bones:
                        if np.abs([points[start], points[end]]).max() < 5000:  # not NaN either
                            cv2.line(picture, tuple(np.int32(points[start]).tolist()),
                                     tuple(np.int32(points[end]).tolist()), colour, 1, cv2.LINE_AA)
                middle = np.nanmean(drawn, 0)
                extent = float((np.nanmax(drawn, 0) - np.nanmin(drawn, 0)).max())
                scale = 130 / max(30.0, 0.75 * extent)
                moved = np.array([[scale, 0, 100 - scale * middle[0]], [0, scale, 130 - scale * middle[1]]])
                cell = cv2.warpAffine(picture, moved, (200, 260), flags=cv2.INTER_CUBIC)
            cv2.putText(cell, "%d  %.2f s" % (shot, made["times"][index]), (4, 14), 0, 0.42,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(cell)
        rows.append(np.hstack(cells))
    cv2.imwrite(str(OUT / "check.jpg"), np.vstack(rows))


def hold_against(players: list[dict], other: dict) -> dict:
    """How far players are from those of a hand-made scene, by role, at the instants both have."""
    said = {}
    for player in players:
        theirs = next((each for each in other["players"] if each["role"] == player["role"]), None)
        if theirs is None or not player["times"]:
            continue
        times, their_times = np.array(player["times"]), np.array(theirs["times"])
        ours, others = as_array(player["joints"]), as_array(theirs["joints"])
        between = np.stack([np.stack([np.interp(times, their_times, others[:, joint, axis])
                                      for axis in range(3)], 1) for joint in range(17)], 1)
        both = np.abs(times[:, None] - their_times[None]).min(1) < 0.03
        apart = 100 * np.linalg.norm(ours - between, axis=2)
        hips = 100 * np.linalg.norm(ours[:, 11:13].mean(1) - between[:, 11:13].mean(1), axis=1)
        phases = dict(all=both, before_shot=both & (times < 0),
                      first_second=both & (times >= 0) & (times < 1), later=both & (times >= 1))
        said[player["role"]] = dict(
            ours=[float(times[0]), float(times[-1])],
            theirs=[float(their_times[0]), float(their_times[-1])], instants_both=int(both.sum()),
            **{name: dict(hips_cm=summary(hips[which]), hands_cm=summary(apart[which][:, 9:11]),
                          joints_cm=summary(apart[which][:, 5:])) for name, which in phases.items()})
    return said


def summary(centimetres: np.ndarray) -> list[float] | None:
    """The middle, and what nine in ten are within."""
    known = centimetres[np.isfinite(centimetres)]
    return [round(float(np.percentile(known, share)), 1) for share in (50, 90)] if len(known) else None


def add_him(move: Any, scene: dict | None, scene_file: Path | None, against: Path | None,
            result: dict) -> None:
    """Everything after the folder is there. Fills `result`."""
    os.environ["KICK3D_WHOLE_MOVE"] = str(move.folder)
    from views import load_cameras
    cameras = load_cameras()
    result["views"] = sorted(cameras)
    seconds, man = choose(cameras, scene, result)
    result["seconds_to_choice"] = round(time.time() - move.began, 1)
    poses = follow(cameras, seconds, man)
    result["pictures"] = {str(shot): len(found) for shot, found in poses.items()}
    result["seconds_to_followed"] = round(time.time() - move.began, 1)
    whole, made, verdict = body_and_verdict(seconds, result)
    result.update(whole_table=how_well(whole), verdict=verdict["verdict"], why=verdict["why"], motion_verdict=made["verdict"],
                  motion_why=made["why"], table=how_well(made))
    if not made["times"]:
        if whole["times"]:
            draw_check(cameras, poses, whole, seconds)
        return
    counts = [len(row["views"]) for row in made["rows"]]
    result.update(body_from=made["times"][0], body_to=made["times"][-1], dropped=made["dropped"],
                  views_at_an_instant={str(count): counts.count(count) for count in sorted(set(counts))})
    draw_check(cameras, poses, whole, seconds)  # what is not drawn in the scene too
    if scene is not None and verdict["verdict"] != "refused":
        result["scene"] = write_scene(scene, stored_setup.is_shown(scene_file), move.folder, made, verdict)
    if against:
        result["against"] = hold_against(
            [dict(made, role=ROLE), *(scene["players"] if scene else [])], json.loads(against.read_text()))


def main() -> None:
    """Runs it for one clip and says how it went."""
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("events", type=Path)
    options.add_argument("video", type=Path)
    options.add_argument("name")
    options.add_argument("--against", type=Path)
    asked = options.parse_args()
    from run import Stopped, paid_so_far
    folder = HERE / "out" / (asked.name + "-goalkeeper")
    began, paid, move, result = time.time(), paid_so_far(folder), None, dict(name=asked.name)
    try:
        move, scene, scene_file = stored_setup.prepare(asked.events, asked.video, asked.name, folder.name)
        result.update(base=str(scene_file) if scene_file else None,
                      seconds_to_setup=round(time.time() - began, 1))
        add_him(move, scene, scene_file, asked.against, result)
    except (Refused, Stopped, SystemExit) as error:
        result.update(verdict="refused", why=[str(error)])
    except NotAsked as error:
        result.update(verdict="not run", why=[str(error)])
    finally:
        if move:
            move.end_all()
    result.update(seconds=round(time.time() - began, 1), paid=paid_so_far(folder) - paid)
    (folder / "goalkeeper.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
