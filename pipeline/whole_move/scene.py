"""Step 9: the scene file in the format of app/scene_format/, that folder's check of it, the verdicts.

Writes FOLDER/scene.json always, and pipeline/live/out/scenes/auto-NAME.json, NAME being the folder's name,
only if no part is refused. With --goalkeeper also the goalkeeper, from
FOLDER/keeper: whatever is wrong with him only leaves him out. Never touches a file there that this step did not make.
"""
import datetime
import json
import sys
import traceback

import clip
from shared import OUT, np
import sequence
from clip import CLIP, SCENES
from file_io import read_json, read_pickle, write_json
from views import SHOTS, exact_frame, load_cameras, seconds_from_shot

sys.path.append(str(clip.ROOT.parent / "app/scene_format"))
import check  # noqa: E402
import fields  # noqa: E402
import verdicts  # noqa: E402
from ball_search import STEP_SECONDS  # noqa: E402
from goalkeeper_side import FILE_NAME, IN_SCENE, LATE, folder_of  # noqa: E402
from setup_views import path_in_scene  # noqa: E402
from tell import LAPTOP, tell  # noqa: E402
from verdict_rules import OWN_MOTION, worst_of  # noqa: E402

MADE_BY = "whole_move/"
WITH_GOALKEEPER = "--goalkeeper"
LATE_NAME = "-keeper"  # after the name of a scene written again with him: a page loads each name once
VIEWS_CHECKED = (
    "Checked: each view's lines of sight to the scorer's joints within 0.45 s of the shot pass those "
    "of the other views by 4 cm or less, once the clocks are shifted to fit. Not checked: the cameras "
    "themselves. A shifted clock can hide a camera that is up to about 2 m off, and the view that was "
    "left out need not be the one with the wrong camera.")
WIDTH, HEIGHT = 1920, 1080
# As KICKING_FOOT_BY_ANKLE in app/scene_format/live_run.py, which cannot be imported: live_run is ours here.
KICKING_FOOT_BY_ANKLE = {"left_ankle": "left", "right_ankle": "right"}
FOOT_FROM_BALL = "swing and sight lines to the ball"  # how the foot of a pass is known: body_solver/ball_touch.py
EVENT_NAMES = {"scorer": "touch", "passer": "pass"}
IN_GOAL = "goal line"  # the event when the ball passes it between the posts, as in the scenes made by hand


def players(bodies: dict, state: dict) -> list[dict]:
    """The scorer, and the passer if there is one."""
    foot = KICKING_FOOT_BY_ANKLE.get(state.get("kicking_ankle"))
    made = []
    for role, motion in bodies.items():
        times = motion["times"]
        misses = [list(row["miss_cm"].values()) for row in motion.get("rows", [])]
        placed = motion.get("placed_from_ball")
        made.append(dict(
            id=role, role=role, name=None, team=None, shirt_number=None,
            kicking_foot=foot if role == "scorer" else motion.get("foot_at_ball"), times=times,
            joints=motion.get("joints", []), toes=None, support=motion.get("support") if times else None,
            score=None,
            miss_cm=[round(float(np.median(known)), 1) if (known := [
                miss for miss in row if miss is not None]) else None
                     for row in misses] if times else None,
            verdict=motion["verdict"], why=[str(why) for why in motion["why"] or []], doubtful=[],
            **(dict(kicking_foot_from=FOOT_FROM_BALL) if motion.get("foot_at_ball") else {}),
            **(dict(placed_from_ball=placed) if placed else {})))
    return made


def before_solver(bodies: dict) -> dict:
    """{player: his triangulated joints, one body for each of his times}, of those with a fitted body."""
    return {role: motion["before"]["joints"] for role, motion in bodies.items() if motion.get("solved")}


def views(state: dict, cameras: dict) -> list[dict]:
    """The views used, with a camera for every picture that has one."""
    made = []
    for number, shot in enumerate(SHOTS):
        frames = sorted(cameras[shot])
        made.append(dict(
            shot=shot, title="Angle %d" % (number + 1),
            first_frame=frames[0], last_frame=frames[-1],
            contact_frame=int(round(exact_frame(shot, 0.0))),
            speed=float(CLIP.shot_speed.get(shot, 1.0)), used=True, why=[],
            times=[round(float(seconds_from_shot(shot, frame)), 5) for frame in frames],
            frames=frames, cameras=[sequence.pack(cameras[shot][frame]) for frame in frames],
            fit_px={}))
    return made


def ball(answer: dict) -> dict:
    """The points, those carried on as "fitted", the places that are only drawn, and the speed after the shot,
    which is not shown: nothing has checked it."""
    filled = [dict(t=point["t"], xyz=np.round(point["xyz"], 3).tolist()) for point in answer.get("filled", [])]
    after = next((touch["after_ms"] for touch in answer["touches"] if abs(touch["t"]) < 0.1), None)
    return dict(
        **(dict(filled=filled) if filled else {}),
        points=[dict(t=point["t"], xyz=np.round(point["xyz"], 3).tolist(), kind=point["kind"])
                for point in answer["ball"] + answer.get("flight", {}).get("points", [])],
        speed_off_foot=dict(
            metres_per_second=None if after is None else round(float(np.linalg.norm(after)), 1),
            verdict=None, show=False,
            why=["this speed has not been through the live chain's checks"]))


def at_goal_line(answer: dict) -> list[dict]:
    """The event of the ball passing the goal line, only if it is clearly inside the goal there."""
    flight = answer.get("flight", {})
    return [dict(name=IN_GOAL, t=flight["goal_line"]["t"], player=None)] if flight.get("where") == "in" else []


def ball_notes(answer: dict) -> dict:
    """What is known of how good the ball is, and where it passes the goal line, measured or fitted."""
    if "flight" not in answer:
        return answer["quality"]
    return dict(answer["quality"], flight={
        key: value for key, value in answer["flight"].items() if key != "points"})


def without_carried(scene: dict, answer: dict) -> dict:
    """The scene without the ball points that are carried on: no two views show the ball there."""
    points = scene["ball"]["points"][:len(answer["ball"])]
    return dict(scene, ball=dict(scene["ball"], points=points))


def joints_in_pictures(poses: dict) -> dict:
    """The joints as they were found: {role: {shot: {frame: joints}}}."""
    return {role: {str(shot): {str(frame): np.round(record[0], 1).tolist()
                               for frame, record in of_shot.items()}
                   for shot, of_shot in by_shot.items()} for role, by_shot in poses.items()}


def seen_in_pictures(poses: dict) -> dict:
    """What check.py holds the 3D against: joints and balls as they were found."""
    balls: dict[str, dict[str, list]] = {}
    for row in read_json(OUT / "sightings.json"):
        if row["finds"]:
            balls.setdefault(str(row["shot"]), {}).setdefault(str(row["frame"]), []).extend(
                find["xy"] for find in row["finds"])
    return dict(joints=joints_in_pictures(poses), ball=balls)


def add_late_goalkeeper() -> None:
    """The scene that is already written, once more with the goalkeeper, under another name."""
    scene = with_goalkeeper(read_json(OUT / "scene.json"), is_shown=True)
    if not read_json(folder_of(clip.FOLDER) / FILE_NAME)[IN_SCENE]:
        return
    scene["name"] += LATE_NAME
    write_json(SCENES / (scene["name"] + ".json"), scene)
    tell_scene(scene, "The scene is written again, now with the goalkeeper.")


def tell_scene(scene: dict, what: str) -> None:
    """The event that has a page load it."""
    times = [point["t"] for point in scene["ball"]["points"]] or scene["players"][0]["times"]
    tell("whole_scene", LAPTOP, what, address="/scenes/%s.json" % scene["name"],
         page="/show.html?scene=" + scene["name"], **{"from": min(times), "to": max(times)})


def main() -> None:
    """Writes the file and checks it."""
    if LATE in sys.argv[1:]:
        add_late_goalkeeper()
        return
    state, answer = read_json(clip.STATE_FILE), read_json(OUT / "ball.json")
    roles = ["scorer"] + (["passer"] if state.get("pass_time") is not None
                          and (OUT / "bodies_passer.json").exists() else [])
    bodies = {role: read_json(OUT / ("bodies_%s.json" % role)) for role in roles}
    if state.get("live_has_no_motion"):
        say_it_is_ours(bodies["scorer"])
    write_json(OUT / "bodies.json", bodies)
    cameras = load_cameras()
    poses = {role: read_pickle(OUT / ("kept_%s.pkl" % role)) for role, made in bodies.items()
             if made["times"]}
    name = "auto-" + clip.FOLDER.name
    file = SCENES / (name + ".json")
    if file.exists() and json.loads(file.read_text())["made"]["source"][:len(MADE_BY)] != MADE_BY:
        raise SystemExit("%s was made by something else" % file)
    (SCENES / (name + LATE_NAME + ".json")).unlink(missing_ok=True)  # ours too, of an earlier run
    events = [dict(name=EVENT_NAMES[by], t=seconds, player=by)
              for seconds, by in reversed(state["touches"])]
    scene = dict(
        format=fields.FORMAT_NAME, version=fields.FORMAT_VERSION, name=name,
        title="%s, the whole move, found without a person" % clip.FOLDER.name,
        made=dict(how="built offline", date=str(datetime.date.today()),
                  source=MADE_BY + " from " + str(CLIP.run.parent.name), by_hand=[]),
        units=fields.UNITS, axes=fields.AXES, time_zero=fields.TIME_ZERO,
        video=dict(path=path_in_scene(CLIP.video, clip.ROOT.parent), fps=float(CLIP.frames_per_second),
                   width=WIDTH, height=HEIGHT, frames=state["frames_read"]),
        joint_names=fields.JOINT_NAMES, players=players(bodies, state), ball=ball(answer),
        events=[*events, dict(name="shot", t=0.0, player="scorer"), *at_goal_line(answer)],
        views=views(state, cameras), sound_shot=SHOTS[0],
        quality=dict(note="No reference 3D exists: the numbers say how well the views agree.",
                     ball=ball_notes(answer), views_left_out=state["left_out"],
                     views_checked=VIEWS_CHECKED, before_body_solver=before_solver(bodies)))
    seen = seen_in_pictures(poses)
    for view in scene["views"]:
        view["fit_px"] = check.fits_in_view(
            view, scene["players"], seen["joints"], np.array([WIDTH, HEIGHT]))
    judge(scene, seen, bodies, answer, state)
    there = {role for role, made in bodies.items() if made["times"]} | ({"ball"} if answer["ball"] else set())
    leave_out(scene, verdicts.show_what_there_is(there))
    verdict, refused = verdicts.overall()
    scene["quality"].update(verdict=verdict, verdicts=verdicts.read())
    if WITH_GOALKEEPER in sys.argv[1:]:
        scene = with_goalkeeper(scene, is_shown=not refused)
    write_json(OUT / "scene.json", scene)
    if refused:
        file.unlink(missing_ok=True)  # ours, of an earlier run: a page must not find it any more
        print("refused:", " | ".join(refused))
        return
    write_json(file, scene)
    tell_scene(scene, "The scene is written and held against the pictures.")
    print("written", file)


def leave_out(scene: dict, parts: set[str]) -> None:
    """Takes the players and the ball that cannot be shown out of the scene. What they did stays an event."""
    scene["players"] = [player for player in scene["players"] if player["id"] not in parts]
    there = {player["id"] for player in scene["players"]}
    for event in scene["events"]:
        event["player"] = event["player"] if event["player"] in there else None
    for view in scene["views"]:
        view["fit_px"] = {player: fits for player, fits in view["fit_px"].items() if player in there}
    if "ball" in parts:
        scene["ball"]["points"] = []
        scene["ball"].pop("filled", None)


def say_it_is_ours(motion: dict) -> None:
    """The live run's own checks have not seen this motion of the scorer: it is rough at best."""
    if not motion["times"]:
        return
    why = "%s; this body is the whole move's own, from %d views" % (OWN_MOTION, len(motion["views"]))
    motion.update(verdict=worst_of([motion["verdict"], "rough"]), why=[why, *(motion["why"] or [])])
    verdicts.say("scorer", "rough", why)


def with_goalkeeper(scene: dict, is_shown: bool) -> dict:
    """The finished scene with the goalkeeper in it; the scene as it is if anything is wrong with him."""
    folder = folder_of(clip.FOLDER)
    said, with_him = read_json(folder / FILE_NAME), json.loads(json.dumps(scene))
    try:
        import goalkeeper
        verdict = dict(verdict=said["verdict"], why=said["why"])
        problems, _ = goalkeeper.add_player(
            with_him, said["body"], verdict, read_pickle(folder / ("kept_%s.pkl" % goalkeeper.ROLE)))
    except Exception as error:  # noqa: BLE001  he must not stop the whole move
        traceback.print_exc()
        problems = ["%s: %s" % (type(error).__name__, error)]
    if problems:
        said["left_out_why"] = problems[:3]
    elif not is_shown:
        said["left_out_why"] = ["the whole move is not shown"]
    write_json(folder / FILE_NAME, {**said, IN_SCENE: is_shown and not problems})
    return scene if problems else with_him


def judge(scene: dict, seen: dict, bodies: dict, answer: dict, state: dict) -> None:
    """The verdicts on the finished parts: the format, the pictures, and the rules of verdicts.py."""
    problems = check.problems_with(scene)
    if problems:
        verdicts.refuse_all("the scene file is not in the format: " + "; ".join(problems[:3]))
    rows = check.compare_with_pictures(without_carried(scene, answer), seen)
    for (shot, who), misses in rows.items():
        wrong = check.far_off({(shot, who): misses}, wrong_only=True)
        if wrong:
            part = "ball" if who.startswith("ball") else who
            verdicts.say(part, "refused", "not where the pictures have it: " + wrong[0],
                         "no %s: not where the pictures have it" % part, leave_out=True)
    pass_time = state.get("pass_time")
    first = min((point["t"] for point in answer["ball"]), default=0.0)
    jumps = verdicts.judge_ball(answer, first if pass_time is None else pass_time, STEP_SECONDS)
    if state.get("slowed_views"):
        verdicts.say("scorer", "rough", "view %s is in slow motion, which was not known in time: what it shows "
                     "is not at the right moment" % ", ".join(map(str, state["slowed_views"])))
    for role, made in bodies.items():
        verdicts.judge_man(role, made, 0.0 if role == "scorer" else pass_time)
    if "passer" in bodies and state.get("skipped_touches"):
        verdicts.say("passer", "good", state["skipped_touches"])
    if "passer" in bodies and jumps:
        verdicts.say("passer", "rough", "the ball's path breaks off at %.2f s, between his touch and the "
                     "shot, so a later touch may be missed and this may not be the pass" % jumps[0])
    print("against the pictures:", check.describe_fit(
        rows, check.compared.count_compared(scene, seen))[:300])


if __name__ == "__main__":
    main()
