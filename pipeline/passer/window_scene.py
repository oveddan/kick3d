"""The scorer, the keeper and the ball of a clip without a long pass, as one scene (CLIP.base_scene).

It takes the place of long_scene.py, whose scene is about the pass; the rules for keeping an
instant, the table and the checks are the same functions. all_scene.py adds the other men.

If the clip has a man who crosses or passes the ball ("passer"), he is in it too, and the last
touches before the shot that the rule of touches.py finds in the ball's path are events. CLIP has
their names: only the cross, or the pass and the scorer's first touch.

    KICK3D_CLIP=yamal pipeline/workflow/.venv/bin/python -B pipeline/passer/window_scene.py
"""
from shared import OUT, np
import body3d
import touches
import window_net
from clip import CLIP
from file_io import read_json, read_pickle, write_json
from keeper import PARTS as KEEPER_PARTS
from long import PARTS as PLAYER_PARTS
from long_scene import (
    ball_point, cameras_at_shot, check_player, describe_part, describe_whole, find_gaps,
    goal_line_time, is_rising, nearest_ankle, one_view_ground, player_from_stretches)
from scene_types import JsonDict, Scene
from views import SHOTS, CamerasByShot, load_cameras, seconds_from_shot
from window_net import HALF_WIDTH, POST_RADIUS

POST_MIDDLE = HALF_WIDTH + POST_RADIUS  # metres from the middle of the goal
HEADER = "header"  # the touch that is measured from the head, and not from the ankles
HEAD = [0, 1, 2, 3, 4]  # joints: nose, eyes, ears
VERBS = {HEADER: "heads"}  # of a touch's name, where "es" does not make it
AT_SHOT = 0.1  # seconds: a touch this near time 0 is the shot
# The words after it are the clip's own (`note_on_ball` in clip.py).
NOTE_OF_EVERY_CLIP = (
    "No reference 3D exists for this clip: every number says how well the views agree, not how "
    "right they are. The ball was measured at {ball[measured]} instants, by views that miss it by "
    "{ball[miss_cm_worst]:.1f} cm at worst; {ball[fitted]} more points are fitted between those.")


def main() -> None:
    """Puts the scene together, checks it and writes it."""
    followed = read_json(OUT / "long_motion.json")
    motion = {role: followed[role] for role in CLIP.followed_players}
    motion["keeper"] = read_json(OUT / "keeper.json")["keeper_joints_upright"]
    parts = {**PLAYER_PARTS, "keeper": KEEPER_PARTS}
    ball = read_json(OUT / "window_net.json")
    early = OUT / "window_early.json"
    if early.exists():
        ball["points"] = read_json(early)["points"] + ball["points"]
    ball["facts"] = describe_ball(ball)

    made = {
        role: player_from_stretches(role, whole_and_more(by_label))
        for role, by_label in motion.items()}
    table = []
    for role, (player, rows) in made.items():
        check_player(player)
        print(role, len(player["times"]), "instants, gaps", find_gaps(player["times"]))
        for start, end in parts[role]:
            own_run = motion[role]["%.2f to %.2f" % (start, end)]
            table.append(describe_part(player, rows, start, end, own_run))
            print(table[-1])

    points = [ball_point(point) for point in ball["points"]]
    assert is_rising([point["t"] for point in points])
    scene = dict(
        units="metres, seconds",
        axes="origin mid goal line, x into the pitch, y along the goal line, z up",
        time_zero="foot meets ball at the shot on goal, to within about two pictures",
        joint_names=body3d.NAMES,
        players=[made_player.player for made_player in made.values()],
        ball=points,
        events=[
            dict(name="shot", t=0.0),
            *(dict(name=event["name"], t=event["t"]) for event in ball["events"])],
        cameras=dict(at_shot=cameras_at_shot(load_cameras())),
    )
    poses = read_pickle(OUT / "long_joints2.pkl")
    scene["one_view_ground"] = one_view_ground(poses, load_cameras())
    scene["quality"] = describe_quality(scene, motion, table, ball["facts"])
    if "passer" in motion:
        add_touches(scene, motion["passer"]["whole"])
    write_json(CLIP.base_scene, scene)


def whole_and_more(by_label: dict[str, JsonDict]) -> list[JsonDict]:
    """A player's stretches that together are his whole motion, in order of time."""
    stretches = [
        stretch for label, stretch in by_label.items()
        if label == "whole" or label.startswith("more, ")]
    return sorted(stretches, key=lambda stretch: stretch["times"][0])


def add_touches(scene: Scene, passer: JsonDict) -> None:
    """Adds the touches before the shot and the goal line to the events, and to `quality`.

    passer: his motion over the whole stretch.
    """
    found = touches.find_touches(scene)
    for touch in found:
        print(touch["t"], touch["kind"], touch["who"], touch["ankle_m"], touch["change_ms"])
    before_shot = [
        touch for touch in found if touch["kind"] == "touch" and touch["t"] < -AT_SHOT]
    last_touches = before_shot[-len(CLIP.touch_names):]
    named = [
        name_touch(name, touch, scene)
        for name, touch in zip(CLIP.touch_names, last_touches, strict=True)]
    goal_line = goal_line_time(scene["ball"])
    scene["events"] = sorted(
        [*scene["events"], *(dict(name=touch["event"], t=touch["t"]) for touch in named),
         dict(name="goal line", t=round(goal_line, 3))],
        key=lambda event: event["t"])
    kick = min(found, key=lambda touch: abs(touch["t"]))
    first_name = CLIP.touch_names[0]
    scene["quality"]["passer_joints"] = describe_whole(
        "the same step on the man who %s the ball" % VERBS.get(first_name, first_name + "es"),
        passer)
    last_words = (
        "The %s is the last touch before the shot." % first_name if len(named) == 1 else
        "The last ones before the shot are, in order: %s." % ", ".join(CLIP.touch_names))
    scene["quality"]["touches_found_by_rule"] = dict(
        what="touches.py: sudden changes in the ball's path, and whose ankle was nearest. "
             + last_words,
        touches=[
            *({key: value for key, value in touch.items() if key != "t"} for touch in named),
            dict(event="shot", found_at=kick["t"], named=kick["who"], ankle_m=kick["ankle_m"])],
        all_found=found)


def name_touch(name: str, touch: JsonDict, scene: Scene) -> JsonDict:
    """A touch of touches.py under its name in the clip, at its exact time, and who made it."""
    times, places = touches.ball_arrays(scene["ball"])
    change = min(
        touches.speed_changes(times, places, touches.WINDOW),
        key=lambda change: abs(change.time - touch["t"]))
    event = window_net.meeting(times, places, change)
    # The rule gives the nearest ball point, where the ball may have left the foot already.
    ankles = {
        player["role"]: touches.nearer_ankle_distance(player, event.time, event.place)
        for player in scene["players"]}
    nearness = dict(ankle_m=ankles)
    distances = ankles
    if name == HEADER:
        distances = nearness["head_m"] = {
            player["role"]: touches.nearest_joint_distance(player, event.time, event.place, HEAD)
            for player in scene["players"]}
    toucher = touches.name_toucher(distances, touches.ANKLE_REACH)
    print("the %s %.3f s, paths %.0f cm apart, by" % (
        name, event.time, 100 * event.paths_apart), toucher, distances)
    return dict(
        event=name, t=round(event.time, 3), found_at=touch["t"], named=toucher, **nearness)


def ball_scripts() -> list[str]:
    """The scripts that found the ball: window_early.py only where it was needed."""
    early = ["window_early.py"] if (OUT / "window_early.json").exists() else []
    return [*early, "window_ball.py", "window_net.py"]


def views_begin(cameras: CamerasByShot) -> str:
    """When each view's cameras begin, the earliest first, as words."""
    begins = sorted((seconds_from_shot(shot, min(cameras[shot])), shot) for shot in cameras)
    return ", ".join("shot %d at %.2f" % (shot, seconds) for seconds, shot in begins)


def describe_ball(ball: JsonDict) -> JsonDict:
    """How the ball was measured in each stretch between two events, and the events themselves."""
    ends = [ball["points"][0]["t"], 0.0]
    ends += [event["t"] for event in ball["events"]] + [ball["points"][-1]["t"]]
    names = ["before the shot", *("up to the " + event["name"] for event in ball["events"])]
    names.append("after the " + ball["events"][-1]["name"])
    stretches = []
    for name, start, end in zip(names, ends, ends[1:]):
        inside = [
            point for point in ball["points"]
            if start < point["t"] <= end or point["t"] == start == ends[0]]
        misses = [miss for point in inside for miss in (point.get("miss_cm") or {}).values()]
        stretches.append(dict(
            name=name, start=start, end=end,
            measured=sum(point["kind"] != "fitted" for point in inside),
            fitted=sum(point["kind"] == "fitted" for point in inside),
            miss_cm_middle=round(float(np.median(misses)), 1), miss_cm_worst=max(misses)))
    flight = read_json(OUT / "window_ball.json")["facts"]
    return dict(
        measured=sum(part["measured"] for part in stretches),
        fitted=sum(part["fitted"] for part in stretches),
        miss_cm_worst=max(part["miss_cm_worst"] for part in stretches),
        stretches=stretches, events=ball["events"],
        speed_at_first_flight_point_ms=flight["speed_at_first_flight_point_ms"])


def describe_quality(
        scene: Scene, motion: dict[str, JsonDict], table: list[JsonDict],
        ball_facts: JsonDict) -> JsonDict:
    """How each part was made and how far it can be trusted."""
    found = tuple(event["name"] for event in ball_facts["events"])
    if found != CLIP.ball_events:
        raise SystemExit("ball events found %s, expected %s" % (found, CLIP.ball_events))
    note = " ".join([NOTE_OF_EVERY_CLIP, CLIP.note_on_ball]).strip()
    same_step = "the chain's motion step with these cameras and clocks, over the whole stretch"
    at_shot = next(point for point in scene["ball"] if point["t"] == 0)
    return dict(
        note=note.format(**numbers_for_note(scene, ball_facts)),
        cameras="Everything uses refitted cameras, one place and lens for each of the %d views. "
                "The chain's stored cameras are not used." % len(SHOTS),
        ball=dict(what=", ".join(ball_scripts()), **ball_facts),
        scorer=describe_whole(same_step, motion["scorer"]["whole"]),
        keeper=describe_whole(
            "the same step on the man nearest the middle of the goal at the shot; "
            + CLIP.note_on_keeper, motion["keeper"]["whole"]),
        stretches=table,
        scene=dict(
            ball_gaps_s=find_gaps([point["t"] for point in scene["ball"]]),
            scorer_ankle_to_ball_at_shot=nearest_ankle(
                scene["players"][CLIP.followed_players.index("scorer")], at_shot)),
    )


def numbers_for_note(scene: Scene, ball_facts: JsonDict) -> dict[str, object]:
    """What can be filled into the note: each event by its name, and these."""
    numbers = dict(
        ball=ball_facts, first_ball_time=scene["ball"][0]["t"],
        last_ball_time=scene["ball"][-1]["t"],
        views_begin=views_begin(load_cameras()))
    for event in ball_facts["events"]:
        numbers[event["name"]] = dict(
            t=event["t"], sideways_before=abs(event["velocity_before"][1]),
            sideways_after=abs(event["velocity_after"][1]),
            cm_from_post=100 * np.hypot(event["xyz"][0], abs(event["xyz"][1]) - POST_MIDDLE))
    return numbers


if __name__ == "__main__":
    main()
