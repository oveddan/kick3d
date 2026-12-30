"""Both players through the pass, step 5: pipeline/live/out/scenes/seriea-pass-long.json.

The stored scene seriea-pass.json, with:
- both players replaced by those of long.py, and the goalkeeper of keeper.py as a third;
- the ball: before the pass from back_ball.py (the passer dribbling), from the pass to the trap
  copied, from the trap into the goal from goal_ball.py, made with the same refitted cameras;
- pass, trap and shot copied, and two events added: the keeper's touch, found by back_touch.py,
  and "goal line", where the ball's path crosses x = 0;
- what back_touch.py found by rule told in `quality`.

An instant is kept only if two or more views saw the man there. What only one view saw is not a
body: it goes, as a place on the grass, to `one_view_ground`, which the page does not draw.
Also prints the table of stretches and writes it to out/long_facts.json.
"""
from typing import NamedTuple

from shared import OUT, ROOT, np
import ptz_track as track
from clip import CLIP
from file_io import read_json, read_pickle, rounded, write_json
from keeper import PARTS as KEEPER_PARTS
from limb_sides import order_with_legs_exchanged
from long import BEHIND_GOAL, PARTS as PLAYER_PARTS, count_missing_joints, joint_misses_cm
from scene_types import (
    ANKLES, ANKLE_HEIGHT, FIRST_BODY_JOINT, JOINT_COUNT, LEFT_HIP, RIGHT_HIP, BallPoint, JsonDict,
    PosesByShot, PosesInShot, Scene, ScenePlayer, Seconds, Shot, StoredBody,
    joints_as_array)
from views import KICK_FRAME, CamerasByShot, CamerasInShot, load_cameras, seconds_from_shot

SCENES = ROOT / "live/out/scenes"

PARTS = {**PLAYER_PARTS, "keeper": KEEPER_PARTS}


# The stretches in which only one view sees a player: (shot, start, end), in seconds from the shot
# on goal. The scorer's last one ends where he jumps at the boards.
ONE_VIEW_STRETCHES = CLIP.one_view_stretches

# Every number below was chosen by hand on this clip.

# An instant is kept with at least this many views ...
FEWEST_VIEWS = 2
# ... and this many of the twelve joints below the head.
FEWEST_JOINTS = 8
# Seconds: the times of a stretch in the table may lie this much outside its rounded ends.
SLACK_AT_START = 0.011
SLACK_AT_END = 0.009
# Seconds: a longer step between two instants is a gap.
LONGEST_STEP = 0.05
# Seconds: the first touch after this is the keeper's; before it, it is still the shot.
AFTER_SHOT = 0.02
# Seconds: from here on the ball is taken from goal_ball.py, so it need not equal the stored one.
STORED_BALL_END = -0.6
# Checks of the motion step that ask whether the stretch is a kick. Failing them says nothing here.
CHECKS_ABOUT_A_KICK = ("same body as at contact", "kicking foot at its fastest, m/s")


class MadePlayer(NamedTuple):
    """A player for the scene file, and how well the views agree at each of his instants."""

    player: ScenePlayer
    rows: list[JsonDict]  # from long.py, `compare_with_views`


def main() -> None:
    """Puts the scene together, checks it and writes it."""
    motion = read_json(OUT / "long_motion.json")
    poses = read_pickle(OUT / "long_joints2.pkl")
    cameras = load_cameras()
    scene = read_json(SCENES / "seriea-pass.json")
    keeper = read_json(OUT / "keeper.json")["keeper_joints_upright"]
    motion["keeper"] = keeper
    after_trap = read_json(OUT / "ball_goal.json")
    before_pass = read_json(OUT / "back_ball.json")
    touches = read_json(OUT / "back_touch.json")

    made = {role: player_from_motion(role, motion) for role in ("passer", "scorer", "keeper")}
    scene["players"] = [made_player.player for made_player in made.values()]

    stored_part = [point for point in scene["ball"] if point["t"] < after_trap["ball"][0]["t"]]
    first_points = [ball_point(point) for point in before_pass["points"]]
    print_join(first_points, stored_part[0])
    scene["ball"] = first_points + stored_part + [ball_point(point) for point in after_trap["ball"]]

    keeper_touch = first_touch_after_shot(touches)
    goal_line = goal_line_time(after_trap["ball"])
    scene["events"].append(dict(name="keeper", t=keeper_touch))
    scene["events"].append(dict(name="goal line", t=round(goal_line, 4)))
    print("goal line at %.4f s, the path's own fit %.3f" % (
        goal_line, after_trap["quality"]["goal_line"]["t"]))

    table = make_table(made, motion)
    scene["one_view_ground"] = one_view_ground(poses, cameras)
    add_quality(scene, motion, table, before_pass, after_trap, touches, keeper_touch)
    add_scene_facts(scene, first=stored_part[0], trap=stored_part[-1])
    scene["cameras"]["at_shot"] = cameras_at_shot(cameras)

    check_and_print(scene, read_json(SCENES / "seriea-pass.json"), stored_part[0]["t"])
    write_json(SCENES / "seriea-pass-long.json", scene)
    write_json(OUT / "long_facts.json", table, indent=1)


# ---- Players

def player_from_motion(role: str, motion: dict[str, JsonDict]) -> MadePlayer:
    """A player from long.py's (or keeper.py's) motion: {role: {label of a stretch: motion}}."""
    labels = ("whole", BEHIND_GOAL.label) if role == "scorer" else ("whole",)
    return player_from_stretches(role, [motion[role][label] for label in labels])


def player_from_stretches(role: str, stretches: list[JsonDict]) -> MadePlayer:
    """A player from the motion of one or more stretches, without the instants not seen enough."""
    player = ScenePlayer(role=role, times=[], joints=[], track=[])
    rows = []
    for stretch in stretches:
        for time, body, row in zip(stretch["times"], stretch["joints"], stretch["rows"]):
            if is_seen_enough(body, row):
                if has_legs_to_exchange(role, time):
                    body, row = with_legs_exchanged(body, row)
                player["times"].append(time)
                player["joints"].append(body)
                player["track"].append(place_on_ground(role, body, row))
                rows.append(row)
    return MadePlayer(player, rows)


def has_legs_to_exchange(role: str, time: Seconds) -> bool:
    """Whether the clip says that his legs are the wrong way round then."""
    stretches_of_role = CLIP.legs_exchanged_by_hand.get(OUT.name, {})
    return any(start <= time <= end for start, end in stretches_of_role.get(role, ()))


def with_legs_exchanged(body: StoredBody, row: JsonDict) -> tuple[StoredBody, JsonDict]:
    """The body with left and right of its legs exchanged, and its row with all that hangs on it.

    toes.py and show_support.py add to a row what they know of each joint, and of each toe.
    """
    order = order_with_legs_exchanged(joints_as_array(body))
    exchanged = dict(row)
    for name in ("support", "score"):
        if row.get(name) is not None:
            exchanged[name] = [row[name][joint] for joint in order]
    for name in ("toes", "toe_support"):
        if name in row:
            exchanged[name] = row[name][::-1]
    return [body[joint] for joint in order], exchanged


def is_seen_enough(body: StoredBody, row: JsonDict) -> bool:
    """Whether enough views saw him and enough of his joints are known."""
    known_joints = sum(joint is not None for joint in body[FIRST_BODY_JOINT:])
    return len(row["views"]) >= FEWEST_VIEWS and known_joints >= FEWEST_JOINTS


def place_on_ground(role: str, body: StoredBody, row: JsonDict) -> list[float]:
    """Where he is on the ground (x, y in metres): the middle of his hips.

    For the passer, and where a hip joint is missing, it is where the lines of sight to the hips
    meet instead.
    """
    left_hip, right_hip = body[LEFT_HIP], body[RIGHT_HIP]
    if role == "passer" or left_hip is None or right_hip is None:
        return row["hips"][:2]
    return [round((left + right) / 2, 3) for left, right in zip(left_hip[:2], right_hip[:2])]


def one_view_ground(poses: dict[str, PosesByShot], cameras: CamerasByShot) -> JsonDict:
    """{player: his places on the grass in each stretch that only one view saw}."""
    places = {
        role: [
            places_from_one_view(shot, start, end, poses[role][shot], cameras[shot])
            for shot, start, end in stretches
        ]
        for role, stretches in ONE_VIEW_STRETCHES.items()
    }
    for role, stretches in places.items():
        for stretch in stretches:
            points = stretch["points"]
            print("one view", role, stretch["shot"], points[0], points[-1], len(points))
    return places


def places_from_one_view(
        shot: Shot, start: Seconds, end: Seconds, poses: PosesInShot,
        cameras: CamerasInShot) -> JsonDict:
    """A player's lower foot put on the grass through one camera, picture by picture."""
    points = []
    for frame, record in sorted(poses.items()):
        time = seconds_from_shot(shot, frame)
        if start <= time <= end:
            ankles = record[0][ANKLES]
            lower = int(np.argmax(ankles[:, 1]))
            on_grass = cameras[frame].on_ground(ankles, ANKLE_HEIGHT)
            points.append(dict(t=round(float(time), 4), xy=rounded(on_grass[lower, :2], 2)))
    return dict(
        shot=shot,
        what="the lower foot put on the grass through one camera: a place, not a body",
        points=points,
    )


# ---- Ball and events

def ball_point(point: JsonDict) -> BallPoint:
    """A ball point with only what the scene file keeps."""
    return dict(t=point["t"], xyz=point["xyz"], kind=point["kind"])


def print_join(before_pass: list[BallPoint], first_stored: BallPoint) -> None:
    """How far the ball moves where the points before the pass join the stored ones."""
    def step(start: BallPoint, end: BallPoint) -> tuple[Seconds, float]:
        metres = np.linalg.norm(np.subtract(end["xyz"], start["xyz"]))
        return end["t"] - start["t"], metres

    seconds, metres = step(before_pass[-1], first_stored)
    seconds_before, metres_before = step(before_pass[-2], before_pass[-1])
    print("join at the pass: %.4f s, %.3f m; the step before it %.3f m in %.4f s" % (
        seconds, metres, metres_before, seconds_before))


def first_touch_after_shot(touches: JsonDict) -> Seconds:
    """When the keeper touched the ball: the first touch back_touch.py found after the shot."""
    return next(
        touch["t"] for touch in touches["touches"]
        if touch["kind"] == "touch" and touch["t"] > AFTER_SHOT)


def goal_line_time(ball: list[JsonDict]) -> Seconds:
    """When the ball's centre crosses the goal line, x = 0, on a straight line between points."""
    before, after = next(
        (before, after) for before, after in zip(ball, ball[1:])
        if before["xyz"][0] > 0 >= after["xyz"][0])
    x_before, x_after = before["xyz"][0], after["xyz"][0]
    return before["t"] + (after["t"] - before["t"]) * x_before / (x_before - x_after)


# ---- The table of stretches

def make_table(made: dict[str, MadePlayer], motion: dict[str, JsonDict]) -> list[JsonDict]:
    """One row for each part of each player's motion, also printed."""
    table = []
    for role, (player, rows) in made.items():
        behind_goal = [(BEHIND_GOAL.start, BEHIND_GOAL.end)] if role == "scorer" else []
        for start, end in PARTS[role] + behind_goal:
            own_run = motion[role]["%.2f to %.2f" % (start, end)]
            row = describe_part(player, rows, start, end, own_run)
            table.append(row)
            print(row)
    return table


def describe_part(
        player: ScenePlayer, rows: list[JsonDict], start: Seconds, end: Seconds,
        own_run: JsonDict) -> JsonDict:
    """How well one part of a player's motion was seen.

    own_run: the motion of this part made by itself, which gives the verdict.
    """
    inside = [
        index for index, time in enumerate(player["times"])
        if start - SLACK_AT_START < time <= end + SLACK_AT_END
    ]
    rows_inside = [rows[index] for index in inside]
    joint_misses = joint_misses_cm(rows_inside)
    hips_misses = [miss for row in rows_inside for miss in row["hips_miss_cm"].values()]
    failed = [name for name, check in own_run["checks"].items() if check["ok"] is False]
    return dict(
        player=player["role"],
        first=player["times"][inside[0]],
        last=player["times"][inside[-1]],
        instants=len(inside),
        **describe_views(rows_inside),
        joints_miss_cm=middle_and_worst(joint_misses),
        hips_miss_cm=middle_and_worst(hips_misses),
        joints_missing=count_missing_joints([player["joints"][index] for index in inside]),
        verdict=own_run["verdict"],
        failed=failed,
        failed_not_about_a_kick=[name for name in failed if name not in CHECKS_ABOUT_A_KICK],
        kind="measured",
    )


def describe_views(rows: list[JsonDict]) -> JsonDict:
    """The fewest and most views that saw him, and {how many views: at how many instants}."""
    counts = [len(row["views"]) for row in rows]
    return dict(
        views=[min(counts), max(counts)],
        instants_by_views={count: counts.count(count) for count in sorted(set(counts))},
    )


def middle_and_worst(misses: list[float]) -> list[float]:
    """The median, to one decimal, and the largest of some misses."""
    return [round(float(np.median(misses)), 1), max(misses)]


# ---- What the scene says about itself

def add_quality(
        scene: Scene, motion: dict[str, JsonDict], table: list[JsonDict], before_pass: JsonDict,
        after_trap: JsonDict, touches: JsonDict, keeper_touch: Seconds) -> None:
    """Fills in the scene's `quality`: how each part was made and how far it can be trusted."""
    quality = scene["quality"]
    quality["cameras"] = (
        "Both players and the ball, all the way, the shot included: the refitted cameras "
        "(halfway line and centre circle added, one place and lens per shot). "
        "The chain's stored cameras are not used.")
    # These two spoke of the stored players and points, which are gone.
    quality.pop("passer_track", None)
    quality.pop("ball_at_shot", None)
    quality["ball_trap_to_goal"] = {
        "what": "goal_ball.py: every point measured, two or more camera places meet",
        **after_trap["quality"],
        "cameras": "refitted, the same as for the players",
    }
    quality["passer_joints"] = describe_whole(
        "the chain's motion step with these cameras and clocks, over the whole stretch",
        motion["passer"]["whole"])
    quality["scorer"] = describe_whole(
        "the same step; from 2.94 s by itself, with two views only", motion["scorer"]["whole"])
    quality["stretches"] = table
    quality["keeper"] = dict(
        touch_s=keeper_touch,
        **describe_whole(
            "the same step on the man nearest the ball at the touch found by rule after the shot; "
            "cameras and clocks as for the others",
            motion["keeper"]["whole"]),
        deflection=describe_deflection(motion["keeper"]["deflection"]),
    )
    quality["ball_before_the_pass"] = dict(
        what="back_ball.py: the ball followed back from the pass; every point measured, "
             "two or more camera places meet",
        **{key: before_pass["facts"][key]
           for key in ("measured", "first", "last", "by_views", "miss_cm")},
    )
    quality["touches_found_by_rule"] = describe_touches(scene, touches)


def describe_whole(what: str, whole: JsonDict) -> JsonDict:
    """The verdict on a player's whole motion, and how far each view's joints are from it."""
    return dict(
        what=what,
        verdict=whole["verdict"],
        why=whole["why"],
        miss_cm_middle={
            str(view["shot"]): view["miss_cm"] for view in whole["views"] if view["used"]},
    )


def describe_deflection(deflection: JsonDict) -> JsonDict:
    """What the keeper's touch did to the ball, and what is not settled about it."""
    return dict(
        deflection["where_the_paths_meet"],
        velocity_before_ms=deflection["before"]["ms"],
        velocity_after_ms=deflection["after"]["ms"],
        speed_before_ms=deflection["before"]["speed_ms"],
        speed_after_ms=deflection["after"]["speed_ms"],
        sure="His right side: knee or thigh, or forearm or hand. They are within 3 cm of each "
             "other at the touch, the pose has wrists but no hands, and the ball moves 0.3 m from "
             "picture to picture, so which of them it was is not settled.",
    )


def describe_touches(scene: Scene, touches: JsonDict) -> JsonDict:
    """The touches back_touch.py found by rule; the scene's own events were set by hand."""
    event_times = {event["name"]: event["t"] for event in scene["events"]}
    without_hand = touches["pass_without_the_point_at_the_pass"]["t"]
    return dict(
        what="back_touch.py: sudden changes in the ball's path, and the nearest ankle among "
             "everybody met in 3D near the ball. A check beside the hand-made choices; "
             "the events' times are not changed by it.",
        touches=[
            describe_touch(name, event_times[name], touches["touches"])
            for name in ("pass", "trap", "shot")
        ],
        pass_time_without_the_hand_picked_instant=dict(
            t=round(without_hand, 3),
            from_the_hand_picked_s=round(without_hand - event_times["pass"], 3),
        ),
        still_by_hand="The clocks and cameras of the views were lined up with the pass pictures "
                      "picked by hand, and the search back began at the ball's place in them. "
                      "So this does not show that the passer is found without a hand.",
    )


def describe_touch(name: str, event_time: Seconds, touches: list[JsonDict]) -> JsonDict:
    """The touch found nearest to one of the scene's events, and who was named for it."""
    touch = min(touches, key=lambda touch: abs(touch["t"] - event_time))
    distances = [person["ankle_m"] for person in touch["who"]["nearest"]]
    nearest, second_nearest = [*distances, None, None][:2]
    return dict(
        event=name,
        found_at=touch["t"],
        event_time_in_this_scene=event_time,
        named=touch["who"]["named"],
        nearest_ankle_m=nearest,
        second_nearest_ankle_m=second_nearest,
        people_met_near_the_ball=touch["who"]["met_in_3d"],
    )


def add_scene_facts(scene: Scene, first: BallPoint, trap: BallPoint) -> None:
    """Fills in quality["scene"]: gaps in the ball, and ankles against the ball at the events."""
    passer, scorer, _ = scene["players"]
    at_shot = next(point for point in scene["ball"] if point["t"] == 0)
    facts = scene["quality"]["scene"]
    facts.update(
        scorer_starts_at=scorer["times"][0],
        passer_ends_at=passer["times"][-1],
        ball_gaps_s=find_gaps([point["t"] for point in scene["ball"]]),
        scorer_ankle_to_ball_at_shot=nearest_ankle(scorer, at_shot),
        passer_ankle_to_ball_at_pass=nearest_ankle(passer, first),
        scorer_ankle_to_ball_at_trap=nearest_ankle(scorer, trap),
    )
    print(facts)


def find_gaps(times: list[Seconds]) -> list[list[Seconds]]:
    """The [end, next start] of every step in time that is longer than LONGEST_STEP."""
    return [[end, start] for end, start in zip(times, times[1:]) if start - end > LONGEST_STEP]


def seconds_covered(times: list[Seconds]) -> Seconds:
    """The time covered without the gaps."""
    steps = [end - start for start, end in zip(times, times[1:])]
    return round(sum(step for step in steps if step <= LONGEST_STEP), 2)


def nearest_ankle(player: ScenePlayer, ball: BallPoint) -> JsonDict:
    """Which ankle of a player is nearest the ball, and how far (metres), at the ball's time."""
    nearest_body = int(np.argmin(np.abs(np.array(player["times"]) - ball["t"])))
    body = player["joints"][nearest_body]
    distances = {
        side: round(float(np.linalg.norm(np.subtract(body[ankle], ball["xyz"]))), 3)
        for side, ankle in zip(("left", "right"), ANKLES) if body[ankle]
    }
    nearest = min(distances, key=distances.get)
    return dict(ankle=nearest, metres=distances[nearest])


def cameras_at_shot(cameras: CamerasByShot) -> list[JsonDict]:
    """The four cameras in the picture of the shot on goal, for the scene file."""
    return [
        dict(shot=shot, frame=frame, camera=track.to_json(cameras[shot][frame]))
        for shot, frame in KICK_FRAME.items()
    ]


# ---- Checks

def check_and_print(scene: Scene, stored: Scene, first_stored_time: Seconds) -> None:
    """Checks the scene and prints how much longer each player is than in the stored scene.

    Raises AssertionError if times do not rise, if lists do not match, or if anything that should
    have been copied is not as it was stored.
    """
    # The stored scene has no keeper.
    stored_times = [player["times"] for player in stored["players"]] + [[]]
    for player, times_before in zip(scene["players"], stored_times):
        check_player(player)
        times = player["times"]
        gaps = [tuple(gap) for gap in find_gaps(times)]
        print(player["role"], "seconds of pose before", seconds_covered(times_before),
              "now", seconds_covered(times), "gaps", gaps, len(times), "instants")

    assert is_rising([point["t"] for point in scene["ball"]])
    assert scene["events"][:3] == stored["events"]
    copied = [
        point for point in scene["ball"] if first_stored_time <= point["t"] < STORED_BALL_END]
    assert copied == [point for point in stored["ball"] if point["t"] < STORED_BALL_END]


def check_player(player: ScenePlayer) -> None:
    """Raises AssertionError if a player's times do not rise or his lists do not match them."""
    assert is_rising(player["times"])
    assert len(player["times"]) == len(player["joints"]) == len(player["track"])
    assert all(len(body) == JOINT_COUNT for body in player["joints"])
    assert None not in player["track"]


def is_rising(times: list[Seconds]) -> bool:
    """Whether every time is later than the one before it."""
    return all(later > earlier for earlier, later in zip(times, times[1:]))


if __name__ == "__main__":
    main()
