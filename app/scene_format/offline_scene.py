"""Reads a scene built offline by pipeline/passer/ into the format's parts.

pipeline/passer/show_views.py and show_support.py are run as programs, since the scripts there work on the
one clip that an environment variable names.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from fields import JOINT_NAMES, Ball, BallSpeed, Event, Player
from sources import PROJECT, SCENES, Source

JsonDict = dict[str, Any]  # Any: decoded JSON
KICKING_FOOT_BY_ANKLE = {"left_ankle": "left", "right_ankle": "right"}
ANKLE_PLACES = [JOINT_NAMES.index(name) for name in KICKING_FOOT_BY_ANKLE]  # left, right
HOW_SUPPORT_WAS_COUNTED = (
    "The scripts did not store how many views measured each joint. The motion step was run again "
    "on the stored joints and cameras, without a model, and support is its count; where that did "
    "not give the stored body exactly, support is null. score and miss_cm are from stored numbers.")


def scene_file(source: Source) -> Path:
    """The scene as pipeline/passer/ wrote it, or its corrected copy."""
    if source.corrected:
        return PROJECT / "pipeline/passer" / source.corrected / "all_scene.json"
    return SCENES / (source.source + ".json")


def ask_passer(source: Source, script: str, *parts: str) -> JsonDict:
    """What a script of pipeline/passer/ prints for a clip. parts: of show_views.py, "views" and so on."""
    environment = {**os.environ, "KICK3D_CLIP": source.passer_clip}
    if source.corrected:
        environment["KICK3D_CORRECTED"] = source.corrected
    answer = subprocess.run(
        [sys.executable, "-B", str(PROJECT / "pipeline/passer" / script), *parts],
        env=environment, stdout=subprocess.PIPE, check=True)
    return json.loads(answer.stdout)


def read_parts(source: Source) -> JsonDict:
    """The parts of the format that depend on the source: video, players, ball, events, ..."""
    scene = json.loads(scene_file(source).read_text())
    added = ask_passer(source, "show_views.py", "views")
    support = ask_passer(source, "show_support.py")
    toes = read_toes(source)
    return dict(
        video=added["video"],
        players=[
            Player(
                **describe_player(player, scene["quality"], added, source),
                **support[player["role"]],
                **describe_toes(player, toes.get(player["role"])))
            for player in scene["players"]
        ],
        ball=Ball(points=scene["ball"], speed_off_foot=ball_speed(scene["quality"])),
        events=name_players(scene),
        views=added["views"],
        quality=dict(scene["quality"], how_well_seen=HOW_SUPPORT_WAS_COUNTED),
    )


def describe_player(
        player: JsonDict, quality: JsonDict, added: JsonDict, source: Source) -> JsonDict:
    """One player of the scene but for how well he was seen, with the verdict kept elsewhere."""
    role = player["role"]
    verdict, why = verdict_of(role, quality, added["why"])
    ankle = added["scorer_kicking_ankle"] if role == "scorer" else None
    return dict(
        id=role.replace(" ", "-"),
        role=role,
        name=source.player_names.get(role, player.get("name")),
        team=player.get("team"),
        shirt_number=source.shirt_numbers.get(role),
        kicking_foot=KICKING_FOOT_BY_ANKLE.get(ankle),
        times=player["times"],
        joints=player["joints"],
        verdict=verdict,
        why=why,
        doubtful=[],
    )


def read_toes(source: Source) -> JsonDict:
    """{role: his toes and the body they hang on}, as pipeline/passer/toes.py wrote them; maybe empty."""
    file = PROJECT / "pipeline/passer" / source.toes
    if not source.toes or not file.exists():
        return {}
    return json.loads(file.read_text())["players"]


def describe_toes(player: JsonDict, made: JsonDict | None) -> JsonDict:
    """A player's `toes` and `toe_support`; both None without toes made for this very body."""
    if made is None:
        return dict(toes=None, toe_support=None)
    ankles = [[body[place] for place in ANKLE_PLACES] for body in player["joints"]]
    if made["times"] != player["times"] or made["ankles"] != ankles:
        print(f"{player['role']}: left without toes, as his body was made again since they were: "
              "run app/scene_format/add_toes.py", file=sys.stderr)
        return dict(toes=None, toe_support=None)
    return dict(toes=made["toes"], toe_support=made["support"])


def verdict_of(role: str, quality: JsonDict, why: dict[str, list[str]]) -> tuple[str, list[str]]:
    """The motion step's verdict on a player, and its reasons. why: those of the other men."""
    if role in quality.get("others", {}).get("men", {}):
        return quality["others"]["men"][role]["verdicts"][0], why[role]
    own = quality["passer_joints"] if role == "passer" else quality[role]
    return own["verdict"], own["why"]


def ball_speed(quality: JsonDict) -> BallSpeed:
    """The speed off the foot, which offline scenes measure but never put through the checks."""
    launch = quality.get("ball_trap_to_goal", {}).get("off_the_foot")
    return BallSpeed(
        metres_per_second=launch["speed_ms"] if launch else None,
        verdict=None,
        show=False,
        why=["the ball speed of an offline scene has not been through the live chain's checks"],
    )


def name_players(scene: JsonDict) -> list[Event]:
    """The events with the id of the player in each, where the scene knows him."""
    touches = scene["quality"].get("touches_found_by_rule", {}).get("touches", [])
    named = {touch["event"]: touch["named"] for touch in touches}
    roles = [player["role"] for player in scene["players"]]
    named.setdefault("shot", "scorer")
    # The keeper's touch is an event that has his role as its name.
    named.update({role: role for role in roles})
    return [
        Event(
            name=event["name"], t=event["t"],
            player=named[event["name"]] if named.get(event["name"]) in roles else None)
        for event in scene["events"]
    ]


def read_sightings(source: Source) -> JsonDict:
    """{"joints": {player id: {shot: {frame: 17 pixels}}}, "ball": {shot: {frame: pixels}}}."""
    seen = ask_passer(source, "show_views.py", "sightings")
    joints = {role.replace(" ", "-"): by_shot for role, by_shot in seen["joints"].items()}
    return dict(joints=joints, ball=seen["ball"])
