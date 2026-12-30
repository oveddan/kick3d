"""Makes the scenes the demo page's menu offers, so that they are alike: `example-NAME.json`.

    pipeline/workflow/.venv/bin/python -B app/scene_format/make_examples.py

Each is a copy of a scene that is there already, with what that scene lacks filled in from the project's
own files: the title of the menu, the scorer's name, the checked speed of the ball off the shot, and what
the ball meets after it. The scenes that are read are never changed, nothing is guessed, and a second run
writes the same files. What was filled in, and from where, is in the file under `quality.example`.

Besides the scenes it needs what pipeline/passer/goal_events.py needs: the clip's
clocks.json in its folder under pipeline/passer/ (not for Serie A). That folder is made if it is not there.
"""
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from convert import write_scene
from fields import Event, Player, Scene
from sources import PROJECT, SCENES

NAMED_ROLES = ("scorer", "passer")  # whose names are filled in
GOOD = "good"
# Pictures between the contact frames of two scenes of one kick, in the shot where they are nearest.
# The page has the same limit (`isSameKick` in app/explorer/src/show/scene_source.ts).
MOST_FRAMES_APART = 4


@dataclass(frozen=True)
class Example:
    """One scene of the menu, and what it is made from. All scenes by their names in SCENES."""

    name: str
    title: str  # as in app/explorer/src/show/clip_menu.ts
    scene: str
    kick: str  # the scene of the same kick alone, whose ball speed went through the checks
    passer_clip: str  # the clip's name in pipeline/passer/clip.py, for the rules on the ball
    names_from: str = ""  # a scene of the same kick that names the players this one does not


EXAMPLES = [
    Example(
        "example-pulisic-bicycle-kick", "Pulisic: bicycle kick",
        scene="auto-20261229-174200-pulisic-solved-full", kick="k3d-pulisic", passer_clip="pulisic",
        names_from="k3d-pulisic-all"),
    Example(
        "example-seriea-pass-and-shot", "Serie A: long pass and low shot",
        scene="k3d-seriea-pass-all", kick="k3d-seriea", passer_clip="seriea"),
    Example(
        "example-yamal-off-the-post", "Lamine Yamal: shot in off the post",
        scene="k3d-yamal-all", kick="k3d-yamal", passer_clip="yamal"),
    Example(
        "example-bellingham-bicycle-kick", "Bellingham: bicycle kick",
        scene="k3d-bellingham-all", kick="k3d-bellingham", passer_clip="bellingham"),
]


def main() -> None:
    """Writes all of them."""
    for example in EXAMPLES:
        scene = make_example(
            example, read_scene(example.scene), kick=read_scene(example.kick),
            named=read_scene(example.names_from) if example.names_from else None,
            found=find_ball_events(example))
        write_scene(SCENES / (example.name + ".json"), scene)
        print("written", example.name, json.dumps(scene["quality"]["example"]))


def read_scene(name: str) -> Scene:
    """A scene by its name."""
    return json.loads((SCENES / (name + ".json")).read_text())


def find_ball_events(example: Example) -> list[dict[str, Any]]:
    """What the ball meets after the shot, `name` and `t`, by the rules in pipeline/passer/goal_events.py."""
    answer = subprocess.run(
        [sys.executable, "-B", str(PROJECT / "pipeline/passer/goal_events.py"),
         str(SCENES / (example.scene + ".json"))],
        env={**os.environ, "KICK3D_CLIP": example.passer_clip}, stdout=subprocess.PIPE, check=True)
    return json.loads(answer.stdout)["events"]


# ---- What is filled in: no files from here on, and what is given is never changed.

def make_example(
        example: Example, scene: Scene, kick: Scene, named: Scene | None,
        found: list[dict[str, Any]]) -> Scene:
    """The scene of the menu. kick: of the kick alone; named: with names; found: the ball's events."""
    for other in [kick, *([named] if named else [])]:
        if not is_same_kick(scene, other):
            raise SystemExit(f"{example.name}: {other['name']} is not the same kick")
    players, new_names = fill_names(scene["players"], named["players"] if named else [])
    events, new_events = fill_events(scene["events"], found)
    ball, launch = checked_ball(scene, kick)
    by_hand = [f"The {role}'s name is from {example.names_from}." for role in new_names]
    notes = dict(
        made_from=example.scene,
        ball_speed_from=example.kick if launch else None,
        names_from=example.names_from if new_names else None, names_filled_in=new_names,
        events_filled_in=new_events)
    quality = dict(scene["quality"], example=notes)
    if launch:
        quality["ball"] = dict(quality.get("ball", {}), launch=launch)
    return Scene(**{
        **scene, "name": example.name, "title": example.title, "players": players, "ball": ball,
        "events": events, "quality": quality,
        "made": dict(scene["made"], by_hand=[*scene["made"]["by_hand"], *by_hand])})


def is_same_kick(scene: Scene, other: Scene) -> bool:
    """Whether two scenes are of one kick: the same video, and contact in the same picture of a shot."""
    contacts = {view["shot"]: view["contact_frame"] for view in other["views"]}
    apart = [
        abs(view["contact_frame"] - contacts[view["shot"]]) for view in scene["views"]
        if view["contact_frame"] is not None and contacts.get(view["shot"]) is not None]
    return (
        scene["video"]["path"] == other["video"]["path"]
        and bool(apart) and min(apart) <= MOST_FRAMES_APART)


def fill_names(players: list[Player], named: list[Player]) -> tuple[list[Player], list[str]]:
    """The players, the scorer and the passer with their names where `named` has them; whose were new."""
    names = {player["role"]: player["name"] for player in named if player["role"] in NAMED_ROLES}
    new = [player["role"] for player in players if not player["name"] and names.get(player["role"])]
    return [
        Player(**{**player, "name": names[player["role"]]}) if player["role"] in new else player
        for player in players], new


def fill_events(
        events: list[Event], found: list[dict[str, Any]]) -> tuple[list[Event], list[str]]:
    """The events in order of time, with those found that they lack; the names of the new ones."""
    known = {event["name"] for event in events}
    new = [Event(name=event["name"], t=event["t"], player=None)
           for event in found if event["name"] not in known]
    return sorted([*events, *new], key=lambda event: event["t"]), [event["name"] for event in new]


def checked_ball(scene: Scene, kick: Scene) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The ball with the speed off the foot that was checked for the kick alone, and what goes under
    `quality.ball.launch` with it: the plus or minus. The ball as it is, and None, if none was good."""
    checked = kick["ball"]["speed_off_foot"]
    if checked["verdict"] != GOOD or not checked["show"]:
        return scene["ball"], None
    return dict(scene["ball"], speed_off_foot=checked), kick["quality"]["ball"]["launch"]


if __name__ == "__main__":
    main()
