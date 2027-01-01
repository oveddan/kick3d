"""The pictures a run left, each with what to check in it: a few to look at first, and all of them on request."""
import re
from pathlib import Path
from typing import Any

from camera_places import places_of, solved_cameras
from run_folder import (RunFolder, last_event, last_event_of_each_shot, shots_without_kick, used_shots)

CONTACT, CAMERA, SHEET, ROUGH = "contact", "camera", "sheet", "rough contact"
NAMES = {  # kind: the file's name
    CONTACT: re.compile(r"contact_(?P<shot>\d+)\.jpg"),
    CAMERA: re.compile(r"camera_(?P<shot>\d+)_(?P<frame>\d+)_(?P<method>[a-z]+)\.jpg"),
    SHEET: re.compile(r"shot_(?P<shot>\d+)\.jpg"),
    ROUGH: re.compile(r"coarse_(?P<shot>\d+)\.jpg"),
}
CHECKS = {
    CONTACT: "the kicker's foot should be touching the ball, and it should be the same kick as in the others",
    CAMERA: "the cyan lines should lie on the painted lines and the goal frame",
    SHEET: "six pictures of the shot: does it show the kick, and did the pick say the same?",
    ROUGH: "small tiles of the shot: the kick should be near the rough frame",
}
OF_WHOLE_MOVE = {  # the file's name: what to check
    r"check\.jpg": "the goalkeeper's 3D body (yellow) should lie on him and on the joints found (red)",
    r"asked_.*\.jpg": "the picture in which the goalkeeper was asked for: is he in it?",
    r"everybody\.jpg": "every 3D body should lie on its player, in every view",
}


def describe(run: RunFolder, kind: str, shot: int, frame: str | None) -> str:
    """What the picture is of."""
    without_kick = shot in shots_without_kick(run.events)
    if kind in (SHEET, ROUGH):
        event = last_event_of_each_shot(run.events, "pick" if kind == SHEET else "rough_contact").get(shot, {})
        if kind == ROUGH:
            return "shot %d, rough frame %s" % (shot, event.get("frame"))
        return "shot %d, %s" % (shot, "not picked" if without_kick else "picked as showing the kick")
    if frame is None:
        frame = last_event_of_each_shot(run.events, "contact").get(shot, {}).get("frame")
    return "shot %d, frame %s%s" % (shot, frame, ", later not picked" if without_kick else "")


def shots_to_look_at(run: RunFolder) -> list[int]:
    """One shot for each camera position behind the 3D body at contact: the one with the surest camera. If
    there is no body, one for each position of a solved camera."""
    cameras = solved_cameras(run.events)
    shots = used_shots(last_event(run.events, "body3d")) or [
        shot for shot in cameras if shot not in shots_without_kick(run.events)]
    places = places_of(run.events, shots) or [[shot] for shot in shots]
    return sorted(max(place, key=lambda shot: cameras.get(shot, {}).get("score") or 0) for place in places)


def files_to_look_at(run: RunFolder, pictures: list[dict[str, Any]]) -> set[str]:
    """The contact picture and the camera overlay of those shots. A shot can have an overlay of every method
    that was tried: then that of the method the run took."""
    chosen = set()
    for shot in shots_to_look_at(run):
        method = last_event_of_each_shot(run.events, "camera").get(shot, {}).get("method")
        for kind in (CONTACT, CAMERA):
            files = [picture["file"] for picture in pictures if (picture["kind"], picture["shot"]) == (kind, shot)]
            files.sort(key=lambda file: not Path(file).stem.endswith("_%s" % method))
            chosen.update(files[:1])
    return chosen


def list_pictures(run: RunFolder) -> list[dict[str, Any]]:
    """[{file, kind, shot, about, check, look_first}], those to look at first in front."""
    found = []
    files = [*run.pictures.glob("*.jpg"), *(run.pictures / "sheets").glob("*.jpg")]
    for file in sorted(files):
        for kind, name in NAMES.items():
            match = name.fullmatch(file.name)
            if match:
                shot = int(match["shot"])
                found.append({"file": str(file), "kind": kind, "shot": shot,
                              "about": describe(run, kind, shot, match.groupdict().get("frame")),
                              "check": CHECKS[kind]})
    first, order = files_to_look_at(run, found), list(NAMES)
    found = [dict(picture, look_first=picture["file"] in first) for picture in found]
    found.sort(key=lambda picture: (not picture["look_first"], order.index(picture["kind"]), picture["shot"],
                                    picture["file"]))
    return found + pictures_of_whole_move(run)


def pictures_of_whole_move(run: RunFolder) -> list[dict[str, Any]]:
    """Those that the whole move and its goalkeeper left. Most leave none."""
    folder = run.whole_move.folder if run.whole_move else None
    files: list[Path] = sorted([*folder.glob("*.jpg"), *(folder / "keeper").glob("*.jpg")]) if folder else []
    return [{"file": str(file), "kind": "whole move", "shot": None, "about": "the whole move", "check": check,
             "look_first": False}
            for file in files for name, check in OF_WHOLE_MOVE.items() if re.fullmatch(name, file.name)]


def as_text(pictures: list[dict[str, Any]], with_all: bool) -> str:
    """Two lines a picture: those to look at first, and the others only if asked for."""
    if not pictures:
        return "No pictures in this run."
    first = [picture for picture in pictures if picture["look_first"]]
    others = [picture for picture in pictures if not picture["look_first"]]

    def lines_of(chosen: list[dict[str, Any]]) -> list[str]:
        return ["  %s\n      %s: %s" % (picture["file"], picture["about"], picture["check"]) for picture in chosen]

    lines = ["Look at these, one shot for each camera position:", *lines_of(first)] if first else [
        "No camera was solved, so there is none to look at first."]
    if with_all:
        return "\n".join([*lines, "The others:", *lines_of(others)])
    return "\n".join([*lines, "%d more with --all." % len(others)])
