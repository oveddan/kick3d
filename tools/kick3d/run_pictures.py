"""The pictures a run left, those to look at first in front, each with what to check in it."""
import re
from pathlib import Path
from typing import Any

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


def list_pictures(run: RunFolder) -> list[dict[str, Any]]:
    """[{file, kind, shot, about, check, look_first}], those of the views behind the 3D first."""
    behind_3d = {shot for step in ("body3d", "body3d_seq") for shot in used_shots(last_event(run.events, step))}
    found = []
    files = [*run.pictures.glob("*.jpg"), *(run.pictures / "sheets").glob("*.jpg")]
    for file in files:
        for kind, name in NAMES.items():
            match = name.fullmatch(file.name)
            if not match:
                continue
            shot, parts = int(match["shot"]), match.groupdict()
            found.append({"file": str(file), "kind": kind, "shot": shot,
                          "about": describe(run, kind, shot, parts.get("frame")), "check": CHECKS[kind],
                          "look_first": kind in (CONTACT, CAMERA) and shot in behind_3d})
    order = list(NAMES)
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


def as_text(pictures: list[dict[str, Any]]) -> str:
    """One line a picture."""
    if not pictures:
        return "No pictures in this run."
    lines = []
    for look_first, title in ((True, "Look at these first, the views the 3D was made from:"), (False, "The others:")):
        chosen = [picture for picture in pictures if picture["look_first"] == look_first]
        if chosen:
            lines += [title, *("  %s\n      %s: %s" % (picture["file"], picture["about"], picture["check"])
                               for picture in chosen)]
    return "\n".join(lines)
