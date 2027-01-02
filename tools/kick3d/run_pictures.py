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


def shots_of_results(run: RunFolder) -> dict[str, list[int]]:
    """{3D result: the shots it was made from}, of those the run has."""
    ball = last_event(run.events, "ball") or {}
    whole_scene = run.whole_move.scene if run.whole_move else {}
    shots = {"body": used_shots(last_event(run.events, "body3d")),
             "motion": used_shots(last_event(run.events, "body3d_seq")),
             "ball at contact": [view["shot"] for view in ball.get("views") or [] if view.get("at_contact")],
             "whole move": used_shots(whole_scene)}
    return {result: of_result for result, of_result in shots.items() if of_result}


def positions_to_look_at(run: RunFolder) -> list[dict[str, Any]]:
    """[{shot, shots, results}], one for each camera position behind any 3D result: the shot to look at, which
    is the one with the surest camera, all shots from there, and the results they are in. If there is no 3D,
    the positions of all solved cameras."""
    cameras, results = solved_cameras(run.events), shots_of_results(run)
    shots = sorted({shot for of_result in results.values() for shot in of_result}) or [
        shot for shot in cameras if shot not in shots_without_kick(run.events)]
    places = places_of(run.events, shots) or [[shot] for shot in shots]
    return [{"shot": max(place, key=lambda shot: cameras.get(shot, {}).get("score") or 0), "shots": place,
             "results": [result for result, of_result in results.items() if set(place) & set(of_result)]}
            for place in places]


def files_to_look_at(run: RunFolder, pictures: list[dict[str, Any]]) -> set[str]:
    """The contact picture and the camera overlay of those shots. A shot can have an overlay of every method
    that was tried: then that of the method the run took."""
    chosen = set()
    for shot in (position["shot"] for position in positions_to_look_at(run)):
        method = last_event_of_each_shot(run.events, "camera").get(shot, {}).get("method")
        for kind in (CONTACT, CAMERA):
            files = [picture["file"] for picture in pictures if (picture["kind"], picture["shot"]) == (kind, shot)]
            files.sort(key=lambda file: not Path(file).stem.endswith("_%s" % method))
            chosen.update(files[:1])
    return chosen


def is_plain(file: Path) -> bool:
    """Whether a file is in the run itself, not a link to one elsewhere, and has a name that can be printed."""
    return not file.is_symlink() and file.name.isprintable()


def list_pictures(run: RunFolder) -> list[dict[str, Any]]:
    """[{file, kind, shot, about, check, look_first}], those to look at first in front."""
    found = []
    files = list(filter(is_plain, [*run.pictures.glob("*.jpg"), *(run.pictures / "sheets").glob("*.jpg")]))
    for file in sorted(files):
        for kind, name in NAMES.items():
            match = name.fullmatch(file.name)
            if match:
                shot = int(match["shot"])
                found.append({"file": str(file), "kind": kind, "shot": shot,
                              "about": describe(run, kind, shot, match.groupdict().get("frame")),
                              "check": CHECKS[kind]})
    first, order = files_to_look_at(run, found), list(NAMES)
    serves = {position["shot"]: position["results"] for position in positions_to_look_at(run)}
    found = [dict(picture, look_first=picture["file"] in first, **(
        {"results": serves[picture["shot"]]} if picture["file"] in first else {})) for picture in found]
    found.sort(key=lambda picture: (not picture["look_first"], order.index(picture["kind"]), picture["shot"],
                                    picture["file"]))
    return found + pictures_of_whole_move(run)


def pictures_of_whole_move(run: RunFolder) -> list[dict[str, Any]]:
    """Those that the whole move and its goalkeeper left. Most leave none."""
    folder = run.whole_move.folder if run.whole_move else None
    files: list[Path] = sorted(filter(is_plain, [*folder.glob("*.jpg"), *(folder / "keeper").glob("*.jpg")])) if folder else []
    return [{"file": str(file), "kind": "whole move", "shot": None, "about": "the whole move", "check": check,
             "look_first": False}
            for file in files for name, check in OF_WHOLE_MOVE.items() if re.fullmatch(name, file.name)]


def say_position(position: dict[str, Any]) -> str:
    """Which shots look from one place, and which results they are in."""
    shots, results = position["shots"], ", ".join(position["results"]) or "no 3D result"
    if len(shots) == 1:
        return "  shot %d: %s" % (shots[0], results)
    return "  shots %s: %s; shown by shot %d" % (" and ".join(map(str, shots)), results, position["shot"])


def as_text(run: RunFolder, pictures: list[dict[str, Any]], with_all: bool) -> str:
    """The camera positions, then two lines a picture: those to look at first, and the others only if asked
    for. A picture with a crop has a third line."""
    if not pictures:
        return "No pictures in this run."
    first = [picture for picture in pictures if picture["look_first"]]
    others = [picture for picture in pictures if not picture["look_first"]]

    def lines_of(chosen: list[dict[str, Any]]) -> list[str]:
        lines = []
        for picture in chosen:
            lines += ["  " + picture["file"], "      %s: %s" % (picture["about"], picture["check"])]
            if "crop" in picture:
                lines.append("      " + ("crop: " + picture["crop"] if picture["crop"] else
                                         "no crop: " + picture["why_no_crop"]))
        return lines

    lines = ["Camera positions, and the results each one serves:", *map(say_position, positions_to_look_at(run)),
             "Look at these, one shot for each camera position:", *lines_of(first)] if first else [
        "No camera was solved, so there is none to look at first."]
    if with_all:
        return "\n".join([*lines, "The others:", *lines_of(others)])
    return "\n".join([*lines, "%d more with --all." % len(others)])
