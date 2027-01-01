"""The pictures every model is scored on. Fixed before the first training of this round.

    $PYTHON scored_pictures.py      # writes held_out.json (tracked) and the crops (work/scored/)

Nothing here is ever a training picture, except in the clips marked TRAINED_ON: their camera views
are scored too, as the round's brief asks, and say nothing about new kicks.
"""
import importlib.util
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

import cameras
import places
from places import DATA, HERE, WORK, Clip
from follow import RUN_WIDTH, Film
from solved_views import body_array

SCORED = WORK / "scored"
LIST = HERE / "held_out.json"
INSTANTS = 9                    # of a clip's solved motion, evenly spread
FARTHEST_FROM_CONTACT = 0.3     # seconds
BODY_MARGIN = 0.10              # of the longer side, round the projected body: the box of the player
MEN_HEIGHT = 1.80               # meters, to turn pixels into percent of his height
SURE_ENOUGH = 0.5               # of a ViTPose point that stands in for a mark
FRONT_LABELS = "training/pose_finetunes/v1/work/data/front"

FRONT = "Pulisic, front view"
HAND_MARKED = "Pulisic, 36 pictures"
RONALDO = "Ronaldo test set"
YAMAL = "Lamine Yamal, 44 pictures"
CAMERAS = "cameras: "           # then the clip
HAND, EYE, FITTED, TEACHER = "a person's marks", "marked by eye, by an AI", "hand-marked 3D body", "ViTPose, not truth"

OLD_RUN = "pipeline/workflows_run/out/run5"
OLD_CLIPS = {                   # clips of the earlier rounds with solved cameras: {name there: video}
    "yamal": "video/7fq5-PfVlCg/source.f299.mp4",
    "seriea": "video/4ow3pfN9g88/source.mp4",
    "pulisic": "video/pulisic-bicycle-kick.mp4",
    "ronaldo": "video/Nt8198a0acA/source.f616.mp4",
    "bellingham": "video/yfbTTmvIGG0/source.mp4",
    "debruyne": "video/RNVDMLhgVbk/source.f137.mp4",
}
UNSEEN = {"yamal", *places.HELD_OUT_CLIPS}      # no training of any round had a picture of these


@dataclass
class Scored:
    """One picture, in pixels of its file counted from the edge."""
    group: str
    name: str
    path: str                   # from the data checkout, or absolute
    box: list[float]            # of the player: left, top, right, bottom
    height: float               # his height in pixels
    marks: dict[str, list[float]]       # {joint: place}
    source: dict[str, str]      # {joint: who placed it}
    # Only for pictures of solved cameras:
    instant: int | None = None
    camera: list[float] | None = None
    to_frame: list[float] | None = None     # left, top, scale: frame place = place / scale + corner


def main() -> None:
    """Build all groups and write the list."""
    pictures = [*front(), *hand_marked(), *ronaldo(), *yamal(), *of_cameras()]
    places.write(WORK / "scored.json", [asdict(picture) for picture in pictures])
    listed: dict[str, Any] = {
        "held out whole, never uploaded": sorted(UNSEEN),
        "scored, and also in training": sorted({picture.group.removeprefix(CAMERAS) for picture in pictures
                                                if picture.group.startswith(CAMERAS)} - UNSEEN),
        "pictures": {group: sorted(picture.name for picture in pictures if picture.group == group)
                     for group in dict.fromkeys(picture.group for picture in pictures)}}
    LIST.write_text(json.dumps(listed, indent=1) + "\n")
    print({group: len(names) for group, names in listed["pictures"].items()})


def load_pictures() -> list[Scored]:
    """The list as it was fixed."""
    return [Scored(**row) for row in places.read(WORK / "scored.json")]


# ---- pictures with marks
def front() -> list[Scored]:
    """The view and files of earlier rounds: feet marked by a person where he did, the rest from the fitted body."""
    folder = DATA / FRONT_LABELS
    stored = places.read(folder / "_annotations.coco.json")
    names, label_of = stored["categories"][0]["keypoints"], {label["image_id"]: label for label in stored["annotations"]}
    pictures = []
    for image in stored["images"]:
        label = label_of[image["id"]]
        left, top, width, height = label["bbox"]
        marks = {joint: list(row[:2]) for joint, row in zip(names, np.reshape(label["keypoints"], (-1, 3)).tolist())
                 if row[2] and joint not in ("head", "neck") and not joint.endswith(("ankle", "toe"))}
        source = dict.fromkeys(marks, FITTED)
        offset = Path(image["file_name"]).stem.split("_")[-1].replace("p", "+").replace("m", "-")
        feet = feet_by_hand(f"front_{offset}", image["crop_box"][:2], 1.0)
        pictures.append(Scored(
            group=FRONT, name=Path(image["file_name"]).stem, path=f"{FRONT_LABELS}/{image['file_name']}",
            box=[left, top, left + width, top + height], height=image["player_height_px"],
            marks=marks | feet, source=source | dict.fromkeys(feet, HAND)))
    return pictures


def feet_by_hand(name: str, corner: list[float], scale: float) -> dict[str, list[float]]:
    """Ankles and toes that a person placed on the bare picture; none for a picture he was not given."""
    path = DATA / "handmarks/marks" / f"{name}.json"
    if not path.is_file():
        return {}
    marks = places.read(path)["blind"]["marks"]
    return {joint: ((np.array([mark["x"], mark["y"]]) + 0.5 - corner) * scale).tolist()
            for joint, mark in marks.items() if mark["status"] == "placed" and joint.endswith(("ankle", "toe"))}


def hand_marked() -> list[Scored]:
    """All 36 pictures a person marked, three views."""
    heights = places.read(DATA / "handmarks/score/predictions.json")["pictures"]
    return [Scored(group=HAND_MARKED, name=row["id"], path=f"handmarks/crops/{row['id']}.png",
                   box=(np.reshape(row["box"], (2, 2)) - row["crop"][:2]).ravel().tolist(), height=heights[row["id"]]["H_px"],
                   marks=(feet := feet_by_hand(row["id"], row["crop"][:2], 1.0)), source=dict.fromkeys(feet, HAND))
            for row in places.read(DATA / "handmarks/frames.json")["frames"]]


def ronaldo() -> list[Scored]:
    """25 test frames; an AI that saw no model's answer placed the points by eye."""
    folder = "training/dataset/ronaldo_test/test"
    held = set(places.read(DATA / "training/pose_finetunes/v1/manifest.json")["ronaldo_test_frames_held_out"])
    stored = places.read(DATA / folder / "_annotations.coco.json")
    names, label_of = stored["categories"][0]["keypoints"], {label["image_id"]: label for label in stored["annotations"]}
    pictures = []
    for image in stored["images"]:
        if image["video_frame"] not in held:
            continue
        label = label_of[image["id"]]
        left, top, width, height = label["bbox"]
        marks = {joint: list(row[:2]) for joint, row in zip(names, np.reshape(label["keypoints"], (-1, 3)).tolist())
                 if row[2] == 2 and joint not in ("head", "neck")}
        pictures.append(Scored(group=RONALDO, name=Path(image["file_name"]).stem, path=f"{folder}/{image['file_name']}",
                               box=[left, top, left + width, top + height], height=image["player_height_px"],
                               marks=marks, source=dict.fromkeys(marks, EYE)))
    return pictures


def yamal() -> list[Scored]:
    """The kick no training has seen. Its points are ViTPose's own, so they can show swaps, not accuracy."""
    proposed = {row["id"]: row for row in places.read(DATA / "training/labels/proposals.json")["pictures"]}
    pictures = []
    for row in places.read(DATA / "training/labels/pictures.json")["pictures"]:
        if row["clip"] != "yamal":
            continue
        corner, scale = np.array(row["crop"][:2]), row["scale"]
        marks = {joint.replace("big_toe", "toe"): ((np.array(one["xy"]) + 0.5 - corner) * scale).tolist()
                 for joint, one in proposed[row["id"]]["joints"].items()
                 if one["conf"] >= SURE_ENOUGH and not joint.endswith(("heel", "eye", "ear", "nose"))}
        pictures.append(Scored(group=YAMAL, name=row["id"], path=f"training/labels/crops/{row['id']}.png",
                               box=((np.reshape(row["box"], (2, 2)) - corner) * scale).ravel().tolist(),
                               height=proposed[row["id"]]["tall"] * scale, marks=marks, source=dict.fromkeys(marks, TEACHER)))
    return pictures


# ---- pictures of one instant from several solved cameras
def of_cameras() -> list[Scored]:
    """Every public clip with two or more solved cameras, INSTANTS moments of each."""
    clips = {name: (video, places.read(DATA / OLD_RUN / name / "motion.json")["motion"]) for name, video in OLD_CLIPS.items()}
    for name, clip in (places.PUBLIC_CLIPS | places.HELD_OUT_CLIPS).items():
        motions = [event for event in places.events(clip) if event["step"] == "body3d_seq"]
        if motions:
            clips[name] = (clip.video, motions[-1])
    pictures = []
    for name, (video, motion) in clips.items():
        pictures += of_clip(name, video, motion)
    return pictures


def of_clip(name: str, video: str, motion: dict[str, Any]) -> list[Scored]:
    """The instants near contact at which at least two cameras are solved."""
    views = [view for view in motion.get("views") or [] if view.get("frames") and view.get("cameras")]
    instants = [number for number in range(len(motion.get("joints") or []))
                if abs(motion["times"][number]) <= FARTHEST_FROM_CONTACT
                and sum(view["cameras"][number] is not None for view in views) >= 2]
    if not instants:
        return []
    picked = [instants[place] for place in np.unique(np.linspace(0, len(instants) - 1, INSTANTS).round().astype(int))]
    film, pictures = Film(Clip(video, "")), []
    wanted = sorted((view["frames"][number], view["shot"], number, view["cameras"][number])
                    for view in views for number in picked if view["cameras"][number] is not None)
    for frame, shot, number, camera in wanted:
        film.load([frame])
        body = body_array(motion["joints"][number])
        picture = cut_round_body(film, frame, body, np.array(camera))
        if picture is None:
            continue
        file_name = f"{name}_{shot}_{frame:05d}"
        cut, box, corner, scale, height = picture
        path = SCORED / f"{file_name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), cut)
        pictures.append(Scored(group=CAMERAS + name, name=file_name, path=str(path), box=box, height=height, marks={},
                               source={}, instant=number, camera=list(camera), to_frame=[*corner, scale]))
    return pictures


def cut_round_body(film: Film, frame: int, body: NDArray[np.float64], camera: cameras.Camera
                   ) -> tuple[NDArray[np.uint8], list[float], list[float], float, float] | None:
    """(crop, player's box in it, its corner in the 1920 frame, its pixels per frame pixel, his height)."""
    known = body[np.isfinite(body).all(axis=1)]
    seen = cameras.project(camera, known)
    low, high = seen.min(axis=0), seen.max(axis=0)
    room = BODY_MARGIN * (high - low).max()
    zoom = film.size[0] / RUN_WIDTH
    box = np.array([*(low - room), *(high + room)]) * zoom
    if box[0] < 0 or box[1] < 0 or box[2] > film.size[0] or box[3] > film.size[1]:
        return None             # cut off by the film's edge: a foot may be missing
    crop, cut = labeling_code().cut_out(film.kept[frame], box.tolist())
    scale = cut.shape[1] / (crop[2] - crop[0])
    in_cut = ((box.reshape(2, 2) - crop[:2]) * scale).ravel().tolist()
    height = camera[12] / np.linalg.norm(known.mean(axis=0) - camera[:3]) * MEN_HEIGHT * zoom * scale
    return cut, in_cut, (np.array(crop[:2]) / zoom).tolist(), scale * zoom, float(height)


def labeling_code() -> Any:
    """training/labels/select.py, loaded by path: its name would hide Python's own `select`."""
    spec = importlib.util.spec_from_file_location("labels_select", DATA / "training/labels/select.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    main()
