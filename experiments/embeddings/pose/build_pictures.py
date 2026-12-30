"""Collect the training and held-out pictures with their 2D joints and each model's miss.

From the project root, with the ViTPose service of pipeline/live/vitpose_server.py running:
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/pose/build_pictures.py

Reads stored labels, answers and runs, and writes, all under out/ (footage, not in git):
    pictures.json       a row for each picture: see `Picture`
    frames/<name>.png   the kicker cut out of the video, for the frames of the stored run
    vitpose.json        ViTPose's answers for pictures that had none; never asked for twice

A miss is how far a model puts the joints from the reference, averaged over the picture's joints
from the shoulders down, in percent of his height.
"""
import base64
import json
import sys
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# These are scripts in other folders, not an installed package.
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "pipeline/workflows_hosted"), str(ROOT / "pipeline/workflows_hosted/contact_exact"),
                str(ROOT / "training/pose_finetunes/v3")]
import clips  # noqa: E402
import evaluate as scoring  # noqa: E402  (its `pick` chooses the player among a model's finds)
import shots as film_shots  # noqa: E402

import solved_views  # noqa: E402
from descriptors import (JOINT_NAMES, JOINT_NUMBER, Direction, JointPixels,  # noqa: E402
                         body_scale, can_be_described)

OUT = HERE / "out"
FRAMES = OUT / "frames"
PICTURES_FILE = OUT / "pictures.json"
VITPOSE_FILE = OUT / "vitpose.json"
VITPOSE_URL = "http://127.0.0.1:8782/"
PICTURES_PER_REQUEST = 16           # what the service looks at in one go

ANSWERS = ROOT / "training/pose_finetunes/v10/work"
# The final recipe ("training c") was trained four times. Averaging the four misses takes out much
# of the luck of a single training. The stored run used the first of them.
IDENTICAL_TRAININGS = ["c", "c2", "c3", "c4"]

# The groups of pictures.
TRAINING = "training"
VALIDATION = "Vinícius (validation)"    # only decided when training stopped
HAND_MARKED = "Pulisic, 36 hand-marked"
PULISIC_FRONT = "Pulisic, front view"
YAMAL = "Lamine Yamal, 44 pictures"
RONALDO_TEST = "Ronaldo test set"
MOTION = "motion frames"                # of the stored run; one row a clip in every table

# The label files' short names of the clips.
CLIP_OF_LABEL = {"yfb": "bellingham", "rnvd": "debruyne", "pfof": "vinicius"}

# How sure ViTPose must be of a joint (0 to 1); a joint below the limit is treated as not known.
SURE_ENOUGH_TO_SCORE = 0.5      # as reference: the limit of the project's own scoring
# To describe a pose. Lower, because at 0.5 the strangest poses drop out: 6 of the 36 hand-marked.
SURE_ENOUGH_TO_DESCRIBE = 0.3
JOINTS_SCORED = JOINT_NAMES[5:]     # shoulders to ankles, as in the project's own tables
BODY_HEIGHT = 1.80                  # metres; only turns a miss into percent of his height

SMALLEST_OVERLAP = 0.3              # of a model's box with his, as in `scoring.pick`

FRAME_STEP = 3                      # every third frame round contact; neighbours look the same
FRAMES_FROM_TRAINING = 2            # a frame this near a training frame counts as trained on
MARGIN = 0.35                       # room round the projected body, as a share of its longer side
FRAME_SIZE = (1920, 1080)           # width, height of all seven videos

PixelBox = list[float]              # left, top, right, bottom


@dataclass(frozen=True)
class Picture:
    """One player in one picture. Joints are in pixels of the picture file."""
    name: str
    group: str
    clip: str
    shot: str
    frame: int                      # of the clip's video, counted from 0
    path: str                       # of the picture file, from the project root
    scale: float                    # pixels of this file per pixel of the video
    joints: list[list[float]]       # 17 x 2; NaN where a joint is not known
    fine_tuned_miss: float | None = None    # percent of his height; None: no answer is stored
    stock_miss: float | None = None
    solved_view: list[float] | None = None  # forward, left, up; None: no camera is solved
    solved_pixels_per_metre: float | None = None


def main() -> None:
    """Build every group, add the solved viewing angles, and store the rows."""
    FRAMES.mkdir(parents=True, exist_ok=True)
    training = training_pictures()
    pictures = [
        *training,
        *proposed_pictures("pfof", "train", VALIDATION),
        *map(with_yamal_misses, proposed_pictures("yamal", "test", YAMAL)),
        *hand_marked_pictures(),
        *pulisic_front_pictures(),
        *ronaldo_test_pictures(),
        *motion_pictures(training),
    ]
    kept = [picture for picture in pictures if can_be_described(np.array(picture.joints))]
    rows = [asdict(with_solved_view(picture)) for picture in kept]
    PICTURES_FILE.write_text(json.dumps(rows, indent=1))
    print_counts(pictures, kept)


def print_counts(pictures: list[Picture], kept: list[Picture]) -> None:
    """A table row a group and clip: pictures found, kept, with a solved view, with a miss."""
    print("| Group | clip | found | kept | solved view | miss of the fine-tune | of stock |")
    print("|---|---|---|---|---|---|---|")
    found = Counter((picture.group, picture.clip) for picture in pictures)
    for group, clip in found:
        members = [picture for picture in kept if (picture.group, picture.clip) == (group, clip)]
        solved = sum(picture.solved_view is not None
                     for picture in map(with_solved_view, members))
        fine_tuned = sum(picture.fine_tuned_miss is not None for picture in members)
        stock = sum(picture.stock_miss is not None for picture in members)
        print(f"| {group} | {clip} | {found[group, clip]} | {len(members)} | {solved} "
              f"| {fine_tuned} | {stock} |")
    print(f"{len(vitpose_answers())} pictures were asked of ViTPose")


def load_pictures() -> list[Picture]:
    """The stored rows, for the other scripts."""
    return [Picture(**row) for row in json.loads(PICTURES_FILE.read_text())]


# ---- small things all groups need
def load(path: Path) -> Any:
    """Decoded JSON; its shape depends on the file."""
    return json.loads(path.read_text())


def relative(path: Path) -> str:
    """The path from the project root, so that no absolute path is stored."""
    return str(path.relative_to(ROOT))


def joints_from_names(places: dict[str, Any]) -> JointPixels:
    """{joint name: [column, row]} as an array; names that are missing become NaN."""
    return np.array([places.get(name, [np.nan, np.nan]) for name in JOINT_NAMES], float)


def frame_from_offset(places: Any, crop: list[float], scale: float) -> JointPixels:
    """Pixels of a video frame to pixels of a crop of it.

    The project's marks count a pixel's middle as a whole number, while model answers count its
    left edge: hence the half pixel.
    """
    return (np.asarray(places, float) - crop[:2] + 0.5) * scale


def keypoints_by_name(annotation: dict[str, Any], names: list[str]) -> dict[str, list[float]]:
    """The labelled joints of a COCO annotation; those marked 0 (no label) are left out."""
    triples = np.reshape(annotation["keypoints"], (-1, 3))
    return {name: triple[:2].tolist() for name, triple in zip(names, triples) if triple[2] > 0}


def coco_rows(folder: Path) -> list[tuple[dict[str, Any], dict[str, Any], list[str]]]:
    """(picture, annotation, joint names) for each picture of a COCO folder with one player."""
    stored = load(folder / "_annotations.coco.json")
    annotation_of = {annotation["image_id"]: annotation for annotation in stored["annotations"]}
    names = stored["categories"][0]["keypoints"]
    return [(image, annotation_of[image["id"]], names) for image in stored["images"]]


# ---- misses
def miss(found: dict[str, Any] | None, reference: dict[str, Any],
         pixels_per_metre: float) -> float | None:
    """Mean distance of a model's joints from the reference, percent of his height.

    found, reference: {joint name: place} in pixels of the same picture. None if the model did not
    find him or shares no joint with the reference.
    """
    shared = [name for name in reference if found and name in found]
    if not shared:
        return None
    offsets = [np.subtract(found[name], reference[name]) for name in shared]
    mean_pixels = np.mean(np.linalg.norm(offsets, axis=1))
    return float(mean_pixels / (pixels_per_metre * BODY_HEIGHT) * 100)


def stored_answer(path: Path, player_box: PixelBox) -> dict[str, Any] | None:
    """The joints a hosted model gave for the player in this box; None if it did not find him."""
    best = scoring.pick(load(path), player_box)
    return best and best[1]


def with_misses(picture: Picture, reference: dict[str, Any], player_box: PixelBox,
                answer_path: Callable[[str], Path]) -> Picture:
    """The picture with both models' misses. answer_path: model name to its stored answer."""
    pixels_per_metre = body_scale(np.array(picture.joints))

    def miss_of(model: str) -> float | None:
        found = stored_answer(answer_path(model), player_box)
        return miss(found, reference, pixels_per_metre)

    known = [value for value in map(miss_of, IDENTICAL_TRAININGS) if value is not None]
    fine_tuned = float(np.mean(known)) if known else None
    return replace(picture, fine_tuned_miss=fine_tuned, stock_miss=miss_of("stock"))


# ---- pictures of the label set
@cache
def label_rows() -> dict[str, dict[str, Any]]:
    """{picture id: where it was cut from}."""
    return {row["id"]: row for row in load(ROOT / "training/labels/pictures.json")["pictures"]}


@cache
def proposals() -> dict[str, dict[str, Any]]:
    """{picture id: ViTPose's joints for it}, in pixels of the video frame."""
    return {row["id"]: row for row in load(ROOT / "training/labels/proposals.json")["pictures"]}


def label_picture(name: str, group: str, joints: JointPixels) -> Picture:
    """A picture of the label set with the given joints."""
    row = label_rows()[name]
    return Picture(name=name, group=group, clip=CLIP_OF_LABEL.get(row["clip"], row["clip"]),
                   shot=row["shot"], frame=row["frame"],
                   path=relative(ROOT / "training/labels/crops" / f"{name}.png"),
                   scale=row["scale"], joints=joints.tolist())


def training_pictures() -> list[Picture]:
    """The pictures training c learned from, with the labels it was given."""
    return [
        label_picture(Path(image["file_name"]).stem, TRAINING,
                      joints_from_names(keypoints_by_name(annotation, names)))
        for image, annotation, names in coco_rows(ANSWERS / "c/data/train")
    ]


def proposed_joints(name: str, sureness: float) -> dict[str, Any]:
    """ViTPose's joints that it is at least this sure of, in pixels of the label crop."""
    row = label_rows()[name]
    return {
        joint: frame_from_offset(found["xy"], row["crop"], row["scale"])
        for joint, found in proposals()[name]["joints"].items()
        if joint in JOINT_NUMBER and found["conf"] >= sureness
    }


def proposed_pictures(label_clip: str, split: str, group: str) -> list[Picture]:
    """The pictures of one clip of the label set, with ViTPose's joints."""
    names = [name for name, row in label_rows().items()
             if (row["clip"], row["split"]) == (label_clip, split)]
    return [
        label_picture(name, group,
                      joints_from_names(proposed_joints(name, SURE_ENOUGH_TO_DESCRIBE)))
        for name in names
    ]


def with_yamal_misses(picture: Picture) -> Picture:
    """Misses against ViTPose: no picture of this kick was marked by hand from nothing."""
    row = label_rows()[picture.name]
    corners = np.reshape(row["box"], (2, 2))
    player_box = ((corners - row["crop"][:2]) * row["scale"]).ravel().tolist()
    proposed = proposed_joints(picture.name, SURE_ENOUGH_TO_SCORE)
    reference = {name: place for name, place in proposed.items() if name in JOINTS_SCORED}

    def answer_path(model: str) -> Path:
        folder = ANSWERS / model / "yamal"
        if model == "stock":
            folder = ROOT / "training/pose_finetunes/v5/work/yamal/stock"
        return folder / f"{picture.name}.json"

    return with_misses(picture, reference, player_box, answer_path)


# ---- the two held-out sets of Pulisic, and Ronaldo's
def hand_marked_pictures() -> list[Picture]:
    """The 36 pictures whose ankles were marked by a person who was shown no proposal."""
    return [hand_marked_picture(row) for row in load(ROOT / "handmarks/frames.json")["frames"]]


def hand_marked_picture(row: dict[str, Any]) -> Picture:
    """One of them. ViTPose's joints describe him; the person's ankles score the models."""
    name, crop = row["id"], row["crop"]
    checked = ANSWERS / "checked"
    body = load(checked / "vitpose/hand" / f"{name}.json")["body"]["people"][0]
    picture = Picture(name=f"hand_{name}", group=HAND_MARKED, clip="pulisic", shot=row["view"],
                      frame=row["frame"], path=relative(ROOT / "handmarks/crops" / f"{name}.png"),
                      scale=1.0, joints=sure_joints(body, SURE_ENOUGH_TO_DESCRIBE).tolist())
    marks = load(ROOT / "handmarks/marks" / f"{name}.json")["blind"]["marks"]
    reference = {
        joint: frame_from_offset([mark["x"], mark["y"]], crop, 1.0)
        for joint, mark in marks.items()
        if joint in JOINTS_SCORED and mark["status"] == "placed"
    }
    player_box = (np.reshape(row["box"], (2, 2)) - crop[:2]).ravel().tolist()
    return with_misses(picture, reference, player_box,
                       lambda model: checked / model / "hand" / f"{name}.json")


def pulisic_front_pictures() -> list[Picture]:
    """The front view, which no training saw. Scored against the project's own labels of it."""
    folder = ROOT / "training/pose_finetunes/v1/work/data/front"
    rows = coco_rows(folder)
    pictures = unscored_pictures(folder, rows, PULISIC_FRONT, "pulisic")
    return [with_front_misses(picture, annotation, names)
            for picture, (_, annotation, names) in zip(pictures, rows)]


def with_front_misses(picture: Picture, annotation: dict[str, Any], names: list[str]) -> Picture:
    """Misses against labels that were drawn from the hand-marked 3D body, not from ViTPose."""
    labelled = keypoints_by_name(annotation, names)
    reference = {name: place for name, place in labelled.items() if name in JOINTS_SCORED}
    left, top, width, height = annotation["bbox"]

    def answer_path(model: str) -> Path:
        folder = ROOT / "training/pose_finetunes/v1/work/answers/stock"
        if model != "stock":
            folder = ANSWERS / model / "answers"
        return folder / "front" / f"{picture.name}.json"

    return with_misses(picture, reference, [left, top, left + width, top + height], answer_path)


def ronaldo_test_pictures() -> list[Picture]:
    """Ronaldo's 61 test pictures. No answer of the final training is stored: no misses."""
    folder = ROOT / "training/dataset/ronaldo_test/test"
    return unscored_pictures(folder, coco_rows(folder), RONALDO_TEST, "ronaldo")


def unscored_pictures(folder: Path, rows: list[Any], group: str, clip: str) -> list[Picture]:
    """Pictures of a COCO folder at the video's own size, described by ViTPose's joints."""
    paths = [folder / image["file_name"] for image, _, _ in rows]
    boxes = [corners_of(annotation["bbox"]) for _, annotation, _ in rows]
    found = ask_vitpose(paths, boxes)
    return [
        Picture(name=path.stem, group=group, clip=clip, shot=image["shot"],
                frame=image["video_frame"], path=relative(path), scale=1.0,
                joints=sure_joints(person, SURE_ENOUGH_TO_DESCRIBE).tolist())
        for path, (image, _, _), person in zip(paths, rows, found)
    ]


def corners_of(coco_box: list[float]) -> PixelBox:
    """[left, top, width, height] as [left, top, right, bottom]."""
    left, top, width, height = coco_box
    return [left, top, left + width, top + height]


# ---- frames of the stored run
def motion_pictures(training: list[Picture]) -> list[Picture]:
    """The kicker in frames round contact that no training saw, in views with a solved camera."""
    trained_frames = {(picture.clip, picture.frame) for picture in training}
    return [
        picture for clip in clips.NAME
        for picture in motion_pictures_of_clip(clip)
        if not is_near_training(picture, trained_frames)
    ]


def is_near_training(picture: Picture, trained_frames: set[tuple[str, int]]) -> bool:
    """Whether a training picture lies within FRAMES_FROM_TRAINING frames."""
    reach = range(-FRAMES_FROM_TRAINING, FRAMES_FROM_TRAINING + 1)
    return any((picture.clip, picture.frame + step) in trained_frames for step in reach)


def motion_pictures_of_clip(clip: str) -> list[Picture]:
    """Every third frame of each view that the run's 3D motion used."""
    sightings = solved_views.sightings_of_clip(clip)
    given = load(solved_views.RUN / clip / "motion.json")["given"]
    pictures = []
    for view in given:
        # people: {frames from contact: everybody the fine-tuned model found}
        people_in = {view["contact"] + int(offset): people
                     for offset, people in view["people"].items()
                     if int(offset) % FRAME_STEP == 0}
        frames = sorted(frame for frame in people_in if (view["shot"], frame) in sightings)
        if frames:
            pictures += motion_pictures_of_view(clip, view["shot"], frames, people_in, sightings)
    return pictures


def motion_pictures_of_view(clip: str, shot: int, frames: list[int], people_in: dict[int, Any],
                            sightings: dict[tuple[int, int], Any]) -> list[Picture]:
    """The view's frames with ViTPose's joints, and the fine-tuned model's miss against them."""
    boxes = {frame: box_round(solved_views.body_in_picture(sightings[shot, frame]))
             for frame in frames}
    paths = save_frames(clip, frames, boxes)
    crops = {frame: with_margin(boxes[frame]) for frame in frames}
    boxes_in_crop = [shifted(boxes[frame], crops[frame]) for frame in frames]
    found = ask_vitpose([paths[frame] for frame in frames], boxes_in_crop)
    pictures = []
    for frame, box, person in zip(frames, boxes_in_crop, found):
        picture = Picture(name=paths[frame].stem, group=MOTION, clip=clip, shot=str(shot),
                          frame=frame, path=relative(paths[frame]), scale=1.0,
                          joints=sure_joints(person, SURE_ENOUGH_TO_DESCRIBE).tolist())
        in_crop = [dict(other, xy=np.array(other["xy"]) - crops[frame][:2])
                   for other in people_in[frame]]
        pictures.append(with_motion_miss(picture, in_crop, box, person))
    return pictures


def with_motion_miss(picture: Picture, people: list[dict[str, Any]], box: PixelBox,
                     vitpose_person: dict[str, Any]) -> Picture:
    """The miss against ViTPose. people: the fine-tuned model's finds in the same picture."""
    overlaps = [scoring.iou(box_round(person["xy"]), box) for person in people]
    # The same rule as `scoring.pick`: of those that fit his box, the one the model is surest of.
    fitting = [number for number, overlap in enumerate(overlaps)
               if overlap >= SMALLEST_OVERLAP]
    if not fitting:
        return picture
    best = max(fitting, key=lambda number: people[number]["score"])
    found = {name: people[best]["xy"][JOINT_NUMBER[name]] for name in JOINTS_SCORED}
    sure = sure_joints(vitpose_person, SURE_ENOUGH_TO_SCORE)
    reference = {name: sure[JOINT_NUMBER[name]] for name in JOINTS_SCORED
                 if np.isfinite(sure[JOINT_NUMBER[name]]).all()}
    pixels_per_metre = body_scale(np.array(picture.joints))
    return replace(picture, fine_tuned_miss=miss(found, reference, pixels_per_metre))


def box_round(places: JointPixels) -> PixelBox:
    """The box round the known places."""
    return [*np.nanmin(places, axis=0).tolist(), *np.nanmax(places, axis=0).tolist()]


def with_margin(box: PixelBox) -> PixelBox:
    """The box with MARGIN on every side, whole pixels, inside the frame."""
    left, top, right, bottom = box
    margin = MARGIN * max(right - left, bottom - top)
    width, height = FRAME_SIZE
    return [max(0, int(left - margin)), max(0, int(top - margin)),
            min(width, int(right + margin)), min(height, int(bottom + margin))]


def shifted(box: PixelBox, crop: PixelBox) -> PixelBox:
    """A box of the frame in pixels of a crop of it."""
    return (np.reshape(box, (2, 2)) - crop[:2]).ravel().tolist()


def save_frames(clip: str, frames: list[int], boxes: dict[int, PixelBox]) -> dict[int, Path]:
    """Cut the player out of the video; what is stored already is not cut again."""
    paths = {frame: FRAMES / f"{clip}_{frame:05d}.png" for frame in frames}
    missing = [frame for frame in frames if not paths[frame].is_file()]
    if missing:
        for frame, picture in film_shots.film(clip).grab(missing).items():
            left, top, right, bottom = with_margin(boxes[frame])
            cv2.imwrite(str(paths[frame]), picture[top:bottom, left:right])
    return paths


# ---- ViTPose
def vitpose_answers() -> dict[str, Any]:
    """{picture path: the person ViTPose found}, as stored so far."""
    return load(VITPOSE_FILE) if VITPOSE_FILE.is_file() else {}


def ask_vitpose(paths: list[Path], boxes: list[PixelBox]) -> list[dict[str, Any]]:
    """The surest person for each picture, asked of the local service if not stored yet."""
    answers = vitpose_answers()
    missing = [(path, box) for path, box in zip(paths, boxes) if relative(path) not in answers]
    for start in range(0, len(missing), PICTURES_PER_REQUEST):
        batch = missing[start:start + PICTURES_PER_REQUEST]
        for (path, _), item in zip(batch, request_vitpose(batch), strict=True):
            answers[relative(path)] = item["people"][0]
        VITPOSE_FILE.write_text(json.dumps(answers))
    return [answers[relative(path)] for path in paths]


def request_vitpose(batch: list[tuple[Path, PixelBox]]) -> list[dict[str, Any]]:
    """One request with several pictures; the service's answer for each."""
    items = [{"image": base64.b64encode(path.read_bytes()).decode(), "box": box}
             for path, box in batch]
    request = urllib.request.Request(VITPOSE_URL, json.dumps({"items": items}).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())["items"]


def sure_joints(person: dict[str, Any], sureness: float) -> JointPixels:
    """ViTPose's joints, NaN where it is less sure than this."""
    is_sure = np.array(person["conf"]) >= sureness
    return np.where(is_sure[:, None], np.array(person["xy"]) + 0.5, np.nan)


# ---- the solved viewing angle
@cache
def solved_view_of_frame(clip: str) -> dict[int, tuple[Direction, float]]:
    """{video frame: (direction to the camera, pixels a metre)} for one clip of the stored run."""
    return {
        frame: (solved_views.solved_view(sighting),
                solved_views.solved_pixels_per_metre(sighting))
        for (_, frame), sighting in solved_views.sightings_of_clip(clip).items()
    }


def with_solved_view(picture: Picture) -> Picture:
    """The picture with its solved viewing angle, if the stored run has one for the frame."""
    solved = solved_view_of_frame(picture.clip).get(picture.frame)
    if solved is None or not np.isfinite(solved[0]).all():
        return picture
    direction, pixels_per_metre = solved
    return replace(picture, solved_view=direction.tolist(),
                   solved_pixels_per_metre=pixels_per_metre)


if __name__ == "__main__":
    main()
