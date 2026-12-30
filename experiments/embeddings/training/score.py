"""Score the two trained models beside training c on every held-out set.

From the project root, with the two model ids that `send.py watch` prints:
    KICK3D_KEYHELPER=http://127.0.0.1:8796 training/exp_unlabelled/.venv/bin/python -B \\
        experiments/embeddings/training/score.py CHOSEN_MODEL_ID RANDOM_MODEL_ID

Asks each model once for every picture (136 calls a model; the answers are kept under out/), and
prints one table a set and a table for ankles. The rules are the project's own: of the players a
model finds, the surest whose box fits the kicker's; a miss is percent of his height.

"c" is the mean over four identical trainings of training c, and "c, lowest to highest" their
range: what one training's luck can do. A difference inside that range says nothing.
"""
import json
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# These are scripts in other folders, not an installed package.
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "training/pose_finetunes/v3"), str(HERE.parent / "pose")]
import evaluate as asking  # noqa: E402  (the project's hosted calls and its choice of player)
from descriptors import JOINT_NAMES, other_side  # noqa: E402

from trust import EXCHANGED_FITS_BETTER  # noqa: E402

ANSWERS = HERE / "out/answers"
BASE_RUNS = ["c", "c2", "c3", "c4"]     # four trainings on the same version, same settings
CHOSEN = "chosen"
RANDOM = "random"

JOINTS_SCORED = JOINT_NAMES[5:]         # shoulders to ankles
ANKLES = ["left_ankle", "right_ankle"]
SURE_ENOUGH_TO_SCORE = 0.5              # of ViTPose, where it is the reference; the project's limit
CLEARLY_SEEN = 2                        # the mark files' word for a joint that is not hidden
BIG_MISS = 10                           # percent of his height

# Neighbouring frames are near copies, so whole stretches of film are drawn again.
STRETCH = 10                            # frames
RESAMPLES = 2000
INTERVAL = (5, 95)                      # percentiles: a 90 % interval
RANDOM_SEED = 0

Places = dict[str, NDArray[np.float64]]     # {joint name: column, row}, pixels of the picture


@dataclass(frozen=True)
class ScoredPicture:
    """A held-out picture and where the kicker's joints are in it."""
    set_name: str
    name: str
    stretch: str                # pictures of one stretch of film are drawn again together
    image: Path
    box: list[float]            # left, top, right, bottom of the kicker
    body_height: float          # pixels
    marks: Places


@dataclass(frozen=True)
class JointMisses:
    """One marked joint and every model's miss on it, percent of his height; NaN: not found."""
    set_name: str
    stretch: str
    joint: str
    miss_of: dict[str, float]   # {run: miss}


def main() -> None:
    """Ask, measure and print."""
    model_of_run = {run: base_model(run) for run in BASE_RUNS}
    model_of_run |= {CHOSEN: sys.argv[1], RANDOM: sys.argv[2]}
    pictures = [*yamal_pictures("ViTPose"), *yamal_pictures("a person's corrections"),
                *front_pictures(), *ronaldo_pictures(), *hand_marked_pictures()]
    asking.asker = cache(asking.asker)      # the platform's library may be loaded only once
    for model in dict.fromkeys(model_of_run.values()):
        ask(model, pictures)
    answers = {run: read_answers(model, pictures) for run, model in model_of_run.items()}
    misses = [row for picture in pictures for row in misses_in(picture, answers)]
    print_table("Shoulders to ankles", misses, JOINTS_SCORED)
    print_table("Ankles", misses, ANKLES)
    print("Toes: no row. Training c and the project it is in have no toe joints.\n")
    print_exchanged(pictures, answers)
    write_rows(model_of_run, misses)


def base_model(run: str) -> str:
    """The id of one of the four identical trainings."""
    record = load(ROOT / f"training/pose_finetunes/v10/epochs_{run}.json")
    return record["parent"]["models"][0]["modelId"]


def load(path: Path) -> Any:
    """Decoded JSON; its shape depends on the file."""
    return json.loads(path.read_text())


# ---- the held-out pictures
def yamal_pictures(judge: str) -> list[ScoredPicture]:
    """The unseen kick: 44 pictures against ViTPose, or the 25 that a person corrected."""
    rows = {row["id"]: row for row in load(ROOT / "training/labels/pictures.json")["pictures"]}
    proposals = {row["id"]: row for row in load(ROOT / "training/labels/proposals.json")["pictures"]}
    corrected = ROOT / "training/labels/corrections_backup_20261224_1235_before_ai_fixes"
    pictures = []
    for name, row in rows.items():
        if row["clip"] != "yamal":
            continue
        joints = proposals[name]["joints"]
        is_mark: Callable[[dict[str, Any]], bool] = is_sure_proposal
        if judge != "ViTPose":
            if not (corrected / f"{name}.json").is_file():
                continue
            joints = load(corrected / f"{name}.json")["joints"]
            is_mark = is_seen_by_person
        marks = {joint: in_crop(joints[joint]["xy"], row["crop"], row["scale"])
                 for joint in JOINTS_SCORED if joint in joints and is_mark(joints[joint])}
        pictures.append(ScoredPicture(
            set_name=f"Unseen clip (Yamal), against {judge}", name=name,
            stretch=stretch_name(row["shot"], row["frame"]),
            image=ROOT / "training/labels/crops" / f"{name}.png",
            box=box_in_crop(row["box"], row["crop"], row["scale"]),
            body_height=proposals[name]["tall"] * row["scale"], marks=marks))
    return pictures


def is_sure_proposal(joint: dict[str, Any]) -> bool:
    """Whether ViTPose was sure enough of its own joint to serve as reference."""
    return joint["conf"] >= SURE_ENOUGH_TO_SCORE


def is_seen_by_person(joint: dict[str, Any]) -> bool:
    """Whether the person left the joint as clearly visible."""
    return joint["state"] == "seen"


def front_pictures() -> list[ScoredPicture]:
    """Pulisic's front view: 31 pictures, labels from a hand-marked 3D body."""
    return coco_pictures("Pulisic, front view", ROOT / "training/pose_finetunes/v1/work/data/front")


def ronaldo_pictures() -> list[ScoredPicture]:
    """Ronaldo's 25 test frames, marked by eye by an AI that saw no model's answer."""
    held_out = set(load(ROOT / "training/pose_finetunes/v1/manifest.json")["ronaldo_test_frames_held_out"])
    pictures = coco_pictures("Test set (Ronaldo)", ROOT / "training/dataset/ronaldo_test/test")
    return [picture for picture in pictures if int(picture.name[-4:]) in held_out]


def coco_pictures(set_name: str, folder: Path) -> list[ScoredPicture]:
    """The pictures of a labelled folder with one player each."""
    stored = load(folder / "_annotations.coco.json")
    names = stored["categories"][0]["keypoints"]
    label_of = {label["image_id"]: label for label in stored["annotations"]}
    pictures = []
    for image in stored["images"]:
        label = label_of[image["id"]]
        left, top, width, height = label["bbox"]
        triples = np.reshape(label["keypoints"], (-1, 3))
        marks = {name: triple[:2] for name, triple in zip(names, triples)
                 if name in JOINTS_SCORED and triple[2] == CLEARLY_SEEN}
        pictures.append(ScoredPicture(
            set_name=set_name, name=Path(image["file_name"]).stem,
            stretch=stretch_name(image["shot"], image["video_frame"]),
            image=folder / image["file_name"], box=[left, top, left + width, top + height],
            body_height=image["player_height_px"], marks=marks))
    return pictures


def hand_marked_pictures() -> list[ScoredPicture]:
    """36 pictures of Pulisic: ankles marked by a person who was shown no proposal."""
    heights = load(ROOT / "handmarks/score/predictions.json")["pictures"]
    pictures = []
    for row in load(ROOT / "handmarks/frames.json")["frames"]:
        name = row["id"]
        marks = load(ROOT / "handmarks/marks" / f"{name}.json")["blind"]["marks"]
        pictures.append(ScoredPicture(
            set_name="Hand-marked (Pulisic), ankles only", name=name,
            stretch=stretch_name(row["view"], row["frame"]),
            image=ROOT / "handmarks/crops" / f"{name}.png",
            box=box_in_crop(row["box"], row["crop"], 1.0), body_height=heights[name]["H_px"],
            marks={joint: in_crop([mark["x"], mark["y"]], row["crop"], 1.0)
                   for joint, mark in marks.items()
                   if joint in ANKLES and mark["status"] == "placed"}))
    return pictures


def in_crop(place: list[float], crop: list[float], scale: float) -> NDArray[np.float64]:
    """Video pixels, counted from a pixel's middle, to crop pixels, counted from the edge."""
    return (np.array(place) - crop[:2] + 0.5) * scale


def box_in_crop(box: list[float], crop: list[float], scale: float) -> list[float]:
    """A box of the video frame in pixels of the crop."""
    return ((np.reshape(box, (2, 2)) - crop[:2]) * scale).ravel().tolist()


def stretch_name(shot: str, frame: int) -> str:
    """Which stretch of film a frame belongs to."""
    return f"{shot} {frame // STRETCH}"


# ---- the models' answers
def answer_path(model: str, picture: ScoredPicture) -> Path:
    """Where a model's answer for a picture is kept."""
    return ANSWERS / model.split("/")[-1] / picture.image.parent.name / f"{picture.name}.json"


def ask(model: str, pictures: list[ScoredPicture]) -> None:
    """Ask the hosted model for every picture that has no stored answer yet."""
    asking.CALLS = HERE / "out/calls.json"      # the borrowed function counts its calls here
    jobs = {answer_path(model, picture): picture.image for picture in pictures}
    asking.run(model.split("/")[-1], model,
               [(as_jpeg(image), path) for path, image in jobs.items()])


def as_jpeg(image: Path) -> bytes:
    """The bytes that earlier scorings sent: a JPEG as it is, others encoded by the same rule."""
    if image.suffix == ".jpg":
        return image.read_bytes()
    return asking.enc(cv2.imread(str(image)))


def read_answers(model: str, pictures: list[ScoredPicture]) -> dict[Path, Places]:
    """{picture file: the joints of the player that fits the kicker's box}; empty: not found."""
    found = {}
    for picture in pictures:
        best = asking.pick(load(answer_path(model, picture)), picture.box)
        found[picture.image] = best[1] if best else {}
    return found


# ---- the misses
def misses_in(picture: ScoredPicture,
              answers: dict[str, dict[Path, Places]]) -> list[JointMisses]:
    """Every marked joint of one picture against every model."""
    return [
        JointMisses(picture.set_name, picture.stretch, joint, {
            run: miss(answers[run][picture.image].get(joint), mark, picture.body_height)
            for run in answers
        })
        for joint, mark in picture.marks.items()
    ]


def miss(place: NDArray[np.float64] | None, mark: NDArray[np.float64],
         body_height: float) -> float:
    """The distance in percent of his height; NaN if the model gave no such joint."""
    if place is None:
        return np.nan
    return float(np.linalg.norm(place - mark) / body_height * 100)


def middle_miss(misses: NDArray[np.float64]) -> float:
    """The median; joints that were not found are left out, as in the project's tables."""
    return float(np.nanmedian(misses))


def share_of_big_misses(misses: NDArray[np.float64]) -> float:
    """Percent of the joints that are missed by more than BIG_MISS; not found counts as big."""
    return float(np.mean(~(misses <= BIG_MISS)) * 100)


# ---- the tables
def print_table(title: str, misses: list[JointMisses], joints: list[str]) -> None:
    """One row a set: the middle miss, then the share of big misses."""
    print(f"## {title}\n")
    print("| Set | joints | measure | c | c, lowest to highest | chosen | random "
          "| chosen minus random (90 %) |")
    print("|---|---|---|---|---|---|---|---|")
    for set_name in dict.fromkeys(row.set_name for row in misses):
        rows = [row for row in misses if row.set_name == set_name and row.joint in joints]
        for measure, label in ((middle_miss, "middle miss, % of height"),
                               (share_of_big_misses, f"over {BIG_MISS} %, % of joints")):
            print_measure(set_name, rows, measure, label)
    print()


def print_measure(set_name: str, rows: list[JointMisses],
                  measure: Callable[[NDArray[np.float64]], float], label: str) -> None:
    """One line of a table."""
    value_of = {run: measure(misses_of(rows, run)) for run in rows[0].miss_of}
    base = [value_of[run] for run in BASE_RUNS]
    low, high = difference_interval(rows, measure)
    difference = value_of[CHOSEN] - value_of[RANDOM]
    print(f"| {set_name} | {len(rows)} | {label} | {np.mean(base):.1f} "
          f"| {min(base):.1f} to {max(base):.1f} | {value_of[CHOSEN]:.1f} | {value_of[RANDOM]:.1f} "
          f"| {difference:+.1f} ({low:+.1f} to {high:+.1f}) |")


def misses_of(rows: list[JointMisses], run: str) -> NDArray[np.float64]:
    """One model's misses, in the order of the rows."""
    return np.array([row.miss_of[run] for row in rows])


def difference_interval(rows: list[JointMisses],
                        measure: Callable[[NDArray[np.float64]], float]) -> tuple[float, float]:
    """Chosen minus random when whole stretches of film are drawn again, both on the same draw.

    It covers the choice of pictures to score, not the luck of a training: see "lowest to highest".
    """
    chosen, at_random = misses_of(rows, CHOSEN), misses_of(rows, RANDOM)
    numbers_of_stretch = defaultdict(list)
    for number, row in enumerate(rows):
        numbers_of_stretch[row.stretch].append(number)
    stretches = list(numbers_of_stretch.values())
    generator = np.random.default_rng(RANDOM_SEED)
    differences = []
    for _ in range(RESAMPLES):
        drawn = generator.integers(len(stretches), size=len(stretches))
        numbers = np.concatenate([stretches[number] for number in drawn])
        differences.append(measure(chosen[numbers]) - measure(at_random[numbers]))
    low, high = np.percentile(differences, INTERVAL)
    return float(low), float(high)


def print_exchanged(pictures: list[ScoredPicture], answers: dict[str, dict[Path, Places]]) -> None:
    """How many pictures of each set a model names with left and right the wrong way round."""
    print("## Pictures with left and right exchanged\n")
    print("| Set | pictures | " + " | ".join(answers) + " |")
    print("|" + "---|" * (len(answers) + 2))
    for set_name in dict.fromkeys(picture.set_name for picture in pictures):
        members = [picture for picture in pictures if picture.set_name == set_name]
        counts = [sum(is_exchanged(picture, answers[run][picture.image]) for picture in members)
                  for run in answers]
        print(f"| {set_name} | {len(members)} | " + " | ".join(map(str, counts)) + " |")


def is_exchanged(picture: ScoredPicture, found: Places) -> bool:
    """Whether the marks fit clearly better with the model's left and right renamed."""
    pairs = [joint for joint in picture.marks if joint in found and other_side(joint) in found
             and other_side(joint) in picture.marks]
    as_named = sum(np.linalg.norm(found[joint] - picture.marks[joint]) for joint in pairs)
    renamed = sum(np.linalg.norm(found[other_side(joint)] - picture.marks[joint])
                  for joint in pairs)
    return bool(renamed < EXCHANGED_FITS_BETTER * as_named)


def write_rows(model_of_run: dict[str, str], misses: list[JointMisses]) -> None:
    """Every miss, for a closer look."""
    rows = [dict(set=row.set_name, stretch=row.stretch, joint=row.joint, misses=row.miss_of)
            for row in misses]
    path = HERE / "out/scores.json"
    path.write_text(json.dumps(dict(models=model_of_run, rows=rows), indent=1))


if __name__ == "__main__":
    main()
