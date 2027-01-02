"""Choose the new pictures, label them, and write the two data sets that are uploaded.

    $PYTHON build_sets.py existing       # trainings 1 and 2: training c's pictures with toes, nothing new
    $PYTHON build_sets.py new b   # training 3; after follow.py, contact_window.py and consensus.py

Training 3 takes every usable picture within 0.25 s of contact, and from the rest of each shot the
pictures that differ most in pose and view. Its feet are the cameras' consensus where there is one.

Writes work/sets/<name>/<split>/ (pictures and COCO labels), work/chosen.json (every
picture with its clip), work/counts.json (per clip) and work/look_<split>.jpg (labels drawn).

Nothing here looks at a scoring picture: the choice is made from training pictures alone.
"""
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

import places
from places import DATA, TRAINING_C, WORK, Clip
from build_pictures import BODY_HEIGHT, CLIP_OF_LABEL, TRAINING, Picture
from descriptors import Distances, body_scale
from embeddings import COMBINED_MIRROR, joint_distances
import held_out  # noqa: E402  (experiments/embeddings/training)
from contact_window import SECONDS_ROUND_CONTACT, contact_frames
from follow import RUN_WIDTH, Film
from slots import ALL_POINTS, COCO_JOINTS, SLOTS, fit_into_slots
from solved_views import Sighting, body_array, body_in_picture
from toe_rule import LONGEST_FOOT, SURE_TOE, trusted_toes
from trust import Evidence, JointMask, names_that_hold, trusted_joints

SMALLEST_HEIGHT = 60            # pixels of the video; the project's limit for a labeled player
NEVER_CLOSER = 0.1              # seconds between two pictures of one shot, whatever the pose
SAME_MOMENT = 0.5               # seconds; within it a picture must also show another pose
# In middle distances between two training pictures (pose and view together, mirror image equal).
SAME_POSE = 0.25                # nearer than this within SAME_MOMENT: a near-duplicate
TOO_LIKE_TRAINING = 0.12        # a validation picture nearer than this to a training picture is dropped
# Away from contact; near contact every usable picture is taken.
MOST_PER_CLIP = 20              # so that no clip takes over
MOST_PER_KIT = 30               # over all clips that kit_groups.py found to show the same kit
SPREAD_PICTURES = 150
LEGS_EXCHANGED = 0.10           # share of his height; if the cameras move both ankles by more, the picture goes
# The clips whose shot with the fewest usable pictures is kept whole for validation.
CLIPS_GIVING_A_VALIDATION_SHOT = ["salah", "ipswich_chelsea_2", "private_1"]
FEWEST_FOR_VALIDATION = 5       # a shot with fewer usable pictures says nothing
MOST_FOR_VALIDATION = 12

# c used 98: no two projects get the same bytes, so that none can share labels. b3: training 3.
JPEG_QUALITY = {"a": 96, "b": 95, "b3": 94}
VISIBLE = 2
# A person's word about a toe on the labeling page, and whether the toe stays a label.
PLACED_BY_A_PERSON = {("seen", "confirmed"): True, ("seen", "moved"): True}


@dataclass(frozen=True)
class Labeled:
    """One picture with its labels, in pixels of the picture."""
    name: str
    clip: str
    shot: str
    frame: int
    seconds: float              # into the video
    path: Path
    scale: float                # picture pixels per video pixel
    box: list[float]            # left, top, right, bottom
    video_box: list[float]      # the same in the whole video frame; empty for training c's pictures
    points: NDArray[np.float64]     # 19 x 3 in the order of slots.ALL_POINTS
    near_contact: bool = False


def existing() -> None:
    """Training c's own pictures and split in both encodings; the same labels, only the toes' slots differ."""
    for attempt in SLOTS:
        for split in ("train", "valid", "test"):
            pictures = pictures_of_c(split)
            write_set(WORK / "sets" / attempt / split, pictures, attempt)
            print(attempt, split, len(pictures), "pictures,", toes_in(pictures), "toes")


def main(attempt: str) -> None:
    """Build training 3's set in this encoding and say what was kept."""
    agreed = places.read(WORK / "consensus.json")
    old = {split: pictures_of_c(split) for split in ("train", "valid", "test")}
    old["train"] = [with_agreed_toes(picture, agreed) for picture in old["train"]]
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    trusted = [picture for name in [*places.training_clips(), *places.OLD_CLIPS]
               for picture in usable_pictures(name, agreed.get(name, {}), counts[name])]
    held_shots = validation_shots(trusted)
    open_to_training = [picture for picture in trusted if picture.shot not in held_shots]
    window = [picture for picture in open_to_training if picture.near_contact]
    pool = without_near_duplicates([picture for picture in open_to_training if not picture.near_contact], counts)
    places.write(WORK / "pool.json", [dict(name=picture.name, clip=picture.clip, shot=picture.shot,
                                           frame=picture.frame, video_box=picture.video_box) for picture in pool])
    spread = choose(old["train"] + window, pool)
    training = old["train"] + window + spread
    checks = new_validation([picture for picture in trusted if picture.shot in held_shots], training, counts)
    for reason, pictures in (("taken near contact", window), ("taken for their pose", spread)):
        for picture in pictures:
            counts[picture.clip][reason] += 1
    sets = {"train": training, "valid": old["valid"] + checks, "test": old["test"]}
    for split, pictures in sets.items():
        write_set(WORK / "sets" / f"{attempt}3" / split, pictures, attempt)
    places.write(WORK / "counts.json", counts)
    places.write(WORK / "chosen.json", [
        dict(name=picture.name, split=split, clip=picture.clip, shot=picture.shot, frame=picture.frame,
             toes=int((picture.points[17:, 2] > 0).sum())) for split, pictures in sets.items() for picture in pictures])
    cv2.imwrite(str(WORK / "look_window.jpg"), contact_sheet(window[::4]))
    cv2.imwrite(str(WORK / "look_spread.jpg"), contact_sheet(spread[::2]))
    cv2.imwrite(str(WORK / "look_valid.jpg"), contact_sheet(checks))
    for clip, row in counts.items():
        print(clip, dict(row))
    for split, pictures in sets.items():
        print(split, len(pictures), "pictures,", toes_in(pictures), "toes,", dict(Counter(picture.clip for picture in pictures)))


def toes_in(pictures: list[Labeled]) -> int:
    """How many toes have a label."""
    return sum(int((picture.points[17:, 2] > 0).sum()) for picture in pictures)


# ---- training c's pictures, with their toes
def pictures_of_c(split: str) -> list[Labeled]:
    """c's own pictures and joints, unchanged, and the toes that were stored for them."""
    folder = TRAINING_C / "data" / split
    stored = places.read(folder / "_annotations.coco.json")
    assert stored["categories"][0]["keypoints"] == COCO_JOINTS
    label_of = {label["image_id"]: label for label in stored["annotations"]}
    toes_of = toes_of_c()
    pictures = []
    for image in stored["images"]:
        label, about = label_of[image["id"]], image["extra"]
        assert about["clip"] != "yamal"
        left, top, width, height = label["bbox"]
        name = Path(image["file_name"]).stem
        points = np.vstack([np.reshape(label["keypoints"], (17, 3)), toes_of[name.removeprefix("copy_")]])
        points[17:, 2] *= points[15:17, 2] > 0      # no toe without its ankle
        pictures.append(Labeled(
            name=name, clip=about["clip"], shot=about["shot"], frame=about["frame"], seconds=np.nan,
            path=folder / image["file_name"], scale=1.0, box=[left, top, left + width, top + height],
            video_box=[], points=points))
    return pictures


def with_agreed_toes(picture: Labeled, agreed: dict[str, Any]) -> Labeled:
    """One of c's pictures, its toes from the cameras where they had a word and no person had."""
    clip = next((name for name, (_, short) in places.OLD_CLIPS.items() if short == picture.clip), None)
    word = next((frames[str(picture.frame)] for frames in agreed.get(clip, {}).values() if str(picture.frame) in frames), {})
    row = next(row for row in places.read(DATA / "training/labels/pictures.json")["pictures"] if row["id"] == picture.name)
    points = picture.points.copy()
    for number, joint in enumerate(ALL_POINTS[17:], start=17):
        if joint in word and points[number - 2, 2] and word_of_a_person(picture.name, joint.replace("toe", "big_toe")) is None:
            points[number] = [0, 0, 0] if word[joint] is None else [
                *((np.array(word[joint][:2]) - row["crop"][:2]) * row["scale"]), VISIBLE]
    return replace(picture, points=points)


def toes_of_c() -> dict[str, NDArray[np.float64]]:
    """{picture: 2 x 3}. A toe a person placed stands; the others must be sure and near the ankle."""
    stored = places.read(TRAINING_C / "export/train/_annotations.coco.json")
    names = stored["categories"][0]["keypoints"]
    file_of = {image["id"]: Path(image["file_name"]).stem for image in stored["images"]}
    proposed = {row["id"]: row for row in places.read(DATA / "training/labels/proposals.json")["pictures"]}
    toes = {}
    for label in stored["annotations"]:
        name = file_of[label["image_id"]]
        points = np.reshape(label["keypoints"], (-1, 3)).astype(float)
        row = proposed[name]
        rows = []
        for side in ("left", "right"):
            toe, ankle = points[names.index(f"{side}_big_toe")], points[names.index(f"{side}_ankle")]
            word = word_of_a_person(name, f"{side}_big_toe")
            sure = row["joints"].get(f"{side}_big_toe", {}).get("conf", 0) >= SURE_TOE
            near = np.linalg.norm(toe[:2] - ankle[:2]) <= LONGEST_FOOT * row["tall"]
            is_label = toe[2] > 0 and (sure and near if word is None else word)
            rows.append([*toe[:2], VISIBLE] if is_label else [0, 0, 0])
        toes[name] = np.array(rows, float)
    return toes


def word_of_a_person(name: str, joint: str) -> bool | None:
    """True: placed or confirmed by a person; False: marked as not seen; None: not looked at."""
    path = DATA / "training/labels/corrections" / f"{name}.json"
    correction = places.read(path) if path.is_file() else {}
    if correction.get("status") != "done" or joint not in correction["joints"]:
        return None
    stored = correction["joints"][joint]
    return PLACED_BY_A_PERSON.get((stored["state"], stored["by"]), False)


# ---- the new pictures
def usable_pictures(name: str, agreed: dict[str, Any], count: Counter[str]) -> list[Labeled]:
    """Every look at the kicker of this clip whose labels pass, cut out and labeled."""
    followed = places.read(WORK / "followed" / f"{name}.json")
    sightings = solved_sightings(name)
    contacts = contact_frames(name)
    film = Film(Clip(places.video_of(name), ""))
    usable = []
    for shot, stored in sorted(followed["shots"].items(), key=lambda item: int(item[0])):
        looks = {int(frame): look for frame, look in stored.items()}
        if not looks:
            continue
        holds = names_that_hold({frame: np.array(look["xy"]) for frame, look in looks.items()})
        frames_allowed = [frame for frame in sorted(looks) if may_be_used(name, frame)]
        for start in range(0, len(frames_allowed), 60):
            frames = frames_allowed[start:start + 60]
            film.load(frames)
            for frame in frames:
                is_near = abs(frame - contacts.get(shot, -10**6)) <= SECONDS_ROUND_CONTACT * followed["fps"]
                count["candidates near contact" if is_near else "candidates elsewhere"] += 1
                before, after = looks.get(frame - followed["step"]), looks.get(frame + followed["step"])
                picture = labeled(name, int(shot), frame, followed, looks[frame], before, after, holds[frame],
                                  sightings.get((int(shot), frame)), film.kept[frame], agreed.get(shot, {}).get(str(frame), {}))
                if picture is None:
                    count["rejected near contact" if is_near else "rejected elsewhere"] += 1
                else:
                    usable.append(replace(picture, near_contact=is_near))
    return usable


def may_be_used(name: str, frame: int) -> bool:
    """Training c's clips hold scoring pictures, and c's own: frames near either are left out."""
    if name not in places.OLD_CLIPS:
        return True
    if name == "pulisic":       # most of the scoring pictures are from this clip
        return False
    short = places.OLD_CLIPS[name][1]
    shot = next((row["id"] for row in places.read(DATA / "training/labels/shots.json")["shots"]
                 if row["clip"] == short and row["range"][0] <= frame <= row["range"][1]), None)
    return shot is not None and held_out.why_not(short, shot, frame) is None


def solved_sightings(name: str) -> dict[tuple[int, int], Sighting]:
    """The 3D body and camera at each frame where the stored run solved them."""
    motion = places.solved_motion(name)
    return {(view["shot"], frame): Sighting(body_array(body), np.array(camera))
            for view in (motion["views"] if motion else []) if view.get("frames") and view.get("cameras")
            for frame, body, camera in zip(view["frames"], motion["joints"], view["cameras"])
            if camera is not None and frame is not None}


def labeled(clip: str, shot: int, frame: int, followed: dict[str, Any], look: dict[str, Any],
            before: dict[str, Any] | None, after: dict[str, Any] | None, holds: JointMask,
            sighting: Sighting | None, whole: NDArray[np.uint8], agreed: dict[str, Any]) -> Labeled | None:
    """One picture with the labels that pass; None if he is too small or too little of him passes.

    agreed: what the cameras say about his feet. It replaces the teacher's point, or takes it away.
    """
    joints, toes = middle_of_pixels(look["xy"]), middle_of_pixels(look["toes"])
    height = body_scale(joints) * BODY_HEIGHT
    if not height >= SMALLEST_HEIGHT:
        return None
    film = (0.0, 0.0, *map(float, followed["size"]))
    evidence = Evidence(
        joints=joints, confidence=np.array(look["conf"]), body_height=height, film=film,
        projected_body=(None if sighting is None
                        else body_in_picture(sighting) * followed["size"][0] / RUN_WIDTH),
        before=before and middle_of_pixels(before["xy"]), after=after and middle_of_pixels(after["xy"]),
        names_hold=holds, refused_by_eye=np.zeros(17, bool))
    passes = trusted_joints(evidence)
    if passes is None:
        return None
    toes_pass = trusted_toes(
        toes, np.array(look["toe_conf"]), joints[15:], passes[15:], before and middle_of_pixels(before["toes"]),
        after and middle_of_pixels(after["toes"]), height, film)
    feet, feet_pass = np.vstack([joints[15:], toes]), np.concatenate([passes[15:], toes_pass])
    moved = []
    for number, joint in enumerate(ALL_POINTS[15:]):
        if joint not in agreed:
            continue
        feet_pass[number] = agreed[joint] is not None
        if agreed[joint] is not None:
            if joint.endswith("ankle"):
                moved.append(np.linalg.norm(feet[number] - agreed[joint][:2]) / height)
            feet[number] = agreed[joint][:2]
    if len(moved) == 2 and min(moved) > LEGS_EXCHANGED:
        return None             # his knees are then the wrong way round too
    feet_pass &= inside(feet, whole)
    feet_pass[2:] &= feet_pass[:2]      # no toe without its ankle
    crop, cut = labeling_code().cut_out(whole, look["box"])
    scale = cut.shape[1] / (crop[2] - crop[0])
    name = f"{clip}_{shot}_{frame:05d}"
    path = WORK / "pictures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cut)
    places_in_cut = (np.vstack([joints[:15], feet]) - crop[:2]) * scale
    is_label = np.concatenate([passes[:15], feet_pass])
    corners = (np.reshape(look["box"], (2, 2)) - crop[:2]) * scale
    low, high = np.maximum(corners[0], 0), np.minimum(corners[1], [cut.shape[1], cut.shape[0]])
    return Labeled(name=name, clip=clip, shot=f"{clip}_{shot}", frame=frame, seconds=frame / followed["fps"],
                   path=path, scale=scale, box=[*low.tolist(), *high.tolist()], video_box=look["box"],
                   points=np.column_stack([np.where(is_label[:, None], places_in_cut, 0),
                                           np.where(is_label, VISIBLE, 0)]))


def inside(points: NDArray[np.float64], whole: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Which points lie in the video frame."""
    with np.errstate(invalid="ignore"):
        return ((points >= 0) & (points < [whole.shape[1], whole.shape[0]])).all(axis=1)


def middle_of_pixels(stored: Any) -> NDArray[np.float64]:
    """The teacher counts from the middle of a pixel, labels from its edge. None becomes NaN."""
    return np.array(stored, float) + 0.5


_LABELING: list[ModuleType] = []


def labeling_code() -> ModuleType:
    """training/labels/select.py, loaded by path: its name would hide Python's own `select`."""
    if not _LABELING:
        spec = importlib.util.spec_from_file_location("labels_select", DATA / "training/labels/select.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _LABELING.append(module)
    return _LABELING[0]


# ---- which of them to take
def described(picture: Labeled, group: str) -> Picture:
    """The picture for the pose and view embedding; a joint without a label is unknown."""
    joints = np.where(picture.points[:17, 2:] > 0, picture.points[:17, :2], np.nan)
    return Picture(name=picture.name, group=group, clip=CLIP_OF_LABEL.get(picture.clip, picture.clip),
                   shot=picture.shot, frame=picture.frame, path="", scale=picture.scale, joints=joints.tolist())


def distances_between(training: list[Labeled], others: list[Labeled]) -> Distances:
    """Pose and view distances among all of them, the training pictures first."""
    rows = [described(picture, TRAINING) for picture in training] + [described(picture, "new") for picture in others]
    return joint_distances(rows)[COMBINED_MIRROR]


def without_near_duplicates(pool: list[Labeled], counts: dict[str, Counter[str]]) -> list[Labeled]:
    """In the order of the film: a picture stays if time or pose sets it apart from those kept."""
    distances = distances_between(pool, [])
    kept: list[int] = []
    for number, picture in enumerate(pool):
        same_shot = [other for other in kept if pool[other].shot == picture.shot]
        if any(is_near_duplicate(picture.seconds - pool[other].seconds, distances[number, other])
               for other in same_shot):
            counts[picture.clip]["dropped as near-duplicates"] += 1
        else:
            kept.append(number)
    return [pool[number] for number in kept]


def is_near_duplicate(gap: float, distance: float) -> bool:
    """Two pictures of one shot: too close in time, or close in time with the same pose."""
    return abs(gap) < NEVER_CLOSER or (abs(gap) < SAME_MOMENT and distance < SAME_POSE)


def choose(training: list[Labeled], pool: list[Labeled]) -> list[Labeled]:
    """The farthest from all that is in, again and again, within the limits per clip and per kit."""
    path = WORK / "kit_groups.json"
    kit_of = places.read(path) if path.is_file() else {}    # before kit_groups.py ran: each clip its own
    table = distances_between(training, pool)[len(training):]
    numbers = farthest_first(table[:, :len(training)], table[:, len(training):],
                             [[picture.clip for picture in pool],
                              ["kit " + kit_of.get(picture.clip, picture.clip) for picture in pool]],
                             SPREAD_PICTURES, [MOST_PER_CLIP, MOST_PER_KIT])
    return [pool[number] for number in numbers]


def farthest_first(to_training: Distances, among_pool: Distances, groupings: list[list[str]], wanted: int,
                   limits: list[int]) -> list[int]:
    """Positions in the pool in the order of choice; each choice counts as covered from then on.

    groupings: for each limit, the group every picture belongs to; no group gives more than its limit.
    """
    to_nearest = np.nanmin(to_training, axis=1)
    taken: list[int] = []
    taken_of: Counter[str] = Counter()
    while len(taken) < wanted:
        is_open = np.array([all(taken_of[groups[number]] < limit for groups, limit in zip(groupings, limits))
                            for number in range(len(to_nearest))])
        is_open[taken] = False
        if not is_open.any():
            break
        farthest = int(np.argmax(np.where(is_open, to_nearest, -1)))
        taken.append(farthest)
        taken_of.update(groups[farthest] for groups in groupings)
        to_nearest = np.fmin(to_nearest, among_pool[:, farthest])
    return taken


# ---- validation by whole shot
def validation_shots(trusted: list[Labeled]) -> set[str]:
    """One whole shot of each listed clip: the smallest that still says something."""
    held = set()
    for clip in CLIPS_GIVING_A_VALIDATION_SHOT:
        sizes = Counter(picture.shot for picture in trusted if picture.clip == clip)
        enough = [(size, shot) for shot, size in sizes.items() if size >= FEWEST_FOR_VALIDATION]
        if len(enough) >= 2:
            held.add(min(enough)[1])
    return held


def new_validation(held: list[Labeled], training: list[Labeled],
                   counts: dict[str, Counter[str]]) -> list[Labeled]:
    """Pictures of the held shots that are no near copies of each other or of a training pose."""
    thinned = without_near_duplicates(held, counts)
    to_training = np.nanmin(distances_between(training, thinned)[len(training):, :len(training)], axis=1)
    kept = []
    for picture, distance in zip(thinned, to_training, strict=True):
        if distance < TOO_LIKE_TRAINING:
            counts[picture.clip]["validation, too like training"] += 1
        else:
            kept.append(picture)
    by_shot = defaultdict(list)
    for picture in kept:
        by_shot[picture.shot].append(picture)
    spread = [members[number] for members in by_shot.values()
              for number in np.unique(np.linspace(0, len(members) - 1, MOST_FOR_VALIDATION).round().astype(int))]
    for picture in spread:
        counts[picture.clip]["chosen for validation"] += 1
    return spread


# ---- the files
def refuse_held_out(pictures: list[Labeled], scoring_frames: Collection[tuple[str, int]]) -> None:
    """Stop if a picture is from a clip or view kept for scoring, or is itself a scoring picture.

    The choice above leaves them out already; this looks at what is about to be written.
    scoring_frames: (the label files' short clip name, frame of its video).
    """
    for picture in pictures:
        short = places.OLD_CLIPS[picture.clip][1] if picture.clip in places.OLD_CLIPS else picture.clip
        if (short in {held_out.UNSEEN_CLIP, *places.HELD_OUT_CLIPS} or picture.shot in held_out.NEVER_USED_SHOTS
                or (short, picture.frame) in scoring_frames):
            raise SystemExit(f"STOP: {picture.name} is kept for scoring")


def write_set(folder: Path, pictures: list[Labeled], attempt: str) -> None:
    """The pictures, encoded anew, and their labels in this attempt's slots; folder is sets/<set>/<split>."""
    # Training c's own two test pictures are on the list of scoring pictures; they stay in the test split.
    refuse_held_out(pictures, set() if folder.name == "test" else held_out.held_out_frames().keys())
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.iterdir():      # an earlier build by this script
        stale.unlink()
    categories = places.read(TRAINING_C / "data/train/_annotations.coco.json")["categories"]
    images, annotations = [], []
    for number, picture in enumerate(pictures):
        cut = cv2.imread(str(picture.path))
        file_name = f"{picture.name}.jpg"
        cv2.imwrite(str(folder / file_name), cut, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY[folder.parent.name]])
        images.append(dict(id=number, file_name=file_name, width=cut.shape[1], height=cut.shape[0]))
        rows = fit_into_slots(picture.points, attempt)
        left, top, right, bottom = picture.box
        box = np.round([left, top, right - left, bottom - top], 1).tolist()
        keypoints = [value for column, row, flag in rows.round(1).tolist() for value in (column, row, int(flag))]
        annotations.append(dict(id=number, image_id=number, category_id=1, bbox=box, area=round(box[2] * box[3], 1),
                                iscrowd=0, keypoints=keypoints, num_keypoints=int((rows[:, 2] > 0).sum())))
    (folder / "_annotations.coco.json").write_text(
        json.dumps(dict(images=images, annotations=annotations, categories=categories)))


LIMBS = [("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"),
         ("ankle", "toe")]
TILE, COLUMNS = 220, 10         # pixels; pictures in a row
SIDE_COLORS = {"left": (255, 120, 0), "right": (0, 140, 255)}   # blue and orange, as BGR


def contact_sheet(pictures: list[Labeled]) -> NDArray[np.uint8]:
    """Every picture with its labels drawn: his left blue, his right orange, toes as dots."""
    tiles = [drawn(picture) for picture in pictures]
    tiles += [np.zeros((TILE, TILE, 3), np.uint8)] * (-len(tiles) % COLUMNS)
    return np.vstack([np.hstack(tiles[start:start + COLUMNS]) for start in range(0, len(tiles), COLUMNS)])


def drawn(picture: Labeled) -> NDArray[np.uint8]:
    """One tile."""
    cut = cv2.imread(str(picture.path))
    scale = TILE / max(cut.shape[:2])
    small = cv2.resize(cut, None, fx=scale, fy=scale)[:TILE, :TILE]
    tile = np.zeros((TILE, TILE, 3), np.uint8)
    tile[:small.shape[0], :small.shape[1]] = small
    row_of = dict(zip(ALL_POINTS, picture.points * [scale, scale, 1]))
    for side, color in SIDE_COLORS.items():
        for upper, lower in LIMBS:
            start, end = row_of[f"{side}_{upper}"], row_of[f"{side}_{lower}"]
            if start[2] and end[2]:
                cv2.line(tile, tuple(start[:2].astype(int)), tuple(end[:2].astype(int)), color, 1, cv2.LINE_AA)
        if row_of[f"{side}_toe"][2]:
            cv2.circle(tile, tuple(row_of[f"{side}_toe"][:2].astype(int)), 3, color, -1)
    cv2.putText(tile, picture.name, (3, TILE - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return tile


if __name__ == "__main__":
    if sys.argv[1:] == ["existing"]:
        existing()
    elif len(sys.argv) == 3 and sys.argv[1] == "new" and sys.argv[2] in SLOTS:
        main(sys.argv[2])
    else:
        raise SystemExit(__doc__)
