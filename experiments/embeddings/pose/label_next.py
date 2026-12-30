"""The crops that are worth labelling next, if distance from the training set is the guide.

From the project root, after build_pictures.py, with the ViTPose service running:
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/pose/label_next.py

Looks at the kicker in frames of the seven clips that are neither trained on nor held out: the
motion frames, and the contact frame of every kick shot. Writes:
    label_next.json         the 30 choices: clip, shot, frame, distance
    out/label_next.jpg      the same as pictures (footage, not in git)
"""
import json
from collections import Counter

import cv2
import numpy as np

import build_pictures
from build_pictures import HERE, MOTION, OUT, SURE_ENOUGH_TO_DESCRIBE, TRAINING, Picture
from descriptors import Distances, can_be_described
from embeddings import COMBINED_MIRROR, joint_distances
from measure import sheet_of
from solved_views import RUN

CHOICES = 30
CONTACT = "contact frames"      # the group of the pictures that are added here
HELD_OUT_CLIP = "yamal"         # the only kick no training has seen


def main() -> None:
    """Gather the candidates, choose, and write the list and the sheet."""
    stored = build_pictures.load_pictures()
    training = [picture for picture in stored if picture.group == TRAINING]
    others = [picture for picture in stored if picture.group not in (TRAINING, MOTION)]
    motion = [picture for picture in stored if picture.group == MOTION]
    candidates = [picture for picture in motion + contact_pictures()
                  if not is_near(picture, training + others)]
    pictures = training + candidates
    table = joint_distances(pictures)[COMBINED_MIRROR]
    chosen, far = farthest_first(table, len(training))
    choices = [pictures[number] for number in chosen]
    write_list(choices, far)
    cv2.imwrite(str(OUT / "label_next.jpg"), sheet_of(choices))
    print("candidates", Counter(picture.clip for picture in candidates))
    print("chosen", Counter(picture.clip for picture in choices))


def is_near(picture: Picture, used: list[Picture]) -> bool:
    """Whether the frame, or one next to it, is trained on or held out for scoring."""
    used_frames = {(other.clip, other.frame) for other in used}
    return build_pictures.is_near_training(picture, used_frames)


def contact_pictures() -> list[Picture]:
    """The kicker at the contact frame of every kick shot, with or without a solved camera."""
    return [picture for clip in build_pictures.clips.NAME
            for trace_path in sorted((RUN / clip).glob("trace_*.json"))
            for picture in contact_picture(clip, trace_path.stem.removeprefix("trace_"))]


def contact_picture(clip: str, shot: str) -> list[Picture]:
    """The picture of one shot; empty if no contact was found or his body cannot be made out."""
    trace = build_pictures.load(RUN / clip / f"trace_{shot}.json")
    if trace["centre"] is None or not trace["box"]:
        return []
    frame, box = trace["centre"], trace["box"][0]
    path = build_pictures.save_frames(clip, [frame], {frame: box})[frame]
    box_in_crop = build_pictures.shifted(box, build_pictures.with_margin(box))
    person = build_pictures.ask_vitpose([path], [box_in_crop])[0]
    joints = build_pictures.sure_joints(person, SURE_ENOUGH_TO_DESCRIBE)
    if not can_be_described(joints):
        return []
    return [Picture(name=f"contact_{clip}_{frame}", group=CONTACT, clip=clip, shot=shot,
                    frame=frame, path=build_pictures.relative(path), scale=1.0,
                    joints=joints.tolist())]


def farthest_first(table: Distances, training_count: int) -> tuple[list[int], list[float]]:
    """The positions of the CHOICES pictures to label, and how far each was when it was chosen.

    table: distances between all pictures, the training pictures first. Each choice counts as
    covered from then on, so a near copy of it is no longer far from anything.
    """
    to_nearest = np.nanmin(table[:, :training_count], axis=1)
    to_nearest[:training_count] = 0     # the training pictures themselves are not candidates
    chosen, far = [], []
    for _ in range(CHOICES):
        farthest = int(np.argmax(to_nearest))
        chosen.append(farthest)
        far.append(float(to_nearest[farthest]))
        to_nearest = np.fmin(to_nearest, table[:, farthest])
        to_nearest[farthest] = 0
    return chosen, far


def write_list(choices: list[Picture], far: list[float]) -> None:
    """label_next.json, in the order of the sheet: left to right, then down."""
    rows = [
        dict(clip=picture.clip, shot=int(picture.shot), frame=picture.frame,
             distance=round(distance, 2),
             # Training on this kick would end the only test on a kick no training has seen.
             ends_the_unseen_test=picture.clip == HELD_OUT_CLIP)
        for picture, distance in zip(choices, far)
    ]
    (HERE / "label_next.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
