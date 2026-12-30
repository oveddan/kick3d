"""Choose the pictures to add to training c: by pose embedding, and at random as the control.

From the project root, with the ViTPose service running:
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/training/choose_sets.py

Writes:
    sets.json                   counts and the names of both choices
    out/upload/<batch>/train/   pictures and COCO labels, in three batches: those in both sets, and
                                those in one only, so that no picture is sent twice
    out/look_<set>.jpg          40 random added pictures of each set with their labels drawn
Footage stays under out/, which is not in git.
"""
import json
import random
import shutil
from collections import Counter
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

import candidates  # first: it makes the scripts of experiments/embeddings/pose importable
import build_pictures
import held_out
import label_next
from build_pictures import CLIP_OF_LABEL, TRAINING, load
from candidates import HERE, OUT, ROOT, Candidate
from descriptors import JOINT_NAMES, JOINT_NUMBER
from embeddings import COMBINED_MIRROR, joint_distances
from trust import BODY_JOINTS, JointMask, trusted_joints

CHOSEN = "chosen"
RANDOM = "random"
BOTH = "both"                   # the batch of pictures that are in both sets

# A bit over a third of the trusted pool. With 200, half of it, the two sets would share most of
# their pictures and could not differ much.
PICTURES_TO_ADD = 150
RANDOM_SEED = 20261228
# Seconds between two pictures of the pool in one shot. Closer ones are near copies, which would
# handicap the random set for a reason that has nothing to do with the embedding.
SMALLEST_GAP = 0.06

UPLOAD = OUT / "upload"
CLASS_NUMBER = 1                # as in training c's own label file
VISIBLE = 2                     # COCO's flag; an unknown joint is written as 0, 0, 0

# The same film may be shown twice in a clip. Small grey copies of whole video frames are compared.
THUMBNAIL = (32, 18)            # width, height
REPLAY_DISTANCE = 200           # frames; nearer ones are the same shot, and alike by nature
SAME_FILM_DIFFERENCE = 2.0      # mean grey levels of 255; the limit of the earlier training sets

# The contact sheets.
SHEET_PICTURES = 40
SHEET_COLUMNS = 8
TILE = 300                      # pixels
LEFT_COLOUR = (255, 120, 0)     # blue, as BGR
RIGHT_COLOUR = (0, 140, 255)    # orange
LIMBS = [("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"),
         ("knee", "ankle")]


def main() -> None:
    """Build the pool, choose twice from it, and write both choices."""
    pool = trusted_pool()
    chosen = choose_by_embedding(pool)
    at_random = choose_at_random(pool, Counter(candidate.clip for candidate in chosen))
    sets = {CHOSEN: chosen, RANDOM: at_random}
    for candidates_of_set in sets.values():
        assert_nothing_held_out(candidates_of_set)
    write_batches(sets)
    write_summary(pool, sets)
    for name, added in sets.items():
        cv2.imwrite(str(OUT / f"look_{name}.jpg"), contact_sheet(added))


# ---- the pool
def trusted_pool() -> list[Candidate]:
    """Every allowed picture of a kicker whose labels pass the trust check, thinned out."""
    pool = []
    for shot, row in candidates.shot_rows().items():
        frames = [frame for frame in candidates.track_of(shot)
                  if held_out.why_not(row["clip"], shot, frame) is None]
        if frames:
            trusted = [candidate for candidate in candidates.gather(shot, frames)
                       if trusted_joints(candidate.evidence) is not None]
            pool += thinned(trusted, frames_a_second(row["clip"]))
            print(f"{shot}: {len(frames)} asked, {len(trusted)} trusted", flush=True)
    return pool


def frames_a_second(clip: str) -> float:
    """The film's own rate."""
    return load(ROOT / "training/labels/shots.json")["clips"][clip]["fps"]


def thinned(of_one_shot: list[Candidate], rate: float) -> list[Candidate]:
    """The pictures, in the order of the film, with SMALLEST_GAP seconds between them."""
    kept: list[Candidate] = []
    for candidate in of_one_shot:
        if not kept or candidate.frame - kept[-1].frame >= SMALLEST_GAP * rate:
            kept.append(candidate)
    return kept


# ---- the two choices
def choose_by_embedding(pool: list[Candidate]) -> list[Candidate]:
    """The farthest from everything in the set, again and again; each choice then counts as in."""
    training = [picture for picture in build_pictures.load_pictures()
                if picture.group == TRAINING]
    distances = joint_distances(training + [as_described(candidate) for candidate in pool])
    label_next.CHOICES = PICTURES_TO_ADD    # the borrowed function reads its count from here
    numbers, _ = label_next.farthest_first(distances[COMBINED_MIRROR], len(training))
    return [pool[number - len(training)] for number in numbers]


def as_described(candidate: Candidate) -> build_pictures.Picture:
    """The candidate for the embedding: only trusted joints, or an error would look like news."""
    joints = np.where(trusted_joints(candidate.evidence)[:, None], candidate.evidence.joints,
                      np.nan)
    return build_pictures.Picture(
        name=candidate.name, group="pool", clip=CLIP_OF_LABEL.get(candidate.clip, candidate.clip),
        shot=candidate.shot, frame=candidate.frame, path=build_pictures.relative(candidate.path),
        scale=candidate.scale, joints=joints.tolist())


def choose_at_random(pool: list[Candidate], count_of_clip: Counter[str]) -> list[Candidate]:
    """As many of each clip as the other set has, so that only the choice within a clip differs."""
    generator = random.Random(RANDOM_SEED)
    return [candidate for clip, count in sorted(count_of_clip.items())
            for candidate in generator.sample(
                [candidate for candidate in pool if candidate.clip == clip], count)]


# ---- nothing that is scored on may be in
def assert_nothing_held_out(added: list[Candidate]) -> None:
    """Stop if a picture is, or is near, a scoring or training picture: by frame and by content."""
    for candidate in added:
        reason = held_out.why_not(candidate.clip, candidate.shot, candidate.frame)
        assert reason is None, (candidate.name, reason)
        assert trusted_joints(candidate.evidence) is not None, candidate.name
    assert len({candidate.name for candidate in added}) == PICTURES_TO_ADD
    for clip in {candidate.clip for candidate in added}:
        assert_not_replayed(clip, [candidate.frame for candidate in added
                                   if candidate.clip == clip])


def assert_not_replayed(clip: str, added_frames: list[int]) -> None:
    """Stop if an added frame shows the same film as a scoring frame elsewhere in the clip."""
    scored = [frame for scored_clip, frame in held_out.held_out_frames() if scored_clip == clip]
    if not scored:
        return
    film = build_pictures.film_shots.film(CLIP_OF_LABEL.get(clip, clip))
    pictures = film.grab(added_frames + scored, width=THUMBNAIL[0])
    small = {frame: cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(float)
             for frame, picture in pictures.items()}
    for added in added_frames:
        for frame in scored:
            is_elsewhere = abs(added - frame) > REPLAY_DISTANCE
            difference = np.abs(small[added] - small[frame]).mean()
            assert not (is_elsewhere and difference < SAME_FILM_DIFFERENCE), (clip, added, frame)


# ---- the files that are sent
def write_batches(sets: dict[str, list[Candidate]]) -> None:
    """One folder for each batch, with the pictures and their labels."""
    shutil.rmtree(UPLOAD, ignore_errors=True)
    for batch, members in split_into_batches(sets).items():
        folder = UPLOAD / batch / "train"
        folder.mkdir(parents=True)
        for candidate in members:
            shutil.copy(candidate.path, folder)
        (folder / "_annotations.coco.json").write_text(json.dumps(coco_labels(members), indent=1))


def split_into_batches(sets: dict[str, list[Candidate]]) -> dict[str, list[Candidate]]:
    """The pictures in both sets, and those in one only."""
    names = {name: {candidate.name for candidate in added} for name, added in sets.items()}
    shared = names[CHOSEN] & names[RANDOM]
    return {
        BOTH: [candidate for candidate in sets[CHOSEN] if candidate.name in shared],
        CHOSEN: [candidate for candidate in sets[CHOSEN] if candidate.name not in shared],
        RANDOM: [candidate for candidate in sets[RANDOM] if candidate.name not in shared],
    }


def coco_labels(members: list[Candidate]) -> dict[str, Any]:
    """The label file, with training c's own category and joint order."""
    training_labels = load(
        ROOT / "training/pose_finetunes/v10/work/c/data/train/_annotations.coco.json")
    assert training_labels["categories"][0]["keypoints"] == JOINT_NAMES
    images = []
    annotations = []
    for number, candidate in enumerate(members):
        height, width = cv2.imread(str(candidate.path)).shape[:2]
        images.append(dict(id=number, file_name=candidate.path.name, width=width, height=height))
        annotations.append(coco_annotation(candidate, number, width, height))
    return dict(images=images, annotations=annotations, categories=training_labels["categories"])


def coco_annotation(candidate: Candidate, number: int, width: int, height: int) -> dict[str, Any]:
    """The box and joints of one picture; a joint that did not pass is left without a label."""
    passes = trusted_joints(candidate.evidence)
    keypoints = []
    for place, joint_passes in zip(candidate.evidence.joints, passes):
        keypoints += [*np.round(place, 1).tolist(), VISIBLE] if joint_passes else [0, 0, 0]
    left, top = np.maximum(candidate.box[:2], 0)
    right, bottom = np.minimum(candidate.box[2:], [width, height])
    box = np.round([left, top, right - left, bottom - top], 1).tolist()
    return dict(id=number, image_id=number, category_id=CLASS_NUMBER, bbox=box,
                area=round(box[2] * box[3], 1), iscrowd=0, keypoints=keypoints,
                num_keypoints=int(passes.sum()))


# ---- what a person looks at
def write_summary(pool: list[Candidate], sets: dict[str, list[Candidate]]) -> None:
    """sets.json, and the same counts on the screen."""
    groups = {"pool": pool, **sets}
    counts = {name: describe_group(members) for name, members in groups.items()}
    batches = {name: len(members) for name, members in split_into_batches(sets).items()}
    names = {name: sorted(candidate.name for candidate in added) for name, added in sets.items()}
    summary = dict(added=PICTURES_TO_ADD, seed=RANDOM_SEED, counts=counts, batches=batches,
                   pictures=names)
    (HERE / "sets.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(dict(counts=counts, batches=batches), indent=1))


def describe_group(members: list[Candidate]) -> dict[str, Any]:
    """Counts by clip, by shot and with a 3D body, and how many of 12 body joints are labelled."""
    labelled = [int((trusted_joints(member.evidence) & BODY_JOINTS).sum()) for member in members]
    with_body = sum(member.evidence.projected_body is not None for member in members)
    return dict(pictures=len(members), clips=dict(Counter(member.clip for member in members)),
                shots=dict(Counter(member.shot for member in members)),
                with_a_3d_body=with_body,
                body_joints_labelled=round(float(np.mean(labelled)), 2))


def contact_sheet(added: list[Candidate]) -> NDArray[np.uint8]:
    """Some of the pictures, drawn at random, with their labels."""
    shown = random.Random(RANDOM_SEED).sample(added, SHEET_PICTURES)
    tiles = [drawn_tile(candidate) for candidate in shown]
    rows = [np.hstack(tiles[start:start + SHEET_COLUMNS])
            for start in range(0, len(tiles), SHEET_COLUMNS)]
    return np.vstack(rows)


def drawn_tile(candidate: Candidate) -> NDArray[np.uint8]:
    """One picture made TILE pixels high and wide, with trusted joints: left blue, right orange."""
    picture = cv2.imread(str(candidate.path))
    scale = TILE / max(picture.shape[:2])
    small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tile = np.zeros((TILE, TILE, 3), np.uint8)
    tile[:small.shape[0], :small.shape[1]] = small[:TILE, :TILE]
    draw_limbs(tile, candidate.evidence.joints * scale, trusted_joints(candidate.evidence))
    label = f"{candidate.shot} {candidate.frame}"
    cv2.putText(tile, label, (4, TILE - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return tile


def draw_limbs(tile: NDArray[np.uint8], joints: NDArray[np.float64], passes: JointMask) -> None:
    """Draw on the tile the limbs whose two ends are both labels."""
    for side, colour in (("left", LEFT_COLOUR), ("right", RIGHT_COLOUR)):
        for upper, lower in LIMBS:
            ends = [JOINT_NUMBER[f"{side}_{upper}"], JOINT_NUMBER[f"{side}_{lower}"]]
            if passes[ends].all():
                start, end = joints[ends].astype(int).tolist()
                cv2.line(tile, start, end, colour, 2, cv2.LINE_AA)


if __name__ == "__main__":
    main()
