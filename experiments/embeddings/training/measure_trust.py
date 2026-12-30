"""Is a label that passes the trust check really better than one that fails? Measured on marks.

From the project root, with the ViTPose service running:
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/training/measure_trust.py

Three sets of marks that owe nothing to the stock model. They are read, never trained on:
    hand        36 Pulisic pictures, ankles marked by a person who was shown no proposal
    front       31 pictures of Pulisic's front view, labels drawn from a hand-marked 3D body
    ronaldo     pictures of Ronaldo marked by eye by an AI, which was shown no proposal
Prints the table of README.md and writes it to trust_check.json.
"""
import json
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

import candidates
from build_pictures import JOINTS_SCORED, coco_rows, keypoints_by_name, load
from candidates import HERE, ROOT, Candidate
from descriptors import JOINT_NUMBER
from trust import Evidence, trusted_joints

CLEARLY_SEEN = 2                # the mark files' own word for a joint that is not hidden
BIG_MISS = 10                   # percent of his height; the project's own limit
# Fixed before the first run: passing labels must have at most half the share of big misses of
# failing ones, and a smaller middle miss. Otherwise the check is not worth trusting.
MOST_BIG_MISSES_KEPT = 0.5

Marks = dict[str, list[float]]  # {joint name: [column, row]}, pixels of the video frame
MarkedPictures = dict[tuple[str, int], Marks]       # {(shot, frame): marks}


@dataclass(frozen=True)
class LabelMiss:
    """One joint of the stock model against its mark."""
    passes: bool
    miss: float                 # percent of his height


def main() -> None:
    """Score passing and failing labels for each set of marks, with and without the veto."""
    marked = {"hand": hand_marks(), "front": front_marks(), "ronaldo": ronaldo_marks()}
    rows = []
    for name, pictures in marked.items():
        found = [(candidate, pictures[candidate.shot, candidate.frame])
                 for candidate in candidates_for(pictures)]
        with_body = [(candidate, marks) for candidate, marks in found
                     if candidate.evidence.projected_body is not None]
        rows.append(table_row(name, "all, no veto", found, without_body))
        if with_body:
            rows.append(table_row(name, "with a 3D body, no veto", with_body, without_body))
            rows.append(table_row(name, "the same, with the veto", with_body, as_it_is))
    (HERE / "trust_check.json").write_text(json.dumps(rows, indent=1) + "\n")
    print_table(rows)


# ---- the marks
def hand_marks() -> MarkedPictures:
    """The person's own marks; only ankles are asked of the model."""
    pictures = {}
    for row in load(ROOT / "handmarks/frames.json")["frames"]:
        marks = load(ROOT / "handmarks/marks" / f"{row['id']}.json")["blind"]["marks"]
        pictures[f"pulisic_{row['view']}", row["frame"]] = {
            joint: [mark["x"], mark["y"]] for joint, mark in marks.items()
            if joint in JOINTS_SCORED and mark["status"] == "placed"
        }
    return pictures


def front_marks() -> MarkedPictures:
    """The front view's labels, moved from the crop back to the video frame."""
    pictures = {}
    for image, annotation, names in coco_rows(ROOT / "training/pose_finetunes/v1/work/data/front"):
        corner = image["crop_box"][:2]
        pictures["pulisic_front", image["video_frame"]] = {
            joint: np.add(place, corner).tolist()
            for joint, place in keypoints_by_name(annotation, names).items()
            if joint in JOINTS_SCORED
        }
    return pictures


def ronaldo_marks() -> MarkedPictures:
    """The clearly seen joints, in the shots through which he was followed."""
    frames = load(ROOT / "training/dataset/ronaldo_test/marks_frame.json")["frames"]
    shots = [name for name, row in candidates.shot_rows().items() if row["clip"] == "ronaldo"]
    return {
        (shot, int(frame)): {joint: [mark["x"], mark["y"]]
                             for joint, mark in row["joints"].items()
                             if joint in JOINTS_SCORED and mark["v"] == CLEARLY_SEEN}
        for frame, row in frames.items() for shot in shots
        if int(frame) in candidates.track_of(shot)
    }


# ---- the model's labels against them
def candidates_for(pictures: MarkedPictures) -> list[Candidate]:
    """The marked pictures in which the kicker was followed, with the model's joints."""
    frames_of_shot: dict[str, list[int]] = {}
    for shot, frame in pictures:
        if frame in candidates.track_of(shot):
            frames_of_shot.setdefault(shot, []).append(frame)
    return [candidate for shot, frames in frames_of_shot.items()
            for candidate in candidates.gather(shot, sorted(frames))]


def as_it_is(evidence: Evidence) -> Evidence:
    """The evidence with its 3D body."""
    return evidence


def without_body(evidence: Evidence) -> Evidence:
    """The same picture judged without the veto."""
    return replace(evidence, projected_body=None)


def table_row(marks_name: str, case: str, found: list[tuple[Candidate, Marks]],
              seen_as: Callable[[Evidence], Evidence]) -> dict[str, object]:
    """One line of the table: passing against failing labels."""
    misses = []
    dropped = 0
    for candidate, marks in found:
        evidence = seen_as(candidate.evidence)
        passes = trusted_joints(evidence)
        dropped += passes is None
        for joint, place in marks.items():
            joint_passes = passes is not None and bool(passes[JOINT_NUMBER[joint]])
            misses.append(LabelMiss(joint_passes, miss_of(candidate, joint, place)))
    passing = summary([label.miss for label in misses if label.passes])
    failing = summary([label.miss for label in misses if not label.passes])
    return dict(marks=marks_name, case=case, pictures=len(found), dropped=dropped,
                passing=passing, failing=failing, is_better=is_clearly_better(passing, failing))


def miss_of(candidate: Candidate, joint: str, place: list[float]) -> float:
    """How far the model's joint is from its mark, percent of his height."""
    left, top, _, _ = candidate.evidence.film
    marked_place = np.array(place) * candidate.scale + (left, top)
    offset = candidate.evidence.joints[JOINT_NUMBER[joint]] - marked_place
    return float(np.linalg.norm(offset) / candidate.evidence.body_height * 100)


def summary(misses: list[float]) -> dict[str, float]:
    """Count, middle miss and number of big misses."""
    if not misses:
        return dict(count=0)
    return dict(count=len(misses), middle=round(float(np.median(misses)), 1),
                big_misses=int(np.sum(np.array(misses) > BIG_MISS)))


def is_clearly_better(passing: dict[str, float], failing: dict[str, float]) -> bool | None:
    """The rule fixed beforehand; None if there is nothing to compare."""
    if not passing["count"] or not failing["count"]:
        return None
    big_share_passing = passing["big_misses"] / passing["count"]
    big_share_failing = failing["big_misses"] / failing["count"]
    return (passing["middle"] < failing["middle"]
            and big_share_passing <= MOST_BIG_MISSES_KEPT * big_share_failing)


def print_table(rows: list[dict[str, object]]) -> None:
    """Markdown, as in README.md."""
    print("| Marks | case | pictures (dropped) | pass: labels, middle miss, over 10 % "
          "| fail: labels, middle miss, over 10 % | clearly better |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        passing, failing = [
            ", ".join(str(value) for value in row[side].values()) for side in ("passing", "failing")
        ]
        print(f"| {row['marks']} | {row['case']} | {row['pictures']} ({row['dropped']}) "
              f"| {passing} | {failing} | {row['is_better']} |")


if __name__ == "__main__":
    main()
