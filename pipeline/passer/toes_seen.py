"""The big toes in the pictures, asked of the local pose service; every answer is kept on disk.

toes.py calls this. Pictures, crops and the rule that ties a toe to an ankle are the live chain's
own (pipeline/live/joints.py, `toes` and `own_toes`); here is only what to ask for, in modest batches, and
the file of answers, so that a run after a change asks only for what is new.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

from shared import np, video
import joints as pose
import sequence
from scene_types import (
    HIPS, SHOULDERS, Box, ColourImage, FrameIndex, JsonDict, PixelPoints, PoseRecord, PosesByShot,
    Shot)

# How many pictures of the video are read at once, and how many crops one request carries. Small,
# as other jobs use the same service and memory.
PICTURES_AT_ONCE = 24
CROPS_AT_ONCE = 32
LONGEST_WAIT = 300  # seconds for one request: the service answers other jobs in between
BOX_PLACES = 1  # decimals of a pixel: a box that differs by less is the same question
ANSWER_PLACES = 3
UPRIGHT = 0  # degrees the crop is turned by before the service looks at it

# (left and right toe in pixels, NaN where there is none; the confidence of each)
OwnToes = tuple[PixelPoints, np.ndarray]
ToesByShot = dict[Shot, dict[FrameIndex, OwnToes]]
Answer = dict[str, np.ndarray]  # "toes" and "ankles" in pixels, "conf": pipeline/live/joints.py, `toes`


class Question(NamedTuple):
    """One man in one picture."""

    shot: Shot
    frame: FrameIndex
    box: tuple[float, ...]  # round him: left, top, right, bottom, in pixels of the full picture
    turn: int | None  # 0: he is upright; None: the service tries both ways up

    @property
    def key(self) -> str:
        """The name of the answer in the file. The shot is left out: a frame is of one shot."""
        return json.dumps([self.frame, self.box, self.turn])


def find_toes(poses_by_man: list[PosesByShot], answers_file: Path) -> list[ToesByShot]:
    """The toes of several men wherever their joints are known, left and right as the joints' are.

    Asks the service for what is not in `answers_file` yet, and adds the answers to it.
    """
    questions = [questions_about(poses) for poses in poses_by_man]
    ask_missing([question for asked in questions for question in asked], answers_file)
    answers = read_answers(answers_file)
    return [
        toes_of_man(poses, asked, answers) for poses, asked in zip(poses_by_man, questions)]


# ---- The questions

def questions_about(poses: PosesByShot) -> list[Question]:
    """One for every picture in which the chain would ask for his toes."""
    return [
        question_about(shot, frame, record)
        for shot, in_shot in poses.items() for frame, record in in_shot.items()
        if has_sure_ankle(record)
    ]


def has_sure_ankle(record: PoseRecord) -> bool:
    """The chain's rule: a toe is only asked for if the pose model is sure enough of an ankle."""
    in_picture = SimpleNamespace(joints={0: record[:2]}, toes={})
    return bool(sequence.needs_toes(in_picture, 0))


def question_about(shot: Shot, frame: FrameIndex, record: PoseRecord) -> Question:
    """The question for one pose. A man who is not upright is looked at both ways up."""
    joints, confidences = record[:2]
    box = sequence.around(joints, confidences)
    # Rows count down from the top of the picture.
    is_upright = joints[SHOULDERS, 1].mean() < joints[HIPS, 1].mean()
    return Question(shot, frame, rounded_box(box), UPRIGHT if is_upright else None)


def rounded_box(box: Box) -> tuple[float, ...]:
    """A box as it is asked for and remembered."""
    return tuple(round(float(edge), BOX_PLACES) for edge in box)


# ---- Asking

def ask_missing(questions: list[Question], answers_file: Path) -> None:
    """Asks what the file has no answer to; each batch is written down as soon as it is there."""
    known = read_answers(answers_file)
    missing = {question.key: question for question in questions if question.key not in known}
    in_order = sorted(missing.values(), key=lambda question: question.frame)
    print("toes: %d crops, %d still to ask" % (len(questions), len(in_order)), file=sys.stderr)
    if not in_order:
        return
    source = video()
    frames = sorted({question.frame for question in in_order})
    for start in range(0, len(frames), PICTURES_AT_ONCE):
        pictures = source.grab(frames[start:start + PICTURES_AT_ONCE])
        here = [question for question in in_order if question.frame in pictures]
        ask_about_pictures(here, pictures, answers_file)


def ask_about_pictures(
        questions: list[Question], pictures: dict[FrameIndex, ColourImage],
        answers_file: Path) -> None:
    """Asks about pictures that have been read, and adds the answers to the file."""
    for start in range(0, len(questions), CROPS_AT_ONCE):
        batch = questions[start:start + CROPS_AT_ONCE]
        looks = [(pictures[asked.frame], np.array(asked.box), asked.turn) for asked in batch]
        found = pose.toes(looks, timeout=LONGEST_WAIT)
        with open(answers_file, "a") as file:
            for asked, answer in zip(batch, found, strict=True):
                file.write(json.dumps(answer_for_file(asked, answer)) + "\n")


def answer_for_file(asked: Question, answer: Answer) -> JsonDict:
    """One line of the file: the question's key, and what the service said."""
    numbers = {
        name: np.round(values, ANSWER_PLACES).tolist() for name, values in answer.items()}
    return dict(key=asked.key, **numbers)


def read_answers(answers_file: Path) -> dict[str, Answer]:
    """{key of a question: its answer}; empty before the first run."""
    if not answers_file.exists():
        return {}
    lines = [json.loads(line) for line in answers_file.read_text().splitlines()]
    return {
        line["key"]: {name: np.array(line[name], float) for name in ("toes", "conf", "ankles")}
        for line in lines
    }


# ---- The answers

def toes_of_man(
        poses: PosesByShot, questions: list[Question], answers: dict[str, Answer]) -> ToesByShot:
    """His toes in every picture asked about, each hung on the ankle it belongs to."""
    toes: ToesByShot = {shot: {} for shot in poses}
    for asked in questions:
        joints, confidences = poses[asked.shot][asked.frame][:2]
        toes[asked.shot][asked.frame] = pose.own_toes(joints, confidences, answers[asked.key])
    return toes
