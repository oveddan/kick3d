"""Asks the decision models about the sheets, through the key helper, and stores the answers."""
import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

# `sheet_shots` has to be imported first: it adds the folders of the modules after it.
from sheet_shots import KEEP, Shot, key, stored_sheet_path, stretch, todo
import ask
import cv2
import pictures
import run_exact
import shots
from contact_report import FrameIndex
from definition_builder import JsonObject
from sheet_build import CHOICE_LINE, DEFINITION_FILES, HERE, JSON_LINE, SHEET_PICTURES
from sheet_layout import TILES_PER_SHEET, ColourImage

REQUEST_TIMEOUT = 600                     # seconds to wait for one hosted answer
KICKS_AT_ONCE = 3                         # requests that run at the same time
LONGEST_ERROR = 700                       # characters of an error message that are kept
# Long parts of an answer that are stored but not printed while asking.
NOT_PRINTED = ("search_probabilities", "last_look_probabilities", "boxes_answer", "last_question")


class Question(NamedTuple):
    """One shot put to one decision model in one of the two ways."""

    way: str          # a key of DEFINITION_FILES
    model: str        # one of MODELS
    shot: Shot

    def file_name(self) -> str:
        """The start of the names of all files that belong to the answer."""
        return "%s_%s_%s" % (self.way, self.model, key(self.shot))

    def answer_path(self) -> Path:
        """The file that holds the stored answer."""
        return KEEP / (self.file_name() + ".json")


def shrink_to_width(picture: ColourImage, width: int) -> ColourImage:
    """The picture made `width` pixels wide with its shape kept; unchanged if it is not wider."""
    old_height, old_width = picture.shape[:2]
    if old_width <= width:
        return picture
    height = round(width * old_height / old_width)
    return cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)


def small_enough_jpegs(frames: list[ColourImage]) -> list[bytes]:
    """The frames as JPEGs, in the first size and quality that make the request small enough.

    In the last size if none does.
    """
    for width, quality in run_exact.SIZES:
        jpegs = [ask.jpg(shrink_to_width(frame, width), quality) for frame in frames]
        if sum(map(len, jpegs)) <= run_exact.MOST:
            return jpegs
    return jpegs


def whole_chain_inputs(shot: Shot, numbers: list[FrameIndex]) -> JsonObject:
    """The inputs of the whole chain: every frame of the stretch, as run_exact.one sends them.

    numbers: the video frame numbers of the stretch.
    """
    largest_width = run_exact.SIZES[0][0]
    film_frames = shots.film(shot["clip"]).grab(numbers, largest_width)
    jpegs = small_enough_jpegs([film_frames[number] for number in numbers])
    return {"frames": [ask.b64(jpeg) for jpeg in jpegs], "numbers": numbers,
            "words": shot["about"] or ""}


def sheet_question(shot: Shot, kind: str) -> str:
    """The question about one stored sheet. kind: what its frames are, in words."""
    question = pictures.FINE.replace(JSON_LINE, CHOICE_LINE)
    assert question != pictures.FINE
    # `k`, `kind` and `about` are the names of the gaps in the question's text.
    return question % dict(k=TILES_PER_SHEET, kind=kind, about=pictures.about(shot["about"]))


def same_pictures_inputs(shot: Shot) -> JsonObject:
    """The two stored sheets of a shot, and the question that belongs to each."""
    return {
        "search_sheet": ask.b64(stored_sheet_path(shot, "search").read_bytes()),
        "last_sheet": ask.b64(stored_sheet_path(shot, "last").read_bytes()),
        "search_question": sheet_question(shot, "evenly spaced frames"),
        "last_question": sheet_question(shot, "consecutive frames"),
    }


def save_drawn_sheets(question: Question, answer: JsonObject) -> None:
    """Keep the sheets that the chain drew as pictures beside the stored answer."""
    for name in SHEET_PICTURES:
        if answer.get(name):
            path = KEEP / ("%s_%s.jpg" % (question.file_name(), name))
            path.write_bytes(base64.b64decode(answer[name]["value"]))


def ask_hosted(question: Question) -> JsonObject:
    """Send a question. Returns what is stored of the answer: everything but the pictures.

    Raises RuntimeError if the request fails.
    """
    shot, numbers = question.shot, stretch(question.shot)
    if question.way == "whole":
        inputs = whole_chain_inputs(shot, numbers)
    else:
        inputs = same_pictures_inputs(shot)
    definition_path = HERE / (DEFINITION_FILES[question.way] % question.model)
    # `seconds_with_retries` also counts reading the definition and saving the pictures, as in all
    # stored answers.
    started = time.time()
    rows, seconds = ask.post(json.loads(definition_path.read_text()), inputs, REQUEST_TIMEOUT)
    answer = rows[0]
    save_drawn_sheets(question, answer)
    seconds_with_retries = time.time() - started
    without_pictures = {name: value for name, value in answer.items()
                        if name not in SHEET_PICTURES}
    return dict(clip=shot["clip"], n=shot["n"], truth=shot["truth"],
                numbers=[numbers[0], numbers[-1]], seconds=round(seconds, 1),
                seconds_with_retries=round(seconds_with_retries, 1), **without_pictures)


def ask_one(question: Question) -> JsonObject:
    """The answer to a question: the stored one if there is one, or else a new hosted request."""
    path = question.answer_path()
    if path.is_file():
        return json.loads(path.read_text())
    answer = ask_hosted(question)
    path.write_text(json.dumps(answer))
    return answer


def answer_or_error(question: Question) -> JsonObject:
    """The answer, or the error of a request that failed, so that the other shots go on."""
    try:
        return ask_one(question)
    except RuntimeError as error:
        shot = question.shot
        return dict(clip=shot["clip"], n=shot["n"], error=str(error)[:LONGEST_ERROR])


def ask_all(way: str, model: str, only: list[str]) -> None:
    """Ask for every shot (or those named in `only`), three at a time, and print the answers."""
    KEEP.mkdir(exist_ok=True)
    chosen_shots = todo(only)
    # Open every film before the threads start, so that no two of them open the same one.
    for shot in chosen_shots:
        shots.film(shot["clip"])
    questions = [Question(way, model, shot) for shot in chosen_shots]
    with ThreadPoolExecutor(KICKS_AT_ONCE) as pool:
        for answer in pool.map(answer_or_error, questions):
            print({name: value for name, value in answer.items() if name not in NOT_PRINTED},
                  flush=True)
    print(ask.count)
    with (KEEP / "requests.log").open("a") as log:
        log.write("%s %s %d\n" % (way, model, ask.count["requests"]))
