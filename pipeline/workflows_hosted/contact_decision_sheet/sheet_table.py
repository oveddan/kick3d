"""Scores the stored answers beside three earlier runs; prints the tables, writes results.json."""
import json
from typing import Any, NotRequired, TypedDict

import numpy as np

from contact_report import (
    NEAR_FRAMES, FrameIndex, Seconds, count_middle_range, group_by_clip, print_table_line,
    write_rows)
from definition_builder import JsonObject
from sheet_shots import (
    HERE, KEEP, Shot, first_sheet_places, key, last_sheet_places, shots, stretch, todo)
from sheet_ask import Question
from sheet_build import DEFINITION_FILES, MODELS, NO_TILE
from sheet_layout import TILES_PER_SHEET
from sheet_offsets import SheetStart

BATCH_RESULTS = HERE.parent / "contact_decision/batch_results.json"
# The three stored runs in BATCH_RESULTS that stand beside the new answers.
STORED_RUNS = ("sheets", "strips", "touching")
NEW_COLUMNS = ["%s %s" % (way, model) for way in DEFINITION_FILES for model in MODELS]


class StoredRun(TypedDict):
    """The answer of an earlier run."""

    frame: FrameIndex | None
    seconds: Seconds


class ScoredAnswer(TypedDict):
    """One answer of a decision model as it stands in results.json."""

    frame: FrameIndex | None
    seconds: Seconds
    first_choice: str | None               # the option chosen on the first sheet
    first_frame: FrameIndex | None         # the frame on that tile
    choice: str | None                     # the option chosen on the last sheet
    probability: float | None              # of that option
    errors: list[Any]                      # what each of the two steps gave as its error, any JSON
    true_on_sheet: bool                    # whether the labelled frame is on the last sheet
    true_tile_probability: float | None    # of the tile that shows the labelled frame
    within_2_probability: float            # of all tiles within 2 frames of it, together
    first_probability: float | None        # of the option chosen on the first sheet
    why: str | None                        # the chain's reason for giving no frame


# A row of results.json. The last four keys are NEW_COLUMNS, each there if it has an answer.
ResultRow = TypedDict("ResultRow", {
    "clip": str,
    "n": int,                      # number of the shot in the video
    "reference": FrameIndex,       # the hand-labelled contact frame
    "sheets": StoredRun,
    "strips": StoredRun,
    "touching": StoredRun,
    "whole gemini-decision-2": NotRequired[ScoredAnswer],
    "whole gpt-6-luna": NotRequired[ScoredAnswer],
    "same gemini-decision-2": NotRequired[ScoredAnswer],
    "same gpt-6-luna": NotRequired[ScoredAnswer],
})


# ---------------------------------------------------------------- scoring an answer

def chosen_tile(choice: str | None) -> int | None:
    """The tile number of a chosen option, or None for "none of these" or no answer."""
    return int(choice) if str(choice).isdigit() else None


def last_sheet_frames(
    question: Question,
    numbers: list[FrameIndex],
    first_tile: int | None,
    stored_starts: dict[str, SheetStart],
) -> list[FrameIndex]:
    """The video frame numbers on the last sheet that was read, in the order of its tiles.

    numbers: the video frame numbers of the stretch.
    first_tile: the tile chosen on the first sheet, or None.
    stored_starts: the content of out/offsets.json, for the stored sheets.
    """
    if question.way == "same":
        start = stored_starts[key(question.shot)]["first"]
        places = range(start, start + TILES_PER_SHEET)
    elif first_tile:
        found = first_sheet_places(len(numbers))[first_tile - 1]
        places = last_sheet_places(len(numbers), found)
    else:
        # Without a tile the chain draws the sheet round the middle.
        places = last_sheet_places(len(numbers), len(numbers) // 2)
    return [numbers[place] for place in places]


def answered_frame(
    question: Question,
    answer: JsonObject,
    shown: list[FrameIndex],
    first_tile: int | None,
) -> FrameIndex | None:
    """The contact frame of an answer, or None if it gives none.

    For the stored sheets it follows from the tile chosen on the last one. The whole chain names it
    itself; then this checks that the chain counts the tiles as `shown` does.
    """
    # KNOWN ISSUE (2026-12-28): a stretch with fewer frames than the sheet has tiles leaves some
    # empty, and an answer that names an empty tile stops the script with an IndexError.
    last_tile = chosen_tile(answer["last_look_choice"])
    if question.way == "same":
        return shown[last_tile - 1] if last_tile else None
    if first_tile and last_tile:
        frame_of_tile = shown[last_tile - 1]
        assert answer["frame"] in (None, frame_of_tile), (
            key(question.shot), answer["frame"], frame_of_tile)
    return answer["frame"]


def probability_of_frame(
    frame: FrameIndex,
    shown: list[FrameIndex],
    probabilities: dict[str, float],
) -> float | None:
    """What the model gave the tile that shows this frame; None if no tile does.

    shown: the frame numbers on the sheet, in the order of its tiles.
    probabilities: {option: probability}, where the options are tile numbers from 1.
    """
    if frame not in shown:
        return None
    return probabilities.get(str(shown.index(frame) + 1))


def probability_near_truth(
        truth: FrameIndex, shown: list[FrameIndex], probabilities: dict[str, float]) -> float:
    """The sum of what the model gave all tiles within 2 frames of the hand label."""
    near_frames = range(truth - NEAR_FRAMES, truth + NEAR_FRAMES + 1)
    return sum(probability_of_frame(frame, shown, probabilities) or 0 for frame in near_frames)


def score_answer(
    question: Question,
    answer: JsonObject,
    stored_starts: dict[str, SheetStart],
) -> ScoredAnswer:
    """One stored answer as it goes into results.json: its frame and how sure the model was.

    answer: what ask_one stored. stored_starts: the content of out/offsets.json.
    """
    truth, numbers = question.shot["truth"], stretch(question.shot)
    first_tile = chosen_tile(answer["search_choice"])
    shown = last_sheet_frames(question, numbers, first_tile, stored_starts)
    first_places = first_sheet_places(len(numbers))
    probabilities = answer["last_look_probabilities"] or {}
    return dict(
        frame=answered_frame(question, answer, shown, first_tile),
        seconds=answer["seconds"],
        first_choice=answer["search_choice"],
        first_frame=numbers[first_places[first_tile - 1]] if first_tile else None,
        choice=answer["last_look_choice"], probability=answer["last_look_probability"],
        errors=[answer["search_error_status"], answer["last_look_error_status"]],
        true_on_sheet=truth in shown,
        true_tile_probability=probability_of_frame(truth, shown, probabilities),
        within_2_probability=round(probability_near_truth(truth, shown, probabilities), 4),
        first_probability=answer["search_probability"], why=answer.get("why"))


def score_new_answers(shot: Shot, stored_starts: dict[str, SheetStart]) -> dict[str, ScoredAnswer]:
    """{column name: scored answer} for every way and model that has a stored answer."""
    questions = [Question(way, model, shot) for way in DEFINITION_FILES for model in MODELS]
    scored = {}
    for question in questions:
        if question.answer_path().is_file():
            answer = json.loads(question.answer_path().read_text())
            column = "%s %s" % (question.way, question.model)
            scored[column] = score_answer(question, answer, stored_starts)
    return scored


def result_rows() -> list[ResultRow]:
    """One dictionary a shot: its hand label, the three stored runs and every new answer."""
    stored_by_shot = {(row["clip"], row["n"]): row
                      for row in json.loads(BATCH_RESULTS.read_text())}
    stored_starts = json.loads((KEEP / "offsets.json").read_text())
    rows = []
    for shot in todo():
        stored = stored_by_shot[shot["clip"], shot["n"]]
        earlier_runs = {run: dict(frame=stored[run]["frame"], seconds=stored[run]["seconds"])
                        for run in STORED_RUNS}
        rows.append(dict(clip=shot["clip"], n=shot["n"], reference=shot["truth"], **earlier_runs,
                         **score_new_answers(shot, stored_starts)))
    return rows


# ---------------------------------------------------------------- the tables

def is_right(row: ResultRow, column: str) -> bool:
    """Whether this column's frame lies within 2 frames of the hand label. No frame is wrong."""
    frame = row[column]["frame"]
    return frame is not None and abs(frame - row["reference"]) <= NEAR_FRAMES


def right_of_answered(rows: list[ResultRow], column: str) -> str:
    """A column's score on some rows, such as "8/10": right answers of all answers."""
    answered = [row for row in rows if column in row]
    return "%d/%d" % (sum(is_right(row, column) for row in answered), len(answered))


def count_no_frame(rows: list[ResultRow], column: str) -> str:
    """How many of a column's answers give no frame, as text."""
    return str(sum(row[column]["frame"] is None for row in rows if column in row))


def median_seconds(rows: list[ResultRow], column: str) -> str:
    """The median time of a column's answers, as text."""
    return "%.1f" % np.median([row[column]["seconds"] for row in rows if column in row])


def print_score_table(rows: list[ResultRow], columns: list[str]) -> None:
    """Right answers per clip and column, then missing frames and the median time."""
    print("| | " + " | ".join(columns) + " |")
    for clip, group in group_by_clip(rows).items():
        cells = [right_of_answered(group, column) for column in columns]
        print_table_line(shots.clips.NAME[clip], cells)
    print_table_line("all", [right_of_answered(rows, column) for column in columns])
    print_table_line("no frame", [count_no_frame(rows, column) for column in columns])
    print_table_line("median s", [median_seconds(rows, column) for column in columns])


def print_overlap(answered: list[ResultRow], column: str) -> None:
    """How many kicks a column and the stored sheets run both got right, and each one alone."""
    right_here = {key(row) for row in answered if is_right(row, column)}
    right_with_sheets = {key(row) for row in answered if is_right(row, "sheets")}
    print("\n" + column, "| both right with sheets", len(right_here & right_with_sheets),
          "only this", len(right_here - right_with_sheets),
          "only sheets", len(right_with_sheets - right_here))


def print_chances(answered: list[ResultRow], column: str) -> None:
    """How often the labelled frame could have been chosen at all, and was then."""
    errors = sum(any(row[column]["errors"]) for row in answered)
    on_sheet = [row for row in answered if row[column]["true_on_sheet"]]
    print("  errors", errors, "| reference frame on the last sheet", len(on_sheet),
          "of", len(answered), "; right among those",
          sum(is_right(row, column) for row in on_sheet))


def print_chosen_probabilities(answered: list[ResultRow], column: str) -> None:
    """How sure the model was of the tile it chose, by how the answer turned out."""
    with_frame = [row for row in answered if row[column]["frame"] is not None]
    right = [row[column]["probability"] for row in with_frame if is_right(row, column)]
    wrong = [row[column]["probability"] for row in with_frame if not is_right(row, column)]
    no_tile = [row[column]["probability"] for row in answered if row[column]["choice"] == NO_TILE]
    print("  chosen tile's probability: right", count_middle_range(right),
          "| wrong", count_middle_range(wrong), "| none", count_middle_range(no_tile))


def print_true_tile_probabilities(answered: list[ResultRow], column: str) -> None:
    """How likely the model found the labelled frame's tile, where that frame was on the sheet."""
    of_true_tile = [row[column]["true_tile_probability"] for row in answered]
    given = [probability for probability in of_true_tile if probability is not None]
    print("  true tile's probability:", count_middle_range(given))


def error_of(row: ResultRow, column: str) -> tuple[str, int, int | None, float]:
    """(clip, shot number, frames too late or, if negative, too early, probability of the tile)."""
    frame = row[column]["frame"]
    frames_late = None if frame is None else frame - row["reference"]
    return row["clip"], row["n"], frames_late, round(row[column]["probability"] or 0, 2)


def print_column_details(rows: list[ResultRow], column: str) -> None:
    """For one way and model: overlap with the stored sheets run, probabilities, and every error."""
    answered = [row for row in rows if column in row]
    print_overlap(answered, column)
    print_chances(answered, column)
    print_chosen_probabilities(answered, column)
    print_true_tile_probabilities(answered, column)
    print("  off by", [error_of(row, column) for row in answered])


def table() -> None:
    """Print the scores of all stored answers and write results.json."""
    rows = result_rows()
    all_columns = ["sheets", *NEW_COLUMNS, "strips", "touching"]
    columns = [column for column in all_columns if any(column in row for row in rows)]
    print_score_table(rows, columns)
    for column in columns:
        if column in NEW_COLUMNS:
            print_column_details(rows, column)
    write_rows(HERE / "results.json", rows)
