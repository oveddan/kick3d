"""One decision request a kick, with its 24 frames as separate pictures.

README.md holds what was fixed before scoring.

    series.py ask MODEL RUN [clip_n ...]
                        # hosted requests: needs KICK3D_KEYHELPER=http://127.0.0.1:8798
    series.py table     # scores the stored answers (asks nobody)

Run it as pipeline/workflow/.venv/bin/python -B experiments/contact/contact_frame/decision_series/series.py.

MODEL: jev, gemini or luna.
RUN: a, or b (the repeat), with the pictures as first fixed (crops.py); wa, or wb, with every
picture at 768 by 432 (wide.py).
"""
import base64
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

# `client` sends a request through the key helper; `contact_report` scores and prints.
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "tools/keyhelper"),
                str(ROOT / "pipeline/workflows_hosted/contact_decision_sheet")]
import client  # noqa: E402
from contact_report import (  # noqa: E402
    NEAR_FRAMES, FrameIndex, Seconds, count_middle_range, group_by_clip, print_table_line,
    write_rows)

ANSWERS = HERE / "answers"
CALL_LOG = ANSWERS / "calls.log"             # a line for every request that was sent

# ---- What is asked ----
URL = "https://openrouter.ai/api/v1/decisions"
MODELS = {
    "jev": "~typesafe/jev-latest",
    "gemini": "google/gemini-decision-2",
    "luna": "openai/gpt-6-luna-decisions",
}
QUESTION = (
    "These are consecutive frames of a soccer kick, in order. "
    "In which frame does the foot first touch the ball?"
)
NONE = "none of these"
WIDE = "w"                                # the runs with 768 x 432 pictures start with this letter
MOST_CALLS = 390                          # requests in all runs together, a limit on the cost
REQUEST_TIMEOUT = 300                     # seconds to wait for one answer
KICKS_AT_ONCE = 3                         # requests that run at the same time
ANSWERED = 200                            # the HTTP status of an answered request
BYTES_IN_MEGABYTE = 1e6
LONGEST_KEPT_TEXT = 1000                  # characters kept of an answer that is not JSON
LONGEST_PRINTED_ERROR = 500               # characters

# ---- How it is scored ----
ALSO_NEAR_FRAMES = 4                      # a wider limit than NEAR_FRAMES, for comparison
# The second rule ("middle") takes every option whose probability is at least this share of the
# chosen option's probability. Fixed in README.md before any answer was seen.
LEAST_SHARE_OF_CHOSEN = 0.9


class Kick(TypedDict):
    """One kick of frames.json, as crops.py writes it."""

    clip: str                             # short name of the video
    n: int                                # number of the shot in that video
    label: FrameIndex                     # the hand-labelled contact frame
    frames: list[FrameIndex]              # the 24 frames of the last contact sheet
    picture: list[int]                    # [width, height] of the pictures crops.py wrote
    tile_difference: float                # how far the cut-outs differ from the sheet's tiles
    windows: list[list[int]]              # [left, top, width, height] a frame, in its 1920 pixels


class StoredAnswer(TypedDict):
    """One file in answers/."""

    kick: str
    model: str
    run: str
    status: int                           # HTTP status
    seconds: Seconds
    megabytes: float                      # size of the request
    pictures: int
    answer: Any                           # decoded JSON; text if the service sent something else


class ReadAnswer(TypedDict):
    """An answered request as it stands in results.json."""

    choice: str                           # "1" to "24", or NONE
    frame: FrameIndex | None              # the video frame of the chosen option
    middle: FrameIndex | None             # the frame by the second rule
    probability: float                    # of the chosen option
    is_top: bool                          # whether no other option is more likely
    probabilities: dict[str, float]
    seconds: Seconds
    megabytes: float
    cost: float | None                    # dollars
    tokens: int | None
    served: str | None                    # the exact model that answered


class ResultRow(TypedDict):
    """A row of results.json: one kick. Under each model's name stands {run: its answer}."""

    kick: str                             # such as "yamal_1"
    clip: str
    label: FrameIndex                     # the hand-labelled contact frame
    label_among_frames: bool              # whether one of the pictures shows it
    first_frame: FrameIndex               # the frame of the first picture
    jev: dict[str, ReadAnswer]
    gemini: dict[str, ReadAnswer]
    luna: dict[str, ReadAnswer]


class Question(NamedTuple):
    """One kick put to one model in one run."""

    model: str                            # a key of MODELS
    run: str                              # a, b, wa or wb
    kick_name: str                        # such as "yamal_1"

    def answer_path(self) -> Path:
        """The file that holds the stored answer."""
        return ANSWERS / ("%s_%s_%s.json" % self)


class Score(NamedTuple):
    """One way of counting right answers: a column of the table."""

    rule: str                             # the key of ReadAnswer that gives the frame
    most_frames: int                      # an answer this far from the hand label is right


SCORES = (Score("frame", NEAR_FRAMES), Score("frame", ALSO_NEAR_FRAMES),
          Score("middle", NEAR_FRAMES), Score("middle", ALSO_NEAR_FRAMES))


def load_kicks() -> dict[str, Kick]:
    """{kick name: its frames, hand label and windows}, as crops.py wrote them."""
    return json.loads((HERE / "frames.json").read_text())


# ---------------------------------------------------------------- asking

def picture_message(path: Path) -> dict[str, Any]:
    """A JPEG file as a part of the request, which is JSON."""
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}


def request_body(question: Question, picture_count: int) -> bytes:
    """The request for one kick as JSON bytes: "Frame 1:", picture, "Frame 2:", picture, ..."""
    pictures_folder = "frames_wide" if question.run.startswith(WIDE) else "frames"
    folder = HERE / pictures_folder / question.kick_name
    picture_numbers = range(1, picture_count + 1)
    state = []
    for number in picture_numbers:
        state += ["Frame %d:" % number, picture_message(folder / ("%d.jpg" % number))]
    options = [str(number) for number in picture_numbers] + [NONE]
    # The API takes the options as the keys of `criteria`; their values may be empty.
    contact = {"type": "choice", "instructions": QUESTION, "criteria": dict.fromkeys(options)}
    body = {"model": MODELS[question.model], "state": state, "questions": {"contact": contact}}
    return json.dumps(body).encode()


def note_call(question: Question) -> None:
    """Write the request to the log before it is sent; stop the program at the limit."""
    if CALL_LOG.is_file() and len(CALL_LOG.read_text().splitlines()) >= MOST_CALLS:
        raise SystemExit("call limit")
    with CALL_LOG.open("a") as log:
        log.write("%s %s %s\n" % question)


def read_stored(question: Question) -> StoredAnswer | None:
    """The stored answer, or None if there is none or the service refused the request."""
    path = question.answer_path()
    if not path.is_file():
        return None
    stored = json.loads(path.read_text())
    return stored if stored["status"] == ANSWERED else None


def decode_answer(raw: bytes) -> Any:
    """The body of an answer as JSON, or the start of its text if it is not JSON."""
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode(errors="replace")[:LONGEST_KEPT_TEXT]


def send(question: Question, picture_count: int) -> StoredAnswer:
    """Send a new request and store its answer, also when the service refused it."""
    body = request_body(question, picture_count)
    note_call(question)
    started = time.time()
    status, _, raw = client.request(
        "POST", URL, {"Content-Type": "application/json"}, body, timeout=REQUEST_TIMEOUT)
    seconds = time.time() - started
    stored = dict(
        kick=question.kick_name, model=question.model, run=question.run, status=status,
        seconds=round(seconds, 2), megabytes=round(len(body) / BYTES_IN_MEGABYTE, 2),
        pictures=picture_count, answer=decode_answer(raw))
    question.answer_path().write_text(json.dumps(stored))
    return stored


def print_answer(stored: StoredAnswer) -> None:
    """One line on an answer: the choice and the cost, or the error."""
    answer = stored["answer"]
    if stored["status"] == ANSWERED:
        shown = (answer["answers"]["contact"]["choice"], answer.get("usage"))
    else:
        shown = str(answer)[:LONGEST_PRINTED_ERROR]
    print(stored["kick"], stored["status"], stored["seconds"], stored["megabytes"], shown,
          flush=True)


def ask_all(model: str, run: str, names: list[str]) -> None:
    """Ask for the named kicks (all if none is named), three at a time, and print the answers.

    A kick that has an answer already is not asked again.
    """
    ANSWERS.mkdir(exist_ok=True)
    kicks = load_kicks()

    def ask(name: str) -> StoredAnswer:
        """The stored answer for the kick with this name, or else a new one."""
        question = Question(model, run, name)
        return read_stored(question) or send(question, len(kicks[name]["frames"]))

    with ThreadPoolExecutor(KICKS_AT_ONCE) as pool:
        for stored in pool.map(ask, names or list(kicks)):
            print_answer(stored)


# ---------------------------------------------------------------- reading the answers

def frame_of_option(frames: list[FrameIndex], option: str) -> FrameIndex | None:
    """The video frame an option stands for, or None for "none of these". Options count from 1."""
    return None if option == NONE else frames[int(option) - 1]


def weighted_middle(
    frames: list[FrameIndex],
    choice: str,
    probabilities: dict[str, float],
) -> FrameIndex | None:
    """The second rule: the mean frame of all options nearly as likely as the chosen one.

    frames: the video frame number of each picture. probabilities: {option: probability}.
    Each frame counts by its probability. Returns None if the choice is "none of these".
    """
    if choice == NONE:
        return None
    least_probability = LEAST_SHARE_OF_CHOSEN * probabilities[choice]
    likely = [option for option, probability in probabilities.items()
              if option != NONE and probability >= least_probability]
    weighted_frames = [frame_of_option(frames, option) * probabilities[option] for option in likely]
    return round(sum(weighted_frames) / sum(probabilities[option] for option in likely))


def read_answer(stored: StoredAnswer, kick: Kick) -> ReadAnswer:
    """A stored answer in the form in which it goes into results.json."""
    answer = stored["answer"]
    usage = answer.get("usage") or {}
    contact = answer["answers"]["contact"]
    choice, probabilities = contact["choice"], contact["probabilities"]
    return dict(
        choice=choice, frame=frame_of_option(kick["frames"], choice),
        middle=weighted_middle(kick["frames"], choice, probabilities),
        probability=probabilities[choice],
        is_top=probabilities[choice] >= max(probabilities.values()),
        probabilities=probabilities, seconds=stored["seconds"], megabytes=stored["megabytes"],
        cost=usage.get("cost"), tokens=usage.get("input_tokens"), served=answer.get("model"))


def answers_by_run(
        model: str, runs: tuple[str, str], name: str, kick: Kick) -> dict[str, ReadAnswer]:
    """{run: answer} of one model for one kick, without the runs that have no answer."""
    stored_by_run = {run: read_stored(Question(model, run, name)) for run in runs}
    return {run: read_answer(stored, kick) for run, stored in stored_by_run.items() if stored}


def result_rows(runs: tuple[str, str]) -> list[ResultRow]:
    """The rows of the results file, a kick each. runs: a run and its repeat."""
    rows = []
    for name, kick in load_kicks().items():
        label, frames = kick["label"], kick["frames"]
        answers = {model: answers_by_run(model, runs, name, kick) for model in MODELS}
        rows.append(dict(kick=name, clip=kick["clip"], label=label,
                         label_among_frames=label in frames, first_frame=frames[0], **answers))
    return rows


# ---------------------------------------------------------------- the scores

def frames_late(row: ResultRow, model: str, run: str, rule: str = "frame") -> int | None:
    """How many frames after the hand label the answer lies; negative if before it.

    rule: "frame" or "middle". Returns None if there is no answer or it gives no frame.
    """
    answer = row[model].get(run)
    if answer is None or answer[rule] is None:
        return None
    return answer[rule] - row["label"]


def count_right(rows: list[ResultRow], model: str, run: str, score: Score) -> int:
    """How many of the rows a model got right by one way of counting."""
    late = [frames_late(row, model, run, score.rule) for row in rows]
    return sum(frames is not None and abs(frames) <= score.most_frames for frames in late)


def print_score_table(rows: list[ResultRow], run: str) -> None:
    """Right answers per clip: for each model by both rules, within 2 and within 4 frames."""
    heads = ["%s: within 2 | within 4 | middle rule within 2 | within 4" % model
             for model in MODELS]
    print("| clip | " + " | ".join(heads) + " |")
    for clip, group in [*group_by_clip(rows).items(), ("all", rows)]:
        cells = [str(count_right(group, model, run, score))
                 for model in MODELS for score in SCORES]
        print_table_line("%s (%d)" % (clip, len(group)), cells)


def print_usage(model: str, answers: list[ReadAnswer]) -> None:
    """One line on a model's answers: how many, how fast, how large and at what cost."""
    megabytes = [answer["megabytes"] for answer in answers]
    numbers = (
        model, answers[0]["served"], len(answers),
        sum(answer["frame"] is None for answer in answers),
        statistics.median(answer["seconds"] for answer in answers),
        min(megabytes), max(megabytes),
        statistics.mean(answer["cost"] or 0 for answer in answers),
        statistics.median(answer["tokens"] or 0 for answer in answers),
        sum(answer["is_top"] for answer in answers))
    print("\n%s %s: answered %d, none of these %d, median %.1f s, %.1f to %.1f MB, "
          "cost a kick %s, tokens %s, choice is the top one %d" % numbers)


def print_top_probabilities(answered: list[ResultRow], model: str, run: str) -> None:
    """The chosen option's probability, by how the answer turned out."""
    right, wrong_frame, no_frame = [], [], []
    for row in answered:
        frames = frames_late(row, model, run)
        if frames is None:
            group = no_frame
        elif abs(frames) <= NEAR_FRAMES:
            group = right
        else:
            group = wrong_frame
        group.append(row[model][run]["probability"])
    print("  top probability: right", count_middle_range(right),
          "| wrong frame", count_middle_range(wrong_frame),
          "| none", count_middle_range(no_frame))


def compare_repeat(
        row: ResultRow, model: str, run: str, repeat: str) -> tuple[str, str, str, float, float]:
    """(kick, choice of the first run and of the repeat, probability of each)."""
    first, second = row[model][run], row[model][repeat]
    return (row["kick"], first["choice"], second["choice"],
            first["probability"], second["probability"])


def print_model_details(rows: list[ResultRow], model: str, run: str, repeat: str) -> None:
    """Usage, probabilities, every kick's error, and the repeats beside the first run."""
    answered = [row for row in rows if run in row[model]]
    if not answered:
        return
    print_usage(model, [row[model][run] for row in answered])
    print_top_probabilities(answered, model, run)
    print("  off by", {row["kick"]: frames_late(row, model, run) for row in answered})
    repeated = [row for row in answered if repeat in row[model]]
    print("  repeats", [compare_repeat(row, model, run, repeat) for row in repeated])


def cost_of(stored: StoredAnswer) -> float:
    """Dollars for one request; 0 if it was refused or the service gave no cost."""
    if stored["status"] != ANSWERED:
        return 0
    usage = (stored["answer"] or {}).get("usage") or {}
    return usage.get("cost") or 0


def total_cost() -> float:
    """Dollars for all stored answers of all runs."""
    return sum(cost_of(json.loads(path.read_text())) for path in ANSWERS.glob("*.json"))


def table(title: str, prefix: str, results_file: str) -> None:
    """Print the scores of one version of the pictures and write its results file.

    prefix: what the names of its runs start with, "" or WIDE.
    """
    print("\n##", title)
    run, repeat = prefix + "a", prefix + "b"
    rows = result_rows((run, repeat))
    print_score_table(rows, run)
    for model in MODELS:
        print_model_details(rows, model, run, repeat)
    write_rows(HERE / results_file, rows)
    print("\ncalls", len(CALL_LOG.read_text().splitlines()), "cost", total_cost())


def main() -> None:
    """Run the command named on the command line."""
    if sys.argv[1] == "table":
        table("as first fixed", "", "results.json")
        table("wide", WIDE, "results_wide.json")
    else:
        model, run, *names = sys.argv[2:]
        ask_all(model, run, names)


if __name__ == "__main__":
    main()
