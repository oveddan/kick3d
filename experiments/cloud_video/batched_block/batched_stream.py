"""Send a video through a hosted Workflow whose Python block is called once for every N frames.

    KICK3D_KEYHELPER=http://127.0.0.1:PORT pipeline/workflow/.venv/bin/python -B \\
        experiments/cloud_video/batched_block/batched_stream.py [CLIP] --batch 32 [--max-seconds 120]

    pipeline/workflow/.venv/bin/python -B experiments/cloud_video/batched_block/batched_stream.py --table
        prints one line for every session in out/, without any call

It answers: does the block get N frames in one call, are they the right ones, and what does a trip
to the sandbox cost per frame. See README.md.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# stream_test.py: the session with the hosted worker
sys.path.insert(0, str(ROOT / "pipeline/workflows_hosted/video"))
import stream_test  # noqa: E402

BLOCK_FILE = HERE / "look_at_batch.py"
DEFINITION_FILE = HERE / "batched_block.json"
OUT = HERE / "out"

DEFAULT_SECONDS = 120           # the longest session this experiment allows itself, with opening
DEFAULT_BATCH = 32              # frames
LARGEST_BATCH = 64              # frames: MAX_STACK_SIZE of Roboflow's image_stack step
FRAMES_SHIFTED = range(-3, 4)   # by how many frames pictures and numbers might be out of step;
                                # chosen by hand
MILLISECONDS = 1000             # in a second
KILOBYTE = 1000                 # bytes

Answer = dict[str, Any]         # what the block returned for one batch: see look_at_batch.py


# ---- the definition
def definition(batch: int, size: stream_test.Size) -> stream_test.Definition:
    """The Workflow: shrink, stack pictures and frame numbers, and on every `batch`-th frame call
    the Python block with both stacks."""
    block = stream_test.python_block(
        "LookAtBatch", "Looks at many frames of a video in one call.",
        {"pictures": ["step_output"], "frame_numbers": ["step_output"]}, "seen",
        BLOCK_FILE.read_text(), "look_at_batch", ["import cv2", "import numpy as np"])
    return {"version": "1.0",
            "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "dynamic_blocks_definitions": [block],
            "steps": [stream_test.shrink_step(size), *stacking_steps(batch), gate_step(batch),
                      {"type": "LookAtBatch", "name": "look",
                       "pictures": "$steps.pictures.frames",
                       "frame_numbers": "$steps.numbers.output"}],
            "outputs": [stream_test.json_output("seen", "$steps.look.seen")]}


def stacking_steps(batch: int) -> list[stream_test.Definition]:
    """Steps on the worker that keep the last `batch` pictures, as JPEGs, and their frame numbers.
    The stack of pictures carries no numbers, so these are kept beside it."""
    return [
        {"type": "roboflow_core/image_stack@v1", "name": "pictures",
         "image": "$steps.small.image", "stack_size": batch},
        {"type": "roboflow_core/property_definition@v1", "name": "number",
         "data": "$inputs.image", "operations": [read_frame_number()]},
        {"type": "roboflow_core/buffer@v1", "name": "numbers",
         "data": "$steps.number.output", "length": batch, "pad": False}]


def gate_step(batch: int) -> stream_test.Definition:
    """Lets the block run only if the frame number is a multiple of `batch`. The conditions have no
    remainder operation: a number divided by the batch must equal the same rounded."""
    divided = [read_frame_number(), {"type": "Divide", "other": batch}]
    rounded = divided + [{"type": "NumberRound", "decimal_digits": 0}]
    is_multiple = {
        "type": "BinaryStatement",
        "left_operand": {"type": "DynamicOperand", "operand_name": "frame", "operations": divided},
        "comparator": {"type": "(Number) =="},
        "right_operand": {"type": "DynamicOperand", "operand_name": "frame", "operations": rounded}}
    return {"type": "roboflow_core/continue_if@v1", "name": "is_batch_full",
            "condition_statement": {"type": "StatementGroup", "statements": [is_multiple]},
            "evaluation_parameters": {"frame": "$inputs.image"},
            "next_steps": ["$steps.look"]}


def read_frame_number() -> stream_test.Definition:
    """The operation that reads a frame's number from the picture's video metadata."""
    return {"type": "ExtractFrameMetadata", "property_name": "frame_number"}


# ---- what the answers say
def summary(rows: list[stream_test.Row], batch: int, seconds: dict[str, float],
            true_brightness: list[float]) -> stream_test.Result:
    """What a session showed. true_brightness: of each frame of the file, decoded here."""
    answers = [row.value for row in rows if isinstance(row.value, dict)]
    result = {"batch": batch, "frames_answered": len(rows), "trips": len(answers),
              "frames_with_errors": len(stream_test.errors_in(rows)),
              "first_errors": stream_test.errors_in(rows)[:stream_test.ERRORS_SHOWN]}
    if not answers:
        return result
    return dict(result, **which_frames_came(rows, answers, batch, true_brightness),
                **speeds(rows, answers, seconds))


def which_frames_came(rows: list[stream_test.Row], answers: list[Answer], batch: int,
                      true_brightness: list[float]) -> stream_test.Result:
    """Whether every frame reached the block once, in order, with its own picture."""
    numbers = [number for answer in answers for number in answer["frames"]]
    session_numbers = [row.frame for row in rows]
    return {
        "every_trip_full": all(len(answer["frames"]) == batch for answer in answers),
        "every_trip_consecutive": all(answer["is_consecutive"] for answer in answers),
        "missing_in_block": len(set(range(1, max(numbers) + 1)) - set(numbers)),
        "repeated_in_block": len(numbers) - len(set(numbers)),
        "in_order_in_block": numbers == sorted(numbers),
        "session_frames_in_order": session_numbers == list(range(1, len(rows) + 1)),
        "frames_after_last_batch": len(rows) - max(numbers),
        "pictures_shifted_by": shift_of_pictures(answers, true_brightness)}


def shift_of_pictures(answers: list[Answer], true_brightness: list[float]) -> int:
    """By how many frames the pictures are off their numbers: 0 if each number came with its own
    picture. The shift at which the brightness the block measured fits the file's best."""
    measured = [pair for answer in answers for pair in zip(answer["frames"], answer["brightness"])]

    def misfit(shift: int) -> float:
        """Mean difference in brightness, 0 to 255, at this shift. The worker counts from 1."""
        return statistics.fmean(
            abs(brightness - true_brightness[number - 1 + shift])
            for number, brightness in measured if 0 <= number - 1 + shift < len(true_brightness))
    return min(FRAMES_SHIFTED, key=misfit)


def speeds(rows: list[stream_test.Row], answers: list[Answer],
           seconds: dict[str, float]) -> stream_test.Result:
    """Frames and trips a second, and what one trip costs."""
    answering = seconds["last_answer"] - seconds["first_answer"]
    with_trip, without_trip = worker_milliseconds(rows)
    plain_frame = statistics.median(without_trip) if without_trip else None
    return {
        "frames_a_second": round((len(rows) - 1) / answering, 1),
        "trips_a_second": round(len(answers) / answering, 2),
        "ms_of_frame_with_trip": round(statistics.median(with_trip), 1) if with_trip else None,
        "slowest_ms_of_frame_with_trip": round(max(with_trip), 1) if with_trip else None,
        "ms_of_frame_without_trip": None if plain_frame is None else round(plain_frame, 1),
        "ms_in_block": statistics.median(answer["ms"] for answer in answers),
        "kilobytes_a_trip": round(
            statistics.fmean(answer["jpeg_bytes"] for answer in answers) / KILOBYTE, 1),
        "picture_size": answers[0]["picture_size"],
        "regions": sorted({str(answer["region"]) for answer in answers})}


def worker_milliseconds(rows: list[stream_test.Row]) -> tuple[list[float], list[float]]:
    """How long the worker was busy with each frame: from taking it until it took the next, on its
    own clock. It takes frames one after the other.

    Returns (of the frames that made a trip to the Python block, of the others).
    """
    with_trip, without_trip = [], []
    for row, following in zip(rows, rows[1:]):
        busy = MILLISECONDS * (following.taken_at - row.taken_at)
        (with_trip if row.value else without_trip).append(busy)
    return with_trip, without_trip


def brightness_of_file(path: Path) -> list[float]:
    """The mean brightness, 0 to 255, of every frame of a video, decoded on this machine and shrunk
    as the Workflow does. Kept in out/, since it takes a while."""
    import cv2
    kept = OUT / ("brightness_%s.json" % path.resolve().parent.name)
    if kept.exists():
        return json.loads(kept.read_text())
    size = stream_test.shrunk_size(stream_test.read_clip(path).size, stream_test.DEFAULT_WIDTH)
    video, means = cv2.VideoCapture(str(path)), []
    while True:
        is_read, picture = video.read()
        if not is_read:
            break
        means.append(float(cv2.resize(picture, size, interpolation=cv2.INTER_AREA).mean()))
    kept.parent.mkdir(exist_ok=True)
    kept.write_text(json.dumps(means))
    return means


# ---- the command line
TABLE_COLUMNS = ("batch", "frames_answered", "frames_a_second", "trips_a_second",
                 "ms_of_frame_with_trip", "ms_of_frame_without_trip", "ms_in_block",
                 "kilobytes_a_trip", "regions", "missing_in_block", "repeated_in_block",
                 "in_order_in_block", "pictures_shifted_by", "session_open")


def print_sessions() -> None:
    """One line for each session in out/, oldest first."""
    print(" | ".join(("session",) + TABLE_COLUMNS))
    for file in sorted(OUT.glob("session_*.json")):
        result = json.loads(file.read_text())
        result["session_open"] = result["seconds"].get("session_open")
        cells = [str(result.get(column)) for column in TABLE_COLUMNS]
        print(" | ".join([file.stem.removeprefix("session_")] + cells))


def read_arguments(words: list[str] | None) -> argparse.Namespace:
    """The command line. Ends the program if a session is asked for that cannot run."""
    out = OUT / time.strftime("session_%H%M%S.json")
    parser = stream_test.shared_parser(__doc__, DEFAULT_SECONDS, out)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH,
                        help="frames a trip, 1 to %d" % LARGEST_BATCH)
    parser.add_argument("--table", action="store_true", help="only print the sessions in out/")
    if "--table" in (sys.argv[1:] if words is None else words):
        return parser.parse_args(words)
    arguments = stream_test.read_arguments(parser, words)
    if not 1 <= arguments.batch <= LARGEST_BATCH:
        parser.error("--batch must be 1 to %d" % LARGEST_BATCH)
    return arguments


def main(words: list[str] | None = None) -> int:
    """Send the clip, write and print what came of it. Returns 0 if the block was called."""
    arguments = read_arguments(words)
    if arguments.table:
        print_sessions()
        return 0
    true_brightness = brightness_of_file(arguments.clip)
    clip = stream_test.read_clip(arguments.clip)
    workflow = definition(arguments.batch,
                          stream_test.shrunk_size(clip.size, stream_test.DEFAULT_WIDTH))
    DEFINITION_FILE.write_text(json.dumps(workflow, indent=1) + "\n")

    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    streamed = stream_test.stream(arguments.clip.resolve(), arguments.max_seconds, workflow, "seen")
    result = dict(summary(streamed.rows, arguments.batch, streamed.seconds, true_brightness),
                  started_at=started_at, frames_in_file=clip.frame_count, ended=streamed.ended,
                  relay=streamed.relay, seconds=streamed.seconds)
    stream_test.write_result(result, streamed.rows, arguments.out)
    stream_test.print_table(result.items())
    return 0 if result["trips"] else 1


if __name__ == "__main__":
    sys.exit(main())
