"""Cut a whole video into shots in one pass through a hosted Workflow, remembering the frames before
in the Python block.

    KICK3D_KEYHELPER=http://127.0.0.1:PORT pipeline/workflow/.venv/bin/python -B \\
        pipeline/workflows_hosted/video/cuts_stream.py [CLIP] [--stored SHOTS.json]

The rule is the one of pipeline/workflows_run/hosted/kick3d-piece-cuts.json, which needs the video in pieces.
The result is compared with the cuts found on this machine (pipeline/workflows_local/video-to-shots.json, run
now) and with a stored list if one is given. See README.md.
"""
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# stream_test.py is beside this file
sys.path.insert(0, str(HERE))
import stream_test  # noqa: E402

PIECE_CUTS_FILE = ROOT / "workflows_run/hosted/kick3d-piece-cuts.json"
BLOCK_FILE = HERE / "cuts_block.py"
DEFAULT_SECONDS = 600

# What the block returns for one frame: `run_stream_cuts` in cuts_block.py says what its keys are
JudgedFrame = dict[str, Any]


# ---- the definition
def block_code(run: str) -> str:
    """The finder as the hosted piece Workflow has it, then the block of this folder.

    run: a name for this session.
    """
    pieces_definition = json.loads(PIECE_CUTS_FILE.read_text())
    code = pieces_definition["dynamic_blocks_definitions"][0]["code"]["run_function_code"]
    finder, mark, _ = code.partition("def run_piece_cuts(")
    assert mark and "def run_cut_chunk(" in finder
    return finder + BLOCK_FILE.read_text().replace("NAME_OF_THIS_RUN", run)


def definition(run: str, size: stream_test.Size) -> stream_test.Definition:
    """The Workflow: shrink each picture to this size, then judge it."""
    block = stream_test.python_block(
        "StreamCuts", "Finds the cuts of a video, one frame at a time.",
        {"image": ["step_output_image"], "fps": ["input_parameter"]}, "cut",
        block_code(run), "run_stream_cuts", ["import cv2", "import numpy as np"])
    cuts = {"type": "StreamCuts", "name": "cuts", "image": "$steps.small.image",
            "fps": "$inputs.fps"}
    return {"version": "1.0",
            "inputs": [{"type": "WorkflowImage", "name": "image"},
                       {"type": "WorkflowParameter", "name": "fps"}],
            "dynamic_blocks_definitions": [block],
            "steps": [stream_test.shrink_step(size), cuts],
            "outputs": [stream_test.json_output("cut", "$steps.cuts.cut")]}


# ---- the shots
def join(found: list[JudgedFrame], fps: float, frame_count: int) -> tuple[list[int], bool]:
    """The shots from the block's answers, one for every frame of the video, in order.

    Returns (the first frame of each shot, whether the block's own yes or no per frame agrees).
    """
    # the hosted definition kick3d-join-cuts, run here
    sys.path.insert(0, str(ROOT / "workflows_run"))
    from blocks_hosted import run_join_cuts
    last = found[-1]
    candidates = [[row["judged"], row["candidate"]] for row in found if row["candidate"]]
    shots = run_join_cuts(None, candidates + last["rest"], fps, frame_count)["shots"]
    starts = [first_frame for first_frame, *_ in shots]

    # the block has not judged the last few frames
    last_judged = 0 if last["judged"] is None else last["judged"]
    starts_by_block = [0] + [row["judged"] for row in found if row["cut_starts_here"]]
    return starts, starts_by_block == [start for start in starts if start <= last_judged]


def find_cuts_here(path: Path) -> tuple[list[int], float, int]:
    """The cuts of the same file found on this machine now, with the code the laptop chain uses.

    Returns (the first frame of each shot, frames a second, the number of frames).
    """
    sys.path[:0] = [str(ROOT / "workflow/cuts"), str(ROOT / "live")]
    from cut_clip import find_shots
    from video import Video
    video = Video(str(path))
    # it gives all fingerprints so far each time: only the last ones are of the whole video
    for histograms, grey_pictures in video.scan():
        pass
    shots = find_shots(histograms, grey_pictures, video.fps)[0]
    return [int(shot[0]) for shot in shots], video.fps, len(histograms)


def compare(streamed: list[int], other: list[int]) -> dict[str, Any]:
    """Whether two lists of first frames are the same, and each start that only one of them has,
    with the nearest of the other: {same, only_streamed: [[start, nearest]], only_other: ...}."""
    return {"same": streamed == other,
            "only_streamed": missing_from(other, streamed),
            "only_other": missing_from(streamed, other)}


def missing_from(starts: list[int], wanted: list[int]) -> list[list[int]]:
    """[a wanted start that is not among these, the nearest one that is]."""
    return [[start, min(starts, key=lambda candidate: abs(start - candidate))]
            for start in wanted if start not in starts]


# ---- the command line
def shots_and_comparisons(found: list[JudgedFrame], clip: stream_test.Clip, path: Path,
                          stored_file: Path | None) -> stream_test.Result:
    """The shots of the whole video, beside those found here and those of a stored list."""
    starts, block_agrees = join(found, clip.fps, clip.frame_count)
    began = time.time()
    local_starts, local_fps, local_frames = find_cuts_here(path)
    result = {
        "block_agrees_with_join": block_agrees,
        "streamed": starts,
        "local": local_starts,
        "local_seconds": round(time.time() - began, 1),
        "local_fps": local_fps,
        "local_frames": local_frames,
        "against_local": compare(starts, local_starts)}
    if stored_file:
        stored = [shot["start"] for shot in json.loads(stored_file.read_text())["shots"]]
        result.update(stored=stored, against_stored=compare(starts, stored))
    return result


def main(words: list[str] | None = None) -> int:
    """Send the clip, write and print what came of it. Returns 0 if every frame was answered."""
    parser = stream_test.shared_parser(__doc__, DEFAULT_SECONDS, HERE / "out/cuts_stream.json")
    parser.add_argument("--stored", type=Path, help="a shots.json with a list `shots` of {start}")
    arguments = stream_test.read_arguments(parser, words)
    clip = stream_test.read_clip(arguments.clip)

    began = time.time()
    size = stream_test.shrunk_size(clip.size, stream_test.DEFAULT_WIDTH)
    streamed = stream_test.stream(
        arguments.clip.resolve(), arguments.max_seconds,
        definition(uuid.uuid4().hex[:8], size), "cut", {"fps": clip.fps})
    rows = streamed.rows
    errors = stream_test.errors_in(rows)
    result = {
        "clip": str(arguments.clip),
        "frames_in_file": clip.frame_count,
        "frames_answered": len(rows),
        "codec": clip.codec,
        "fps": clip.fps,
        "ended": streamed.ended,
        "relay": streamed.relay,
        "seconds": streamed.seconds,
        "seconds_in_all": round(time.time() - began, 1),
        "frames_with_errors": len(errors),
        "first_errors": errors[:stream_test.ERRORS_SHOWN]}

    found = [row.value for row in rows if isinstance(row.value, dict)]
    is_every_frame = [row["frame"] for row in found] == list(range(clip.frame_count))
    result["complete"] = is_every_frame and not errors
    if result["complete"]:          # never a shot list from part of a video
        result.update(shots_and_comparisons(found, clip, arguments.clip, arguments.stored))
    stream_test.write_result(result, rows, arguments.out)
    stream_test.print_table(result.items())
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
