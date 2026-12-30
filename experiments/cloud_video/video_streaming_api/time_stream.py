"""Time a video through Roboflow's Serverless Video Streaming API, with and without a Python block.

    pipeline/workflow/.venv/bin/python -B experiments/cloud_video/video_streaming_api/time_stream.py --dry-run
        prints what would be sent, without any call

    KICK3D_KEYHELPER=http://127.0.0.1:PORT pipeline/workflow/.venv/bin/python -B \\
        experiments/cloud_video/video_streaming_api/time_stream.py [CLIP] [--max-seconds 240]
        opens three sessions, one after the other: these are billed

It answers: what does a Python block cost per frame, and on which machine does it run. This is the
API that stream_test.py already uses; see README.md.
"""
import argparse
import json
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# stream_test.py: the session with the hosted worker
sys.path.insert(0, str(ROOT / "pipeline/workflows_hosted/video"))
import stream_test  # noqa: E402

BLOCK_FILE = HERE / "look_around.py"
ENDPOINT = "https://serverless.roboflow.com/initialise_webrtc_worker"
OUTPUT = "seen"                 # the output that every definition here has
DEFAULT_SECONDS = 240           # a session; the whole default clip took 234 s with a Python block
MILLISECONDS = 1000             # in a second

# Variables that Roboflow's code sets in only one of the two places (file and line in README.md)
ONLY_IN_EXTERNAL_SANDBOX = "WEBEXEC_WS_MAX_CONNECTION_SECONDS"
ONLY_ON_WORKER = "WEBRTC_MODAL_IMAGE_NAME"


# ---- the definitions
def measurements(size: stream_test.Size) -> dict[str, stream_test.Definition]:
    """{name of a measurement: its Workflow}. size: what each picture is shrunk to first."""
    run = uuid.uuid4().hex[:8]                      # a name no earlier run had
    return {"no_python_block": stream_test.definition_without_block(size),
            "python_block": stream_test.definition(run, size),
            "block_says_where": definition_that_looks_around(size)}


def definition_that_looks_around(size: stream_test.Size) -> stream_test.Definition:
    """A Workflow whose Python block reports its own time and hints of where it runs."""
    block = stream_test.python_block(
        "LookAround", "Says how long it took and what hints there are of where it runs.",
        {"image": ["input_image", "step_output_image"]}, OUTPUT, BLOCK_FILE.read_text(),
        "look_around", [])
    return {"version": "1.0",
            "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "dynamic_blocks_definitions": [block],
            "steps": [stream_test.shrink_step(size),
                      {"type": "LookAround", "name": "look", "image": "$steps.small.image"}],
            "outputs": [stream_test.json_output(OUTPUT, "$steps.look." + OUTPUT)]}


# ---- without a session
def request_body(workflow: stream_test.Definition, limit: int) -> dict[str, Any]:
    """What the SDK would post to ENDPOINT for this Workflow. Written down here after
    inference_sdk/webrtc/session.py, not taken from a session. limit: seconds."""
    return {"workflow_configuration": {
                "type": "WorkflowConfiguration", "image_input_name": "image",
                "workflows_parameters": {}, "workflow_specification": workflow},
            "webrtc_offer": "(made when a session opens)",
            "webrtc_config": "(relay addresses, asked for when a session opens)",
            "webrtc_realtime_processing": False,
            "video_file_upload": True,
            "stream_output": [],
            "data_output": [OUTPUT],
            "processing_timeout": limit}


def print_plan(clip: stream_test.Clip, workflows: dict[str, stream_test.Definition],
               limit: int) -> None:
    """Print every request that a real run would make."""
    print("DRY RUN: no session is opened. %d frames, %d bytes would be uploaded each time."
          % (clip.frame_count, clip.byte_count))
    for name, workflow in workflows.items():
        print("\n%s: POST %s (through the key helper)" % (name, ENDPOINT))
        print(json.dumps(request_body(workflow, limit), indent=1))


# ---- what the answers say
def summary(streamed: stream_test.Streamed) -> stream_test.Result:
    """The speed of one session and, if its block said so, where the block ran."""
    answers = [row.value for row in streamed.rows if isinstance(row.value, dict)]
    result = {"frames_answered": len(streamed.rows), "ended": streamed.ended,
              "worker_ms_a_frame": worker_milliseconds(streamed.rows),
              "first_errors": stream_test.errors_in(streamed.rows)[:stream_test.ERRORS_SHOWN],
              **stream_test.transfer_speeds(streamed.rows, streamed.seconds)}
    if answers and "environment_names" in answers[-1]:
        result.update(place_of(answers[-1]))
    return result


def worker_milliseconds(rows: list[stream_test.Row]) -> float | None:
    """The middle time from the worker taking one frame to taking the next, on its own clock."""
    taken_at = [row.taken_at for row in rows if row.taken_at is not None]
    gaps = [MILLISECONDS * (later - earlier) for earlier, later in zip(taken_at, taken_at[1:])]
    return round(statistics.median(gaps), 1) if gaps else None


def place_of(answer: dict[str, Any]) -> stream_test.Result:
    """Where the block ran, from the last answer it gave."""
    names = answer["environment_names"]
    return {"place": place_in_words(names), "regions": answer["regions"],
            "self_is_kept": answer["count_on_self"] > 1, "environment_names": names}


def place_in_words(names: list[str]) -> str:
    """Which of the two known machines has these environment variables."""
    if ONLY_IN_EXTERNAL_SANDBOX in names:
        return "external sandbox, apart from the worker"
    if ONLY_ON_WORKER in names:
        return "on the streaming worker itself"
    return "not known: neither telling variable is set"


# ---- the command line
def read_arguments(words: list[str] | None) -> argparse.Namespace:
    """The command line. Only a real run looks for the key helper."""
    out = HERE / "out" / time.strftime("times_%Y%m%d_%H%M%S.json")
    parser = stream_test.shared_parser(__doc__, DEFAULT_SECONDS, out)
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would be sent and open no session")
    if "--dry-run" in (sys.argv[1:] if words is None else words):
        return parser.parse_args(words)
    return stream_test.read_arguments(parser, words)


def run_all(clip_path: Path, workflows: dict[str, stream_test.Definition],
            limit: int) -> dict[str, stream_test.Result]:
    """One session for each Workflow, one after the other. limit: seconds for each."""
    results = {}
    for name, workflow in workflows.items():
        streamed = stream_test.stream(clip_path, limit, workflow, OUTPUT)
        results[name] = summary(streamed)
        print("\n" + name)
        stream_test.print_table(results[name].items())
    return results


def main(words: list[str] | None = None) -> int:
    """Print the plan, or run it. Returns 0 if every session answered frames."""
    arguments = read_arguments(words)
    clip = stream_test.read_clip(arguments.clip)
    workflows = measurements(stream_test.shrunk_size(clip.size, stream_test.DEFAULT_WIDTH))
    if arguments.dry_run:
        print_plan(clip, workflows, arguments.max_seconds)
        return 0
    results = run_all(arguments.clip.resolve(), workflows, arguments.max_seconds)
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(results, indent=1) + "\n")
    return 0 if all(result["frames_answered"] for result in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
