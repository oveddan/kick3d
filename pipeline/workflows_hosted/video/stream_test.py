"""One whole video file through a hosted Workflow, with Roboflow's own SDK (inference_sdk.webrtc),
through the key helper. No key is seen or sent from here.

    KICK3D_KEYHELPER=http://127.0.0.1:PORT pipeline/workflow/.venv/bin/python -B \\
        pipeline/workflows_hosted/video/stream_test.py [CLIP] [--max-seconds 900] [--width 320] [--acks]

It answers: does a whole clip go through, does a Python block remember the frame before, and does
every frame arrive once and in order. See README.md.
"""
import argparse
import collections
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# the client of the key helper
sys.path.insert(0, str(ROOT.parent / "tools/keyhelper"))
import client  # noqa: E402

# The limits and waiting times below were chosen by hand
DEFAULT_CLIP = ROOT.parent / "video/4ow3pfN9g88/source.mp4"
DEFAULT_SECONDS = 900
LONGEST_SECONDS = 3600                  # the most Roboflow's side accepts
DEFAULT_WIDTH = 320                     # pixels, as the cut finder shrinks a picture
PLACEHOLDER_KEY = "held-by-keyhelper"   # the SDK wants a key; the helper drops this one and adds
                                        # the real one itself
POLL_SECONDS = 2                        # how often to look whether the session still moves
STALL_SECONDS = 90                      # without a piece sent or a frame answered: give up
RELAY_TIMEOUT = 20                      # seconds
REPORT_EVERY = 500                      # frames
LONGEST_ERROR, END_OF_ERROR = 1500, 300 # characters of an error that are kept
ERRORS_SHOWN = 3
SAME_BRIGHTNESS = 1e-6                  # by how much two differences of brightness (0 to 255) may
                                        # differ and still be the same number
LEAST_ANSWERING_SECONDS = 0.01          # so as not to divide by nothing

Definition = dict[str, Any]             # a Workflow definition, or a part of one: JSON
Result = dict[str, Any]                 # what is written to --out: JSON, its keys as in README.md
Size = tuple[int, int]                  # width, height in pixels


class Row(NamedTuple):
    """One frame's answer. Written to --out as a list, in this order."""
    frame: int | None           # the session's frame number
    value: Any                  # the output: what the block returned, a number with --bare, or None
    errors: list[str]
    taken_at: float | None      # when the worker took the frame, seconds on its own clock
    answered_at: float          # when the answer came, seconds from the start


class Clip(NamedTuple):
    """What is known of a video file without decoding it."""
    frame_count: int
    codec: str
    fps: float                  # frames a second; 0 if the file does not say
    size: Size
    byte_count: int


class Streamed(NamedTuple):
    """What came of sending a video."""
    rows: list[Row]
    seconds: dict[str, float]   # {what happened: seconds from the start}, and how many pieces
    ended: str                  # how it ended, in words
    relay: str                  # whether relay addresses were had, in words


# ---- the definitions
# Three places a block could keep something: a variable of its own code, `self`, and a module it
# registers. RUN is new each time, so that a sandbox still warm from an earlier run does not count
# on from there. This text runs on Roboflow's side.
REMEMBER_CODE = '''import os
import sys
import time
import uuid

RUN = "%s"
STATE = {"count": 0, "brightness": None, "loaded": None}


def run(self: object, image: "WorkflowImageData") -> dict[str, dict]:
    """What this block remembers of the frames before, and which frame it is looking at."""
    start = time.time()
    STATE["loaded"] = STATE["loaded"] or uuid.uuid4().hex[:8]
    STATE["count"] += 1
    self.kick3d_count = getattr(self, "kick3d_count", 0) + 1
    module_name = "kick3d_" + RUN
    kept = sys.modules.setdefault(module_name, type(sys)(module_name))
    kept.count = getattr(kept, "count", 0) + 1

    brightness, before = float(image.numpy_image.mean()), STATE["brightness"]
    STATE["brightness"] = brightness
    video = getattr(image, "video_metadata", None)
    return {"seen": {
        "frame": getattr(video, "frame_number", None),
        "count": STATE["count"],
        "count_on_self": self.kick3d_count,
        "count_in_module": kept.count,
        "brightness": brightness,
        "difference": None if before is None else brightness - before,
        "loaded": STATE["loaded"],
        "region": os.environ.get("MODAL_REGION"),
        "at": start,
        "ms": round(1000 * (time.time() - start), 2),
        "size": list(image.numpy_image.shape[:2])}}
'''


def definition(run: str, size: Size | None = None) -> Definition:
    """A Workflow with one Python block that remembers. run: a name for this run; size: what each
    picture is shrunk to first, None for not at all."""
    block = python_block(
        "Remember", "Counts frames and compares each with the one before.",
        {"image": ["input_image", "step_output_image"]}, "seen", REMEMBER_CODE % run, "run", [])
    image = "$steps.small.image" if size else "$inputs.image"
    remember = {"type": "Remember", "name": "remember", "image": image}
    return {"version": "1.0",
            "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "dynamic_blocks_definitions": [block],
            "steps": [shrink_step(size), remember] if size else [remember],
            "outputs": [json_output("seen", "$steps.remember.seen")]}


def definition_without_block(size: Size) -> Definition:
    """The same without a Python block, to see what the block costs: shrink, and a stock step that
    answers with a number."""
    stack = {"type": "roboflow_core/image_stack@v1", "name": "stack",
             "image": "$steps.small.image", "stack_size": 1}
    return {"version": "1.0",
            "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "steps": [shrink_step(size), stack],
            "outputs": [json_output("seen", "$steps.stack.frames_count")]}


def python_block(block_type: str, description: str, inputs: dict[str, list[str]], output: str,
                 code: str, function: str, imports: list[str]) -> Definition:
    """A custom block with one output, a dictionary. inputs: {name: what it may be wired to}."""
    return {
        "type": "DynamicBlockDefinition",
        "manifest": {
            "type": "ManifestDescription", "block_type": block_type, "description": description,
            "inputs": {name: {"type": "DynamicInputDefinition", "selector_types": selector_types}
                       for name, selector_types in inputs.items()},
            "outputs": {output: {"type": "DynamicOutputDefinition", "kind": ["dictionary"]}}},
        "code": {"type": "PythonCode", "run_function_code": code, "run_function_name": function,
                 "imports": imports}}


def shrink_step(size: Size) -> Definition:
    """Roboflow's own resize step, on the worker. A Python block runs in another machine's sandbox,
    and every picture is sent there: a small one is quicker."""
    width, height = size
    return {"type": "roboflow_core/image_preprocessing@v1", "name": "small",
            "image": "$inputs.image", "task_type": "resize", "width": width, "height": height}


def json_output(name: str, selector: str) -> Definition:
    """An output of a definition."""
    return {"type": "JsonField", "name": name, "selector": selector}


def shrunk_size(size: Size, width: int) -> Size | None:
    """The size with this width and the same shape, as the cut finder shrinks a picture. None for
    width 0: no shrinking."""
    if not width:
        return None
    full_width, full_height = size
    return width, round(full_height * width / full_width)


# ---- sending a video
def read_clip(path: Path) -> Clip:
    """What the file says of itself. The frames are counted without decoding them."""
    import av
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        frame_count = sum(1 for packet in video.demux(stream) if packet.size)
        return Clip(frame_count, stream.codec_context.name, float(stream.average_rate or 0),
                    (stream.width, stream.height), path.stat().st_size)


def let_sdk_through_helper() -> str:
    """Let the SDK's plain HTTP calls into the helper, which wants a header of its own, and nowhere
    near a proxy. Returns the helper's address."""
    import requests
    helper = client._base()
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    original_request = requests.Session.request

    def request(session: requests.Session, method: str, url: str,
                **options: Any) -> requests.Response:
        """In place of Session.request, whose options are handed on as they are."""
        if url.startswith(helper + "/"):
            options["headers"] = dict(options.get("headers") or {}, **{"X-Keyhelper": "1"})
        return original_request(session, method, url, **options)
    requests.Session.request = request
    return helper


def fetch_relays(helper: str) -> tuple[dict[str, Any] | None, str]:
    """Roboflow's relay (TURN) addresses. The SDK asks for them itself only when it is pointed
    straight at Roboflow. Their short-lived login is used, never shown or saved.

    Returns (the configuration as Roboflow gives it, or None; what happened, in words).
    """
    import requests
    try:
        answer = requests.get(helper + "/sdk/api.roboflow.com/webrtc_turn_config",
                              timeout=RELAY_TIMEOUT)
        if answer.status_code != 200:
            return None, "HTTP %d; going on without a relay" % answer.status_code
        config = answer.json()
        if not ("iceServers" in config or {"urls", "username", "credential"} <= set(config)):
            return None, "an answer of another shape; going on without a relay"
        return config, "got them"
    except (OSError, ValueError, TypeError) as error:
        return None, "%s; going on without a relay" % type(error).__name__


class Progress:
    """What has come of a session so far. The SDK reports to it from threads of its own."""

    def __init__(self, output: str) -> None:
        """output: the name of the definition's output that is kept."""
        self.output = output
        self.rows: list[Row] = []
        self.times: dict[str, float] = {}
        self.started = self.last_moved = time.monotonic()

    def seconds(self) -> float:
        """Seconds from the start until now."""
        return round(time.monotonic() - self.started, 2)

    def moved(self) -> None:
        """Something happened: the session has not stalled."""
        self.last_moved = time.monotonic()

    def has_stalled(self) -> bool:
        """Whether nothing has happened for too long."""
        return time.monotonic() - self.last_moved > STALL_SECONDS

    def piece_sent(self, done: int, total: int) -> None:
        """The SDK has sent so many of the pieces of the file."""
        self.moved()
        self.times.setdefault("first_piece_sent", self.seconds())
        self.times["pieces_sent"], self.times["pieces"] = done, total
        if done == total:
            self.times["last_piece_sent"] = self.seconds()

    def frame_answered(self, data: dict[str, Any] | None, about: Any) -> None:
        """An answer came. about: the SDK's VideoMetadata of the frame, or None."""
        self.moved()
        self.times.setdefault("first_answer", self.seconds())
        self.times["last_answer"] = self.seconds()
        value = (data or {}).get(self.output)
        if about:
            self.rows.append(Row(about.frame_id, value, list(about.errors),
                                 about.received_at.timestamp(), self.seconds()))
        else:
            self.rows.append(Row(None, value, [], None, self.seconds()))
        if len(self.rows) % REPORT_EVERY == 0:
            print("%d frames answered, %.0f s" % (len(self.rows), self.seconds()), flush=True)


def stream(path: Path, limit: int, workflow: Definition, output: str,
           parameters: dict[str, Any] | None = None, acks: bool = False) -> Streamed:
    """Send a video through a definition and gather one of its outputs for every frame.

    limit: seconds after which to stop, here and on Roboflow's side.
    parameters: the definition's other inputs.
    acks: whether the worker waits for word that a frame's answer has come before it takes the next.
    """
    helper = let_sdk_through_helper()
    from inference_sdk import InferenceConfiguration, InferenceHTTPClient
    from inference_sdk.webrtc import StreamConfig, VideoFileSource
    relay, relay_note = fetch_relays(helper)
    progress = Progress(output)

    sdk = InferenceHTTPClient(api_url=helper + "/sdk/serverless.roboflow.com",
                              api_key=PLACEHOLDER_KEY)
    sdk.configure(InferenceConfiguration(api_key_transport="header"))
    # Every frame is run, in order, also without acks. In StreamConfig "realtime" only decides
    # whether this side sends that word; the worker is told by the source, which overrides it
    source = VideoFileSource(str(path), on_upload_progress=progress.piece_sent,
                             realtime_processing=False)
    config = StreamConfig(data_output=[output], realtime_processing=not acks, turn_server=relay,
                          processing_timeout=limit, workflow_parameters=parameters or {})
    session = sdk.webrtc.stream(source=source, workflow=workflow, image_input="image",
                                config=config)

    @session.on_data
    def answered(data: dict[str, Any] | None, about: Any) -> None:
        """A function of its own: the SDK looks at how many arguments it takes."""
        progress.frame_answered(data, about)

    with session:
        ended = wait_for_end(session, progress, limit)
    progress.times["all"] = progress.seconds()
    return Streamed(progress.rows, progress.times, ended, relay_note)


def wait_for_end(session: Any, progress: Progress, limit: int) -> str:
    """Wait until a session of the SDK is over, stalls or has lasted too long (limit: seconds).

    Returns how it ended, in words, also if that was an error.
    """
    try:
        while True:
            try:
                session.wait(timeout=POLL_SECONDS)
                return "the service said it was done, or the connection closed"
            except TimeoutError:
                if "session_open" not in progress.times:        # a cold start is not a stall
                    progress.times["session_open"] = progress.seconds()
                    progress.moved()
                if progress.seconds() > limit:
                    return "stopped here after --max-seconds"
                if progress.has_stalled():
                    return "stopped here: nothing moved for %d s" % STALL_SECONDS
    except KeyboardInterrupt:
        return "stopped by hand"
    except Exception as error:  # noqa: BLE001  (the SDK raises several kinds)
        return "failed: " + describe_error(error)


def describe_error(error: Exception) -> str:
    """What went wrong. What the helper or the service said is in the error's text."""
    text = str(error)
    if "HTTP 403" in text and '"keyhelper": true' in text:
        return ("the key helper refused the call. It was probably started before the video call "
                "was added: restart it. (%s)" % text[-END_OF_ERROR:].replace("\n", " "))
    return "%s: %s" % (type(error).__name__, text[:LONGEST_ERROR])


# ---- what the answers say
def judge(rows: list[Row], sent: int) -> Result:
    """Whether every frame came through once and in order, and whether the block remembered.

    rows: as they arrived; sent: the number of frames in the file.
    """
    good = [row.value for row in rows if isinstance(row.value, dict)]
    numbers = [seen["frame"] for seen in good if seen["frame"] is not None]
    wrong = wrong_differences(good)
    times_broke = {"variable": breaks_in_count(good, "count"),
                   "self": breaks_in_count(good, "count_on_self"),
                   "module": breaks_in_count(good, "count_in_module")}
    is_going_up = all(later > earlier for earlier, later in zip(numbers, numbers[1:]))
    missing = max(numbers) - min(numbers) + 1 - len(set(numbers)) if numbers else None
    return {
        "frames_in_file": sent,
        "frames_answered": len(rows),
        "frames_with_a_result": len(good),
        "frames_with_errors": len(errors_in(rows)),
        "whole_clip": bool(sent) and len(good) == sent,
        "in_order": bool(numbers) and len(numbers) == len(good) and is_going_up,
        "first_and_last_frame_number": [numbers[0], numbers[-1]] if numbers else None,
        "missing_numbers": missing,
        "repeated_numbers": sum(times - 1 for times in collections.Counter(numbers).values()),
        "state_kept": len(good) > 1 and not times_broke["variable"] and not wrong,
        "times_the_count_broke": times_broke,
        "differences_not_to_the_frame_before": wrong,
        "times_the_code_was_loaded": len({seen["loaded"] for seen in good}),
        "picture_size": good[0]["size"] if good else None}


def breaks_in_count(good: list[dict[str, Any]], name: str) -> int:
    """How often a count did not go up by one from an answer to the next: 0 if it was never lost."""
    return sum(1 for before, after in zip(good, good[1:]) if after[name] != before[name] + 1)


def wrong_differences(good: list[dict[str, Any]]) -> int:
    """How often the block's difference in brightness was not that to the frame before."""
    wrong = 0
    for before, after in zip(good, good[1:]):
        true_difference = after["brightness"] - before["brightness"]
        said = after["difference"]
        if said is None or abs(said - true_difference) > SAME_BRIGHTNESS:
            wrong += 1
    return wrong


def errors_in(rows: list[Row]) -> list[list[str]]:
    """The errors of each frame that has any."""
    return [row.errors for row in rows if row.errors]


def transfer_speeds(rows: list[Row], seconds: dict[str, float]) -> Result:
    """How long the upload took and how fast the answers came, as far as they did."""
    found = {}
    if "last_piece_sent" in seconds:
        upload = seconds["last_piece_sent"] - seconds["first_piece_sent"]
        found["seconds_to_upload"] = round(upload, 2)
    if len(rows) > 1:
        answering = max(LEAST_ANSWERING_SECONDS, seconds["last_answer"] - seconds["first_answer"])
        found["answers_a_second"] = round((len(rows) - 1) / answering, 2)
        in_block = sorted(row.value["ms"] for row in rows if isinstance(row.value, dict))
        found["block_ms_middle"] = in_block[len(in_block) // 2] if in_block else None
    return found


def result_of(arguments: argparse.Namespace, clip: Clip, streamed: Streamed) -> Result:
    """Everything that is written to --out but the frames."""
    rows = streamed.rows
    result = dict(judge(rows, clip.frame_count), clip=str(arguments.clip),
                  bytes=clip.byte_count, codec=clip.codec, fps=clip.fps,
                  ended=streamed.ended, relay=streamed.relay, bare=arguments.bare,
                  width=arguments.width, acks=arguments.acks, seconds=streamed.seconds,
                  first_errors=errors_in(rows)[:ERRORS_SHOWN],
                  **transfer_speeds(rows, streamed.seconds))
    if arguments.bare and len(rows) > 1:
        # its answer is a bare number: only the count of answers says anything
        result.update(whole_clip=len(rows) == clip.frame_count, frames_with_a_result=len(rows),
                      in_order=None, state_kept=None)
    return result


def yes_or_no(value: Any) -> str:
    """For the printed table."""
    return "yes" if value else "NO"


def print_result(result: Result, out: Path) -> None:
    """The table a person reads. out: where the whole answer was written."""
    if result["bare"]:
        order, memory = "not checked", "no block"
    else:
        order, memory = order_in_words(result), memory_in_words(result)
    seconds = result["seconds"]
    table = (
        ("whole clip went through", "%s (%d of %d frames)" % (
            yes_or_no(result["whole_clip"]), result["frames_with_a_result"],
            result["frames_in_file"])),
        ("in order, none dropped", order),
        ("the block remembers", memory),
        ("seconds to upload", result.get("seconds_to_upload", "not finished")),
        ("seconds in all", seconds["all"]),
        ("answers a second", result.get("answers_a_second", "-")),
        ("session open after", seconds.get("session_open", "-")),
        ("the block's own ms", result.get("block_ms_middle", "-")),
        ("frames with errors", "%d %s" % (result["frames_with_errors"],
                                          result["first_errors"][:1] or "")),
        ("relay addresses", result["relay"]),
        ("how it ended", result["ended"]),
        ("written to", out))
    print_table(table)


def order_in_words(result: Result) -> str:
    """Whether every frame came once and in order."""
    is_right = result["in_order"] and result["whole_clip"] and not result["missing_numbers"]
    return "%s (%s missing, %d repeated)" % (
        yes_or_no(is_right), result["missing_numbers"], result["repeated_numbers"])


def memory_in_words(result: Result) -> str:
    """Whether the block kept what it knew, and how often each of the three places lost it."""
    broke = result["times_the_count_broke"]
    return "%s (breaks: variable %d, self %d, module %d; loaded %d times)" % (
        yes_or_no(result["state_kept"]), broke["variable"], broke["self"], broke["module"],
        result["times_the_code_was_loaded"])


def print_table(table: Any) -> None:
    """Two columns. table: any (name, value) pairs; the values are of every kind."""
    for name, value in table:
        print("%-24s %s" % (name, value))


def write_result(result: Result, rows: list[Row], out: Path) -> None:
    """Write the result with all frames."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(result, frames=rows), separators=(",", ":")))


# ---- the command line
def shared_parser(description: str, seconds: int, out: Path) -> argparse.ArgumentParser:
    """The options that this script and cuts_stream.py share. seconds, out: their defaults."""
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", nargs="?", type=Path, default=DEFAULT_CLIP)
    parser.add_argument("--max-seconds", type=int, default=seconds,
                        help="stop here and on Roboflow's side after this long, 1 to %d "
                             "(default %d)" % (LONGEST_SECONDS, seconds))
    parser.add_argument("--out", type=Path, default=out)
    return parser


def read_arguments(parser: argparse.ArgumentParser, words: list[str] | None) -> argparse.Namespace:
    """The command line. Ends the program if the clip or the key helper is not there.

    words: None for those the program was started with.
    """
    arguments = parser.parse_args(words)
    if not 1 <= arguments.max_seconds <= LONGEST_SECONDS:
        parser.error("--max-seconds must be 1 to %d" % LONGEST_SECONDS)
    if not arguments.clip.is_file():
        sys.exit("STOP: no such clip: %s" % arguments.clip)
    if not client.available("roboflow"):
        sys.exit("STOP: no key helper with the roboflow key answers at $%s. "
                 "This script never reads a key itself." % client.ENV)
    return arguments


def own_arguments(words: list[str] | None) -> argparse.Namespace:
    """The command line of this script."""
    parser = shared_parser(__doc__, DEFAULT_SECONDS, HERE / "out/stream_test.json")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH,
                        help="shrink each picture to this width on the worker before the Python "
                             "block sees it; 0: do not (default %d)" % DEFAULT_WIDTH)
    parser.add_argument("--acks", action="store_true",
                        help="the SDK's own batch setting: each frame waits until the answer "
                             "before it has been acknowledged from here")
    parser.add_argument("--bare", action="store_true",
                        help="no Python block at all, for the speed of the rest; answers nothing "
                             "about memory or frame numbers")
    return read_arguments(parser, words)


def workflow_for(arguments: argparse.Namespace, clip: Clip) -> Definition:
    """The definition that the command line asks for."""
    if arguments.bare:
        full_width, _ = clip.size
        return definition_without_block(shrunk_size(clip.size, arguments.width or full_width))
    # a name no earlier run had
    return definition(uuid.uuid4().hex[:8], shrunk_size(clip.size, arguments.width))


def main(words: list[str] | None = None) -> int:
    """Send the clip, write and print what came of it. Returns 0 if the whole clip went through."""
    arguments = own_arguments(words)
    clip = read_clip(arguments.clip)
    print("%s: %.1f MB, %d frames, %s, %.2f frames a second" % (
        arguments.clip, clip.byte_count / 1e6, clip.frame_count, clip.codec,
        clip.fps), flush=True)
    streamed = stream(arguments.clip.resolve(), arguments.max_seconds,
                      workflow_for(arguments, clip), "seen", acks=arguments.acks)
    result = result_of(arguments, clip, streamed)
    write_result(result, streamed.rows, arguments.out)
    print_result(result, arguments.out)
    is_bare_and_whole = arguments.bare and len(streamed.rows) == clip.frame_count
    return 0 if result["whole_clip"] or is_bare_and_whole else 1


if __name__ == "__main__":
    sys.exit(main())
