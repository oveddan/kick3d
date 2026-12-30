"""NEVER RUN, and it cannot run now: the key helper no longer forwards the Cloud Streaming calls,
because they would let any caller cancel, or read the results of, any streaming job we have.

Time a live source through Roboflow Cloud Streaming, on a saved Workflow, for a fixed time.

    pipeline/workflow/.venv/bin/python -B experiments/cloud_video/cloud_streaming_test.py --dry-run
        prints every request, sends nothing

    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B \\
        experiments/cloud_video/cloud_streaming_test.py [--source ID] [--seconds 120]
        starts one job and cancels it at the end: billed by the second until it is cancelled

    ... cloud_streaming_test.py --cancel JOB_ID
        only cancels a job, should a run have been killed

It needs a source that is already connected. It answers: how many results a second, how late they
are, and how many frames are left out. See README.md.
"""
import argparse
import json
import signal
import statistics
import sys
import time
import uuid
from contextlib import closing
from typing import Any, NamedTuple

import certifi
import websocket

from through_helper import (HERE, ROOT, WORKFLOW, WORKSPACE, Call, CallFailed, Json,
                            find_block_answer, print_table, require_helper, save, send,
                            send_patiently, show)

# breaks_in_count(): whether the block remembered, as in the earlier test
sys.path.insert(0, str(ROOT / "pipeline/workflows_hosted/video"))
import stream_test  # noqa: E402

SOURCES = "/%s/video-sources/v1" % WORKSPACE
STREAMS = "/%s/video-jobs/v1" % WORKSPACE
PROCESSOR = "gpu-s-v1"              # the smallest: 0.1 credits an hour at the standard rate
# States in which a job is not billed any more. A guess: the documentation at hand names only
# queued, running, waiting and blocked, as the active ones
ENDED_STATES = ("cancelled", "canceled", "completed", "failed", "stopped", "ended")

DEFAULT_SECONDS = 120               # of reading results
STATE_POLL_SECONDS = 3
LONGEST_START = 300                 # seconds until the job must be running
LONGEST_CANCEL_WAIT = 60            # seconds to watch a cancelled job end
START_ATTEMPTS = 3                  # with the same Idempotency-Key, so it is one job
CANCEL_ATTEMPTS = 6
SOCKET_TIMEOUT = 5                  # seconds without a message before looking at the clock
RECONNECT_PAUSE = 1                 # seconds


class Arrival(NamedTuple):
    """One message of the results feed. Written to out/ as a list, in this order."""
    seconds: float                  # since reading began, on this machine's clock
    message: Json


# ---- the calls
def list_sources() -> Call:
    """The video sources of the workspace."""
    return Call("GET", SOURCES)


def inspect_workflow() -> Call:
    """What the saved Workflow needs and returns. Costs nothing, and shows that it is found."""
    return Call("GET", SOURCES + "/workflow-interface", {"workflowUrl": WORKFLOW})


def list_active_jobs() -> Call:
    """The jobs that are queued, running, waiting or blocked."""
    return Call("GET", STREAMS, {"activeOnly": "true"})


def start_job(source: str, idempotency_key: str) -> Call:
    """Run the Workflow on a source, until it is cancelled."""
    return Call("POST", "%s/%s/jobs" % (SOURCES, source),
                body={"workflowUrl": WORKFLOW, "processorSize": PROCESSOR,
                      "workflowParameters": {}},
                headers={"Idempotency-Key": idempotency_key})


def read_job(job: str) -> Call:
    """The state of a job."""
    return Call("GET", "%s/%s" % (STREAMS, job))


def subscribe(job: str) -> Call:
    """Ask for the address of the results feed and a short-lived token for it."""
    return Call("POST", "%s/%s/results/subscribe" % (STREAMS, job))


def cancel_job(job: str) -> Call:
    """Stop a job, and its billing."""
    return Call("POST", "%s/%s/cancel" % (STREAMS, job))


# ---- reading answers whose exact shape the documentation at hand does not give
def entries(answer: Any) -> list[Json]:
    """The list in an answer: the answer itself, or the first list it holds."""
    if isinstance(answer, list):
        return answer
    for value in answer.values():
        if isinstance(value, list):
            return value
    raise CallFailed("no list in the answer, only %s" % sorted(answer), False)


def job_in(answer: Json) -> Json:
    """The job in an answer: under `job`, or the answer itself."""
    inner = answer.get("job")
    return inner if isinstance(inner, dict) else answer


def id_of(job: Json) -> str:
    """The id of a job. Raises CallFailed if it has none."""
    job_id = job.get("id") or job.get("jobId")
    if not isinstance(job_id, str):
        raise CallFailed("no job id in the answer, only %s" % sorted(job), False)
    return job_id


# ---- the steps of a run
def choose_source(wanted: str | None) -> str:
    """The id of the source to use: the one asked for, or the only one that is connected."""
    connected = [source["id"] for source in entries(send_patiently(list_sources()))
                 if source.get("status") == "connected"]
    if wanted in connected or (wanted is None and len(connected) == 1):
        return wanted or connected[0]
    raise CallFailed("need one connected source, or --source with one of these: %s" % connected,
                     False)


def active_job_ids() -> set[str]:
    """The ids of all jobs that are active now."""
    return {id_of(job) for job in entries(send_patiently(list_active_jobs()))}


def wait_until_running(job: str) -> None:
    """Wait until the job runs. Raises CallFailed if it ends instead or takes too long."""
    give_up_at = time.monotonic() + LONGEST_START
    while time.monotonic() < give_up_at:
        about = job_in(send_patiently(read_job(job)))
        state = about.get("state")
        if state == "running":
            return
        if state in ENDED_STATES or state == "blocked":
            raise CallFailed("the job is %s: %s" % (state, about.get("error")), False)
        time.sleep(STATE_POLL_SECONDS)
    raise CallFailed("the job did not run within %d s" % LONGEST_START, False)


def read_results(job: str, seconds: float) -> list[Arrival]:
    """Every message of the results feed for so many seconds, over as many connections as needed."""
    arrivals: list[Arrival] = []
    began = time.monotonic()
    while time.monotonic() - began < seconds:
        grant = send_patiently(subscribe(job))
        if grant.get("ended"):
            break
        if "eventsUrl" not in grant:
            time.sleep(max(RECONNECT_PAUSE, float(grant.get("retryAfterSeconds") or 0)))
            continue
        if read_connection(grant, began, seconds, arrivals):
            break
        time.sleep(RECONNECT_PAUSE)
    return arrivals


def read_connection(grant: Json, began: float, seconds: float, arrivals: list[Arrival]) -> bool:
    """Read one connection until the time is up or it closes. Returns whether the feed ended."""
    try:
        with closing(open_feed(grant)) as feed:
            while time.monotonic() - began < seconds:
                message = next_message(feed)
                if message is None:
                    continue
                arrivals.append(Arrival(round(time.monotonic() - began, 4), message))
                if message.get("type") == "end":
                    return True
    except (websocket.WebSocketException, OSError) as error:
        # the type only: the text could quote the token
        print("the results connection closed (%s)" % type(error).__name__, flush=True)
    return False


def open_feed(grant: Json) -> websocket.WebSocket:
    """Connect to the results feed with its own token. The API key is not involved."""
    if not grant["eventsUrl"].startswith("wss://"):
        raise CallFailed("Roboflow gave a results address that is not wss", False)
    return websocket.create_connection(
        grant["eventsUrl"], timeout=SOCKET_TIMEOUT, redirect_limit=0,
        header={"Authorization": "Bearer " + grant["accessToken"]},
        sslopt={"ca_certs": certifi.where()})


def next_message(feed: websocket.WebSocket) -> Json | None:
    """The next message, or None if none came for a while."""
    try:
        text = feed.recv()
    except websocket.WebSocketTimeoutException:
        return None
    return json.loads(text) if text else None


# ---- cancelling, whatever happened
def cancel_and_watch(job: str) -> bool:
    """Cancel a job and wait until it has ended. Returns whether it was seen to end."""
    for attempt in range(CANCEL_ATTEMPTS):
        try:
            send(cancel_job(job))
            print("cancelled %s" % job, flush=True)
            break
        except CallFailed as error:
            print("cancelling, attempt %d: %s" % (attempt + 1, error), flush=True)
            time.sleep(STATE_POLL_SECONDS)
    if watch_it_end(job):
        return True
    print("\nWARNING: %s was not seen to end and may still be billed. Stop it in the app under "
          "Cloud, Streams, or run this script with --cancel %s" % (job, job), flush=True)
    return False


def watch_it_end(job: str) -> bool:
    """Whether a job ends or leaves the list of active jobs within a while."""
    give_up_at = time.monotonic() + LONGEST_CANCEL_WAIT
    while time.monotonic() < give_up_at:
        try:
            state = job_in(send(read_job(job))).get("state")
            has_ended = state in ENDED_STATES
            if has_ended or (state != "running" and job not in active_job_ids()):
                print("its state is now: %s" % state, flush=True)
                return True
        except CallFailed as error:
            print("looking at %s: %s" % (job, error), flush=True)
        time.sleep(STATE_POLL_SECONDS)
    return False


def find_lost_jobs(source: str, active_before: set[str]) -> list[str]:
    """Jobs that a start without a clear answer may have left: active now, not before, and on our
    source with our Workflow."""
    lost = []
    for job in entries(send_patiently(list_active_jobs())):
        text = json.dumps(job)
        if id_of(job) not in active_before and source in text and WORKFLOW in text:
            lost.append(id_of(job))
    return lost


def cancel_everything(job: str | None, source: str, active_before: set[str]) -> bool:
    """Cancel our job, or if its id never came, whatever the start may have left. A second Ctrl-C
    does not interrupt this. Returns whether nothing of ours was left running."""
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, signal.SIG_IGN)
    if job:
        return cancel_and_watch(job)
    try:
        lost = find_lost_jobs(source, active_before)
    except CallFailed as error:
        print("\nWARNING: could not look for a job that may have started (%s). Look in the app "
              "under Cloud, Streams" % error, flush=True)
        return False
    return all([cancel_and_watch(job_id) for job_id in lost])


def stop_on_signals() -> None:
    """Let a request to terminate, or a closed terminal, end the run like Ctrl-C does."""
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, signal.default_int_handler)


# ---- what the results say
def summary(arrivals: list[Arrival]) -> Json:
    """The speed and delay of the results, and what was left out."""
    kinds = [arrival.message.get("type") for arrival in arrivals]
    results = [arrival for arrival in arrivals if arrival.message.get("type") == "result"]
    frames = [arrival.message["result"] for arrival in results]
    return {"results": len(results), **speed(results), **delays(frames),
            "gap_messages": kinds.count("gap"),
            "results_missing_by_seq": missing([one.message.get("seq") for one in results]),
            "frames_missing_by_frame_id": missing([frame.get("frameId") for frame in frames]),
            "ended_by_service": "end" in kinds, **block_summary(frames)}


def speed(results: list[Arrival]) -> Json:
    """Results a second, from the first to the last."""
    if len(results) < 2 or results[-1].seconds == results[0].seconds:
        return {"results_a_second": None}
    lasted = results[-1].seconds - results[0].seconds
    return {"first_result_after_seconds": round(results[0].seconds, 2),
            "results_a_second": round((len(results) - 1) / lasted, 2)}


def delays(frames: list[Json]) -> Json:
    """The middle and the worst of the delay that Roboflow gives for each frame."""
    given = [frame["latencyMs"] for frame in frames if frame.get("latencyMs") is not None]
    if not given:
        return {"latency_ms_middle": None}
    return {"latency_ms_middle": round(statistics.median(given), 1),
            "latency_ms_worst": round(max(given), 1)}


def missing(numbers: list[Any]) -> int | None:
    """How many whole numbers between the lowest and the highest are not there. None if they are
    not numbers."""
    if not numbers or not all(isinstance(number, int) for number in numbers):
        return None
    return max(numbers) - min(numbers) + 1 - len(set(numbers))


def block_summary(frames: list[Json]) -> Json:
    """What the Python block says: its own time, and whether it remembered the frame before."""
    answers = [find_block_answer(frame.get("outputs")) for frame in frames]
    good = [answer for answer in answers if answer]
    if not good:
        return {"block_answers": 0}
    own_times = [answer["ms"] for answer in good]
    return {"block_answers": len(good), "block_ms_middle": statistics.median(own_times),
            "block_ms_worst": max(own_times),
            "times_the_count_broke": stream_test.breaks_in_count(good, "count"),
            "times_the_code_was_loaded": len({answer["loaded"] for answer in good})}


# ---- the command line
def run(wanted_source: str | None, seconds: float) -> int:
    """Start a job, read its results, always cancel it. Returns 0 if results came and it ended."""
    source = choose_source(wanted_source)
    print("the Workflow: %s" % json.dumps(send_patiently(inspect_workflow())), flush=True)
    active_before = active_job_ids()
    stop_on_signals()
    job = None
    arrivals: list[Arrival] = []
    is_stopped = False
    try:
        started = send_patiently(start_job(source, str(uuid.uuid4())), START_ATTEMPTS)
        job = id_of(job_in(started))
        print("started %s" % job, flush=True)
        wait_until_running(job)
        arrivals = read_results(job, seconds)
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    finally:
        is_stopped = cancel_everything(job, source, active_before)
    return report(job, arrivals) if is_stopped else 1


def report(job: str | None, arrivals: list[Arrival]) -> int:
    """Save the messages, then judge and print. Returns 0 if there were results."""
    folder = HERE / "out" / ("streaming_%s" % (job or "no_job"))
    save(folder, "messages.json", arrivals)
    result = summary(arrivals)
    save(folder, "result.json", result)
    print_table(result)
    print("saved in %s" % folder)
    return 0 if result["results"] else 1


def print_plan(source: str | None, seconds: float) -> None:
    """Print every request that a real run would make."""
    print("DRY RUN: nothing is sent.")
    show(list_sources(), "once")
    show(inspect_workflow(), "once")
    show(list_active_jobs(), "once before the start, and while watching the job end")
    show(start_job(source or "SOURCE_ID", "a new UUID"), "once: billed until cancelled")
    show(read_job("JOB_ID"), "every %d s until running, and again until ended"
         % STATE_POLL_SECONDS)
    show(subscribe("JOB_ID"), "once for each connection")
    print("\nWebSocket <eventsUrl from that answer>   [for %g s, not through the helper]\n"
          "  Authorization: Bearer <accessToken from that answer, not the API key>" % seconds)
    show(cancel_job("JOB_ID"), "always, up to %d attempts" % CANCEL_ATTEMPTS)


def read_arguments(words: list[str] | None) -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print every request, send nothing")
    parser.add_argument("--source", help="id of the source; needed if several are connected")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS,
                        help="how long to read results (default %(default)s)")
    parser.add_argument("--cancel", metavar="JOB_ID", help="only cancel this job")
    return parser.parse_args(words)


def main(words: list[str] | None = None) -> int:
    """Print the plan, cancel a job, or run the test."""
    arguments = read_arguments(words)
    if arguments.dry_run:
        print_plan(arguments.source, arguments.seconds)
        return 0
    require_helper()
    if arguments.cancel:
        return 0 if cancel_and_watch(arguments.cancel) else 1
    try:
        return run(arguments.source, arguments.seconds)
    except CallFailed as error:
        print("STOPPED: %s" % error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
