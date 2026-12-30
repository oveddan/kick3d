"""Time one stored video through a Roboflow Cloud Job, every frame, on a saved Workflow.

    pipeline/workflow/.venv/bin/python -B experiments/cloud_video/cloud_jobs_test.py --dry-run
        prints every request, sends nothing

    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B \\
        experiments/cloud_video/cloud_jobs_test.py [CLIP]
        uploads the clip and runs one job: this is billed

It answers: how long from start to finish, does every frame come back once and in order, and what
the Python block says of its own time. See README.md.
"""
import argparse
import io
import json
import statistics
import sys
import tarfile
import time
import uuid
from pathlib import Path
from typing import Any

import requests

from through_helper import (HERE, ROOT, WORKFLOW, WORKSPACE, Call, CallFailed, Json,
                            find_block_answer, print_table, require_helper, save, send,
                            send_patiently, show)

# judge(): whether every frame came once and in order, as in the earlier test
sys.path.insert(0, str(ROOT / "pipeline/workflows_hosted/video"))
import stream_test  # noqa: E402

BATCHES = "/data-staging/v1/external/%s/batches/" % WORKSPACE
JOBS = "/batch-processing/v1/external/%s/jobs/" % WORKSPACE
LONGEST_PROCESSING = 3600           # seconds, asked of Roboflow; the helper allows no more

UPLOAD_TIMEOUT = 900                # seconds
INGEST_POLL_SECONDS = 30            # the helper allows only so many calls
LONGEST_INGEST = 600                # seconds
JOB_POLL_SECONDS = 30
LONGEST_WAIT = 2400                 # seconds, from the start of the job until this side gives up
MILLISECONDS = 1000                 # in a second


# ---- the calls
def register_video(batch: str, file_name: str) -> Call:
    """Ask for a signed address to upload the video to. The batch is made with it."""
    return Call("POST", BATCHES + batch + "/upload/video",
                {"fileName": file_name, "displayName": batch})


def count_batch(batch: str) -> Call:
    """How many files the batch has."""
    return Call("GET", BATCHES + batch + "/count")


def start_job(job: str, batch: str) -> Call:
    """Run the Workflow on every frame: no maxVideoFPS, so nothing is left out."""
    specification = {"type": "workflows-processing-specification-v1", "workspace": WORKSPACE,
                     "workflowId": WORKFLOW, "imageInputName": "image",
                     "persistImagesOutputs": False, "aggregationFormat": "jsonl"}
    return Call("POST", JOBS + job, body={
        "type": "simple-video-processing-v1",
        "jobInput": {"type": "staging-batch-input-v1", "batchId": batch},
        "computeConfiguration": {"type": "compute-configuration-v2"},
        "processingTimeoutSeconds": LONGEST_PROCESSING,
        "processingSpecification": specification})


def read_job(job: str) -> Call:
    """The state of the job."""
    return Call("GET", JOBS + job)


def list_stages(job: str) -> Call:
    """The steps that Roboflow split the job into, with their times."""
    return Call("GET", JOBS + job + "/stages")


def list_tasks(job: str, stage: str) -> Call:
    """The tasks of one stage, with their times and errors."""
    return Call("GET", JOBS + job + "/stages/" + stage + "/tasks")


def list_parts(batch: str) -> Call:
    """The parts of the batch that holds the results."""
    return Call("GET", BATCHES + batch + "/parts")


def list_files(batch: str, part: str, page: str | None = None) -> Call:
    """The files of one part, each with a signed address."""
    query = {"partName": part}
    if page:
        query["nextPageToken"] = page
    return Call("GET", BATCHES + batch + "/list", query)


# ---- the steps of a run
def upload(clip: Path, batch: str) -> None:
    """Register the video, then send it in one request to the signed address, without a key."""
    details = send(register_video(batch, clip.name))["signedURLDetails"]
    address = require_https(details["uploadURL"])
    with clip.open("rb") as video:
        answer = requests.put(address, data=video, headers=details["extensionHeaders"],
                              timeout=UPLOAD_TIMEOUT, allow_redirects=False)
    if not answer.ok or answer.is_redirect:
        raise CallFailed("the upload was answered with HTTP %d" % answer.status_code, False)


def require_https(address: str) -> str:
    """The address, if it is https."""
    if not address.startswith("https://"):
        raise CallFailed("Roboflow gave an address that is not https", False)
    return address


def wait_for_ingest(batch: str) -> None:
    """Wait until the batch says it has the video."""
    give_up_at = time.monotonic() + LONGEST_INGEST
    while time.monotonic() < give_up_at:
        if send_patiently(count_batch(batch))["count"] >= 1:
            return
        time.sleep(INGEST_POLL_SECONDS)
    raise CallFailed("the batch stayed empty for %d s" % LONGEST_INGEST, False)


def start_once(job: str, batch: str) -> None:
    """Start the job, never twice: after an unclear answer, look whether it is there."""
    try:
        send(start_job(job, batch))
    except CallFailed as error:
        if not error.is_unclear:
            raise
        print("unclear whether the job started (%s); looking for it" % error, flush=True)
        send_patiently(read_job(job))


def wait_for_job(job: str, folder: Path) -> Json:
    """Look at the job now and then until it is over. Returns what Roboflow says of it.

    Every look is kept in looks.json, so that a job that never ends can still be explained.
    """
    started = time.monotonic()
    looks = []
    while time.monotonic() < started + LONGEST_WAIT:
        about = send_patiently(read_job(job))["job"]
        seconds = round(time.monotonic() - started, 1)
        looks.append({"seconds_since_start": seconds, "job": about})
        save(folder, "looks.json", looks)
        print("%6.0f s  stage: %s, %s" % (seconds, about.get("currentStage"),
                                          about.get("lastNotification")), flush=True)
        if about.get("isTerminal"):
            return about
        time.sleep(JOB_POLL_SECONDS)
    raise CallFailed("the job %s was not over after %d s. The helper has no call that stops it: "
                     "see it in the app under Cloud, Jobs" % (job, LONGEST_WAIT), False)


def read_stages(job: str) -> list[Json]:
    """The stages of the job, each with its tasks."""
    stages = send_patiently(list_stages(job))["stages"]
    for stage in stages:
        stage["tasks"] = send_patiently(list_tasks(job, stage["processingStageId"]))["tasks"]
    return stages


# ---- the results
def fetch_rows(batch: str) -> list[Json]:
    """Every line of every JSONL file of the results, in the order of the files' names."""
    files = []
    for part in send_patiently(list_parts(batch))["batchParts"]:
        files += files_of_part(batch, part["partName"])
    files.sort(key=file_order)
    print("result files: %s" % [file["fileName"] for file in files], flush=True)
    rows = []
    for file in files:
        rows += read_rows(file["fileName"], download(file["downloadURL"]))
    return rows


def file_order(file: Json) -> str:
    """What the result files are sorted by."""
    return file["fileName"]


def files_of_part(batch: str, part: str) -> list[Json]:
    """The files of one part of the results, from all pages of the list."""
    files, page = [], None
    while True:
        answer = send_patiently(list_files(batch, part, page))
        files += answer["filesMetadata"]
        page = answer.get("nextPageToken")
        if not page:
            return files


def download(address: str) -> bytes:
    """A result file, from its signed address, without a key."""
    answer = requests.get(require_https(address), timeout=UPLOAD_TIMEOUT)
    answer.raise_for_status()
    return answer.content


def read_rows(name: str, content: bytes) -> list[Json]:
    """The lines of a JSONL file, or of those inside an archive. Nothing is unpacked to disk."""
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in content.splitlines() if line.strip()]
    if not name.endswith((".tar", ".tar.gz")):
        return []
    rows = []
    with tarfile.open(fileobj=io.BytesIO(content)) as archive:
        for member in sorted(archive.getmembers(), key=member_order):
            if member.isfile() and member.name.endswith(".jsonl"):
                rows += read_rows(member.name, archive.extractfile(member).read())
    return rows


def member_order(member: tarfile.TarInfo) -> str:
    """What the files in an archive are sorted by."""
    return member.name


# ---- what the results say
def judge_rows(rows: list[Json], frame_count: int) -> Json:
    """Whether every frame came once and in order, whether the block remembered, and its time."""
    answers = [find_block_answer(row) for row in rows]
    as_streamed = [stream_test.Row(None, answer, [], None, 0.0) for answer in answers]
    result = stream_test.judge(as_streamed, frame_count)
    result.pop("frames_with_errors")        # the result files do not say
    return {**result, **block_times([answer for answer in answers if answer])}


def block_times(answers: list[Json]) -> Json:
    """The block's own time, and the time from one frame to the next on the block's clock."""
    if len(answers) < 2:
        return {}
    own_times = [answer["ms"] for answer in answers]
    started_at = [answer["at"] for answer in answers]
    between = [MILLISECONDS * (later - earlier)
               for earlier, later in zip(started_at, started_at[1:])]
    return {"block_ms_middle": statistics.median(own_times), "block_ms_worst": max(own_times),
            "ms_between_frames_middle": round(statistics.median(between), 2),
            "ms_between_frames_worst": round(max(between), 1),
            "seconds_first_to_last_frame": round(max(started_at) - min(started_at), 1)}


# ---- the command line
class Watch:
    """The seconds that each step took."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.began = self.last = time.monotonic()

    def finished(self, step: str) -> None:
        """A step is done: note how long it took."""
        now = time.monotonic()
        self.seconds[step] = round(now - self.last, 1)
        self.seconds["all"] = round(now - self.began, 1)
        self.last = now
        print("%s: %.1f s" % (step, self.seconds[step]), flush=True)


def run(clip: Path, name: str, folder: Path) -> int:
    """Upload, run, fetch and judge. name: of the batch and the job. Returns 0 if all came back."""
    frame_count = stream_test.read_clip(clip).frame_count
    watch = Watch()
    upload(clip, name)
    watch.finished("upload")
    wait_for_ingest(name)
    watch.finished("ingest")
    start_once(name, name)
    about = wait_for_job(name, folder)
    watch.finished("job")
    save(folder, "job.json", {"job": about, "seconds": watch.seconds})
    save(folder, "stages.json", read_stages(name))
    if about.get("error"):
        print("the job failed: %s" % about.get("lastNotification"))
        return 1
    rows = fetch_rows(name + "-export")
    watch.finished("fetch_results")
    save(folder, "rows.json", rows)
    return report(rows, frame_count, about, watch, folder)


def report(rows: list[Json], frame_count: int, about: Json, watch: Watch, folder: Path) -> int:
    """Judge the results, print and save. Returns 0 if every frame came back in order."""
    result = {"seconds": watch.seconds,
              "roboflow_created_at": about.get("createdAt"),
              "roboflow_last_update": about.get("lastUpdate"), **judge_rows(rows, frame_count)}
    save(folder, "result.json", result)
    print_table(result)
    print("saved in %s" % folder)
    return 0 if result["whole_clip"] and result["in_order"] else 1


def print_plan(clip: Path, name: str) -> None:
    """Print every request that a real run would make."""
    size = clip.stat().st_size
    print("DRY RUN: nothing is sent.")
    show(register_video(name, clip.name), "once")
    print("\nPUT <signedURLDetails.uploadURL from that answer>   [once, not through the helper, "
          "no key]\n  <extensionHeaders from that answer>\n  the file, %d bytes, in one request"
          % size)
    show(count_batch(name), "every %d s until it says 1" % INGEST_POLL_SECONDS)
    show(start_job(name, name), "once: billed")
    show(read_job(name), "every %d s until isTerminal" % JOB_POLL_SECONDS)
    show(list_stages(name), "once")
    show(list_tasks(name, "STAGE_ID"), "once for each stage")
    show(list_parts(name + "-export"), "once")
    show(list_files(name + "-export", "PART_NAME"), "once for each part and page")
    print("\nGET <downloadURL of each result file>   [once each, not through the helper, no key]")


def read_arguments(words: list[str] | None) -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", nargs="?", type=Path, default=stream_test.DEFAULT_CLIP)
    parser.add_argument("--dry-run", action="store_true", help="print every request, send nothing")
    return parser.parse_args(words)


def main(words: list[str] | None = None) -> int:
    """Print the plan, or run it."""
    arguments: Any = read_arguments(words)
    name = "kick3d-" + uuid.uuid4().hex[:8]     # new each time: nothing is mixed or overwritten
    if arguments.dry_run:
        print_plan(arguments.clip, name)
        return 0
    require_helper()
    print("batch and job: %s" % name, flush=True)
    try:
        return run(arguments.clip, name, HERE / "out" / ("jobs_" + name))
    except CallFailed as error:
        print("STOPPED: %s" % error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
