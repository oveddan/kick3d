"""Does a Workflow remember the frame before, with Roboflow's Buffer and Cache blocks?

    pipeline/workflow/.venv/bin/python -B experiments/cloud_video/buffer_memory_test.py local [--frames 400]
        runs the definition over the start of the clip in the engine on this machine, no calls

    export KICK3D_KEYHELPER=http://127.0.0.1:PORT
    pipeline/workflow/.venv/bin/python -B experiments/cloud_video/buffer_memory_test.py save
        saves the Workflow in the workspace, once: it cannot be changed from here afterwards
    pipeline/workflow/.venv/bin/python -B experiments/cloud_video/buffer_memory_test.py job
        uploads the clip and runs one Cloud Job on every frame: this is billed
    pipeline/workflow/.venv/bin/python -B experiments/cloud_video/buffer_memory_test.py judge out/buffer_...
        judges the saved results of a run again, no calls

The same job compares three memories: a variable in a Python block's code, the Buffer block, and
the Cache blocks. See README.md.
"""
import argparse
import collections
import json
import statistics
import sys
import uuid
from pathlib import Path
from typing import Any

import cloud_jobs_test
from through_helper import (HERE, ROOT, WORKSPACE, Call, CallFailed, Json, print_table,
                            require_helper, save, send)

sys.path.insert(0, str(ROOT / "pipeline/workflows_hosted/video"))
import stream_test  # noqa: E402

WORKFLOW = "kick3d-buffer-memory"
CLIP = HERE / "out/source-h264.mp4"
CACHE_KEY = "frame_before"
LOCAL_FRAMES = 400
LEAST_POLL_SECONDS = 60
LONGEST_WAIT = 4500                 # seconds: two Python blocks may take twice as long as one
SAME_BRIGHTNESS = 1e-9
MILLISECONDS = 1000                 # in a second
MEMORIES = {                        # {memory: (output, entry with the frame before, difference)}
    "in_block": ("measured", "in_block_previous_frame", "in_block_difference"),
    "buffer": ("compared", "buffer_previous_frame", "buffer_difference"),
    "cache": ("compared", "cache_previous_frame", "cache_difference")}


# ---- the definition
def python_block(block_type: str, description: str, inputs: list[str], outputs: list[str],
                 code_file: str, function: str) -> Json:
    """A custom Python block. Its inputs are wired to other steps, its outputs are dictionaries."""
    return {
        "type": "DynamicBlockDefinition",
        "manifest": {
            "type": "ManifestDescription", "block_type": block_type, "description": description,
            "inputs": {name: {"type": "DynamicInputDefinition",
                              "selector_types": ["step_output_image" if name == "image"
                                                 else "step_output"]} for name in inputs},
            "outputs": {name: {"type": "DynamicOutputDefinition", "kind": ["dictionary"]}
                        for name in outputs}},
        "code": {"type": "PythonCode", "run_function_code": (HERE / code_file).read_text(),
                 "run_function_name": function, "imports": []}}


def definition(size: stream_test.Size) -> Json:
    """Shrink, measure, buffer and cache get, compare, cache set. size: what to shrink to."""
    small = "$steps.small.image"
    blocks = [
        python_block("Measure", "Mean brightness of one frame.", ["image"], ["measured"],
                     "measure_block.py", "measure"),
        python_block("Compare", "Compares a frame with the one before, which it is given.",
                     ["measured", "last_two", "cached"], ["compared", "to_store"],
                     "compare_block.py", "compare")]
    steps = [
        stream_test.shrink_step(size),
        {"type": "Measure", "name": "measure", "image": small},
        {"type": "roboflow_core/buffer@v1", "name": "last_two",
         "data": "$steps.measure.measured", "length": 2, "pad": True},
        {"type": "roboflow_core/cache_get@v1", "name": "get_before", "image": small,
         "key": CACHE_KEY},
        {"type": "Compare", "name": "compare", "measured": "$steps.measure.measured",
         "last_two": "$steps.last_two.output", "cached": "$steps.get_before.output"},
        {"type": "roboflow_core/cache_set@v1", "name": "set_before", "image": small,
         "key": CACHE_KEY, "value": "$steps.compare.to_store"}]
    return {"version": "1.0", "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "dynamic_blocks_definitions": blocks, "steps": steps,
            "outputs": [stream_test.json_output("measured", "$steps.measure.measured"),
                        stream_test.json_output("compared", "$steps.compare.compared")]}


def definition_for(clip: Path) -> Json:
    """The definition, with the size that this clip's frames are shrunk to."""
    size = stream_test.read_clip(clip).size
    return definition(stream_test.shrunk_size(size, stream_test.DEFAULT_WIDTH))


# ---- on this machine
def run_locally(clip: Path, frame_limit: int) -> list[Json]:
    """One engine, kept for all frames, as a video pipeline keeps it."""
    sys.path.insert(0, str(ROOT / "pipeline/workflows_local"))
    import av
    import engine
    from datetime import datetime, timezone
    kept_engine = engine.start(definition_for(clip))
    rows = []
    with av.open(str(clip)) as video:
        for frame_number, frame in enumerate(video.decode(video=0), start=1):
            if frame_number > frame_limit:
                break
            about = {"video_identifier": "local", "frame_number": frame_number,
                     "frame_timestamp": datetime.now(timezone.utc)}
            image = {"type": "numpy_image", "value": frame.to_ndarray(format="bgr24"),
                     "video_metadata": about}
            rows += kept_engine.run(runtime_parameters={"image": [image]},
                                    serialize_results=True)
    return engine.plain(rows)


# ---- on Roboflow's side
def save_workflow(clip: Path) -> int:
    """Save the definition in the workspace. In the body, as pipeline/workflows_hosted/save.py does."""
    specification = definition_for(clip)
    config = json.dumps({"specification": specification}, separators=(",", ":"))
    kept = send(Call("POST", "/%s/createWorkflow" % WORKSPACE, body={
        "name": WORKFLOW, "url": WORKFLOW, "template": "{}", "config": config}))["workflows"]
    is_same = json.loads(kept["config"])["specification"] == specification
    print("saved as %s; the definition that came back is %s"
          % (kept["url"], "the same" if is_same else "NOT the same"))
    return 0 if is_same and kept["url"] == WORKFLOW else 1


def run_job(clip: Path) -> int:
    """Upload, run one job, fetch and judge, with the steps of cloud_jobs_test.py."""
    # its functions read these when they are called
    cloud_jobs_test.WORKFLOW = WORKFLOW
    cloud_jobs_test.JOB_POLL_SECONDS = cloud_jobs_test.INGEST_POLL_SECONDS = LEAST_POLL_SECONDS
    cloud_jobs_test.LONGEST_WAIT = LONGEST_WAIT
    name = "kick3d-" + uuid.uuid4().hex[:8]
    folder = HERE / "out" / ("buffer_" + name)
    print("batch and job: %s" % name, flush=True)
    watch = cloud_jobs_test.Watch()
    cloud_jobs_test.upload(clip, name)
    watch.finished("upload")
    cloud_jobs_test.wait_for_ingest(name)
    watch.finished("ingest")
    cloud_jobs_test.start_once(name, name)
    about = cloud_jobs_test.wait_for_job(name, folder)
    watch.finished("job")
    save(folder, "job.json", {"job": about, "seconds": watch.seconds})
    save(folder, "stages.json", cloud_jobs_test.read_stages(name))
    if about.get("error"):
        print("the job failed: %s" % about.get("lastNotification"))
        return 1
    rows = cloud_jobs_test.fetch_rows(name + "-export")
    watch.finished("fetch_results")
    save(folder, "rows.json", rows)
    save(folder, "job.json", {"job": about, "seconds": watch.seconds})
    return report(folder, clip)


# ---- what the results say
def parsed(value: Any) -> Any:
    """An output, which a table of results may hold as JSON text."""
    return json.loads(value) if isinstance(value, str) else value


def judge(rows: list[Json], frame_count: int) -> Json:
    """Whether every frame came once and in order, which memory held the frame before, and where
    the two blocks ran."""
    outputs = [{name: parsed(row.get(name)) for name in ("measured", "compared")} for row in rows]
    good = [output for output in outputs if output["measured"] and output["compared"]]
    frames = [output["measured"]["frame"] for output in good]
    brightness_of = {output["measured"]["frame"]: output["measured"]["brightness"]
                     for output in good}
    result = {"frames_in_file": frame_count, "rows": len(rows), "rows_with_both_answers": len(good),
              "once_each_and_in_order": frames == list(range(1, frame_count + 1)),
              "both_blocks_name_the_same_frame": all(
                  output["measured"]["frame"] == output["compared"]["frame"]
                  == output["compared"]["buffer_newest_frame"] for output in good)}
    for memory in MEMORIES:
        result[memory] = judge_memory(good, memory, brightness_of)
    for block in ("measured", "compared"):
        result["runs_of_" + block] = places([output[block] for output in good])
    pairs = [(output["measured"]["loaded"], output["compared"]["region"]) for output in good]
    result["blocks_in_different_regions"] = sum(
        output["measured"]["region"] != output["compared"]["region"] for output in good)
    result["measure_sandbox_and_compare_region"] = {
        "%s, %s" % pair: count for pair, count in collections.Counter(pairs).most_common()}
    return {**result, **times(good)}


def judge_memory(good: list[Json], memory: str, brightness_of: dict[int, float]) -> Json:
    """How often this memory held the frame before, out of all frames but the first."""
    output_name, previous_name, difference_name = MEMORIES[memory]
    steps = right = right_difference = 0
    first_wrong = None
    for output in good:
        frame, answer = output["measured"]["frame"], output[output_name]
        if frame == 1:
            continue
        steps += 1
        if answer[previous_name] == frame - 1:
            right += 1
        elif first_wrong is None:
            first_wrong = frame
        before, difference = brightness_of.get(frame - 1), answer[difference_name]
        if before is not None and difference is not None:
            true_difference = output["measured"]["brightness"] - before
            right_difference += abs(difference - true_difference) < SAME_BRIGHTNESS
    return {"steps": steps, "right": right, "share": round(right / steps, 4) if steps else None,
            "right_difference": right_difference, "first_wrong_frame": first_wrong}


def places(answers: list[Json]) -> Json:
    """How many frames each sandbox answered: {region and load id: count}."""
    counts = collections.Counter("%s %s" % (answer["region"], answer["loaded"])
                                 for answer in answers)
    return dict(counts.most_common())


def times(good: list[Json]) -> Json:
    """The blocks' own time, and the time from one frame to the next on the first block's clock."""
    if len(good) < 2:
        return {}
    started_at = [output["measured"]["at"] for output in good]
    between = [MILLISECONDS * (later - earlier)
               for earlier, later in zip(started_at, started_at[1:])]
    measure_to_compare = [MILLISECONDS * (output["compared"]["at"] - output["measured"]["at"])
                          for output in good]
    return {"ms_between_frames_middle": round(statistics.median(between), 1),
            "ms_between_frames_worst": round(max(between), 1),
            "ms_measure_to_compare_middle": round(statistics.median(measure_to_compare), 1),
            "seconds_first_to_last_frame": round(max(started_at) - min(started_at), 1)}


def report(folder: Path, clip: Path) -> int:
    """Judge the saved rows of a job, print and save. Returns 0 if the buffer was always right."""
    rows = json.loads((folder / "rows.json").read_text())
    job = json.loads((folder / "job.json").read_text())
    result = judge(rows, stream_test.read_clip(clip).frame_count)
    seconds = job["seconds"]
    result.update(seconds=seconds, billing=job["job"].get("billing"),
                  results_a_second=round(len(rows) / seconds["job"], 2))
    save(folder, "result.json", result)
    print_table(result)
    return exit_code(result)


def exit_code(result: Json) -> int:
    """0 if all frames came back in order and the buffer always held the frame before."""
    is_right = result["buffer"]["steps"] and result["buffer"]["right"] == result["buffer"]["steps"]
    return 0 if is_right and result["once_each_and_in_order"] else 1


# ---- the command line
def main(words: list[str] | None = None) -> int:
    """Run what was asked for."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("local", "save", "job", "judge"))
    parser.add_argument("folder", nargs="?", type=Path, help="for judge: the folder of a run")
    parser.add_argument("--clip", type=Path, default=CLIP)
    parser.add_argument("--frames", type=int, default=LOCAL_FRAMES, help="for local")
    arguments = parser.parse_args(words)
    if arguments.action == "local":
        result = judge(run_locally(arguments.clip, arguments.frames), arguments.frames)
        print_table(result)
        return exit_code(result)
    if arguments.action == "judge":
        if arguments.folder is None:
            parser.error("judge needs the folder of a run")
        return report(arguments.folder, arguments.clip)
    require_helper()
    try:
        return save_workflow(arguments.clip) if arguments.action == "save" else run_job(
            arguments.clip)
    except CallFailed as error:
        print("STOPPED: %s" % error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
