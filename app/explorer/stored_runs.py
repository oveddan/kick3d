"""What the demo page (show.html) asks the server for: the list of stored runs, and the file of one.

Nothing is computed here: a run is a folder a finished run left, with its events in one file.
"""
import json
from pathlib import Path
from typing import Any, Iterator

PAGE_FOLDER = Path(__file__).resolve().parent
PROJECT_FOLDER = PAGE_FOLDER.parents[1]
WORKFLOW_RUNS = PROJECT_FOLDER / "pipeline/workflows_run/out"
LAPTOP_RUNS = PROJECT_FOLDER / "pipeline/live/out"
FULL_LAPTOP_RUNS = LAPTOP_RUNS / "all-clips"
PAGE_RUNS = PAGE_FOLDER / "runs"
SCENES = LAPTOP_RUNS / "scenes"

Event = dict[str, Any]  # one line of a run's file; its keys depend on its "step" (README.md)


def stored_files() -> Iterator[tuple[str, Path]]:
    """Every stored run as (name in the page's address, events file).

    A Workflow run is named after its batch and its clip, "run7-seriea"; the others after their
    folder.
    """
    for file in WORKFLOW_RUNS.glob("run*/*/events.jsonl"):
        yield f"{file.parent.parent.name}-{file.parent.name}", file
    for folder in (LAPTOP_RUNS, FULL_LAPTOP_RUNS):
        for file in folder.glob("*/events.jsonl"):
            yield file.parent.name, file
    for file in PAGE_RUNS.glob("*/recorded.jsonl"):
        yield file.parent.name, file


def file_of_run(name: str) -> Path | None:
    """The events file of the stored run with this name, or None if there is none."""
    return dict(stored_files()).get(name)


def last_event_of_each_step(file: Path) -> dict[str, Event]:
    """The last event of every step in a run's file, by the name of the step."""
    latest = {}
    for line in file.read_text().splitlines():
        # a run that is still being written can end in half a line
        try:
            event = json.loads(line)
        except ValueError:
            continue
        latest[event.get("step")] = event
    return latest


def summary_of_run(name: str, file: Path) -> dict[str, Any] | None:
    """What the page's menu shows of one run, or None if the run never got to the 3D motion.

    `frames` is the number of frames of its video: that is how the page knows the clip.
    `finished` is in seconds since 1970. The verdicts and the ball's speed are the run's own.
    """
    steps = last_event_of_each_step(file)
    cuts, motion = steps.get("cuts", {}), steps.get("body3d_seq")
    if motion is None or "frames_read" not in cuts:
        return None
    ball = steps.get("ball", {})
    return {
        "name": name,
        "finished": file.stat().st_mtime,
        "frames": cuts["frames_read"],
        "fps": cuts["fps"],
        "motion_verdict": motion["verdict"],
        "ball_verdict": ball.get("verdict"),
        "ball_launch": ball.get("launch"),
    }


def list_stored_runs() -> list[dict[str, Any]]:
    """The summaries of all stored runs that got to the 3D motion, the newest first."""
    summaries = [summary_of_run(name, file) for name, file in stored_files()]
    usable = [summary for summary in summaries if summary]
    return sorted(usable, key=lambda summary: summary["finished"], reverse=True)


def scene_dates() -> dict[str, float]:
    """When each stored scene was written, in seconds since 1970, by its name."""
    return {file.stem: file.stat().st_mtime for file in SCENES.glob("*.json")}


def newest_page_change() -> float:
    """When a file of the demo page last changed, in seconds since 1970."""
    page_files = [*PAGE_FOLDER.glob("show.*"), *PAGE_FOLDER.glob("show/*.js")]
    return max(file.stat().st_mtime for file in page_files)
