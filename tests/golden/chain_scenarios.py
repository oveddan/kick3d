"""Scenarios for the chain runner, pipeline/workflows_run/run.py: what it asks of each Workflow, in which
order, and every file it writes, when the Workflows answer as they did in a stored run."""
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import fixture_files
import names
from scenarios import scenario

PROGRAM = Path(__file__).resolve().parent / "run_chain_with_stand_ins.py"
LONGEST_RUN = 120                   # seconds before a run counts as stuck
CLOCK_FIELDS = ("t", "seconds", "start", "ready", "first_start", "last_end", "longest", "added_up")
PLACEHOLDER = "a time"

# case: (story, options of the stand-ins and of run.py)
ONE_FAILED_CALL = {"kick3d-body": [503], "kick3d-contact-exact": [200, 400]}
ALWAYS_FAILING = {"kick3d-motion-further": [400], "kick3d-body": [503, 503],
                  "kick3d-combine": [400]}
RUNS = {
    "debruyne": ("debruyne", []),
    "seriea_failing": ("seriea_failing", []),
    "debruyne_cuts_hosted": ("debruyne", ["--cuts", "hosted"]),
    "debruyne_with_failed_calls": ("debruyne", ["--troubles", json.dumps(ONE_FAILED_CALL)]),
    "seriea_no_motion": ("seriea_failing", ["--troubles", json.dumps(ALWAYS_FAILING)]),
    "everything_refused": ("debruyne", ["--refused"]),
    "pick_fails": ("seriea_failing", ["--troubles", json.dumps({"kick3d-pick": [400]})]),
}


def _without_clock(line: dict[str, Any]) -> dict[str, Any]:
    """One event, request or summary with its own clock readings replaced; its fields all stay.

    Only the top level is touched: a "t" deeper down is data, such as when the ball was where."""
    readings = {key for key, value in line.items()
                if key in CLOCK_FIELDS and isinstance(value, (int, float))}
    cleaned = {key: PLACEHOLDER if key in readings else value for key, value in line.items()}
    if "last_event_of_step" in cleaned:
        cleaned["last_event_of_step"] = sorted(cleaned["last_event_of_step"])
    if isinstance(cleaned.get("steps"), dict):          # timing.json
        cleaned["steps"] = {name: _without_clock(row) for name, row in cleaned["steps"].items()}
    return cleaned


def _parts_of_story(story: str) -> dict[str, str]:
    """{content: its name} of the large parts of a story, to write them once and not ten times."""
    content = fixture_files.read("inputs", "chain_" + story)
    parts = {name: content[name] for name in ("motion", "body", "ball", "scene", "picks")}
    parts.update({"numbers of shot " + shot: view for shot, view in content["numbers"].items()})
    return {json.dumps(part): name for name, part in parts.items()}


def _pointing_to_story(value: Any, parts: dict[str, str]) -> Any:
    """The value with every part that is exactly a part of the story replaced by its name."""
    if not isinstance(value, (dict, list)):
        return value
    name = parts.get(json.dumps(value))
    if name:
        return "exactly the story's " + name
    if isinstance(value, dict):
        return {key: _pointing_to_story(item, parts) for key, item in value.items()}
    return [_pointing_to_story(item, parts) for item in value]


def _read_result(file: Path, folder: Path) -> Any:
    """The content of one written file: decoded if JSON, else as text (the stand-in pictures)."""
    text = file.read_text().replace(str(folder), "WORK")
    if file.suffix == ".jsonl":
        return [_without_clock(json.loads(line)) for line in text.splitlines()]
    if file.suffix == ".json":
        return _without_clock(json.loads(text))
    return text


def _run_chain(story: str, options: list[str]) -> dict[str, Any]:
    """Runs the program in a folder of its own -> exit code, requests asked, files written."""
    with tempfile.TemporaryDirectory() as made:
        folder = Path(made).resolve()
        environment = dict(os.environ, KICK3D_GOLDEN_SOURCE=str(names.SOURCE),
                           KICK3D_POSE="rfdetr", KICK3D_WHOLE_MOVE="")
        command = [sys.executable, "-B", str(PROGRAM), story, str(folder / "out"),
                   str(folder / "asked.jsonl"), *options]
        done = subprocess.run(command, env=environment, capture_output=True, text=True,
                              timeout=LONGEST_RUN)
        is_finished = (folder / "out/timing.json").exists()
        assert is_finished, "the runner broke off:\n" + done.stderr[-3000:]
        written = sorted(file for file in (folder / "out").rglob("*") if file.is_file())
        files = {str(file.relative_to(folder / "out")): _read_result(file, folder)
                 for file in written}
        asked = _read_result(folder / "asked.jsonl", folder)
    result = {"exit_code": done.returncode, "asked": asked, "files": files}
    return _pointing_to_story(result, _parts_of_story(story))


LONG_LISTS = ("events.jsonl", "requests.jsonl")
USUAL_RUNS = ("debruyne", "seriea_failing")         # recorded before the runs that point to them


def _pointing_to_lines(lines: list[Any], usual: list[Any], what: str) -> list[Any]:
    """The lines with each one that the usual run has as well replaced by its number there."""
    number_of = {json.dumps(line): number for number, line in reversed(list(enumerate(usual)))}
    return ["%s %d of the usual run" % (what, number_of[text]) if text in number_of else line
            for text, line in ((json.dumps(line), line) for line in lines)]


def _pointing_to_usual_run(result: dict[str, Any], story: str) -> dict[str, Any]:
    """A run with what it has in common with the recorded usual run of its story written shortly."""
    usual = fixture_files.read("answers", "chain.run-" + story)
    files = {name: _pointing_to_lines(content, usual["files"][name], name)
             if name in LONG_LISTS else content for name, content in result["files"].items()}
    asked = _pointing_to_lines(result["asked"], usual["asked"], "request")
    return dict(result, asked=asked, files=files)


@scenario("chain", *RUNS)
def run(case: str) -> dict[str, Any]:
    """One whole run with the jobs done one after another, so that every order is fixed."""
    story, options = RUNS[case]
    result = _run_chain(story, options)
    return result if case in USUAL_RUNS else _pointing_to_usual_run(result, story)


@scenario("chain")
def run_with_real_threads() -> dict[str, Any]:
    """With real threads: how often each Workflow is asked, and the same results.

    Not every request can be pinned here: whether the camera is followed before or after the people
    in the contact picture are known is a matter of timing."""
    result = _run_chain("debruyne", ["--threads"])
    asked = Counter("%s %s" % (line["side"], line["definition"]) for line in result["asked"])
    results = {name: result["files"][name] for name in ("scene.json", "motion.json")}
    return {"asked": dict(sorted(asked.items())), "files": sorted(result["files"]),
            "exit_code": result["exit_code"], **results}
