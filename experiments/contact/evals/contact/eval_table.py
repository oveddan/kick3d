"""Scores a run beside the stored runs, and writes table.md and results.json."""
import json
from pathlib import Path
from typing import NotRequired, TypedDict

from contact_report import NEAR_FRAMES, FrameIndex, Seconds
from eval_cases import Case
from eval_results import CaseResult, RunResults
from eval_service import JsonObject
from eval_spec import WORKFLOWS


class ComparedAnswer(TypedDict):
    """A Workflow's answer for a Case beside the stored one."""

    frame: FrameIndex | None
    seconds: Seconds | None
    row: JsonObject | None             # the Case's row as the service gave it
    stored: FrameIndex | None          # the frame of the stored run on the same pictures


# A row of results.json. The last three keys are those of WORKFLOWS, each there if it was run.
ResultRow = TypedDict("ResultRow", {
    "name": str,                       # of the Case
    "label": str,                      # "strong" or "weak"
    "truth": FrameIndex,               # the hand-labelled frame
    "kick3d-contact-exact-film": NotRequired[ComparedAnswer],
    "kick3d-contact-gemini-decision-2-film": NotRequired[ComparedAnswer],
    "kick3d-contact-gpt-6-luna-film": NotRequired[ComparedAnswer],
})


def is_near(frame: FrameIndex | None, case: Case) -> bool:
    """Whether a frame lies within 2 frames of the Case's hand label. No frame does not."""
    return frame is not None and abs(frame - case["truth"]["contact_frame"]) <= NEAR_FRAMES


def stored_frame(workflow: str, case: Case) -> FrameIndex | None:
    """The frame of the stored run on the same pictures, or None if there is no such run."""
    return case["stored"].get(WORKFLOWS[workflow].stored_run)


def clip_groups(cases: list[Case]) -> list[tuple[str, list[Case]]]:
    """[(title, its Cases)], one for each clip."""
    groups = []
    for clip in dict.fromkeys(case["clip"] for case in cases):
        of_clip = [case for case in cases if case["clip"] == clip]
        weak = " (weak labels)" if of_clip[0]["label"] == "weak" else ""
        groups.append((of_clip[0]["clip_name"] + weak, of_clip))
    return groups


def table_cell(workflow: str, group: list[Case], results: dict[str, CaseResult]) -> str:
    """Right answers of a Workflow on some Cases as "2/3", then the stored run's as "(3)"."""
    right = sum(is_near(results.get(case["name"], CaseResult()).frame, case) for case in group)
    cell = "%d/%d" % (right, len(group))
    if WORKFLOWS[workflow].stored_run:
        cell += " (%d)" % sum(is_near(stored_frame(workflow, case), case) for case in group)
    return cell


def result_table(cases: list[Case], results: RunResults) -> str:
    """The scores as a Markdown table: a line for each clip, the strong labels, and all Cases."""
    lines = [
        "Contact frame within %d frames of the hand label. In brackets the stored run on the same "
        "pictures." % NEAR_FRAMES,
        "",
        "| clip | " + " | ".join(results) + " |",
        "|---" * (len(results) + 1) + "|",
    ]
    strong = [case for case in cases if case["label"] == "strong"]
    groups = [*clip_groups(cases), ("**strong labels**", strong), ("**all**", cases)]
    for title, group in groups:
        cells = [table_cell(workflow, group, results[workflow]) for workflow in results]
        lines.append("| %s | %s |" % (title, " | ".join(cells)))
    return "\n".join(lines) + "\n"


def result_row(case: Case, results: RunResults) -> ResultRow:
    """A Case with every Workflow's answer beside the stored one."""
    row = dict(name=case["name"], label=case["label"], truth=case["truth"]["contact_frame"])
    for workflow in results:
        result = results[workflow].get(case["name"], CaseResult())
        row[workflow] = dict(frame=result.frame, seconds=result.seconds, row=result.row,
                             stored=stored_frame(workflow, case))
    return row


def write_results(
        out: Path, cases: list[Case], results: RunResults, about_run: JsonObject) -> str:
    """Write table.md and results.json to the run's folder. Returns the table.

    about_run: the run's ids and state, which stand at the top of results.json.
    """
    table = result_table(cases, results)
    (out / "table.md").write_text(table)
    rows = [result_row(case, results) for case in cases]
    (out / "results.json").write_text(json.dumps(dict(about_run, rows=rows), indent=1))
    return table
