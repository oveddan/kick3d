"""What the two evals test and check, in the form in which the service takes it."""
import json
from pathlib import Path
from typing import NamedTuple

from contact_report import NEAR_FRAMES
from eval_service import MILLISECONDS_IN_SECOND, JsonObject

HERE = Path(__file__).resolve().parent
LONGEST_CASE_SECONDS = 60        # that still passes; the stored runs took 24 to 68

# ---- The Workflows and what they are fed ----
DATASET = "kick3d contact frames"
# {input of the Workflow: input of the Case}, for those that take frames and those that take strips
FRAME_INPUTS = {
    "film": "film", "film_2": "film_2", "film_3": "film_3", "film_4": "film_4",
    "numbers": "numbers", "tile_width": "tile_width", "tile_height": "tile_height",
    "words": "words",
}
STRIP_INPUTS = {
    "film": "strips", "film_2": "strips_2", "numbers": "strip_numbers",
    "tile_width": "strip_width", "tile_height": "strip_height",
}


class TestedWorkflow(NamedTuple):
    """How a Workflow is fed, and what it is compared with."""

    inputs: dict[str, str]             # {input of the Workflow: input of the Case}
    stored_run: str | None             # the stored run on the same pictures (a key of Case.stored)


# The names are those of the files written by build.py.
WORKFLOWS = {
    "kick3d-contact-exact-film": TestedWorkflow(FRAME_INPUTS, "exact"),
    "kick3d-contact-gemini-decision-2-film": TestedWorkflow(STRIP_INPUTS, "strips"),
    "kick3d-contact-gpt-6-luna-film": TestedWorkflow(STRIP_INPUTS, None),
}


class Eval(NamedTuple):
    """One of the two evals."""

    name: str                          # on Roboflow
    workflows: list[str]               # keys of WORKFLOWS


# By the name on the command line.
EVALS = {
    "contact": Eval("kick3d contact frame", ["kick3d-contact-exact-film"]),
    "compare": Eval("kick3d contact Argon against decision models", list(WORKFLOWS)),
}
# What the dataset was made with, before the 40-megapixel limit was known. Cases also carry film_2,
# film_3, film_4 and strips_2, which the service takes without a declaration.
PICTURE_INPUTS = ("film", "strips")
PLAIN_INPUTS = ("numbers", "tile_width", "tile_height", "words",
                "strip_numbers", "strip_width", "strip_height")
DATASET_INPUTS = [
    *({"name": name, "type": "InferenceImage"} for name in PICTURE_INPUTS),
    *({"name": name, "type": "WorkflowParameter"} for name in PLAIN_INPUTS),
]


def frame_check() -> JsonObject:
    """The check that the contact frame lies near the hand label."""
    return {
        "id": "contact-frame", "name": "Contact within %d frames" % NEAR_FRAMES,
        "output": "contact-frame", "semanticType": "numeric", "checkKind": "outcome",
        "groundTruth": {"kind": "path", "path": "$.contact_frame"},
        "evaluator": {"type": "numeric@1"},
        "passRule": {"measurement": "absoluteDelta", "operator": "<=", "value": NEAR_FRAMES},
    }


def time_check() -> JsonObject:
    """The check that a Case does not take too long."""
    budget = {"maxLatencyMs": LONGEST_CASE_SECONDS * MILLISECONDS_IN_SECOND}
    return {
        "id": "latency", "name": "Within %d s" % LONGEST_CASE_SECONDS,
        "semanticType": "latency", "checkKind": "runtime",
        "evaluator": {"type": "latency@1", "config": budget},
        "passRule": {"measurement": "latencyOverBudgetMs", "operator": "<=", "value": 0},
    }


def spec(which: str) -> JsonObject:
    """The checks of an eval ("contact" or "compare") in the form the service takes."""
    name = EVALS[which].name
    spec_id = name.replace(" ", "-").lower()
    contact_output = {
        "id": "contact-frame", "name": "Contact frame", "kind": "numeric",
        "description": "Number of the video frame in which the foot meets the ball; "
                       "-1 when none was given.",
    }
    return {"schemaVersion": "workflow-evals/spec/v1", "id": spec_id + "-v1", "specId": spec_id,
            "name": name, "inputs": DATASET_INPUTS, "checks": [frame_check(), time_check()],
            "outputs": [contact_output]}


def subject(workflow: str) -> JsonObject:
    """A Workflow to be tested: its name and its whole definition."""
    definition = json.loads((HERE / (workflow + ".json")).read_text())
    return {"kind": "inline", "subjectKey": workflow, "manifest": definition}


def binding(workflow: str) -> JsonObject:
    """Which input of a Case goes to which input of the Workflow, and where the frame is read."""
    inputs = {}
    for workflow_input, case_input in WORKFLOWS[workflow].inputs.items():
        inputs[workflow_input] = {"kind": "path", "path": "$." + case_input}
    frame = {"kind": "path", "path": "$[0].contact_frame"}
    return {"schemaVersion": "workflow-evals/binding-set/v1", "id": workflow + "-bindings",
            "inputs": inputs, "outputs": {"contact-frame": {"value": frame}}}


def dataset_body() -> JsonObject:
    """The description with which the dataset is made."""
    truth = {"path": "cases[].groundTruth.contact_frame", "valueKind": "numeric"}
    return {
        "name": DATASET,
        "description": "Frames of one shot as tiles of one picture; "
                       "the truth is the hand-labelled frame of contact.",
        "inputs": DATASET_INPUTS, "groundTruthContract": [truth],
    }
