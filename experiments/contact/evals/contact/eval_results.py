"""Reads the answers of a finished run."""
import json
from typing import NamedTuple

from contact_report import FrameIndex, Seconds
from eval_cases import Case
from eval_service import MILLISECONDS_IN_SECOND, JsonObject, Service, find, stop


class CaseResult(NamedTuple):
    """What a Workflow answered for one Case. All None if the run has no row for it."""

    frame: FrameIndex | None = None
    seconds: Seconds | None = None
    row: JsonObject | None = None      # as the service gave it


# What a run gives: {Workflow: {case name: result}}
RunResults = dict[str, dict[str, CaseResult]]


def read_executions(service: Service, run_path: str, workflows: list[str]) -> list[JsonObject]:
    """The run's executions, one a Workflow, in the order the service gives them."""
    executions = service.call("GET", run_path + "/executions", save_as="executions.json")["items"]
    if service.dry_run:
        return [{"id": "EXECUTION%d" % index} for index in range(len(workflows))]
    if len(executions) != len(workflows):
        stop("%d Workflows were asked and %d came back; the answers are in %s"
             % (len(workflows), len(executions), service.out))
    return executions


def workflow_of(
    service: Service,
    execution: JsonObject,
    index: int,
    workflows: list[str],
    already_found: RunResults,
) -> str:
    """Which Workflow an execution ran.

    index: the execution's place in the list; used in a dry run, where the executions are made up.
    already_found: the Workflows of the executions before this one.
    """
    if len(workflows) == 1:
        workflow = workflows[0]
    else:
        # The service gives the Workflow's name somewhere in the execution.
        text = json.dumps(execution)
        workflow = next((name for name in workflows if name in text), None)
    if workflow is None or workflow in already_found:
        if not service.dry_run:
            stop("cannot tell which execution is which Workflow; the answers are in %s"
                 % service.out)
        workflow = workflows[index]
    return workflow


def frame_from_delta(truth: FrameIndex, delta: float | None) -> FrameIndex | None:
    """The contact frame a Workflow gave, or None if it gave none.

    The service does not give the frame itself but `signedDelta`: the answer less the hand label.
    A frame below 0 is the Workflow's -1, which stands for "no frame".
    """
    if delta is None:
        return None
    frame = round(truth + delta)
    return frame if frame >= 0 else None


def read_case_result(row: JsonObject, truth: FrameIndex) -> CaseResult:
    """The result in a Case's row. truth: the hand-labelled frame."""
    milliseconds = find(row, "latencyMs")
    seconds = None if milliseconds is None else round(milliseconds / MILLISECONDS_IN_SECOND, 1)
    return CaseResult(frame_from_delta(truth, find(row, "signedDelta")), seconds, row)


def case_name_of(row: JsonObject, names: dict[str, str]) -> str | None:
    """The name of the Case a row is about, or None if it is not one of ours. names: {id: name}."""
    # The Case's id stands under one of these keys.
    possible_ids = (row.get("caseId"), row.get("id"), find(row, "caseId"))
    return next((names[case_id] for case_id in possible_ids if case_id in names), None)


def read_execution(
    service: Service,
    execution_path: str,
    workflow: str,
    names: dict[str, str],
    truths: dict[str, FrameIndex],
) -> dict[str, CaseResult]:
    """The results of one Workflow: {case name: result}.

    names: {case id: case name}. truths: {case name: hand-labelled frame}.
    """
    service.call("GET", execution_path + "/results/overview", save_as="overview_%s.json" % workflow)
    results = {}
    for row in service.all_rows(execution_path + "/cases", save_as="cases_%s" % workflow):
        name = case_name_of(row, names)
        if name:
            results[name] = read_case_result(row, truths[name])
    return results


def read_results(
    service: Service,
    run_path: str,
    workflows: list[str],
    cases: list[Case],
    case_ids: dict[str, str],
) -> RunResults:
    """Every answer of a finished run. case_ids: {case name: id}."""
    names = {case_id: name for name, case_id in case_ids.items()}
    truths = {case["name"]: case["truth"]["contact_frame"] for case in cases}
    results = {}
    for index, execution in enumerate(read_executions(service, run_path, workflows)):
        workflow = workflow_of(service, execution, index, workflows, results)
        execution_path = run_path + "/executions/%s" % execution["id"]
        results[workflow] = read_execution(service, execution_path, workflow, names, truths)
    return results
