"""Run one of the two evals on Roboflow, through the key helper.

    export KICK3D_KEYHELPER=http://127.0.0.1:PORT
    pipeline/workflow/.venv/bin/python -B experiments/contact/evals/contact/run_eval.py [contact|compare] [--limit N] [--fresh]
    ... run_eval.py [contact|compare] --dry-run [--limit N]
            prints every request with its size, sends nothing, needs no helper
    ... run_eval.py --list-decision-models
            the models and question types of every decision block the hosted service has;
            creates nothing
    ... run_eval.py [contact|compare] --check
            reads what the service offers and lets it judge the checks; creates nothing

contact   the live chain's exact-contact Workflow: contact frame within 2 frames of the hand label,
          and within 60 s
compare   the same Cases, that Workflow (Gemini Argon) beside the strips Workflow with each decision
          model (build.py, DECISIONS): the same two checks

What exists under the same name on Roboflow is used again.
Writes out/<eval>/<run>/: every answer as it came, results.json, table.md.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

# `client` lies in tools/keyhelper, `contact_report` in contact_decision_sheet, the eval_ files
# beside this one.
sys.path[:0] = [str(HERE), str(ROOT / "tools/keyhelper"),
                str(ROOT / "pipeline/workflows_hosted/contact_decision_sheet")]
import client  # noqa: E402
from eval_cases import CASES_FILE  # noqa: E402
from eval_models import BLOCK_LIST, list_models, show_models  # noqa: E402, F401
from eval_results import read_results  # noqa: E402
# The tests take `find`, `id_of_named`, `new_id`, `show_models` and `spec` from this file.
from eval_service import (  # noqa: E402, F401
    JsonObject, Service, find, id_of_named, new_id, stop)
from eval_setup import (  # noqa: E402
    check, check_bindings, find_or_make_cases, find_or_make_checks, find_or_make_dataset,
    find_or_make_eval)
from eval_spec import EVALS, binding, spec, subject  # noqa: E402, F401
from eval_table import write_results  # noqa: E402

SECONDS_IN_MINUTE = 60
# The states of a finished run
FINAL_STATES = ("completed", "partially_completed", "failed", "cancelled")
POLL_EVERY = 120                 # seconds between two looks at a run; each look is a counted call
NUMBER_OF_CASES = 48             # what build_cases.py makes


def start_run(
    service: Service,
    eval_id: str,
    workflows: list[str],
    case_ids: list[str],
    fresh: bool,
) -> str:
    """Start the run and return its id. This is what costs.

    fresh: ask the models again even if the service still has the answers of an earlier run.
    """
    executions = [{"subject": subject(workflow), "bindingSet": binding(workflow)}
                  for workflow in workflows]
    body = {"executions": executions,
            "caseSelection": {"kind": "explicit", "caseIds": case_ids}}
    if fresh:
        body["executionReuse"] = "never"
    answer = service.call("POST", "/%s/runs" % eval_id, body, save_as="run_started.json")
    return new_id(answer, "run")


def run_state(answer: JsonObject) -> str | None:
    """The state of a run, whether the answer is the run itself or holds it under "run"."""
    return answer.get("state") or (answer.get("run") or {}).get("state")


def wait_for_run(service: Service, run_path: str, run: str, minutes: float) -> str:
    """Look at the run every two minutes until it has ended. Returns its last state.

    run_path: the run's address in the service. minutes: how long to wait before giving up.
    """
    give_up_at = time.time() + minutes * SECONDS_IN_MINUTE
    last_state = None
    while True:
        state = run_state(service.call("GET", run_path, save_as="run.json"))
        if state != last_state and not service.dry_run:
            print(time.strftime("%H:%M:%S"), state, flush=True)
        last_state = state
        if state in FINAL_STATES:
            return state
        if time.time() > give_up_at:
            stop("run %s is still %s after %g minutes; it goes on at Roboflow, and can be "
                 "cancelled in the app" % (run, state, minutes))
        time.sleep(POLL_EVERY)


# ---------------------------------------------------------------- the command line

def read_arguments() -> argparse.Namespace:
    """The command line's options."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("eval", choices=EVALS, nargs="?", default="contact")
    parser.add_argument("--limit", type=int, default=NUMBER_OF_CASES, help="only the first N cases")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--list-decision-models", action="store_true")
    parser.add_argument("--fresh", action="store_true",
                        help="ask the models again even if the service still has the answers of an "
                             "earlier run")
    parser.add_argument("--run", metavar="ID",
                        help="read this run, already started, instead of starting one")
    parser.add_argument("--minutes", type=float, default=60, help="how long to wait for the run")
    options = parser.parse_args()
    if options.limit < 1:
        parser.error("--limit must be at least 1")
    return options


def run_eval(service: Service, options: argparse.Namespace) -> None:
    """Set the eval up, run it (or read the run named by --run), and write the results."""
    workflows = EVALS[options.eval].workflows
    cases = json.loads(CASES_FILE.read_text())[:options.limit]
    dataset = find_or_make_dataset(service)
    case_ids = find_or_make_cases(service, dataset, cases)
    checks = find_or_make_checks(service, options.eval)
    if not options.run:
        check_bindings(service, workflows, checks, dataset)
    eval_id = find_or_make_eval(service, options.eval, checks, dataset)

    run = options.run or start_run(
        service, eval_id, workflows, list(case_ids.values()), options.fresh)
    run_path = "/%s/runs/%s" % (eval_id, run)
    state = wait_for_run(service, run_path, run, options.minutes)
    results = read_results(service, run_path, workflows, cases, case_ids)
    if service.dry_run:
        print("%d requests besides the uploads and the waiting; nothing was sent" % service.sent)
        return
    about_run = dict(eval=eval_id, spec=checks, dataset=dataset, run=run, state=state)
    table = write_results(service.out, cases, results, about_run)
    print(table + "\nrun %s: %s\n%s" % (run, state, service.out))


def check_ready(options: argparse.Namespace) -> None:
    """Stop if the Cases or the key helper that the command needs are missing."""
    if not options.list_decision_models and not CASES_FILE.is_file():
        stop("no Cases here; first run experiments/contact/evals/contact/build_cases.py")
    if not options.dry_run and not client.available("roboflow"):
        stop("needs KICK3D_KEYHELPER=http://127.0.0.1:PORT with a running key helper that holds "
             "the Roboflow key (or use --dry-run)")


def make_service(options: argparse.Namespace, helper: str) -> Service:
    """The service, with a folder for this run's answers, named by the time it started.

    helper: the key helper's address. A dry run makes no folder.
    """
    out = HERE / "out" / options.eval / time.strftime("%Y%m%d-%H%M%S")
    if not options.dry_run:
        out.mkdir(parents=True)
    return Service(helper, options.dry_run, out)


def main() -> None:
    """Do what the command line asks for."""
    options = read_arguments()
    check_ready(options)
    helper = os.environ.get("KICK3D_KEYHELPER", "").rstrip("/")
    if options.list_decision_models and options.dry_run:
        print("GET  https://%s  0 bytes" % BLOCK_LIST)
    elif options.list_decision_models:
        list_models(helper)
    elif options.check:
        service = make_service(options, helper)
        check(service, options.eval)
        print("nothing was created; the answers are in", service.out)
    else:
        run_eval(make_service(options, helper), options)


if __name__ == "__main__":
    main()
