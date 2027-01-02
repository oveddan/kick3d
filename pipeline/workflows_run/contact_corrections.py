"""What the judge of the contact step found in many runs, in one table. Free: it only reads files.

    python3 pipeline/workflows_run/contact_corrections.py FOLDER... [--json FILE]

Takes every contact_corrections.json under the folders (run.py writes one a run with
KICK3D_CONTACT_JUDGE=1). First how often each mistake came and what came of it, then every mistake
with the feedback that was added to the prompt: what fixed it is a hint for the prompt, and each row
is a case for the eval once somebody has looked at it.
"""
import argparse
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

FILE = "contact_corrections.json"  # CORRECTIONS_FILE in run.py
OUTCOMES = ("another_candidate", "fixed", "dropped", "request_failed")
RIGHT_EVENTS = ("scoring_contact", "cannot_tell")

Run = dict[str, Any]
Mistake = dict[str, Any]


def read_runs(folders: Iterable[Path]) -> list[Run]:
    """The content of every such file, with the folder of the run as `run`."""
    files = sorted({file for folder in folders for file in folder.rglob(FILE)})
    return [dict(json.loads(file.read_text()), run=str(file.parent)) for file in files]


def mistakes_of(runs: list[Run]) -> list[Mistake]:
    """One row for each contact that the judge called another event."""
    return [dict(run=run["run"], video=run["video"], shot=row["shot"],
                 event=row["first_verdict"]["event"], outcome=row["outcome"],
                 first_frame=row["first_frame"], second_frame=row["second_frame"],
                 player=row["first_verdict"]["player"], added_to_prompt=row["added_to_prompt"])
            for run in runs for row in run["shots"] if row["first_verdict"]["event"] not in RIGHT_EVENTS]


def timings_of(runs: list[Run]) -> Counter[str]:
    """How often the judge called the right contact early, on time or late. No frame was moved."""
    return Counter(row["first_verdict"]["timing"] for run in runs for row in run["shots"]
                   if row["first_verdict"]["event"] == "scoring_contact")


def table(runs: list[Run]) -> str:
    """Both parts as text."""
    mistakes = mistakes_of(runs)
    by_kind = Counter((mistake["event"], mistake["outcome"]) for mistake in mistakes)
    judged = sum(len(run["shots"]) for run in runs)
    lines = ["%d runs, %d contacts judged, %d called wrong" % (len(runs), judged, len(mistakes)), "",
             "%-14s%8s" % ("mistake", "times") + "".join("%24s" % outcome for outcome in OUTCOMES)]
    for event, times in Counter(mistake["event"] for mistake in mistakes).most_common():
        lines.append("%-14s%8d" % (event, times)
                     + "".join("%24d" % by_kind[event, outcome] for outcome in OUTCOMES))
    timings = ", ".join("%s %d" % item for item in timings_of(runs).most_common())
    lines += ["", "timing of the right ones: %s" % (timings or "none"), ""]
    for mistake in sorted(mistakes, key=lambda row: (OUTCOMES.index(row["outcome"]), row["event"])):
        lines.append("%(outcome)s | %(event)s | %(video)s shot %(shot)d | %(first_frame)s -> "
                     "%(second_frame)s | %(added_to_prompt)s" % mistake)
    return "\n".join(lines)


def main() -> None:
    """Prints the table."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--json", type=Path, help="write the mistakes there too, a list of rows")
    arguments = parser.parse_args()
    runs = read_runs(arguments.folders)
    print(table(runs))
    if arguments.json:
        arguments.json.write_text(json.dumps(mistakes_of(runs), indent=1) + "\n")


if __name__ == "__main__":
    main()
