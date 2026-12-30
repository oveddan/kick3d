"""Cuts the inputs of contact_scenarios.py out of the stored answers of the contact comparisons.

Only record.py uses this. Of the clips that were asked, two are kept: Pulisic and Ronaldo.
"""
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

# Decoded JSON, whose shape differs from file to file.
Json = dict[str, Any]

CLIPS_KEPT = ("pulisic", "ronaldo")
CASES_KEPT = 6                          # of experiments/contact/evals/contact/cases/cases.json, the first ones
SERIES = "experiments/contact/contact_frame/decision_series"
SHEETS = "pipeline/workflows_hosted/contact_decision_sheet"
# Runs in the project's own folder, because the shots are read from stored runs that are not in git.
PRINT_SHOTS = """
import json, sys
sys.path.insert(0, "pipeline/workflows_hosted/contact_exact")
import shots
print(json.dumps({clip: shots.shots(clip) for clip in %r}))
"""


def _read_json(file: Path) -> Any:
    """Decoded content of a JSON file."""
    return json.loads(file.read_text())


def _of_kept_clips(folder: Path) -> list[Path]:
    """The answer files of the kept clips."""
    return [file for file in sorted(folder.glob("*.json"))
            if any("_%s_" % clip in file.name for clip in CLIPS_KEPT)]


def series(data_root: Path) -> Json:
    """The kicks and the stored answers of experiments/contact/contact_frame/decision_series."""
    folder = data_root / SERIES
    kicks = {name: kick for name, kick in _read_json(folder / "frames.json").items()
             if kick["clip"] in CLIPS_KEPT}
    answers = {file.name: _read_json(file) for file in _of_kept_clips(folder / "answers")}
    return {"kicks": kicks, "answers": answers}


def _shots(data_root: Path) -> dict[str, list[Json]]:
    """The picked shots of the kept clips, as pipeline/workflows_hosted/contact_exact/shots.py lists them."""
    command = [sys.executable, "-B", "-c", PRINT_SHOTS % (CLIPS_KEPT,)]
    done = subprocess.run(command, cwd=data_root, capture_output=True, text=True, check=True)
    return json.loads(done.stdout.splitlines()[-1])


def _without_long_texts(answer: Json) -> Json:
    """A stored answer without the two texts the table does not read."""
    return {key: value for key, value in answer.items()
            if key not in ("boxes_answer", "last_question")}


def sheets(data_root: Path) -> Json:
    """The shots, sheet starts and stored answers of contact_decision_sheet."""
    out = data_root / SHEETS / "out"
    starts = {name: row for name, row in _read_json(out / "offsets.json").items()
              if name.split("_")[0] in CLIPS_KEPT}
    answers = {file.name: _without_long_texts(_read_json(file)) for file in _of_kept_clips(out)}
    return {"shots": _shots(data_root), "offsets": starts, "answers": answers}


def everything(data_root: Path) -> dict[str, Json]:
    """{fixture name: content} of all inputs of contact_scenarios.py."""
    cases = _read_json(data_root / "experiments/contact/evals/contact/cases/cases.json")[:CASES_KEPT]
    return {"contact_series": series(data_root), "contact_sheets": sheets(data_root),
            "contact_cases": {"cases": cases}}
