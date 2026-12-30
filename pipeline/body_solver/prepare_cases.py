"""Writes one case a stored live run, for measurements.py (its layout is described there).

    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/prepare_cases.py

Runs the hosted motion step's own code on this laptop: on what the run gave it, which must give the
stored answer again, and once without each view that was used. No call is made.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runs  # noqa: E402


def prepare(run: runs.Run) -> str:
    """Writes the case of one run. Returns a line about it."""
    result = run.result()
    motion, given = result["motion"], result["given"]
    case = dict(clip=run.clip, run=run.name, given=given, motion=motion, at_contact=None,
                left_out=[])
    note = "refused"
    if motion.get("joints"):
        again = runs.chain_again(given, motion["fps"])
        same = again["motion"].get("joints") == motion["joints"]
        note = "the same answer again" if same else "ANOTHER ANSWER THAN STORED"
        case["at_contact"] = again["body"]["joints"]
        used = [row["shot"] for row in motion["views"] if row.get("used")]
        for hidden in used if len(used) > 2 else []:
            rest = [view for view in given if view["shot"] != hidden]
            without = runs.chain_again(rest, motion["fps"])["motion"]
            case["left_out"].append(dict(shot=hidden,
                                         motion=without if without.get("joints") else None))
    runs.CASES.mkdir(parents=True, exist_ok=True)
    (runs.CASES / ("%s__%s.json" % (run.clip, run.name))).write_text(json.dumps(case))
    return "%s %s: %s" % (run.clip, run.name, note)


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        for line in pool.map(prepare, runs.list_runs()):
            print(line)
