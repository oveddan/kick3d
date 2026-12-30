"""The pick's variants: seconds a clip, and the shots picked against those of `now`.

    python3 -B experiments/local_vs_hosted/faster_questions/score_pick.py WORK
"""
import collections
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402


def main() -> None:
    """A line per variant."""
    work = Path(sys.argv[1])
    rows = json.loads((score.ROOT / "pipeline/workflows_hosted/e2e/results.json").read_text())
    known = {row["clip"]: [contact["known"] for contact in row["contacts"]] for row in rows}
    picked: dict[tuple[str, int], dict[str, set[int]]] = collections.defaultdict(dict)
    seconds: dict[tuple[str, int], dict[str, float]] = collections.defaultdict(dict)
    for line in (work / "answers/pick.jsonl").open():
        row = json.loads(line)
        if row["error"]:
            print("failed", row["variant"], row["clip"], row["error"][:150])
            continue
        answer, name = row["answer"], (row["variant"], row["again"])
        if row["variant"].startswith("pick-no-judge"):
            shots = {number for number, each in enumerate(answer) if each["kick_seen"]}
        else:
            shots = {each["shot"] for each in answer[0]["picks"] if each["picked"]}
        picked[name][row["clip"]], seconds[name][row["clip"]] = shots, row["seconds"]
    first = picked["now", 0]
    for name, mine in picked.items():
        times = list(seconds[name].values())
        changes = {clip: "+%s -%s" % (sorted(shots - first[clip]), sorted(first[clip] - shots))
                   for clip, shots in mine.items() if clip in first and shots != first[clip]}
        lost = [(clip, shot) for clip, shots in mine.items() for shot in first.get(clip, set()) - shots
                if score.known_of(work, clip, str(shot), known) is not None]
        print("%s%s | %d clips | middle %.1f most %.1f s | %s | picks %d, now %d | %s | labelled lost %s" % (
            name[0], " again" * name[1], len(mine), score.place(times, 0.5), max(times),
            {clip: round(value) for clip, value in seconds[name].items()},
            sum(map(len, mine.values())), sum(len(first[clip]) for clip in mine if clip in first),
            changes, lost))


if __name__ == "__main__":
    main()
