"""Seconds and agreement of every variant asked so far.

    python3 -B experiments/local_vs_hosted/faster_questions/score.py WORK rough|exact [--clips]
Against `now` (its first answer) on the same input, and against the frames known from labels:
strong labels (Yamal, Pulisic, Ronaldo, Serie A) and weak ones (Bellingham, Vinicius).
"""
import collections
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
CLIPS = "yamal pulisic ronaldo seriea bellingham vinicius debruyne nq".split()


def known_of(work: Path, clip: str, shot: str, known: dict[str, list[int]]) -> int | None:
    """The labelled contact frame inside this shot, if there is one."""
    recorded = json.loads((work / "inputs" / clip / ("rough_%s.json" % shot)).read_text())
    frames = recorded["inputs"]["frames"][0]
    step = frames[1] - frames[0]
    inside = [frame for frame in known.get(clip, []) if frames[0] - step <= frame <= frames[-1] + step]
    return inside[0] if inside else None


def place(values: list[float], part: float) -> float:
    """The value at this part of the sorted list."""
    return sorted(values)[min(int(part * len(values)), len(values) - 1)]


def main() -> None:
    """A line per variant; with --clips also a line per clip."""
    work, kind = Path(sys.argv[1]), sys.argv[2]
    rows = json.loads((ROOT / "pipeline/workflows_hosted/e2e/results.json").read_text())
    known = {row["clip"]: [contact["known"] for contact in row["contacts"]] for row in rows}
    weak = {row["clip"] for row in rows if row["weak_labels"]}
    answers: dict[tuple[str, int], dict[tuple[str, str], Any]] = collections.defaultdict(dict)
    failed: collections.Counter[tuple[str, int]] = collections.Counter()
    for line in (work / "answers" / (kind + ".jsonl")).open():
        row = json.loads(line)
        if row["error"]:
            failed[row["variant"], row["again"]] += 1
        else:
            answers[row["variant"], row["again"]][row["clip"], row["shot"]] = (
                row["answer"][0].get("frame"), row["seconds"], row["load"])
    first = answers["now", 0]
    truth = {key: known_of(work, *key, known) for key in first}
    near = 2 if kind == "exact" else 0
    rates = {clip: json.loads((work / "inputs" / clip / "pick.json").read_text())["inputs"]["fps"]
             for clip in CLIPS}

    def is_right(clip: str, found: int | None, frame: int) -> bool:
        """Exact: within 2 frames. Rough: the contact is in the stretch contact-exact then gets,
        2.2 seconds before the rough frame to 0.6 after it."""
        if found is None or near:
            return found is not None and abs(found - frame) <= near
        return -0.6 <= (found - frame) / rates[clip] <= 2.2

    print("variant | answers | seconds middle, 9 in 10, most | same as now: exact, <=1, <=2, <=12, "
          "one of them none | strong labels right, now on the same | weak | load")
    for (variant, again), mine in answers.items():
        gaps, lone = [], 0
        for key in mine.keys() & first.keys():
            ours, theirs = mine[key][0], first[key][0]
            if ours is None or theirs is None:
                lone += (ours is None) != (theirs is None)
                gaps += [0] if ours is theirs else []
            else:
                gaps.append(abs(ours - theirs))
        compared = len(mine.keys() & first.keys())

        def right(source: dict[tuple[str, str], Any], use_weak: bool, clip: str = "") -> str:
            """How many labelled shots of `mine` this source has right."""
            keys = [key for key in mine if truth.get(key) is not None and key in first
                    and (key[0] in weak) == use_weak and (not clip or key[0] == clip)]
            good = sum(is_right(key[0], source[key][0], truth[key]) for key in keys)
            return "%d/%d" % (good, len(keys))

        seconds = [each[1] for each in mine.values()]
        print("%s%s | %d (%d failed) | %.1f %.1f %.1f | %s of %d, none %d | %s, now %s | %s, now %s | %d-%d" % (
            variant, " again" if again else "", len(mine), failed[variant, again],
            place(seconds, 0.5), place(seconds, 0.9), max(seconds),
            " ".join(str(sum(gap <= most for gap in gaps)) for most in (0, 1, 2, 12)), compared,
            lone, right(mine, False), right(first, False), right(mine, True), right(first, True),
            min(each[2] for each in mine.values()), max(each[2] for each in mine.values())))
        if "--clips" in sys.argv:
            for clip in CLIPS:
                here = [key for key in mine if key[0] == clip]
                if here:
                    print("    %-10s %2d shots, middle %.1f s, right %s, now %s" % (
                        clip, len(here), place([mine[key][1] for key in here], 0.5),
                        right(mine, clip in weak, clip), right(first, clip in weak, clip)))


if __name__ == "__main__":
    main()
