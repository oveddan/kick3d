"""The seconds of one finished run of each clip, and what its own timeline gives with the changes.

    python3 -B .../totals_faster.py SCRATCHPAD WORK
sheets local: kick3d-sheets on the laptop: SHEETS_LOCAL seconds from the last frames to the pick.
per shot: also no wait for the whole-video question. A picked shot starts when its own label and its
rough contact are there; both are asked when its sheet is ready. Here every shot is made to wait for
the slowest label or rough contact of the clip's picked shots, as measured in WORK (the middle of
the clip is given too; the second pass, 8 requests at once), so shots that start sooner are not counted as a gain.
"""
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
SHEETS_LOCAL = 1.6  # all sheets of Serie A, four at once (../bench_local.py)
CLIPS = "yamal pulisic ronaldo seriea bellingham vinicius debruyne nq".split()


def lines(file: Path) -> list[dict[str, Any]]:
    """The rows of a .jsonl file."""
    return [json.loads(line) for line in file.open()]


def main() -> None:
    """A line per clip."""
    scratchpad, work = Path(sys.argv[1]), Path(sys.argv[2])
    seconds: dict[tuple[str, str, str], float] = {}
    for kind in ("rough", "label"):
        for row in lines(work / "answers" / (kind + ".jsonl")):
            if row["variant"] == "now" and row["again"] == 1 and not row["error"]:
                seconds[kind, row["clip"], row["shot"]] = row["seconds"]
    for clip in CLIPS:
        run = scratchpad / "early" / clip / "normal-1"
        rows = [row for row in lines(run / "requests.jsonl") if not row["error"]]
        ends = {name: max(row["start"] + row["seconds"] for row in rows if row["workflow"] == name)
                for name in ("sheet-frames", "kick3d-pick")}
        [pick] = [row for row in rows if row["workflow"] == "kick3d-pick"]
        now = json.loads((run / "timing.json").read_text())["seconds"]
        sheets_saved = pick["start"] - ends["sheet-frames"] - SHEETS_LOCAL
        shots = [str(event["shot"]) for event in lines(run / "events.jsonl")
                 if event["step"] == "pick" and event["picked"]]
        waits = sorted(max(seconds["label", clip, shot], seconds["rough", clip, shot])
                       for shot in shots)
        print("%-10s now %5.1f | sheets local %5.1f | and per shot %5.1f | pick took %.1f, a shot now "
              "waits middle %.1f most %.1f" % (
                  clip, now, now - sheets_saved, now - sheets_saved - (pick["seconds"] - waits[-1]),
                  pick["seconds"], waits[len(waits) // 2], waits[-1]))


if __name__ == "__main__":
    main()
