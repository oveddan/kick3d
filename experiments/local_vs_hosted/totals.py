"""Hosted seconds from the logs of finished runs, and the chain's total with some Workflows local.

    python3 -B experiments/local_vs_hosted/totals.py SCRATCHPAD

The second total is each Serie A run's own timeline with two waits made shorter, where nothing else
runs beside them: from the last sheet-frames to the pick (kick3d-sheets), and from
kick3d-motion-further to the end (motion, ball, streaks, combine). kick3d-body runs beside the
longer view-to-numbers, so it saves nothing. Contact, cameras and joints keep the run's own time.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRATCHPAD = Path(sys.argv[1])
# measured by bench_local.py; the sheets: all 16, four at once
LOCAL_SHEETS_WALL = 1.6
LOCAL_SECONDS = {"kick3d-motion-further": 2.43, "kick3d-ball": 0.08, "kick3d-ball-streaks": 0.08,
                 "kick3d-combine": 0.01}
SERIE_A = [ROOT / "pipeline/workflows_run/out/run4/seriea", *(SCRATCHPAD / "rehearsal/seriea" / name for name in "34"),
           *(SCRATCHPAD / "early/seriea" / ("normal-%d" % number) for number in (1, 2, 3))]
OTHERS = [folder for folder in [*(ROOT / "pipeline/workflows_run/out/run4").iterdir(),
                                *(SCRATCHPAD / "early").glob("*/normal-*")]
          if folder.is_dir() and folder not in SERIE_A]


def requests_of(folder: Path) -> list[dict]:
    """The calls of a run that did not fail."""
    lines = (folder / "requests.jsonl").read_text().splitlines()
    return [row for row in map(json.loads, lines) if not row["error"]]


def table(title: str, folders: list[Path]) -> None:
    """Calls, seconds a call, and how the seconds go with the size."""
    print("\n%s: %d runs" % (title, len(folders)))
    rows = [row for folder in folders for row in requests_of(folder) if "hosted" in row["where"]]
    for name in dict.fromkeys(row["workflow"] for row in rows):
        mine = [row for row in rows if row["workflow"] == name]
        seconds = sorted(row["seconds"] for row in mine)
        print("%-24s calls %4d (%.1f a run)  least %5.1f  middle %5.1f  9 in 10 %5.1f  most %5.1f  MB %.1f"
              % (name, len(mine), len(mine) / len(folders), seconds[0], statistics.median(seconds),
                 seconds[int(0.9 * (len(seconds) - 1))], seconds[-1],
                 statistics.median(row["sent_mb"] for row in mine)))


def end(row: dict) -> float:
    """When a call ended."""
    return row["start"] + row["seconds"]


def total(folder: Path) -> dict:
    """Where the seconds of one run went, and its total with the Python-only Workflows local."""
    rows = requests_of(folder)
    of = lambda name: [row for row in rows if row["workflow"] == name]     # noqa: E731
    now = json.loads((folder / "timing.json").read_text())["seconds"]
    [pick] = of("kick3d-pick")
    frames_done = max(map(end, of("sheet-frames")))
    sheets = pick["start"] - frames_done
    shots = max(map(end, of("contact-to-camera") + of("kick3d-motion-joints") + of("kick3d-picture")
                    + of("contact-toes") + of("kick3d-contact-exact"))) - end(pick)
    tail = {name: sum(row["seconds"] for row in of(name)) for name in LOCAL_SECONDS}
    saved_tail = sum(tail[name] - LOCAL_SECONDS[name] * len(of(name)) for name in tail)
    return dict(run="/".join(folder.parts[-2:]), now=now, before=round(frames_done, 1),
                sheets=round(sheets, 1), pick=round(pick["seconds"], 1),
                shots=round(shots, 1), longest_exact=max(r["seconds"] for r in of("kick3d-contact-exact")),
                numbers=round(max(map(end, of("view-to-numbers")))
                              - min(row["start"] for row in of("view-to-numbers")), 1),
                motion=round(tail["kick3d-motion-further"], 1),
                looks=round(max(map(end, of("kick3d-ball-looks"))) - min(r["start"] for r in of("kick3d-ball-looks")), 1),
                ball_and_scene=round(sum(tail.values()) - tail["kick3d-motion-further"], 1),
                python_local=round(now - (sheets - LOCAL_SHEETS_WALL) - saved_tail, 1))


def main() -> None:
    """Prints the tables."""
    table("Serie A, the usual order", SERIE_A)
    table("The other clips, the usual order", OTHERS)
    totals = [total(folder) for folder in SERIE_A]
    print()
    for row in totals:
        print(row)
    for name in ("now", "python_local", "sheets", "pick", "shots", "motion", "looks", "ball_and_scene"):
        print(name, "middle", round(statistics.median(row[name] for row in totals), 1))


if __name__ == "__main__":
    main()
