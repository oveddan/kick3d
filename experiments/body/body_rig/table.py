"""Tables of compare.py: chain / home-made solver / rig, one row a run, then one a clip.

    python3 experiments/body/body_rig/table.py [FILE.json] [--clips]
"""
import json
import sys
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent
HOME = FOLDER.parents[2] / "pipeline/body_solver/results/jointed.json"


def middle(values) -> float:
    """Median, nan for nothing."""
    values = [value for value in values if value is not None and not np.isnan(value)]
    return float(np.median(values)) if values else float("nan")


def numbers(row: dict, when: str) -> dict:
    """What the tables show of one body ("before" or "after") of one row."""
    place = 0 if when == "before" else 1
    views = [view[when] for view in row["pixels"].values()]
    hidden = [view for view in row.get("left_out") or [] if "before" in view]
    scene, check = (row["scene"] or {}).get(when), row["contact_check"][when]
    found = dict(limb=row["limbs"][when][1], px=middle([view[0] for view in views]),
                 px90=middle([view[1] for view in views]),
                 hidden=middle([view[when][0] for view in hidden]),
                 hidden90=middle([view[when][1] for view in hidden]),
                 hidden_legs=middle([view[when + "_legs"][0] for view in hidden]),
                 check=check["as named"], ankle=row["ankle_speed"][place],
                 toe=row["toe_speed"][place], jitter=row["jitter"][place])
    for what in ("all", "ankles", "toes"):
        found["scene " + what] = scene[what][0] if scene else float("nan")
        found["scene90 " + what] = scene[what][1] if scene else float("nan")
    found["naming"] = min(check, key=check.get)
    return found


def cell(values: list) -> str:
    """chain / home-made / rig."""
    shown = [value if isinstance(value, str) else "-" if value is None or np.isnan(value)
             else "%.0f" % value if abs(value) >= 20 else "%.1f" % value for value in values]
    if len(shown) == 2:
        shown.insert(1, "-")
    return " / ".join([shown[0], shown[2], shown[1]] if len(values) > 2 else shown)


def spread(rows: list, when: str) -> tuple[float, float]:
    """Kicking ankle at contact across runs with the same foot: middle and furthest, cm."""
    points = np.array([row["ankle_at_contact"][when] for row in rows], float)
    off = 100 * np.linalg.norm(points - np.nanmedian(points, 0), axis=1)
    return float(np.nanmedian(off)), float(np.nanmax(off))


def main() -> None:
    """Prints them."""
    files = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    rows = json.loads(Path(files[0] if files else FOLDER / "results.json").read_text())
    home = {(row["clip"], row["run"]): row for row in json.loads(HOME.read_text())
            if "limbs" in row} if HOME.is_file() else {}
    good, columns = [row for row in rows if "limbs" in row], [
        "limb", "px", "px90", "hidden", "hidden90", "hidden_legs", "check", "naming", "ankle",
        "toe", "jitter", "scene all", "scene ankles", "scene toes", "scene90 all"]
    table = {}
    for row in good:
        same = home.get((row["clip"], row["run"]))
        table[row["clip"], row["run"]] = [numbers(row, "before"), numbers(row, "after")] + (
            [numbers(same, "after")] if same else [])
    if "--clips" not in sys.argv:
        print("| clip, run | n, views | " + " | ".join(columns) + " | exchanged legs, arms |"
              " placed % | s |\n" + "|---" * (len(columns) + 5) + "|")
        for row in good:
            exchanged = row["engine"]["exchanged"].values()
            print("| %s %s | %d, %d | %s | %d, %d of %d | %g | %g |" % (
                row["clip"], row["run"], row["instants"], row["views"],
                " | ".join(cell([body[name] for body in table[row["clip"], row["run"]]])
                           for name in columns),
                sum(view["legs"] for view in exchanged), sum(view["arms"] for view in exchanged),
                sum(row["engine"]["pictures"].values()), row["placed"], row["seconds"]))
        for row in rows:
            if "limbs" not in row:
                print("| %s %s | refused: %s |" % (row["clip"], row["run"], row["why"][:70]))
        print()
    numeric, clips = [name for name in columns if name != "naming"], {}
    for (clip, _), three in table.items():
        clips.setdefault(clip, []).append(three)
    print("| middle over runs | " + " | ".join(numeric) + " |\n" + "|---" * (len(numeric) + 1)
          + "|")
    lines = {}
    for clip, runs in clips.items():
        runs = [three for three in runs if len(three) == max(map(len, runs))]
        lines[clip] = {name: [middle([three[which][name] for three in runs])
                              for which in range(len(runs[0]))] for name in numeric}
        print("| %s (%d) | %s |" % (clip, len(runs),
                                    " | ".join(cell(lines[clip][name]) for name in numeric)))
    width = min(len(line["px"]) for line in lines.values())
    print("| **mean of clips** | %s |" % " | ".join(
        cell([float(np.nanmean([line[name][which] for line in lines.values()]))
              for which in range(width)]) for name in numeric))
    print("\n| kicking ankle at contact, spread cm: middle, furthest | runs | |\n|---|---|---|")
    for clip in clips:
        own = [row for row in good if row["clip"] == clip]
        for foot in sorted({row["kicking"] for row in own}):
            same = [row for row in own if row["kicking"] == foot]
            others = [home[row["clip"], row["run"]] for row in same
                      if (row["clip"], row["run"]) in home]
            if len(same) > 1:
                print("| %s, %s | %d | %.1f, %.1f / %s / %.1f, %.1f |" % (
                    clip, foot.split("_")[0], len(same), *spread(same, "before"),
                    "%.1f, %.1f" % spread(others, "after") if len(others) > 1 else "-",
                    *spread(same, "after")))


if __name__ == "__main__":
    main()
