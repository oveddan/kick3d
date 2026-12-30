"""Prints the tables of a results file (measurements.py): before > after.

    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/table.py [FILE.json]
"""
import json
import sys
from pathlib import Path

import numpy as np


def pair(values) -> str:
    """Middle / 90th percentile."""
    return "/".join("%g" % value for value in values)


def main() -> None:
    """The tables, as markdown."""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results") / "jointed.json"
    rows = json.loads(path.read_text())
    print("| clip, run | n, views | limb % mid/worst | pictures px, middle view mid/p90 | worst view"
          " p90 | own check cm | nearest naming | ankle, toe m/s | standing foot cm | placed % |"
          " changed mid/leg | s |\n" + "|---" * 12 + "|")
    for row in rows:
        name = "%s %s" % (row["clip"], row["run"])
        if "limbs" not in row:
            print("| %s | refused: %s |" % (name, row["why"][:60]))
            continue
        cells = []
        for when in ("before", "after"):
            pixels = np.array([view[when] for view in row["pixels"].values()])
            check = row["contact_check"][when]
            cells.append((pair(row["limbs"][when]), pair(np.round(np.median(pixels, 0), 1)),
                          "%g" % pixels[:, 1].max(), str(check["as named"]),
                          min(check, key=check.get)))
        joined = " | ".join("%s > %s" % (one, other) for one, other in zip(*cells))
        print("| %s | %d, %d | %s | %g > %g, %g > %g | %g > %g | %g | %d/%d | %g |" % (
            name, row["instants"], row["views"], joined, *row["ankle_speed"], *row["toe_speed"],
            *row["jitter"], row["placed"], row["changed_middle"], row["changed_leg"],
            row["seconds"]))
    print("\n| clip, run | shift ms | scene, all | ankles | toes | exactly same time, all |\n"
          + "|---" * 6 + "|")
    for row in rows:
        if row.get("scene"):
            scene = row["scene"]
            print("| %s %s | %d | %s |" % (row["clip"], row["run"], scene["shift_ms"], " | ".join(
                "%s > %s" % (pair(scene["before"][what]), pair(scene["after"][what]))
                for what in ("all", "ankles", "toes", "all_same_time"))))
    print("\n| clip, run | view left out: px mid/p90, all joints | knees to toes |\n"
          + "|---" * 3 + "|")
    for row in rows:
        left_out = [view for view in row.get("left_out") or [] if "before" in view]
        if left_out:
            print("| %s %s | %s | %s |" % (row["clip"], row["run"], "; ".join(
                "%s: %s > %s" % (view["shot"], pair(view["before"]), pair(view["after"]))
                for view in left_out), "; ".join(
                "%s > %s" % (pair(view["before_legs"]), pair(view["after_legs"]))
                for view in left_out)))
    print("\n| clip | runs | kicking ankle at contact, spread cm (middle, furthest) |\n"
          + "|---" * 3 + "|")
    for clip in dict.fromkeys(row["clip"] for row in rows):
        own = [row for row in rows if row["clip"] == clip and "limbs" in row]
        feet = {row["kicking"] for row in own}
        for foot in sorted(feet):
            same = [row for row in own if row["kicking"] == foot]
            if len(same) < 2:
                continue
            cells = []
            for when in ("before", "after"):
                points = np.array([row["ankle_at_contact"][when] for row in same], float)
                off = 100 * np.linalg.norm(points - np.nanmedian(points, 0), axis=1)
                cells.append("%.0f, %.0f" % (np.nanmedian(off), np.nanmax(off)))
            print("| %s, %s | %d | %s > %s |" % (clip, foot, len(same), *cells))


if __name__ == "__main__":
    main()
