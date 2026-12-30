"""The rig on every stored run, held against the live chain with the home-made solver's yardsticks
(pipeline/body_solver/measurements.py, on the cases that pipeline/body_solver/prepare_cases.py wrote).

    experiments/body/body_rig/.venv/bin/python -B experiments/body/body_rig/compare.py [--out FILE] [--no-left-out] [--no-sizes]
                                                     [--no-smooth] [--no-shift-clocks]
                                                     [--points FOLDER] [--clip CLIP]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

import fit
from measurements import LIMBS, measure_file
from rig import Rig
from runs import CASES

FOLDER = Path(__file__).resolve().parent


def rig_engine(views, times, first_points, options: fit.Options) -> dict[str, Any]:
    """The rig as an engine of measurements.py."""
    answer = fit.fit_views(views, times, options, Rig(), first_points)
    points = np.array(answer["points"])[:, :19]
    worst = 0.0
    for upper, lower in LIMBS.values():
        for side in (0, 1):
            lengths = np.linalg.norm(points[:, upper + side] - points[:, lower + side], axis=1)
            worst = max(worst, float(np.ptp(lengths)))
    kept = ("start", "cost_of_starts", "size", "sizes", "trust", "shifts", "pictures", "kicking")
    return dict(points=points, measured=np.array(answer["measured"])[:, :19],
                seconds=answer["seconds"], limb_change_mm=round(1000 * worst, 2),
                exchanged={shot: {group: len(which) for group, which in groups.items()}
                           for shot, groups in answer["exchanged"].items()},
                **{name: answer[name] for name in kept})


def main() -> None:
    """All cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FOLDER / "results.json")
    parser.add_argument("--points", type=Path, help="keeps every run's body there, for look.py")
    parser.add_argument("--clip", default="", help="only this one")
    parser.add_argument("--no-left-out", action="store_true")
    parser.add_argument("--no-sizes", action="store_true")
    parser.add_argument("--no-smooth", action="store_true")
    parser.add_argument("--no-shift-clocks", action="store_true")
    arguments = parser.parse_args()
    options = fit.Options(not arguments.no_sizes, not arguments.no_smooth,
                          not arguments.no_shift_clocks)
    started, paths = time.time(), sorted(CASES.glob(arguments.clip + "*.json"))
    with ProcessPoolExecutor(8) as pool:
        found = list(pool.map(partial(measure_file, engine=partial(rig_engine, options=options),
                                      with_left_out=not arguments.no_left_out), paths))
    if arguments.points:
        arguments.points.mkdir(parents=True, exist_ok=True)
        for path, (_, points) in zip(paths, found):
            if points is not None:
                np.save(arguments.points / (path.stem + ".npy"), points)
    rows = [row for row, _ in found]
    # one run a line, so the file stays short and a changed run is one changed line
    arguments.out.write_text("[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n")
    print(len(found), "runs,", round(time.time() - started), "s ->", arguments.out)


if __name__ == "__main__":
    main()
