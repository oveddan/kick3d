"""Draws the body over the pictures at the instants the rig changed most: for each view the live
chain's body, the home-made solver's and the rig's.

    pipeline/workflow/.venv/bin/python -B experiments/body/body_rig/look.py POINTS_FOLDER RESULTS.json FOLDER [CLIP__RUN ...]

POINTS_FOLDER is what `compare.py --points` kept. Orange: his left arm and leg. Blue: his right.
The pictures are broadcast footage: keep the sheets out of git.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline/body_solver"))
import look as home_look  # noqa: E402
from evidence import body_at, body_from_event, fill_over_time, views_from_motion  # noqa: E402
from runs import CASES, POINTS, RESULTS, ROOT, VIDEO  # noqa: E402

SIDE = home_look.SIDE


def clocks(rows: list, case: dict, name: str) -> dict:
    """What a fit added to the clock of every view, pictures, by shot."""
    row = next((row for row in rows if (row["clip"], row["run"]) == (case["clip"], case["run"])
                and "engine" in row), None)
    return row["engine"].get(name) or {} if row else {}


def sheet(run: str, points_folder: Path, rows: list, home_rows: list, folder: Path) -> None:
    """Writes the sheet of one run: a row an instant, a block a view."""
    case = json.loads((CASES / (run + ".json")).read_text())
    times, chain = body_from_event(case["motion"])
    rig, home = np.load(points_folder / (run + ".npy")), np.load(POINTS / "jointed" / (run + ".npy"))
    bodies = [("chain", chain, {}), ("home", home, clocks(home_rows, case, "lateness")),
              ("rig", rig, clocks(rows, case, "shifts"))]
    video = cv2.VideoCapture(str(ROOT.parent / VIDEO[case["clip"]]))
    contact = {view["shot"]: view["contact"] for view in case["given"]}
    instants, change = home_look.most_changed(times, fill_over_time(times, chain), rig)
    lines = []
    for instant in instants:
        cells = []
        for view in views_from_motion(case["given"], case["motion"]):
            nearest = int(np.argmin(np.abs(view.times - times[instant])))
            video.set(cv2.CAP_PROP_POS_FRAMES, contact[view.shot] + int(view.offsets[nearest]))
            found, picture = video.read()
            if not found:
                continue
            picture = cv2.resize(picture, (1920, 1080))
            drawn = [view.cameras.project(body_at(
                times, points, view.times + late.get(str(view.shot), 0) * (times[1] - times[0])
                ))[nearest] for _, points, late in bodies]
            every = np.concatenate([body[5:] for body in drawn])
            every = every[np.isfinite(every).all(1)]
            size = 1.25 * max(np.ptp(every, axis=0).max(), 40)
            corner = (every.min(0) + every.max(0)) / 2 - size / 2
            panels = np.hstack([home_look.panel(picture, body, corner, size) for body in drawn])
            for number, (name, _, _) in enumerate(bodies):
                text = name if number else "chain  shot %d %+.2f s, rig moved it %d cm" % (
                    view.shot, times[instant], 100 * change[instant])
                for colour, thick in ((255, 255, 255), 3), ((0, 0, 0), 1):
                    cv2.putText(panels, text, (number * SIDE + 6, 16 + 16 * (number > 0)), 0, 0.45,
                                colour, thick, cv2.LINE_AA)
            panels[:, -4:] = 0
            cells.append(panels)
        lines.append(np.hstack(cells))
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / (run + ".jpg")), np.vstack(lines))


if __name__ == "__main__":
    KEPT, FOUND, OUT = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    HOME = json.loads((RESULTS / "jointed.json").read_text())
    for one in sys.argv[4:] or sorted(path.stem for path in KEPT.glob("*.npy")):
        sheet(one, KEPT, FOUND, HOME, OUT)
        print(OUT / (one + ".jpg"))
