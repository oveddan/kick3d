"""Draws the body before and after over the pictures, at the instants that changed most.

    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/look.py ENGINE FOLDER [CLIP__RUN ...]

One sheet a run: a row an instant, and for each view the live chain's body (left) and the engine's
(right). A joint the chain left empty is not drawn. Orange: his left arm and leg. Blue: his right. Needs the points measure.py kept.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import body_at, body_from_event, fill_over_time, views_from_motion  # noqa: E402
from runs import CASES, POINTS, RESULTS, ROOT, VIDEO  # noqa: E402

LEFT, RIGHT, MIDDLE = (0, 140, 255), (255, 160, 0), (230, 230, 230)     # blue, green, red
BONES = [(5, 7, LEFT), (7, 9, LEFT), (11, 13, LEFT), (13, 15, LEFT), (15, 17, LEFT),
         (6, 8, RIGHT), (8, 10, RIGHT), (12, 14, RIGHT), (14, 16, RIGHT), (16, 18, RIGHT),
         (5, 6, MIDDLE), (11, 12, MIDDLE), (5, 11, MIDDLE), (6, 12, MIDDLE)]
SIDE = 300                      # pixels of a panel
INSTANTS, APART = 3, 0.06       # seconds between the instants shown


def most_changed(times, before, after):
    """The instants that changed most in the mean over the joints, some way apart."""
    change = np.linalg.norm(after - before, axis=-1)[:, 5:].mean(1)
    chosen = []
    for instant in np.argsort(-change):
        if all(abs(times[instant] - times[other]) >= APART for other in chosen):
            chosen.append(int(instant))
        if len(chosen) == INSTANTS:
            break
    return sorted(chosen), change


def panel(picture, pixels, corner, size):
    """A square cut of the picture with one body on it."""
    cut = cv2.warpAffine(picture, np.array([[SIDE / size, 0, -corner[0] * SIDE / size],
                                            [0, SIDE / size, -corner[1] * SIDE / size]]),
                         (SIDE, SIDE))
    placed = (pixels - corner) * SIDE / size
    for one, other, colour in BONES:
        ends = placed[[one, other]]
        if np.isfinite(ends).all() and np.abs(ends).max() < 5000:
            cv2.line(cut, *(tuple(int(value) for value in end) for end in ends), colour, 2,
                     cv2.LINE_AA)
    return cut


def sheet(engine, name, folder):
    """Writes the sheet of one run."""
    case = json.loads((CASES / (name + ".json")).read_text())
    times, before = body_from_event(case["motion"])
    after = np.load(POINTS / engine / (name + ".npy"))
    row = next(row for row in json.loads((RESULTS / (engine + ".json")).read_text())
               if row["clip"] == case["clip"] and row["run"] == case["run"])
    lateness = row["engine"].get("lateness") or {}
    video = cv2.VideoCapture(str(ROOT.parent / VIDEO[case["clip"]]))
    contact = {view["shot"]: view["contact"] for view in case["given"]}
    instants, change = most_changed(times, fill_over_time(times, before), after)
    rows = []
    for instant in instants:
        cells = []
        for view in views_from_motion(case["given"], case["motion"]):
            nearest = int(np.argmin(np.abs(view.times - times[instant])))
            video.set(cv2.CAP_PROP_POS_FRAMES, contact[view.shot] + int(view.offsets[nearest]))
            found, picture = video.read()
            if not found:
                continue
            if picture.shape[1] != 1920:
                picture = cv2.resize(picture, (1920, 1080))
            late = lateness.get(str(view.shot), 0) * (times[1] - times[0])
            bodies = [view.cameras.project(body_at(times, points, view.times + shift))[nearest]
                      for points, shift in ((before, 0), (after, late))]
            both = np.concatenate([bodies[0][5:], bodies[1][5:]])
            both = both[np.isfinite(both).all(1)]
            size = 1.25 * max(np.ptp(both, axis=0).max(), 40)
            corner = (both.min(0) + both.max(0)) / 2 - size / 2
            pair = np.hstack([panel(picture, body, corner, size) for body in bodies])
            text = "shot %d  %+.2f s  moved %d cm" % (view.shot, times[instant],
                                                     100 * change[instant])
            cv2.putText(pair, text, (6, 16), 0, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(pair, text, (6, 16), 0, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.line(pair, (SIDE, 24), (SIDE, SIDE), (255, 255, 255), 1)
            pair[:, -3:] = 0
            cells.append(pair)
        rows.append(np.hstack(cells))
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / (name + ".jpg")), np.vstack(rows))


if __name__ == "__main__":
    ENGINE, FOLDER = sys.argv[1], Path(sys.argv[2])
    for run in sys.argv[3:] or sorted(path.stem for path in (POINTS / ENGINE).glob("*.npy")):
        sheet(ENGINE, run, FOLDER)
        print(FOLDER / (run + ".jpg"))
