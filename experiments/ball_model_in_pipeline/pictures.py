"""Pictures of the difference, in out/pictures (match footage: not in git).

    KICK3D_DATA=CHECKOUT_WITH_THE_RUNS pipeline/workflow/.venv/bin/python -B experiments/ball_model_in_pipeline/pictures.py [CLIP ...]

paths.png           both ball paths from above, one panel a clip
CLIP_sheet_N.jpg    where the two paths are apart or only one has a place: a row an instant; for each view one crop round
                    today's place (blue circle) and one round the new one's (orange). A thin square is that model's own find.
"""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

import compare
import measures
import swap

sys.path[:0] = [str(swap.ROOT / "pipeline"), str(swap.ROOT / "pipeline/live")]
from pitchcam.camera import Camera  # noqa: E402

PICTURES = compare.OUT / "pictures"
TAGS = ("current", "new")
COLORS = {"current": "#257de0", "new": "#f47230"}
COLORS_BGR = {"current": (224, 125, 37), "new": (48, 114, 244)}
HALF_CROP, CELL = 70, 300  # pixels
ROWS_ON_SHEET, MOST_INSTANTS, MOST_VIEWS = 7, 21, 3


def folders_of(move: compare.Move) -> dict[str, Path]:
    """Both detectors' folders of a move, if they were made with the detectors that swap.MODELS names now."""
    folders = {tag: compare.OUT / "whole" / move.name / tag for tag in TAGS}
    for tag, folder in folders.items():
        swap.check_detector(folder, tag)
    return folders


def draw_paths(moves: list) -> None:
    """Both paths from above, meters, on one scale within a panel."""
    if not moves:
        print("no move is finished with both detectors: no paths.png")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    across = 4
    figure, axes = plt.subplots(-(-len(moves) // across), across, figsize=(17, 4.6 * -(-len(moves) // across)), squeeze=False)
    for axis in axes.flat[len(moves):]:
        axis.axis("off")
    for move, axis in zip(moves, axes.flat):
        folders = folders_of(move)
        for tag, size in zip(TAGS, (34, 9)):
            places = measures.places_of(measures.read(folders[tag] / "ball.json"))
            points = np.array([places[step] for step in sorted(places)]).reshape(-1, 3)
            axis.scatter(points[:, 1], points[:, 0], s=size, color=COLORS[tag], linewidths=0, label={"current": "today's detector", "new": "new detector"}[tag])
            if 0 in places:
                axis.scatter(places[0][1], places[0][0], s=110, facecolors="none", edgecolors="#191919", linewidths=1.2)
        axis.plot([-3.66, 3.66], [0, 0], color="#191919", linewidth=3)
        axis.set_title(move.clip, loc="left", fontsize=12, color="#191919")
        axis.set_aspect("equal", adjustable="datalim")
        axis.grid(color="#e6e6e6", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=8, colors="#666666")
        axis.spines[:].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", frameon=False, ncol=2, fontsize=11)
    figure.suptitle("The ball's path from above, both detectors (meters; black bar: the goal; ring: the shot)", x=0.01, ha="left", fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(PICTURES / "paths.png", dpi=110)


def cameras_of(folder: Path) -> dict:
    """{view: {picture: camera}}."""
    stored = pickle.loads((folder / "long_cams.pkl").read_bytes())
    return {int(shot): {int(frame): Camera(float(one["focal"]), np.array(one["rotation"], float), np.array(one["position"], float),
                                           tuple(one.get("size", (1920, 1080))), float(one["k1"])) for frame, one in entry["cams"].items()}
            for shot, entry in stored.items()}


def steps_to_show(places: dict) -> list[int]:
    """Where the paths are clearly apart, or only one has a place; evenly thinned."""
    both = measures.apart(*(places[tag] for tag in TAGS))
    steps = sorted({step for step, meters in both.items() if meters > measures.CLEARLY_APART}
                   | (set(places["current"]) ^ set(places["new"])))
    return steps if len(steps) <= MOST_INSTANTS else [steps[round(at)] for at in np.linspace(0, len(steps) - 1, MOST_INSTANTS)]


def crop_of(picture: np.ndarray, middle: np.ndarray, marks: list, words: str) -> np.ndarray:
    """A cell: the crop, enlarged, with its marks [(pixel, tag, half width of a square or None for a circle)]."""
    left, top = (int(np.clip(middle[axis] - HALF_CROP, 0, picture.shape[1 - axis] - 2 * HALF_CROP)) for axis in (0, 1))
    scale = CELL / (2 * HALF_CROP)
    cell = cv2.resize(picture[top:top + 2 * HALF_CROP, left:left + 2 * HALF_CROP], (CELL, CELL), interpolation=cv2.INTER_CUBIC)
    for pixel, tag, half in marks:
        x_in, y_in = (int((pixel[axis] - corner) * scale) for axis, corner in ((0, left), (1, top)))
        if half is None:
            cv2.circle(cell, (x_in, y_in), 34 if tag == "current" else 28, COLORS_BGR[tag], 2)
        else:
            reach = int(half * scale)
            cv2.rectangle(cell, (x_in - reach, y_in - reach), (x_in + reach, y_in + reach), COLORS_BGR[tag], 1)
    cv2.putText(cell, words, (5, 16), 0, 0.45, (0, 0, 0), 3)
    cv2.putText(cell, words, (5, 16), 0, 0.45, (255, 255, 255), 1)
    return cell


def shown_on(look: dict) -> dict[str, tuple[int, list[str]]]:
    """For each detector's cell: the picture, and the detectors whose finds were made in that picture. The two can have
    looked at different pictures for one instant. One that did not look is shown on the other's."""
    frames = {tag: look[tag]["frame"] for tag in TAGS if tag in look}
    of_cell = {tag: frames.get(tag, next(iter(frames.values()))) for tag in TAGS} if frames else {}
    return {tag: (frame, [finder for finder in frames if frames[finder] == frame]) for tag, frame in of_cell.items()}


def draw_sheets(move: compare.Move, title: str) -> None:
    """The contact sheets of one run, in files that start with `title`."""
    from finish import stored_video
    folders = folders_of(move)
    places = {tag: measures.places_of(measures.read(folder / "ball.json")) for tag, folder in folders.items()}
    steps = steps_to_show(places)
    print(move.clip, "instants that differ:", len(steps))
    if not steps:
        return
    cameras, source, looks = cameras_of(folders["current"]), stored_video(move.state["video"]), {}
    for tag, folder in folders.items():
        for row in measures.read(folder / "sightings.json"):
            looks.setdefault((row["shot"], round(row["t"] / measures.STEP_SECONDS)), {})[tag] = row
    rows = []
    for step in steps:
        cells = []
        for shot in move.state["shots"]:
            look = looks.get((shot, step), {})
            inside = {}
            for cell_tag, (frame, finders) in shown_on(look).items():
                if frame not in cameras[shot]:
                    continue
                marks, middles = [], {}
                for tag in TAGS:
                    if step in places[tag]:
                        middles[tag] = cameras[shot][frame].project(np.array([places[tag][step]]))[0]
                        marks.append((middles[tag], tag, None))
                    if tag in finders:
                        marks += [(find["xy"], tag, 7 if tag == "current" else 9) for find in look[tag].get("finds", [])]
                middle = middles.get(cell_tag)
                if middle is not None and 0 <= middle[0] < 1920 and 0 <= middle[1] < 1080:
                    inside[cell_tag] = (frame, middle, marks)
            if not inside:
                continue
            grabbed = source.grab([frame for frame, _, _ in inside.values()])
            for tag in TAGS:
                if tag in inside:
                    frame, middle, marks = inside[tag]
                    cells.append(crop_of(grabbed[frame], middle, marks, "%+.2f s view %d %s" % (step * measures.STEP_SECONDS, shot, tag)))
                else:
                    cells.append(np.full((CELL, CELL, 3), 60, np.uint8))
        cells = cells[:2 * MOST_VIEWS]
        if cells:
            rows.append(np.hstack([*cells, *[np.zeros((CELL, CELL, 3), np.uint8)] * (2 * MOST_VIEWS - len(cells))]))
    for start in range(0, len(rows), ROWS_ON_SHEET):
        name = "%s_sheet_%d.jpg" % (title.replace(" ", "_"), start // ROWS_ON_SHEET + 1)
        cv2.imwrite(str(PICTURES / name), np.vstack(rows[start:start + ROWS_ON_SHEET]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    PICTURES.mkdir(parents=True, exist_ok=True)
    moves = [move for move in compare.first_of_each(compare.moves())
             if all((folder / "ball.json").exists() for folder in folders_of(move).values())]
    if len(sys.argv) > 1:  # runs by name, also those that are not the newest of their clip
        for move in compare.moves():
            if move.name in sys.argv[1:]:
                draw_sheets(move, "%s %s" % (move.clip, move.name))
        return
    draw_paths(moves)
    for move in moves:
        draw_sheets(move, move.clip)


if __name__ == "__main__":
    main()
