"""The same cut-outs as crops.py makes, but every picture 768 by 432 pixels. Asks nobody.

    pipeline/workflow/.venv/bin/python -B experiments/contact/contact_frame/decision_series/wide.py

Reads frames.json (written by crops.py) and the films. Writes frames_wide/<clip>_<n>/<1..24>.jpg.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# `sheet_layout` and `shots` lie in two folders of workflows_hosted, `series` beside this file.
HOSTED = HERE.parents[3] / "pipeline/workflows_hosted"
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(HOSTED / "contact_decision_sheet"), str(HOSTED / "contact_exact")]
import cv2  # noqa: E402
import shots  # noqa: E402
from series import Kick, load_kicks  # noqa: E402
from sheet_layout import ColourImage  # noqa: E402

FILM_WIDTH = 1920               # pixels; crops.py gives its windows in frames of this width
# Jev, one of the three models, refuses smaller pictures: it did not take 480 x 270 but took this.
PICTURE_WIDTH = 768
PICTURE_HEIGHT = PICTURE_WIDTH * 9 // 16      # 432: the windows are 16:9
JPEG_QUALITY = 90               # as in crops.py


def save_wide_picture(frame: ColourImage, window: list[int], path: Path) -> None:
    """Cut the window out of a video frame, make it 768 by 432 pixels and save it as a JPEG.

    window: [left, top, width, height] in pixels of the 1920-wide frame.
    """
    left, top, width, height = window
    cut_out = frame[top:top + height, left:left + width]
    # Area averaging is the better way to shrink a picture, cubic the better way to enlarge one.
    method = cv2.INTER_AREA if width > PICTURE_WIDTH else cv2.INTER_CUBIC
    picture = cv2.resize(cut_out, (PICTURE_WIDTH, PICTURE_HEIGHT), interpolation=method)
    cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


def save_kick(name: str, kick: Kick) -> None:
    """Write the pictures of one kick, numbered from 1 as the tiles of the contact sheet were."""
    film_frames = shots.film(kick["clip"]).grab(kick["frames"], FILM_WIDTH)
    folder = HERE / "frames_wide" / name
    folder.mkdir(parents=True, exist_ok=True)
    for tile_index, (frame_number, window) in enumerate(zip(kick["frames"], kick["windows"])):
        path = folder / ("%d.jpg" % (tile_index + 1))
        save_wide_picture(film_frames[frame_number], window, path)


def main() -> None:
    """Write the pictures of every kick in frames.json."""
    for name, kick in load_kicks().items():
        save_kick(name, kick)


if __name__ == "__main__":
    main()
