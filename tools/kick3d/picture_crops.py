"""The kicker cut out of the contact pictures and enlarged. In the whole picture he is often 60 pixels tall, and
whether his foot touches the ball cannot be seen. Needs OpenCV: the Python of the pipeline."""
from pathlib import Path
from typing import Any

from run_folder import RunFolder, last_event_of_each_shot
from run_pictures import CONTACT

ROUND_HIM = 0.5  # of the longer side of his box, added on every side, so that the ball is in
LONGER_SIDE = 900  # pixels of a crop
NO_AREA = "the kicker's box that the run wrote is empty or outside the picture, look at the whole picture"
NO_BOX = "the run has no box of the kicker for this shot, look at the whole picture"


class CannotCrop(Exception):
    """Why no crop was made. Nothing was written."""


def area_of_crop(box: list[float], width: int, height: int) -> tuple[int, int, int, int] | None:
    """left, top, right, bottom in pixels, or None if nothing of the box is in the picture. box: top, left, bottom,
    right in thousandths of the picture."""
    top, left, bottom, right = (part / 1000 * side for part, side in zip(box, (height, width, height, width)))
    if min(bottom, height) - max(top, 0) < 1 or min(right, width) - max(left, 0) < 1:
        return None
    more = ROUND_HIM * max(bottom - top, right - left)
    return (max(0, round(left - more)), max(0, round(top - more)),
            min(width, round(right + more)), min(height, round(bottom + more)))


def add_crops(run: RunFolder, pictures: list[dict[str, Any]], folder: Path) -> list[dict[str, Any]]:
    """The pictures, each contact picture with `crop`: the file made in `folder`, or None and `why_no_crop`."""
    folder = folder.resolve()
    for kept in (run.folder, run.pictures, run.whole_move and run.whole_move.folder):
        if kept and folder.is_relative_to(Path(kept).resolve()):
            raise CannotCrop("%s is in the folder of the run, which is left as it is: name another one" % folder)
    try:
        import cv2
    except ImportError as error:
        raise CannotCrop("--crops needs OpenCV: use pipeline/workflow/.venv/bin/python") from error
    folder.mkdir(parents=True, exist_ok=True)
    contacts = last_event_of_each_shot(run.events, "contact")
    with_crops = []
    for picture in pictures:
        if picture["kind"] != CONTACT:
            with_crops.append(picture)
            continue
        box = contacts.get(picture["shot"], {}).get("kicker_box")
        whole = cv2.imread(picture["file"]) if box else None
        if whole is None:
            with_crops.append(dict(picture, crop=None, why_no_crop="it cannot be read" if box else NO_BOX))
            continue
        area = area_of_crop(box, whole.shape[1], whole.shape[0])
        if area is None:
            with_crops.append(dict(picture, crop=None, why_no_crop=NO_AREA))
            continue
        left, top, right, bottom = area
        part = whole[top:bottom, left:right]
        scale = LONGER_SIDE / max(part.shape[:2])
        file = folder / ("crop_" + Path(picture["file"]).name)
        is_written = cv2.imwrite(str(file), cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
        with_crops.append(dict(picture, crop=str(file)) if is_written else
                          dict(picture, crop=None, why_no_crop="%s could not be written" % file))
    return with_crops
