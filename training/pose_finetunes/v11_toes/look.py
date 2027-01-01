"""Twenty answers of one model drawn on their pictures, to be looked at before any number.

    $PYTHON look.py <model>         # writes work/look_<model>.jpg

Left limbs blue, right limbs orange. Toes are filled dots, ankles rings. The pictures are spread
over all scored clips by a rule, not picked by hand.
"""
import sys

import cv2
import numpy as np
from numpy.typing import NDArray

import places
from places import DATA, HERE, WORK
from score import Found, found_by  # before build_sets, which puts folders with another score.py on the path
from scored_pictures import Scored, load_pictures
from build_sets import LIMBS, SIDE_COLORS  # noqa: E402

PICTURES, COLUMNS, TILE = 20, 5, 420


def main(name: str) -> None:
    """Every n-th picture of the list."""
    slots, pictures = places.read(HERE / "models.json")[name]["slots"], load_pictures()
    shown = [pictures[number] for number in np.linspace(0, len(pictures) - 1, PICTURES).round().astype(int)]
    tiles = [drawn(picture, found_by(name, slots, picture)) for picture in shown]
    rows = [np.hstack(tiles[start:start + COLUMNS]) for start in range(0, PICTURES, COLUMNS)]
    cv2.imwrite(str(WORK / f"look_{name}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def drawn(picture: Scored, found: Found) -> NDArray[np.uint8]:
    """One picture made TILE pixels large."""
    image = cv2.imread(str(DATA / picture.path))
    scale = TILE / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)[:TILE, :TILE]
    tile = np.zeros((TILE, TILE, 3), np.uint8)
    tile[:small.shape[0], :small.shape[1]] = small
    spot = {joint: tuple((place[:2] * scale).astype(int).tolist()) for joint, place in found.items()}
    for side, color in SIDE_COLORS.items():
        for upper, lower in LIMBS:
            if f"{side}_{upper}" in spot and f"{side}_{lower}" in spot:
                cv2.line(tile, spot[f"{side}_{upper}"], spot[f"{side}_{lower}"], color, 1, cv2.LINE_AA)
        if f"{side}_toe" in spot:
            cv2.circle(tile, spot[f"{side}_toe"], 5, color, -1, cv2.LINE_AA)
        if f"{side}_ankle" in spot:
            cv2.circle(tile, spot[f"{side}_ankle"], 6, color, 1, cv2.LINE_AA)
    cv2.putText(tile, picture.name, (4, TILE - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


if __name__ == "__main__":
    main(sys.argv[1])
