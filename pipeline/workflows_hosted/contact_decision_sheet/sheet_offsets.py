"""Works out which frames each stored last sheet shows, by comparing it with the first sheet.

Which frame the last sheet starts with was not stored. It follows from the tile that was named on
the first sheet, so there are few possible starts; the frames that both sheets show must then look
the same.
"""
import json
from typing import TypedDict

from sheet_shots import (
    KEEP, Place, Shot, first_sheet_places, key, last_sheet_places, stored_sheet_path, stretch, todo)
import cv2
import numpy as np
from sheet_layout import TileValues, comparable_tiles


class SheetStart(TypedDict):
    """Where a stored last sheet starts: an entry of out/offsets.json."""

    first: Place                   # the frame on its first tile
    off: float                     # largest difference of a frame that both sheets show
    shared: int                    # how many frames both sheets show
    next_best: float               # `off` for the second best start: how clearly the first one won


def shared_tile_differences(
    first_tiles: list[TileValues],
    last_tiles: list[TileValues],
    first_places: list[Place],
    last_places: list[Place],
) -> list[float]:
    """How different the frames look that both sheets show, one number a frame.

    first_tiles, last_tiles: comparable tiles of the two sheets. first_places, last_places: which
    frame of the stretch each tile shows. Returns mean differences in grey levels of 0 to 255.
    """
    differences = []
    for tile_on_first_sheet, place in zip(first_tiles, first_places):
        if place in last_places:
            tile_on_last_sheet = last_tiles[last_places.index(place)]
            differences.append(float(np.abs(tile_on_first_sheet - tile_on_last_sheet).mean()))
    return differences


def score_starts(
    first_tiles: list[TileValues],
    last_tiles: list[TileValues],
    frame_count: int,
) -> dict[Place, tuple[float, int]]:
    """How well each possible start of the last sheet explains the two stored sheets.

    frame_count: how many frames the stretch has.
    Returns {place of the last sheet's first frame: (largest mean difference of a frame that both
    sheets show, how many frames both show)}.
    """
    first_places = first_sheet_places(frame_count)
    # The last sheet was placed by the tile named on the first one, or, when no tile was named, by
    # the middle of the stretch. So these are all the places where it can start.
    possible_finds = [*first_places, frame_count // 2]
    scores = {}
    for found in possible_finds:
        last_places = last_sheet_places(frame_count, found)
        differences = shared_tile_differences(first_tiles, last_tiles, first_places, last_places)
        scores.setdefault(last_places[0], (max(differences), len(differences)))
    return scores


def find_start(shot: Shot) -> SheetStart:
    """Where the stored last sheet starts: the start with the smallest difference."""
    first_tiles, last_tiles = (
        comparable_tiles(cv2.imread(str(stored_sheet_path(shot, which))))
        for which in ("search", "last"))
    scores = score_starts(first_tiles, last_tiles, len(stretch(shot)))
    best, second = sorted(scores, key=lambda start: scores[start][0])[:2]
    difference, shared = scores[best]
    next_difference, _ = scores[second]
    return dict(first=best, off=round(difference, 2), shared=shared,
                next_best=round(next_difference, 2))


def offsets() -> None:
    """Find which frames each stored last sheet shows, and write out/offsets.json."""
    starts = {}
    for shot in todo():
        starts[key(shot)] = find_start(shot)
        print(key(shot), starts[key(shot)], flush=True)
    KEEP.mkdir(exist_ok=True)
    (KEEP / "offsets.json").write_text(json.dumps(starts, indent=1))
