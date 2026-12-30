"""What a line of cases.json holds. build_cases.py writes it, run_eval.py reads it."""
from pathlib import Path
from typing import TypedDict

from contact_report import FrameIndex

CASES_FOLDER = Path(__file__).resolve().parent / "cases"
CASES_FILE = CASES_FOLDER / "cases.json"


class CaseInputs(TypedDict):
    """The inputs of a Case that are not pictures."""

    numbers: list[FrameIndex]          # the frame on each tile of the film
    tile_width: int                    # pixels, without the filling round a tile
    tile_height: int
    words: str                         # a sentence that describes the shot
    strip_numbers: list[FrameIndex]    # the middle frame of each strip
    strip_width: int
    strip_height: int


class SavedPieces(TypedDict, total=False):
    """The large pictures of a film or of the strips."""

    files: list[str]                   # names in cases/
    megabytes: float                   # all of them together
    pixels: list[list[int]]            # [width, height] of each
    size: list[int]                    # of a film only: [frame width in pixels, JPEG quality]


class Case(TypedDict):
    """One kick."""

    name: str                          # such as "yamal_1"
    clip: str                          # short name of the video
    clip_name: str                     # its name in tables
    shot: int                          # number of the shot in the video
    label: str                         # "strong" or "weak": how far the hand label can be trusted
    tuned_on: bool                     # whether questions and numbers were chosen on this kick
    truth: dict[str, FrameIndex]       # {"contact_frame": the hand label}
    stored: dict[str, FrameIndex | None]       # the contact frame of the stored runs
    same_pictures_as_stored_run: bool
    film: SavedPieces
    strips: SavedPieces
    inputs: CaseInputs
