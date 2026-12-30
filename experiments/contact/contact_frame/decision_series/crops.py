"""Cut the frames of each stored contact sheet out of the film again, as separate large pictures.

A contact sheet is one picture of 24 numbered tiles. Each tile is a video frame, cropped around the
kicker. The crop windows of that run were not stored, so this script recovers them: it searches
each frame for the place that looks like the tile, then cuts the same window from the larger film.

Runs offline, on stored files only:
    pipeline/workflow/.venv/bin/python -B experiments/contact/contact_frame/decision_series/crops.py

Writes, beside this file:
    frames/<clip>_<shot number>/<1..24>.jpg   the pictures, in time order
    frames.json                               frame numbers, windows, and how well each kick matched

The same frame is used at several sizes, and names say which one a pixel belongs to:
    sent       the size the frames had when the sheet was made (for example 1280 wide)
    film       1920 wide; the pictures are cut from this one
    tile       the size of a tile on the sheet
    working    the tile's size, or a quarter of it in the quick first pass of the search
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple, TypedDict

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

# `sheet`, `sheet_layout` and `shots` are scripts in other folders, not an installed package,
# so their folders have to be on the import path before they can be imported.
sys.dont_write_bytecode = True
sys.path[:0] = [
    str(ROOT / "pipeline/workflows_hosted/contact_decision_sheet"),
    str(ROOT / "pipeline/workflows_hosted/contact_exact"),
]
import sheet  # noqa: E402
import shots  # noqa: E402
from sheet_layout import (  # noqa: E402
    CELL_WIDTH,
    ROWS_HIDDEN_BY_NUMBER,
    TILE_HEIGHT,
    TILE_WIDTH,
    TILES_PER_SHEET,
    ColourImage,
    cut_tile,
)

# Crop windows, as made by `windows` in pipeline/workflows_hosted/contact_exact/pictures.py.
WINDOW_SHAPE_WIDTH = 16  # every window is 16:9
WINDOW_SHAPE_HEIGHT = 9
FILM_WIDTH = 1920  # width the film frames are read at
SMALLEST_WINDOW_WIDTH = 400  # narrowest window that run allowed, in film pixels

# The search for the window. These values were chosen by hand; no comparison is recorded.
FULL_SCALE = 1  # compare at the tile's own size
QUICK_SCALE = 0.25  # compare at a quarter of it: faster and less exact
QUICK_WIDTH_STEP = 8  # the quick pass tries every 8th width, in sent pixels
FINE_WIDTH_REACH = 10  # the fine pass tries this many sent pixels either side of the quick answer
PROBE_TILES = (3, 12, 20)  # tile indexes (from 0) that judge a width: early, middle, late
DOES_NOT_FIT = 1e9  # difference given to a width that is impossible; far above any real one

# The pictures written out. The README fixes these limits.
SMALLEST_PICTURE_WIDTH = CELL_WIDTH  # no smaller than on the sheet
LARGEST_PICTURE_WIDTH = 768
JPEG_QUALITY = 90

WORKERS = 3  # kicks handled at the same time


# --- Types: units, and the records passed between the steps ---

SentPixels = int  # a length in a sent frame
FractionalSentPixels = float  # a place in a sent frame that can fall between two pixels
FrameNumber = int  # counts from 0 at the start of the clip's film


class Size(NamedTuple):
    """Width and height in pixels; the variable's name says of which picture."""

    width: int
    height: int


class Window(NamedTuple):
    """A crop window in a film frame, in film pixels."""

    left: int
    top: int
    width: int
    height: int


class Match(NamedTuple):
    """The crop window's top left corner in a sent frame, and how well it reproduces the tile."""

    difference: float  # per colour value: 0 (identical) to 255, or DOES_NOT_FIT
    left: FractionalSentPixels
    top: FractionalSentPixels


class SheetFrame(NamedTuple):
    """One tile of a sheet, with the whole video frame it was cropped from at both sizes."""

    tile: ColourImage  # without its white border
    film_frame: ColourImage
    sent_frame: ColourImage


class FilmGeometry(NamedTuple):
    """Sizes in the film frames of one kick."""

    film: Size
    window: Size
    film_pixels_per_sent_pixel: float


class Kick(TypedDict):
    """The keys used here of a labelled kick, as listed by `sheet.todo()`."""

    clip: str
    n: int  # the shot's number in the clip
    truth: FrameNumber  # the labelled contact frame


class KickEntry(TypedDict):
    """One kick in frames.json."""

    clip: str
    n: int
    label: FrameNumber
    frames: list[FrameNumber]
    picture: tuple[int, int]  # width and height of the saved pictures
    tile_difference: float  # of the worst tile
    windows: list[list[int]]  # [left, top, width, height] of each frame


# --- Sizes and resizing, used by several steps ---


def clamp(value: int, lowest: int, highest: int) -> int:
    """The value, moved to the nearest end if it lies outside lowest..highest."""
    return min(max(value, lowest), highest)


def height_of_window(window_width: int, frame_height: int) -> int:
    """Height of a 16:9 window of this width, but never taller than the frame.

    Both arguments and the result are pixels of the same frame, sent or film.
    """
    height = round(window_width * WINDOW_SHAPE_HEIGHT / WINDOW_SHAPE_WIDTH)
    return min(frame_height, height)


def interpolation_for(width_before: float, width_after: float) -> int:
    """The OpenCV resize method: area for shrinking, cubic for enlarging and for equal widths."""
    if width_before > width_after:
        return cv2.INTER_AREA
    return cv2.INTER_CUBIC


def shrink_to_width(film_frame: ColourImage, width: SentPixels) -> ColourImage:
    """The frame made this many pixels wide, keeping its proportions."""
    height = round(width * film_frame.shape[0] / film_frame.shape[1])
    return cv2.resize(film_frame, (width, height), interpolation=cv2.INTER_AREA)


# --- Reading what was stored about a kick ---


def read_sent_width(kick_name: str) -> SentPixels:
    """Width of the frames that were sent when this kick's sheet was made."""
    cases = json.loads((ROOT / "experiments/contact/evals/contact/cases/cases.json").read_text())
    case = next(case for case in cases if case["name"] == kick_name)
    return case["film"]["size"][0]  # "size" is [width, JPEG quality]


def read_frame_numbers(kick: Kick) -> list[FrameNumber]:
    """Film frame numbers of the sheet's tiles, in tile order."""
    # The sheet shows consecutive frames out of a longer stretch of the shot. offsets.json
    # says at which place in that stretch (counted from 0) the first tile is.
    offsets = json.loads((sheet.KEEP / "offsets.json").read_text())
    first_place = offsets[sheet.key(kick)]["first"]
    return sheet.stretch(kick)[first_place:first_place + TILES_PER_SHEET]


def read_tiles(kick_name: str, tile_count: int) -> list[ColourImage]:
    """The first tile_count tiles of the kick's stored sheet, in order."""
    sheet_picture = cv2.imread(str(shots.OUT / "exact" / (kick_name + "_last_sheet.jpg")))
    return [cut_tile(sheet_picture, tile_index) for tile_index in range(tile_count)]


def check_same_size(film_frames: list[ColourImage]) -> None:
    """Stop if the frames differ in size: the film is measured once, on the kick's first frame."""
    shapes = {film_frame.shape for film_frame in film_frames}
    if len(shapes) > 1:
        raise ValueError(f"the film changes size within one kick: {sorted(shapes)}")


def read_film_frames(clip: str, frame_numbers: list[FrameNumber]) -> list[ColourImage]:
    """The numbered frames of the clip's film, 1920 pixels wide, in the order asked for."""
    frames_by_number = shots.film(clip).grab(frame_numbers, FILM_WIDTH)
    film_frames = [frames_by_number[frame_number] for frame_number in frame_numbers]
    check_same_size(film_frames)
    return film_frames


def read_sheet_frames(kick: Kick, frame_numbers: list[FrameNumber]) -> list[SheetFrame]:
    """The tiles of the kick's stored sheet, in order, each with its video frame at both sizes."""
    kick_name = sheet.key(kick)
    tiles = read_tiles(kick_name, len(frame_numbers))
    film_frames = read_film_frames(kick["clip"], frame_numbers)
    sent_width = read_sent_width(kick_name)
    sent_frames = [shrink_to_width(film_frame, sent_width) for film_frame in film_frames]
    return [SheetFrame(*parts) for parts in zip(tiles, film_frames, sent_frames)]


# --- Finding where in a frame a tile was cropped from ---


def scale_frame_to_tile(
    sent_frame: ColourImage, sent_window: Size, working_scale: float
) -> ColourImage:
    """Resize a whole frame so that the crop window becomes exactly as big as the tile.

    The tile is a resized crop. With the whole frame resized by the same amount, the players are
    equally big in both and the tile can be laid straight onto the frame.
    """
    frame_height, frame_width = sent_frame.shape[:2]
    # Sent pixels -> tile pixels (tile size / window size) -> working pixels (working_scale).
    scaled_width = round(frame_width * TILE_WIDTH / sent_window.width * working_scale)
    scaled_height = round(frame_height * TILE_HEIGHT / sent_window.height * working_scale)
    interpolation = interpolation_for(sent_window.width, TILE_WIDTH * working_scale)
    return cv2.resize(sent_frame, (scaled_width, scaled_height), interpolation=interpolation)


def prepare_tile(tile: ColourImage, working_scale: float) -> tuple[ColourImage, int]:
    """Scale the tile like the frame and cut off the rows with its number, which is not in the film.

    Returns (the rest of the tile, how many rows were cut off), both at the working scale.
    """
    if working_scale != FULL_SCALE:
        scaled_size = (round(TILE_WIDTH * working_scale), round(TILE_HEIGHT * working_scale))
        tile = cv2.resize(tile, scaled_size, interpolation=cv2.INTER_AREA)
    skipped_rows = round(ROWS_HIDDEN_BY_NUMBER * working_scale)
    return tile[skipped_rows:], skipped_rows


def fits_inside(tile: ColourImage, scaled_frame: ColourImage) -> bool:
    """Whether the tile is no taller and no wider than the frame."""
    tile_height, tile_width = tile.shape[:2]
    frame_height, frame_width = scaled_frame.shape[:2]
    return tile_height <= frame_height and tile_width <= frame_width


def best_match(tile: ColourImage, scaled_frame: ColourImage) -> tuple[float, tuple[int, int]]:
    """Slide the tile over every position in the frame and pick the one that looks most alike.

    The tile must fit inside the frame. Returns (difference, (left, top)): the typical difference
    per colour value (0 to 255, 0 is identical), and the tile's corner in pixels of scaled_frame.
    """
    # Each position scores the sum of the squared colour differences: the lowest is the best.
    scores = cv2.matchTemplate(scaled_frame, tile, cv2.TM_SQDIFF)
    lowest_score, _, position, _ = cv2.minMaxLoc(scores)
    # Sum of squares -> root mean square, so that scores at both scales mean the same.
    # KNOWN ISSUE (2026-12-28): for a near-perfect match, rounding inside OpenCV may give a score
    # just below zero. The root is then a complex number, which cannot be compared with others.
    difference = (lowest_score / tile.size) ** 0.5
    return difference, position


def to_sent_pixels(
    position: tuple[int, int], skipped_rows: int, sent_window: Size, working_scale: float
) -> tuple[FractionalSentPixels, FractionalSentPixels]:
    """Turn the (left, top) where the tile was found into the window's (left, top) when sent."""
    scaled_left, scaled_top_below_number = position
    # The window itself starts higher than the match, by the rows cut off with the number.
    scaled_top = scaled_top_below_number - skipped_rows
    # Working pixels -> tile pixels (/ working_scale) -> sent pixels (window size / tile size).
    left = scaled_left / working_scale * sent_window.width / TILE_WIDTH
    top = scaled_top / working_scale * sent_window.height / TILE_HEIGHT
    return left, top


def match_tile_to_frame(
    tile: ColourImage, sent_frame: ColourImage, window_width: SentPixels, quick: bool
) -> Match:
    """Find where in a frame a tile was cropped from, supposing the crop was window_width wide.

    quick: compare at a quarter of the tile's size, which is faster and less exact.
    Returns the best place. If the tile is larger than the resized frame, so that this width is
    impossible, returns a Match with the difference DOES_NOT_FIT and the corner at 0, 0.
    """
    working_scale = QUICK_SCALE if quick else FULL_SCALE
    sent_window = Size(window_width, height_of_window(window_width, sent_frame.shape[0]))
    scaled_frame = scale_frame_to_tile(sent_frame, sent_window, working_scale)
    tile_to_find, skipped_rows = prepare_tile(tile, working_scale)
    if not fits_inside(tile_to_find, scaled_frame):
        return Match(DOES_NOT_FIT, 0, 0)

    difference, position = best_match(tile_to_find, scaled_frame)
    left, top = to_sent_pixels(position, skipped_rows, sent_window, working_scale)
    return Match(difference, left, top)


# --- Finding the width of the crop window: one sheet uses one width for all its tiles ---


def best_width(widths: list[SentPixels], probes: list[SheetFrame], quick: bool) -> SentPixels:
    """The width whose windows look most like the tiles; the first one listed if several tie."""

    def mean_difference(window_width: SentPixels) -> float:
        """Over the probes: 0 is identical, huge if a tile does not fit (see DOES_NOT_FIT)."""
        matches = [
            match_tile_to_frame(probe.tile, probe.sent_frame, window_width, quick)
            for probe in probes
        ]
        return np.mean([match.difference for match in matches])

    return min(widths, key=mean_difference)


def find_window_width(frames: list[SheetFrame]) -> SentPixels:
    """Find the width of the sheet's crop window: a quick search, then a fine one near its answer.

    frames: all frames of the sheet, in tile order.
    """
    # KNOWN ISSUE (2026-12-28): a sheet with fewer than 21 tiles stops here with an IndexError,
    # because the last probe is tile index 20. Every stored sheet has 24.
    probes = [frames[tile_index] for tile_index in PROBE_TILES]
    sent_width = frames[0].sent_frame.shape[1]
    smallest_width = round(SMALLEST_WINDOW_WIDTH * sent_width / FILM_WIDTH)  # film -> sent pixels

    # The whole frame is always tried too, even if the steps do not land on it.
    quick_widths = [*range(smallest_width, sent_width, QUICK_WIDTH_STEP), sent_width]
    quick_answer = best_width(quick_widths, probes, quick=True)

    narrowest = max(smallest_width, quick_answer - FINE_WIDTH_REACH)
    widest = min(sent_width, quick_answer + FINE_WIDTH_REACH)
    fine_widths = list(range(narrowest, widest + 1))
    return best_width(fine_widths, probes, quick=False)


# --- Cutting the windows out of the film ---


def measure_film(frame: SheetFrame, sent_window_width: SentPixels) -> FilmGeometry:
    """Work out the sizes in film pixels. Any frame of the kick will do: all are the same size."""
    film_height, film_width = frame.film_frame.shape[:2]
    film_pixels_per_sent_pixel = film_width / frame.sent_frame.shape[1]
    window_width = min(film_width, round(sent_window_width * film_pixels_per_sent_pixel))
    window_height = height_of_window(window_width, film_height)
    return FilmGeometry(
        film=Size(film_width, film_height),
        window=Size(window_width, window_height),
        film_pixels_per_sent_pixel=film_pixels_per_sent_pixel,
    )


def place_window(match: Match, geometry: FilmGeometry) -> Window:
    """The crop window in the film frame, from the place found in the sent frame."""
    film, window, film_pixels_per_sent_pixel = geometry
    left = round(match.left * film_pixels_per_sent_pixel)
    top = round(match.top * film_pixels_per_sent_pixel)
    # Rounding can push the window a little over the frame's edge: move it back inside.
    return Window(
        left=clamp(left, 0, film.width - window.width),
        top=clamp(top, 0, film.height - window.height),
        width=window.width,
        height=window.height,
    )


def cut_window(film_frame: ColourImage, window: Window) -> ColourImage:
    """A view into the film frame, not a copy."""
    bottom = window.top + window.height
    right = window.left + window.width
    return film_frame[window.top:bottom, window.left:right]


def difference_from_tile(crop: ColourImage, tile: ColourImage) -> float:
    """Check a crop against its tile: the mean colour difference (0 to 255, 0 is identical)."""
    remade_tile = cv2.resize(crop, (TILE_WIDTH, TILE_HEIGHT), interpolation=cv2.INTER_AREA)
    # Floats, because subtracting bytes would wrap round below zero.
    remade_rows = remade_tile[ROWS_HIDDEN_BY_NUMBER:].astype(float)
    difference = np.abs(remade_rows - tile[ROWS_HIDDEN_BY_NUMBER:]).mean()
    return round(float(difference), 2)


# --- Saving the pictures ---


def picture_size(window: Window) -> Size:
    """The size to save a window at: its own size, unless too small or too large."""
    width = clamp(window.width, SMALLEST_PICTURE_WIDTH, LARGEST_PICTURE_WIDTH)
    height = round(width * window.height / window.width)  # keeps the window's proportions
    return Size(width, height)


def resize_for_saving(crop: ColourImage, window: Window) -> ColourImage:
    """The crop at the size to save it. window: where the crop was cut."""
    size = picture_size(window)
    if size.width == window.width:
        return crop
    interpolation = interpolation_for(window.width, size.width)
    return cv2.resize(crop, size, interpolation=interpolation)


# --- One kick from start to end, then all of them ---


def recut_frames(
    frames: list[SheetFrame], sent_window_width: SentPixels, folder: Path
) -> tuple[list[Window], list[float]]:
    """Cut every frame's window out of the film and save it, as 1.jpg, 2.jpg, ... in the folder.

    Returns (the windows, how much each cut picture differs from its tile), in tile order.
    """
    geometry = measure_film(frames[0], sent_window_width)
    folder.mkdir(parents=True, exist_ok=True)

    windows = []
    differences = []
    for tile_number, frame in enumerate(frames, start=1):
        match = match_tile_to_frame(frame.tile, frame.sent_frame, sent_window_width, quick=False)
        window = place_window(match, geometry)
        crop = cut_window(frame.film_frame, window)
        picture = resize_for_saving(crop, window)
        path = folder / f"{tile_number}.jpg"
        cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        windows.append(window)
        differences.append(difference_from_tile(crop, frame.tile))
    return windows, differences


def describe_kick(
    kick: Kick, frame_numbers: list[FrameNumber], windows: list[Window], differences: list[float]
) -> KickEntry:
    """The kick's entry for frames.json."""
    return {
        "clip": kick["clip"],
        "n": kick["n"],
        "label": kick["truth"],
        "frames": frame_numbers,
        "picture": tuple(picture_size(windows[0])),  # all windows of a kick are one size
        "tile_difference": max(differences),
        "windows": [list(window) for window in windows],
    }


def recut_kick(kick: Kick) -> tuple[str, KickEntry]:
    """Recover the windows of one kick's sheet and save its frames as separate pictures.

    Returns the kick's name and its entry for frames.json.
    """
    kick_name = sheet.key(kick)
    frame_numbers = read_frame_numbers(kick)
    frames = read_sheet_frames(kick, frame_numbers)
    window_width = find_window_width(frames)
    windows, differences = recut_frames(frames, window_width, HERE / "frames" / kick_name)
    return kick_name, describe_kick(kick, frame_numbers, windows, differences)


def shows_label(entry: KickEntry) -> bool:
    """Whether the labelled contact frame is among the kick's frames."""
    # It can be missing: the sheet was placed by a model's first guess.
    return entry["label"] in entry["frames"]


def print_kick(kick_name: str, entry: KickEntry) -> None:
    """Print one line about a finished kick, with its first and last window."""
    print(
        kick_name,
        entry["label"],
        shows_label(entry),
        len(entry["frames"]),
        entry["picture"],
        entry["windows"][0],
        entry["windows"][-1],
        entry["tile_difference"],
        flush=True,
    )


def main() -> None:
    """Recut every labelled kick, a few at a time, and write frames.json."""
    cv2.setNumThreads(1)  # the kicks already run side by side, in separate processes
    entries: dict[str, KickEntry] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for kick_name, entry in pool.map(recut_kick, sheet.todo()):
            entries[kick_name] = entry
            print_kick(kick_name, entry)
    (HERE / "frames.json").write_text(json.dumps(entries, indent=1))

    labels_shown = sum(shows_label(entry) for entry in entries.values())
    print(len(entries), "kicks; label among the frames:", labels_shown)


if __name__ == "__main__":
    main()
