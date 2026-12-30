"""Build the 48 Cases of the evals on this laptop. Asks nobody.

    pipeline/workflow/.venv/bin/python -B experiments/contact/evals/contact/build_cases.py

A Case is one kick with a hand-labelled contact frame. An eval takes single pictures as inputs, not
lists of them, so the pictures of a kick travel as tiles of a few large pictures. Written to cases/:

<name>.film.jpg, .film_2, .film_3, .film_4
    Every frame that pipeline/workflows_hosted/contact_exact/run_exact.py sent for the kick, in the same size
    and JPEG quality. Checked: the frames, cut and encoded again one by one, must weigh what the
    stored answer says was sent.
<name>.strips.jpg, .strips_2
    The pictures that pipeline/workflows_hosted/contact_decision/batch.py sent for the kick
    (out/batch/strips_*.npz), decoded and put on large pictures, in the same JPEG quality. A strip
    is 5 neighbouring frames side by side.
cases.json
    A line a Case: its hand label, the stored answers and all inputs of the Workflows.

A "shot" is a dictionary made by contact_exact/shots.py, described by `Shot` in
pipeline/workflows_hosted/contact_decision_sheet/sheet_shots.py.
"""
import json
import math
import sys
from collections.abc import Iterator
from itertools import zip_longest
from pathlib import Path
from typing import NamedTuple, Never, NotRequired, TypedDict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

# `sheet_shots` has to be imported before `ask`, `run_exact` and `shots`: it adds the folders in
# which those three and their own imports are found.
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(ROOT / "pipeline/workflows_hosted/contact_decision_sheet")]
from sheet_shots import Shot, key, stretch  # noqa: E402
import ask  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import shots  # noqa: E402
from contact_report import FrameIndex, group_by_clip, write_rows  # noqa: E402
from definition_builder import JsonObject  # noqa: E402
from eval_cases import CASES_FILE, CASES_FOLDER, Case, CaseInputs, SavedPieces  # noqa: E402
from run_exact import SIZES  # noqa: E402
from sheet_ask import shrink_to_width  # noqa: E402
from sheet_layout import ColourImage  # noqa: E402

STRIPS_RUN = ROOT / "pipeline/workflows_hosted/contact_decision"       # the stored run with strips
SENT_ANSWERS = shots.OUT / "exact"        # the stored answers of run_exact.py

# Pixels in one uploaded picture: 39.6 million is taken, 40.3 million is "not a valid image"
# (tried 2026-12-28).
MOST_PIXELS = 40_000_000
LONGEST_SIDE = 65500            # pixels; the JPEG library does not write a longer side
JPEG_BLOCK = 16                 # pixels; a JPEG is compressed in squares of this size
FILM_PIECES = 4                 # large pictures that the frames of a kick are spread over
STRIP_PIECES = 2                # the same for its strips
BYTES_IN_MEGABYTE = 1e6

# (width in pixels, JPEG quality) that run_exact.py may have used for a kick whose stored answer
# does not say it: its own list, and two more.
POSSIBLE_SIZES = SIZES + ((640, 80), (1280, 40))
STRIP_QUALITIES = (85, 75, 60, 45)      # the JPEG qualities batch.py tries, best first
JPEG_SIZE_MARKER = b"\xff\xc0"          # in a JPEG, the tables of the quality stand before this


class SentAnswer(TypedDict):
    """What is read here of run_exact.py's stored answer for a kick."""

    frames: int                            # how many frames were sent
    megabytes: float                       # their weight as JPEGs
    truth: FrameIndex                      # the hand label at that time
    coarse: FrameIndex                     # the contact frame of the first, rough look
    size: NotRequired[list[int]]           # [width in pixels, JPEG quality]; older answers lack it


class SavedPicture(TypedDict):
    """One large picture in cases/."""

    file: str
    megabytes: float
    pixels: list[int]                      # [width, height]


class SentFrames(NamedTuple):
    """The frames of a kick as run_exact.py sent them."""

    pictures: list[ColourImage]
    width: int                             # pixels; the widest a frame may be
    quality: int                           # JPEG quality
    same_weight: bool                      # whether they weigh what the stored answer says


class SentStrips(NamedTuple):
    """The strips of a kick as batch.py sent them."""

    pictures: list[ColourImage]
    middle_frames: list[FrameIndex]        # the frame in the middle of each strip
    quality: int                           # JPEG quality


# ---------------------------------------------------------------- large pictures made of tiles

def tile_columns(tile_count: int, tile_height: int, tile_width: int) -> int:
    """How many tiles to put side by side so that the large picture is about square.

    Fewer if the empty places in its last row would take it over the pixel limit.
    tile_height, tile_width: pixels of a tile, already filled up to whole JPEG blocks.
    """
    columns_if_square = round((tile_count * tile_height / tile_width) ** 0.5)
    columns = min(tile_count, max(1, columns_if_square))
    while columns > 1:
        rows = math.ceil(tile_count / columns)
        if rows * columns * tile_height * tile_width <= MOST_PIXELS:
            break
        columns -= 1
    return columns


def fill_to_jpeg_blocks(picture: ColourImage) -> ColourImage:
    """The picture with its last row and column repeated until its sides are multiples of 16 pixels.

    So no JPEG block of the large picture holds pixels of two tiles.
    """
    height, width = picture.shape[:2]
    fill_below = -height % JPEG_BLOCK
    fill_right = -width % JPEG_BLOCK
    return cv2.copyMakeBorder(picture, 0, fill_below, 0, fill_right, cv2.BORDER_REPLICATE)


def join_tiles(pictures: list[ColourImage]) -> ColourImage:
    """Pictures of one size as tiles of one large picture, left to right, then top to bottom.

    Empty places at the end are black.
    """
    # `run_cut` in film_blocks.py knows one size of tile: any other would come out wrong.
    sizes = {picture.shape for picture in pictures}
    assert len(sizes) == 1, "pictures of different sizes: %s" % sizes
    tiles = [fill_to_jpeg_blocks(picture) for picture in pictures]
    tile_height, tile_width = tiles[0].shape[:2]
    columns = tile_columns(len(tiles), tile_height, tile_width)
    empty_places = -len(tiles) % columns
    tiles += [np.zeros_like(tiles[0])] * empty_places
    rows = [np.hstack(tiles[start:start + columns]) for start in range(0, len(tiles), columns)]
    return np.vstack(rows)


def save_jpeg(file_name: str, picture: ColourImage, quality: int) -> SavedPicture:
    """Write a picture to cases/. Returns what cases.json says about it."""
    data = ask.jpg(picture, quality)
    (CASES_FOLDER / file_name).write_bytes(data)
    height, width = picture.shape[:2]
    megabytes = round(len(data) / BYTES_IN_MEGABYTE, 1)
    return dict(file=file_name, megabytes=megabytes, pixels=[width, height])


def split_evenly(pictures: list[ColourImage], piece_count: int) -> list[list[ColourImage]]:
    """The pictures, in order, in `piece_count` lists of about the same length.

    `run_cut` in film_blocks.py works out the same split, so both must stay the same.
    """
    starts = [round(len(pictures) * piece / piece_count) for piece in range(piece_count + 1)]
    return [pictures[start:end] for start, end in zip(starts, starts[1:])]


def can_be_uploaded(picture: SavedPicture) -> bool:
    """Whether a saved picture keeps the limits on pixels and on the length of a side."""
    width, height = picture["pixels"]
    return width * height <= MOST_PIXELS and max(width, height) < LONGEST_SIDE


def save_in_pieces(
        name: str, pictures: list[ColourImage], quality: int, piece_count: int) -> SavedPieces:
    """Put the pictures, in order, on `piece_count` large pictures and save those.

    name: start of the file names; the second piece gets "_2" and so on.
    """
    saved = []
    for piece_index, piece in enumerate(split_evenly(pictures, piece_count)):
        ending = "_%d" % (piece_index + 1) if piece_index else ""
        saved.append(save_jpeg(name + ending + ".jpg", join_tiles(piece), quality))
    assert all(can_be_uploaded(picture) for picture in saved), saved
    return dict(files=[picture["file"] for picture in saved],
                megabytes=round(sum(picture["megabytes"] for picture in saved), 1),
                pixels=[picture["pixels"] for picture in saved])


# ---------------------------------------------------------------- the pictures of the stored runs

def read_sent_answer(shot: Shot, frame_numbers: list[FrameIndex]) -> SentAnswer:
    """run_exact.py's stored answer for the kick, checked to be about the same frames and label."""
    name = key(shot)
    sent = json.loads((SENT_ANSWERS / (name + ".json")).read_text())
    same_frames = len(frame_numbers) == sent["frames"] and sent["coarse"] == shot["coarse"]
    assert same_frames and sent["truth"] == shot["truth"], (name, len(frame_numbers), sent)
    return sent


def megabytes_as_jpegs(pictures: list[ColourImage], quality: int) -> float:
    """What the pictures weigh together as JPEGs of this quality, rounded as run_exact.py does."""
    total_bytes = sum(len(ask.jpg(picture, quality)) for picture in pictures)
    return round(total_bytes / BYTES_IN_MEGABYTE, 1)


def frames_as_sent(shot: Shot, frame_numbers: list[FrameIndex]) -> SentFrames:
    """The kick's frames in the size and JPEG quality in which run_exact.py sent them.

    If no size gives the stored weight, the frames of the last size tried are returned, with
    `same_weight` False.
    """
    sent = read_sent_answer(shot, frame_numbers)
    largest_width = SIZES[0][0]
    film_frames = shots.film(shot["clip"]).grab(frame_numbers, largest_width)
    sizes_to_try = [sent["size"]] if "size" in sent else POSSIBLE_SIZES
    last_candidate = None
    for width, quality in sizes_to_try:
        pictures = [shrink_to_width(film_frames[number], width) for number in frame_numbers]
        same_weight = megabytes_as_jpegs(pictures, quality) == sent["megabytes"]
        last_candidate = SentFrames(pictures, width, quality, same_weight)
        if same_weight:
            return last_candidate
    assert last_candidate is not None, "no size to try"
    return last_candidate


def quality_tables(jpeg: bytes) -> bytes:
    """The start of a JPEG file. For pictures of one kind it depends only on the JPEG quality."""
    return jpeg[:jpeg.index(JPEG_SIZE_MARKER)]


def jpeg_quality(jpeg: bytes, picture: ColourImage) -> int:
    """The JPEG quality with which `jpeg` was written: one of the four batch.py tries.

    picture: any colour picture; it is encoded in each quality until the tables are the same.
    Raises StopIteration if none fits.
    """
    return next(quality for quality in STRIP_QUALITIES
                if quality_tables(ask.jpg(picture, quality)) == quality_tables(jpeg))


def strips_as_sent(name: str) -> SentStrips:
    """The strips batch.py sent for the kick with this name."""
    stored = np.load(STRIPS_RUN / "out/batch" / ("strips_%s.npz" % name), allow_pickle=True)
    jpegs = [data.tobytes() for data in stored["data"]]
    pictures = [cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) for jpeg in jpegs]
    middle_frames = [int(number) for number in stored["numbers"]]
    return SentStrips(pictures, middle_frames, jpeg_quality(jpegs[0], pictures[0]))


# ---------------------------------------------------------------- one Case

def describe_kick(shot: Shot, stored_answers: JsonObject) -> JsonObject:
    """The part of a Case that says which kick it is, its hand label and the stored answers."""
    clip = shot["clip"]
    return dict(
        name=key(shot), clip=clip, clip_name=shots.clips.NAME[clip], shot=shot["n"],
        label="weak" if clip in shots.WEAK else "strong",
        tuned_on=(clip, shot["n"]) in shots.TUNED_ON,
        truth=dict(contact_frame=shot["truth"]),
        stored=dict(exact=stored_answers["sheets"]["frame"],
                    strips=stored_answers["strips"]["frame"]))


def workflow_inputs(
    shot: Shot,
    frame_numbers: list[FrameIndex],
    frames: SentFrames,
    strips: SentStrips,
) -> CaseInputs:
    """The inputs of the Workflows that are not pictures.

    The blocks that cut the large pictures up again need the size of a tile.
    """
    tile_height, tile_width = frames.pictures[0].shape[:2]
    strip_height, strip_width = strips.pictures[0].shape[:2]
    return dict(
        numbers=frame_numbers, tile_width=tile_width, tile_height=tile_height,
        words=shot["about"] or "",
        strip_numbers=strips.middle_frames, strip_width=strip_width, strip_height=strip_height)


def build_case(shot: Shot, stored_answers: JsonObject) -> Case:
    """Save the large pictures of one kick and return its Case, a line of cases.json.

    stored_answers: the kick's row in contact_decision/batch_results.json.
    """
    name = key(shot)
    frame_numbers = stretch(shot)
    frames = frames_as_sent(shot, frame_numbers)
    strips = strips_as_sent(name)
    film = save_in_pieces(name + ".film", frames.pictures, frames.quality, FILM_PIECES)
    return dict(
        **describe_kick(shot, stored_answers),
        same_pictures_as_stored_run=frames.same_weight,
        film=dict(film, size=[frames.width, frames.quality]),
        strips=save_in_pieces(name + ".strips", strips.pictures, strips.quality, STRIP_PIECES),
        inputs=workflow_inputs(shot, frame_numbers, frames, strips))


# ---------------------------------------------------------------- all Cases

def refuse_to_ask(*arguments: object, **named_arguments: object) -> Never:
    """Stands in for the functions that send a request."""
    raise RuntimeError("building Cases asks nobody")


def labelled_shots() -> Iterator[Shot]:
    """Every shot that has a hand label, clip by clip."""
    for clip in shots.clips.NAME:
        for shot in shots.shots(clip):
            if shot["truth"] is not None:
                yield shot


def build_all_cases() -> list[Case]:
    """Build a Case for every shot with a hand label, and print a line for each."""
    stored_rows = json.loads((STRIPS_RUN / "batch_results.json").read_text())
    stored_by_shot = {(row["clip"], row["n"]): row for row in stored_rows}
    cases = []
    for shot in labelled_shots():
        case = build_case(shot, stored_by_shot[shot["clip"], shot["n"]])
        cases.append(case)
        print(case["name"], case["truth"]["contact_frame"], case["film"], case["strips"],
              case["same_pictures_as_stored_run"], flush=True)
    return cases


def one_of_each_clip_in_turn(cases: list[Case]) -> list[Case]:
    """The Cases in a new order: the first of each clip, then the second of each, and so on."""
    ordered = []
    for cases_in_turn in zip_longest(*group_by_clip(cases).values()):
        # A clip that has run out of Cases gives None.
        ordered += [case for case in cases_in_turn if case]
    return ordered


def main() -> None:
    """Build all Cases and write cases.json."""
    ask.post = refuse_to_ask
    ask.client.request = refuse_to_ask
    CASES_FOLDER.mkdir(exist_ok=True)
    cases = build_all_cases()

    # Strong labels first and the clips mixed, so that a run of the first few sees different clips.
    strong = one_of_each_clip_in_turn([case for case in cases if case["label"] == "strong"])
    weak = one_of_each_clip_in_turn([case for case in cases if case["label"] == "weak"])
    write_rows(CASES_FILE, strong + weak, ensure_ascii=False)
    different = sum(not case["same_pictures_as_stored_run"] for case in cases)
    print(len(strong), "strong,", len(weak), "weak;", different,
          "differ from the stored run's pictures")


if __name__ == "__main__":
    main()
