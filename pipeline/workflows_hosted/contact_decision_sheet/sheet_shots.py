"""The shots with a hand-labelled contact, and which of their frames the two contact sheets show.

The contact is searched in a stretch of frames round a rough answer. The first ("search") sheet
shows 24 frames spread over the whole stretch, the second ("last") sheet 24 consecutive ones round
the tile named on the first.
"""
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

HERE = Path(__file__).resolve().parent
EXACT = HERE.parent / "contact_exact"

# The modules of the exact-contact chain lie in contact_exact. `shots` has to be imported first:
# it adds the folders in which the others find their own imports.
sys.dont_write_bytecode = True
sys.path[:0] = [str(EXACT)]
import shots  # noqa: E402
import designs  # noqa: E402
from contact_report import FrameIndex  # noqa: E402
from sheet_layout import TILES_PER_SHEET  # noqa: E402

KEEP = HERE / "out"                       # the answers and offsets.json
STORED_SHEETS = EXACT / "out/exact"       # the sheets of the run that got 29 of 35 kicks right

# The last sheet starts this share of its 24 tiles before the found frame, which puts that frame
# on tile 14. The same 0.55 as `_last` in contact_exact/blocks/exact.py.
SHARE_BEFORE_FOUND = 0.55

Place = int                        # number of a frame in the searched stretch; its first is 0


class ShotName(TypedDict):
    """What names a shot, in shots and in result rows."""

    clip: str                      # short name of the video, such as "yamal"
    n: int                         # number of the shot in that video


class Shot(ShotName):
    """One shot of a video, as contact_exact/shots.py makes it."""

    a: FrameIndex                  # first frame of the shot
    b: FrameIndex                  # last frame of the shot
    fps: float
    truth: FrameIndex | None       # the hand-labelled contact frame
    live: FrameIndex | None        # the live chain's answer
    about: str | None              # a sentence that describes the shot
    coarse: FrameIndex             # the contact frame of the first, rough look


def todo(only: Sequence[str] = ()) -> list[Shot]:
    """The shots to work on: those with a hand label that is reliable ("strong").

    only: names like "yamal:1" (clip:shot number); empty means all.
    """
    chosen = []
    for clip in shots.clips.NAME:
        if clip in shots.WEAK:
            continue
        for shot in shots.shots(clip):
            asked_for = not only or "%s:%d" % (clip, shot["n"]) in only
            if shot["truth"] is not None and asked_for:
                chosen.append(shot)
    return chosen


def key(shot: ShotName) -> str:
    """The shot's name in file names and results, for example "yamal_1"."""
    return "%s_%d" % (shot["clip"], shot["n"])


def stretch(shot: Shot) -> list[FrameIndex]:
    """The numbers of all video frames in which the contact is searched, in order.

    They run from 2.2 seconds before to 0.6 seconds after the rough answer (designs.BACK and
    designs.AHEAD), cut off at the ends of the shot. The same frames as run_exact.one sends.
    """
    first_of_shot, last_of_shot = shot["a"], shot["b"]

    def inside_shot(frame: float) -> FrameIndex:
        """The nearest whole frame number that lies in the shot."""
        return int(min(max(round(frame), first_of_shot), last_of_shot))

    first = inside_shot(shot["coarse"] - designs.BACK * shot["fps"])
    last = inside_shot(shot["coarse"] + designs.AHEAD * shot["fps"])
    return list(range(first, last + 1))


def first_sheet_places(frame_count: int) -> list[Place]:
    """Which frames the first sheet shows: 24 places spread evenly, both ends included.

    frame_count: how many frames the stretch has.
    Returns places in the stretch (0 is its first frame), fewer than 24 if the stretch is short.
    """
    gaps = TILES_PER_SHEET - 1
    return sorted({round((frame_count - 1) * tile / gaps) for tile in range(TILES_PER_SHEET)})


def last_sheet_places(frame_count: int, found: Place) -> list[Place]:
    """Which frames the last sheet shows: 24 consecutive ones with the found one on tile 14.

    frame_count: how many frames the stretch has. found: place of the found frame in the stretch.
    Returns places in the stretch (0 is its first frame).
    """
    tiles_before = round(TILES_PER_SHEET * SHARE_BEFORE_FOUND)
    # Near an end of the stretch the sheet is moved so that it still lies inside.
    first = max(min(found - tiles_before, frame_count - TILES_PER_SHEET), 0)
    return list(range(first, min(first + TILES_PER_SHEET, frame_count)))


def stored_sheet_path(shot: Shot, which: str) -> Path:
    """The picture of a stored sheet. which: "search" (the first sheet) or "last"."""
    return STORED_SHEETS / ("%s_%s_sheet.jpg" % (key(shot), which))
