"""How the comparisons of contact frames are scored, printed and written to results files.

Used by the scripts of this folder, experiments/contact/contact_frame/decision_series and experiments/contact/evals/contact. It only imports from
the standard library, so that a script that works on stored answers starts without the videos.
"""
import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FrameIndex = int            # number of a frame in its video; the first frame is 0
Seconds = float

NEAR_FRAMES = 2             # an answer this many frames or less from the hand label counts as right


def group_by_clip[Row: Mapping[str, Any]](rows: Sequence[Row]) -> dict[str, list[Row]]:
    """{clip: its rows}, both in the order in which they come. A row has the key "clip"."""
    groups = {}
    for row in rows:
        groups.setdefault(row["clip"], []).append(row)
    return groups


def count_middle_range(values: list[float]) -> str:
    """The number, middle and range of some probabilities as text; "none" if there are none."""
    if not values:
        return "none"
    numbers = (len(values), statistics.median(values), min(values), max(values))
    return "n %d, middle %.2f, %.2f to %.2f" % numbers


def print_table_line(title: str, cells: list[str]) -> None:
    """One line of a Markdown table."""
    print("| %s | " % title + " | ".join(cells) + " |")


def write_rows(path: Path, rows: Sequence[Mapping[str, Any]], ensure_ascii: bool = True) -> None:
    """Write a JSON list with one row a line, so that a changed row is one changed line in git."""
    lines = [json.dumps(row, ensure_ascii=ensure_ascii) for row in rows]
    path.write_text("[\n" + ",\n".join(lines) + "\n]\n")
