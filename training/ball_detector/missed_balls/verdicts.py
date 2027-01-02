"""Reads verdicts.txt, the eye check of the proposed boxes, written picture by picture from the review sheets."""
import re
from typing import NamedTuple

from places import HERE, picture_name

FILE = HERE / "verdicts.txt"


class Verdict(NamedTuple):
    """What was seen in a picture."""

    use: bool  # False: left out
    right: tuple[int, ...]  # numbers of the proposals that are balls, from 1
    by_hand: tuple[float, float] | None  # a ball nothing proposed, on a 480x270 copy of the picture
    all_boxed: bool  # every ball in the picture has a box, so the whole picture can be used


def parse(text: str) -> Verdict:
    """'1,2c' -> two balls are right and the picture has others."""
    if text == "x":
        return Verdict(False, (), None, False)
    if text == "-":
        return Verdict(True, (), None, True)
    place = re.search(r"r@(\d+),(\d+)", text)
    rest = re.sub(r"r@\d+,\d+", "", text)
    numbers = tuple(int(number) for number in re.findall(r"\d+", rest))
    if not numbers and not place:
        raise ValueError("no verdict in %r" % text)
    return Verdict(True, numbers, (float(place[1]), float(place[2])) if place else None, "c" not in rest)


def verdicts() -> dict[str, Verdict]:
    """{picture id: verdict}, every picture once."""
    found: dict[str, Verdict] = {}
    for line in FILE.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        clip, rest = line.split(":", 1)
        for item in rest.split(";"):
            frame, text = item.strip().split(" ", 1)
            name = picture_name(clip, int(frame))
            if name in found:
                raise ValueError("two verdicts for " + name)
            found[name] = parse(text.strip())
    return found
