"""Makes text from outside harmless before anybody reads it. The files of a run can come from anywhere, and some of
their text is what a model read in a video. An agent reads what is printed here: nothing in it may look like a line
of its own, or steer the terminal."""
import unicodedata
from typing import Any

MOST_LETTERS = 1000  # of one text


def without_controls(text: str, kept: str = "") -> str:
    """The text without control characters, escape codes and letters that are not seen. kept: those that may stay."""
    return "".join(letter for letter in text if letter in kept or not unicodedata.category(letter).startswith("C"))


def in_one_line(text: str, most: int = MOST_LETTERS) -> str:
    """The text in one line, with single spaces. Of a longer one the middle goes: the end of an error tells most."""
    near_enough = text if len(text) <= 4 * most else text[:2 * most] + " " + text[-2 * most:]
    text = " ".join(without_controls(near_enough, kept="\n\r\t\v\f").split())
    return text if len(text) <= most else text[:most // 2] + " ... " + text[-most // 2:]


def cleaned(value: Any) -> Any:
    """A value from a JSON file, with every text in it cleaned, the names of its fields too."""
    if isinstance(value, str):
        return in_one_line(value)
    if isinstance(value, dict):
        return {in_one_line(name): cleaned(part) for name, part in value.items()}
    return [cleaned(part) for part in value] if isinstance(value, list) else value
