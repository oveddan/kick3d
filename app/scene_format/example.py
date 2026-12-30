"""Puts a shortened real file into README.md as the example, so that it cannot go out of date.

    pipeline/workflow/.venv/bin/python -B app/scene_format/example.py
"""
import json
from pathlib import Path
from typing import Any

from sources import SOURCE_BY_NAME

README = Path(__file__).with_name("README.md")
EXAMPLE = SOURCE_BY_NAME["k3d-pulisic"]
START, END = "<!-- example: made by example.py -->\n", "<!-- end of example -->"
LONGEST_LIST = 1  # entries kept of a list
SHORT_LISTS = 3  # a point's three numbers stay together


def main() -> None:
    """Replaces the example in README.md."""
    text = README.read_text()
    before, rest = text.split(START)
    _, after = rest.split(END)
    scene = json.loads(EXAMPLE.file.read_text())
    lines = [f"  {json.dumps(key)}: {json.dumps(shorten(scene[key]), ensure_ascii=False)}"
             for key in scene if key != "quality"]
    example = "```\n{\n" + ",\n".join(lines) + ",\n  \"quality\": {...}\n}\n```\n"
    README.write_text(before + START + example + END + after)


def shorten(value: Any) -> Any:
    """The same value with only the start of every long list. Any: decoded JSON."""
    if isinstance(value, dict):
        return {key: shorten(entry) for key, entry in value.items()}
    if not isinstance(value, list) or not value:
        return value
    if len(value) <= SHORT_LISTS and not isinstance(value[0], (list, dict)):
        return value
    left_out = len(value) - LONGEST_LIST
    more = [f"... {left_out} more"] if left_out else []
    return [shorten(entry) for entry in value[:LONGEST_LIST]] + more


if __name__ == "__main__":
    main()
