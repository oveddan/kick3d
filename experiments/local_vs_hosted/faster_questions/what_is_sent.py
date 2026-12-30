"""What each hosted Workflow call of one recorded run sends and gets: megabytes, kinds of picture.

    python3 -B experiments/local_vs_hosted/faster_questions/what_is_sent.py FOLDER_OF_RECORDED_CALLS
"""
import base64
import collections
import json
import struct
import sys
from pathlib import Path
from typing import Any, Iterator


def pictures(value: Any) -> Iterator[bytes]:
    """The pictures anywhere in the inputs."""
    if isinstance(value, dict):
        for each in value.values():
            yield from pictures(each)
    elif isinstance(value, list):
        for each in value:
            yield from pictures(each)
    elif isinstance(value, str) and len(value) > 400:
        try:
            yield base64.b64decode(value, validate=True)
        except ValueError:
            return


def kind(data: bytes) -> str:
    """PNG or JPEG, and the size in pixels."""
    if data[:4] == b"\x89PNG":
        return "PNG %dx%d" % struct.unpack(">II", data[16:24])
    if data[:2] != b"\xff\xd8":
        return "other"
    place = 2
    while data[place + 1] not in (0xC0, 0xC2):
        place += 2 + struct.unpack(">H", data[place + 2:place + 4])[0]
    height, width = struct.unpack(">HH", data[place + 5:place + 9])
    return "JPEG %dx%d" % (width, height)


def main() -> None:
    """One line per Workflow."""
    names: dict[str, dict[str, Any]] = {}
    seen: dict[bytes, set[str]] = collections.defaultdict(set)
    for file in sorted(Path(sys.argv[1]).glob("*.json")):
        call = json.loads(file.read_text())
        row = names.setdefault(call["name"], dict(calls=0, sent=0, got=0, kinds={}))
        row["calls"] += 1
        row["sent"] += len(json.dumps(call["inputs"]))
        row["got"] += len(json.dumps(call["answers"]))
        for picture in pictures(call["inputs"]):
            seen[picture].add(call["name"])
            count, size = row["kinds"].get(kind(picture), (0, 0))
            row["kinds"][kind(picture)] = count + 1, size + len(picture)
    for name, row in names.items():
        most = sorted(row["kinds"].items(), key=lambda each: -each[1][1])[:3]
        print("%-28s %2d calls  sent %6.1f MB  got %5.1f MB  " % (
            name, row["calls"], row["sent"] / 1e6, row["got"] / 1e6),
              ["%s: %d, %d kB each" % (label, count, size / count / 1000)
               for label, (count, size) in most])
    print("all: sent %.1f MB" % (sum(row["sent"] for row in names.values()) / 1e6))
    twice = [picture for picture, users in seen.items() if len(users) > 1]
    print("the same bytes in more than one Workflow: %d pictures, %.2f MB" % (
        len(twice), sum(map(len, twice)) / 1e6))


if __name__ == "__main__":
    main()
