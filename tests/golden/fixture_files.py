"""Reads and writes tests/golden/fixtures: one file a kind, one line a fixture.

`inputs.jsonl`: what is fed in. `calls.jsonl`: single calls of one function. `answers.jsonl`: whole
scenarios. A line is the JSON list [name, content]; the lines are sorted by name."""
import functools
import json
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parent / "fixtures"
LARGEST_FIXTURE = 500_000          # bytes of one fixture's content; the fixtures live in git


def _file_of(kind: str) -> Path:
    """The file that holds all fixtures of one kind."""
    return FIXTURES / (kind + ".jsonl")


def _as_json(value: Any) -> str:
    """JSON in as few characters as possible, a list item or key a word."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _split_line(line: str) -> tuple[str, str]:
    """The name in a line [name,content], and the content still as JSON text."""
    name, name_end = json.JSONDecoder().raw_decode(line, len("["))
    return name, line[name_end + len(","):-len("]")]


@functools.lru_cache(maxsize=None)
def texts_by_name(file: Path) -> dict[str, str]:
    """The JSON text of every fixture in a file, read once; empty if there is no such file."""
    if not file.exists():
        return {}
    # Not splitlines(): it also splits at characters that JSON leaves as they are inside a text.
    lines = file.read_text(encoding="utf-8").rstrip("\n").split("\n")
    return dict(_split_line(line) for line in lines)


def read(kind: str, name: str) -> Any:
    """A fresh copy each time, because the code under test may change what it is given.

    Takes a name as it was written or as names_in lists it."""
    return json.loads(texts_by_name(_file_of(kind))[name.replace("+", "/")])


def write(kind: str, name: str, content: Any) -> None:
    """Stores one fixture, in place of an older one of that name, and rewrites the file."""
    assert "+" not in name, "%s/%s: a plus sign stands for a slash in names_in" % (kind, name)
    text = _as_json(content)
    size = len(text.encode())
    assert size < LARGEST_FIXTURE, "%s/%s is %d bytes" % (kind, name, size)
    file = _file_of(kind)
    # The file may have been deleted since it was last read.
    texts_by_name.cache_clear()
    texts = {**texts_by_name(file), name: text}
    lines = ["[%s,%s]\n" % (_as_json(each), texts[each]) for each in sorted(texts)]
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("".join(lines), encoding="utf-8")
    texts_by_name.cache_clear()


def names_in(kind: str) -> list[str]:
    """The names of all fixtures of one kind, with a plus sign for each slash."""
    return sorted(name.replace("/", "+") for name in texts_by_name(_file_of(kind)))
