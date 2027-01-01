#!/usr/bin/env python3
"""Which files enter the Docker image: writes .dockerignore from the files that are in git. Run it after adding a folder or a kind of file.

    python3 tools/setup/image_files.py                   # writes .dockerignore
    python3 tools/setup/image_files.py --look FOLDER     # lists the files of a checkout that are not in git and would still enter; changes nothing

Everything is left out but what is let in, one line for each folder and kind of file, such as !pipeline/live/*.py. A folder that git does not
know stays out, and so does a new kind of file in a known folder: videos, run outputs, weights, keys.
"""
from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from pathlib import Path, PurePosixPath

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
IGNORE_FILE = ".dockerignore"
FOLDERS = ("app", "experiments", "handmarks", "pipeline", "scene", "tests", "tools", "training", "v2")
ROOT_FILES = ("package.json", "package-lock.json", "pyproject.toml", "tsconfig.json", "tsconfig.react.json", "tsconfig.tests.json", "vite.config.mjs")
NOT_NEEDED = (".png", ".jpg", ".jpeg", ".gif", ".gitignore")
ONE_BY_ONE = ("app/explorer",)  # the built page and pages with pictures in them lie here beside the sources
HEAD = """# Written by tools/setup/image_files.py from the files that are in git. Do not edit: run it again after adding a folder or a kind of file.
*
"""


def files_of(folder: Path, *options: str) -> list[str]:
    listed = subprocess.run(["git", "-C", str(folder), "ls-files", "-z", *options], stdout=subprocess.PIPE, check=True).stdout
    return [name for name in listed.decode().split("\0") if name]


def kind_of(file: PurePosixPath) -> str:
    return file.suffix or file.name


def is_wanted(file: PurePosixPath) -> bool:
    return str(file) in ROOT_FILES or (file.parts[0] in FOLDERS and kind_of(file) not in NOT_NEEDED)


def pattern_for(file: PurePosixPath) -> str:
    alone = len(file.parts) == 1 or str(file.parent) in ONE_BY_ONE or not file.suffix
    return "!%s" % (file if alone else file.parent / ("*" + file.suffix))


def ignore_text(tracked: list[str]) -> str:
    patterns = {pattern_for(file) for file in map(PurePosixPath, tracked) if is_wanted(file)}
    return HEAD + "".join(pattern + "\n" for pattern in sorted(patterns))


def enters(name: str, patterns: list[str]) -> bool:
    """Whether Docker takes this file in. Only for what is written here: everything out, then lines that let in, * within one folder."""
    file = PurePosixPath(name)
    return any(PurePosixPath(pattern[1:]).parent == file.parent and fnmatch.fnmatchcase(file.name, PurePosixPath(pattern[1:]).name)
               for pattern in patterns)


def let_in(text: str) -> list[str]:
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    if lines[:1] != ["*"] or any(not line.startswith("!") for line in lines[1:]):
        raise ValueError("%s is not as image_files.py writes it" % IGNORE_FILE)
    return lines[1:]


def not_in_git_but_entering(folder: Path) -> list[str]:
    by_folder: dict[PurePosixPath, list[str]] = {}
    for pattern in let_in((PROJECT / IGNORE_FILE).read_text()):
        by_folder.setdefault(PurePosixPath(pattern[1:]).parent, []).append(pattern)
    return [name for name in files_of(folder, "--others") if enters(name, by_folder.get(PurePosixPath(name).parent, []))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--look", type=Path, metavar="FOLDER", help="a checkout to look through")
    arguments = parser.parse_args()
    if arguments.look:
        entering = not_in_git_but_entering(arguments.look)
        print("\n".join([*entering, "%d files that are not in git would enter the image" % len(entering)]))
        return 1 if entering else 0
    (PROJECT / IGNORE_FILE).write_text(ignore_text(files_of(PROJECT)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
