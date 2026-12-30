"""Runs a script of the project from a temporary copy of the folders it needs, with stand-ins for
the modules that would open a film or a network connection. Whatever it writes stays in the copy."""
import contextlib
import importlib.util
import io
import runpy
import shutil
import sys
import tempfile
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import names

CODE_AND_DEFINITIONS = (".py", ".json")
SKIPPED_FOLDERS = ("out", "answers", "frames", "frames_wide", "__pycache__")


def _is_wanted(file: Path, folder: Path) -> bool:
    """Code and definitions, but no results of earlier runs."""
    inside = file.relative_to(folder).parts
    return file.suffix in CODE_AND_DEFINITIONS and not set(inside) & set(SKIPPED_FOLDERS)


def _copy_folder(folder: str, tree: Path) -> None:
    """Copies the code and definitions of one folder of the source tree."""
    source = names.SOURCE / folder
    for file in filter(Path.is_file, source.rglob("*")):
        if _is_wanted(file, source):
            target = tree / folder / file.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)


def _comes_from(module: Any, folder: Path) -> bool:
    """Whether a loaded module's file is in this folder."""
    file = getattr(module, "__file__", None)
    return bool(file) and Path(file).resolve().is_relative_to(folder)


@contextlib.contextmanager
def _imports_kept_apart(tree: Path) -> Iterator[None]:
    """Inside, the project's modules are loaded anew from the copy; afterwards all is as before."""
    modules_before, path_before = dict(sys.modules), list(sys.path)
    source = names.SOURCE.resolve()
    own_folder = Path(__file__).resolve().parent
    for name, module in modules_before.items():
        if _comes_from(module, source) and not _comes_from(module, own_folder) \
                and ".venv" not in str(module.__file__):
            del sys.modules[name]
    sys.path[:] = [place for place in path_before
                   if not Path(place).resolve().is_relative_to(source) or ".venv" in place]
    try:
        yield
    finally:
        added = [name for name, module in sys.modules.items() if _comes_from(module, tree)]
        for name in added:
            del sys.modules[name]
        sys.modules.update(modules_before)
        sys.path[:] = path_before


class CopiedTree:
    """The copy, with a method for each way to use a script in it."""

    def __init__(self, root: Path, stand_ins: dict[str, types.ModuleType]) -> None:
        """root: the top folder of the copy. stand_ins: modules by the name a script imports."""
        self.root, self.stand_ins = root, stand_ins

    def put(self, file: str, content: str | bytes) -> None:
        """Writes one more file into the copy."""
        path = self.root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode() if isinstance(content, str) else content)

    def read(self, file: str) -> str:
        """A file the script wrote, as text."""
        return (self.root / file).read_text()

    def run(self, script: str, *arguments: str) -> dict[str, Any]:
        """The script as from the command line -> what it printed and how it ended."""
        printed, ended = io.StringIO(), None
        with mock.patch.dict(sys.modules, self.stand_ins), \
                mock.patch.object(sys, "argv", [script, *arguments]), \
                contextlib.redirect_stdout(printed):
            try:
                runpy.run_path(str(self.root / script), run_name="__main__")
            except SystemExit as stop:
                ended = stop.code
        text = printed.getvalue().replace(str(self.root), "TREE")
        for folder_today, folder_then in names.MOVED_FOLDERS.items():
            text = text.replace("TREE/" + folder_today, "TREE/" + folder_then)
        return {"printed": text.splitlines(), "ended": ended}

    def load(self, script: str) -> types.ModuleType:
        """The script as a module, to call its functions."""
        found = importlib.util.spec_from_file_location("golden_copy", self.root / script)
        module = importlib.util.module_from_spec(found)
        with mock.patch.dict(sys.modules, self.stand_ins):
            found.loader.exec_module(module)
        return module


@contextlib.contextmanager
def copied_tree(folders: list[str], stand_ins: dict[str, types.ModuleType]
                ) -> Iterator[CopiedTree]:
    """A temporary copy of these folders of the source tree. `stand_ins`: {module name: module}."""
    with tempfile.TemporaryDirectory() as made:
        root = Path(made).resolve()
        for folder in folders:
            _copy_folder(folder, root)
        with _imports_kept_apart(root):
            yield CopiedTree(root, stand_ins)


def module_with(name: str, **content: Any) -> types.ModuleType:
    """A stand-in module holding these names."""
    module = types.ModuleType(name)
    vars(module).update(content)
    return module
