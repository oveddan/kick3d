"""Runs one step in a process of its own: a script of pipeline/whole_move/, or one of pipeline/passer/ unchanged.

    KICK3D_WHOLE_MOVE=FOLDER pipeline/workflow/.venv/bin/python -B pipeline/whole_move/step.py long_cameras
"""
import importlib
import multiprocessing
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Puts pipeline/whole_move/ before pipeline/passer/ on the path, so that `clip` is ours, and runs the step."""
    name = sys.argv[1]
    sys.argv = [name + ".py", *sys.argv[2:]]
    sys.path[:0] = [str(HERE), str(HERE.parent / "passer")]
    importlib.import_module(name).main()


if __name__ == "__main__":
    # the default on a Mac; on Linux a worker would otherwise copy this process, threads and all
    multiprocessing.set_start_method("spawn")
    main()
