"""Whether what a command needs is there, asked before anything is paid. Each answer is None, or one line that
says what is missing and what to do. tools/setup/check.py knows what that is; here is only what each command needs of it.
"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "tools/setup"))
import check  # noqa: E402

PYTHON = PROJECT / check.parts.ENVIRONMENT_PYTHON  # of the programs of the pipeline, whichever Python runs this
CAMERA_WEIGHTS, POSE_WEIGHTS = ("pnlcalib",), ("vitpose", "vitpose-toes")  # names in tools/setup/parts.py


def in_one_line(item: check.Item) -> str | None:
    return None if item.ok else "%s: %s. To fix: %s. Everything at once: python3 tools/setup/check.py" % (item.name, item.detail, item.fix)


def missing_key_helper() -> str | None:
    """Whether the key helper answers, has a Roboflow key, and its address is set."""
    return in_one_line(check.check_key_helper())


def missing_pose_service() -> str | None:
    """Whether the ViTPose service answers, which `joints` and `rerun` ask."""
    return in_one_line(check.check_pose_service())


def missing_weights(names: tuple[str, ...]) -> str | None:
    """The first of these weights that is not there."""
    items = (check.check_weights(weights, with_checksums=False) for weights in check.parts.WEIGHTS if weights.name in names)
    return next(filter(None, map(in_one_line, items)), None)


def missing_environment() -> str | None:
    """Whether the Python environment is there and has its packages."""
    return in_one_line(check.check_environment())


def missing_for_a_run() -> str | None:
    """The first thing that a run lacks. The built page is not asked for: only the live page needs it."""
    return missing_key_helper() or missing_weights(CAMERA_WEIGHTS + POSE_WEIGHTS) or missing_environment()
