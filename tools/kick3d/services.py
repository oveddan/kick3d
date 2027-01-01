"""Whether what a command needs is there, asked before anything is paid. Each answer is None, or one line that
says what is missing and what to do. tools/setup/check.py knows what that is; here is only what each command needs of it.
"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "tools/setup"))
import check  # noqa: E402


def in_one_line(item: check.Item) -> str | None:
    return None if item.ok else "%s: %s. To fix: %s. Everything at once: python3 tools/setup/check.py" % (item.name, item.detail, item.fix)


def missing_key_helper() -> str | None:
    """Whether the key helper answers, has a Roboflow key, and its address is set."""
    return in_one_line(check.check_key_helper())


def missing_pose_service() -> str | None:
    """Whether the ViTPose service answers, which `joints` and `rerun` ask."""
    return in_one_line(check.check_pose_service())


def missing_for_a_run() -> str | None:
    """The first thing that a run lacks. The built page is not asked for: only the live page needs it."""
    missing = missing_key_helper()
    for weights in check.parts.WEIGHTS:
        missing = missing or in_one_line(check.check_weights(weights, with_checksums=False))
    return missing or in_one_line(check.check_environment())
