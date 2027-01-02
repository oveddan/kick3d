#!/usr/bin/env python3
"""Says what is there and what is missing for a run. Changes nothing, starts nothing, costs nothing.

    python3 tools/setup/check.py            # one line for each thing, then READY or NOT READY
    python3 tools/setup/check.py --json     # the same for a program, see below
    python3 tools/setup/check.py --page     # the web page is needed too; a run from the command line does without
    python3 tools/setup/check.py --page --skip weights --skip service      # only what the tests and the page need

Exit status: 0 if everything needed is there, 1 if something is missing.

--json prints one object:
    {"ready": bool, "missing": [name, ...],
     "items": [{"name", "kind", "needed": bool, "ok": bool, "detail": what was found, "fix": what to do, or null}, ...]}
`ready` is true when `missing` is empty: the items that are needed and not ok. Kinds and names:
    program       uv, node                           not needed for a run, only for the setup
    environment   workflow
    page          page-build                         needed only with --page
    weights       pnlcalib, vitpose, vitpose-toes    compared by size; --checksums reads them whole
    service       key-helper, pose-service         the second is not needed for a run, which starts its own ViTPose;
                                                   only single steps that find joints ask it (KICK3D_VITPOSE)
Names are unique within a kind; in `missing` they are written kind:name.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

if sys.version_info < (3, 9):
    sys.exit("Python 3.9 or later is needed, this is %d.%d. With uv: uv run --no-project --python 3.12 tools/setup/check.py" % sys.version_info[:2])

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "demo")]
import demo_setup  # noqa: E402
import parts  # noqa: E402
import setup  # noqa: E402

KINDS = ("program", "environment", "page", "weights", "service")
SECONDS_FOR_AN_ENVIRONMENT = 180  # the first import after an installation is slow
SECONDS_FOR_A_SERVICE = 5
START_HELPER = "start it in a terminal of its own: python3 -I -B tools/keyhelper/keyhelper.py --only roboflow (keys: tools/keyhelper/README.md)"
START_POSES = "start it in a terminal of its own: pipeline/workflow/.venv/bin/python -B pipeline/live/vitpose_server.py"

# Run by the environment's own Python: names what it lacks and the device that PyTorch will use
LOOK_INSIDE = """
import importlib, json, sys
missing = []
for name in json.loads(sys.argv[1]):
    try:
        importlib.import_module(name)
    except BaseException as error:
        missing.append("%s (%s: %s)" % (name, type(error).__name__, str(error)[:150]))
device = None
if "torch" in sys.modules:
    import torch
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(json.dumps([sys.version.split()[0], device, missing]))
"""


class Item(NamedTuple):
    name: str
    kind: str
    needed: bool
    ok: bool
    detail: str
    fix: str | None


def check_programs() -> list[Item]:
    has_uv, version = shutil.which("uv") is not None, setup.node_version()
    has_node = version is not None and version >= parts.OLDEST_NODE
    about_node = "version %d.%d" % version if version else "not installed"
    return [Item("uv", "program", False, has_uv, "installed" if has_uv else "not installed", None if has_uv else parts.GET_UV),
            Item("node", "program", False, has_node, about_node, None if has_node else parts.GET_NODE)]


def check_environment() -> Item:
    def item(ok: bool, detail: str) -> Item:
        return Item("workflow", "environment", True, ok, "%s/.venv %s" % (parts.ENVIRONMENT_FOLDER, detail), None if ok else parts.SETUP + " --no-weights")

    python_program = parts.PROJECT / parts.ENVIRONMENT_PYTHON
    if not python_program.exists():
        return item(False, "is not there")
    modules = json.dumps(parts.MODULES)
    try:
        told = subprocess.run([str(python_program), "-B", "-c", LOOK_INSIDE, modules], cwd=parts.PROJECT,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=SECONDS_FOR_AN_ENVIRONMENT)
        if told.returncode:
            return item(False, "does not work (Python ended with %d)" % told.returncode)
        python, device, missing = json.loads(told.stdout.splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as error:
        return item(False, "does not work (%s)" % type(error).__name__)
    if missing:
        return item(False, "lacks %s" % ", ".join(missing))
    return item(True, "has Python %s, PyTorch on %s" % (python, device))


def check_page(needed: bool) -> Item:
    why_not = demo_setup.stale_page_scripts()
    return Item("page-build", "page", needed, why_not is None, why_not or "built, as new as its sources", "npm ci && npm run build" if why_not else None)


def check_weights(weights: parts.Weights, with_checksums: bool) -> Item:
    wrong = weights.missing(with_checksums)
    size = parts.in_words(sum(download.size for download in weights.files))
    if not wrong:
        return Item(weights.name, "weights", True, True, "%s, %s" % (weights.purpose, size), None)
    return Item(weights.name, "weights", True, False, "%s; %d of %d files missing or not right, the first: %s"
                % (weights.purpose, len(wrong), len(weights.files), wrong[0].place),
                parts.SETUP + " --only-weights" + (" --checksums" if with_checksums else ""))


def check_key_helper() -> Item:
    def item(ok: bool, detail: str, fix: str | None = None) -> Item:
        return Item("key-helper", "service", True, ok, detail, fix)

    is_set = bool(os.environ.get(parts.HELPER_VARIABLE))
    address = (os.environ.get(parts.HELPER_VARIABLE) or parts.HELPER_DEFAULT).rstrip("/")
    try:
        status = demo_setup.fetch_json(address + "/status", SECONDS_FOR_A_SERVICE, {"X-Keyhelper": "1", "Content-Type": "application/json"})
        state = demo_setup.state_of_helper(status, int(os.environ.get(parts.MOST_CALLS_VARIABLE) or parts.MOST_CALLS_DEFAULT))
    except (OSError, ValueError, KeyError, TypeError):
        return item(False, "no key helper answers at %s" % address, START_HELPER)
    if state.trouble:
        return item(False, "answers at %s: %s; %s" % (address, state.about, state.trouble), "stop it (Ctrl-C in its terminal), then " + START_HELPER)
    if not is_set:
        return item(False, "answers at %s, but %s is not set" % (address, parts.HELPER_VARIABLE), "export %s=%s" % (parts.HELPER_VARIABLE, address))
    return item(True, "answers at %s: %s" % (address, state.about))


def check_pose_service() -> Item:
    address = (os.environ.get(parts.POSE_VARIABLE) or parts.POSE_DEFAULT).rstrip("/")
    try:
        about = demo_setup.fetch_json(address + "/", SECONDS_FOR_A_SERVICE)
        is_ready, finds_toes, device = about["ready"], about["toes"], about["device"]
    except (OSError, ValueError, KeyError, TypeError):
        return Item("pose-service", "service", False, False, "none answers at %s; a full run starts its own" % address, START_POSES)
    if not is_ready or not finds_toes:
        return Item("pose-service", "service", False, False, "answers at %s but finds no toes: %s" % (address, about.get("note")),
                    "%s, then start it again" % parts.SETUP)
    return Item("pose-service", "service", False, True, "answers at %s, on %s" % (address, device), None)


def check_all(kinds: list[str], with_checksums: bool, page_needed: bool) -> list[Item]:
    items: list[Item] = []
    if "program" in kinds:
        items += check_programs()
    if "environment" in kinds:
        items.append(check_environment())
    if "page" in kinds:
        items.append(check_page(page_needed))
    if "weights" in kinds:
        items += [check_weights(weights, with_checksums) for weights in parts.WEIGHTS]
    if "service" in kinds:
        items += [check_key_helper(), check_pose_service()]
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    parser.add_argument("--skip", action="append", choices=KINDS, default=[], help="leave out a kind; may be given more than once")
    parser.add_argument("--page", action="store_true", help="the web page is needed too; a run from the command line does without")
    parser.add_argument("--checksums", action="store_true", help="read all weights and compare their SHA-256, not only their sizes")
    arguments = parser.parse_args()

    items = check_all([kind for kind in KINDS if kind not in arguments.skip], arguments.checksums, arguments.page)
    missing = ["%s:%s" % (item.kind, item.name) for item in items if item.needed and not item.ok]
    if arguments.json:
        print(json.dumps({"ready": not missing, "missing": missing, "items": [item._asdict() for item in items]}, indent=2))
        return 1 if missing else 0
    for item in items:
        state = "ok      " if item.ok else "MISSING " if item.needed else "not here"
        print("%s %-12s %-13s %s" % (state, item.kind, item.name, item.detail))
        if item.fix:
            print("         to fix: %s" % item.fix)
    print("\nREADY" if not missing else "\nNOT READY: %s" % ", ".join(missing))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
