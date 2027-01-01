"""Whether what a command needs answers, asked before anything is paid. Each answer is None, or one line that
says what is missing and what to do. The full check of this machine is tools/setup/check.py.
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
KEY_HELPER = "KICK3D_KEYHELPER"
POSE_SERVICE, USUAL_POSE_SERVICE = "KICK3D_VITPOSE", "http://127.0.0.1:8782"  # as in pipeline/live/joints.py
SECONDS_TO_ANSWER = 5
# a run starts a ViTPose of its own, and reads the pitch markings with two networks: these are their files
FILES_OF_A_RUN = ("pipeline/vitpose/.venv/bin/python", "pipeline/vitpose/hf_cache", "pipeline/autocam/downloads")


def missing_key_helper() -> str | None:
    """Whether the key helper answers and may still ask Roboflow."""
    sys.path.insert(0, str(PROJECT / "tools/keyhelper"))
    import client
    start = ("start one with `python3 -I -B tools/keyhelper/keyhelper.py --only roboflow --port PORT` in a terminal of "
             "its own, then `export %s=http://127.0.0.1:PORT`" % KEY_HELPER)
    if not os.environ.get(KEY_HELPER):
        return "%s is not set: %s" % (KEY_HELPER, start)
    try:
        roboflow = client.status()["services"]["roboflow"]
    except (OSError, ValueError, KeyError) as error:
        return "no key helper answers at %s (%s): %s" % (os.environ[KEY_HELPER], error, start)
    if not roboflow["available"]:
        return "the key helper at %s has no Roboflow key: %s" % (os.environ[KEY_HELPER], start)
    if roboflow["calls"] >= roboflow["limit"]:
        return "the key helper has made all the %d Roboflow calls it may: ask its owner" % roboflow["limit"]
    return None


def missing_pose_service() -> str | None:
    """Whether the ViTPose service answers, which `joints` and `rerun` ask."""
    address = os.environ.get(POSE_SERVICE, USUAL_POSE_SERVICE)
    try:
        with urllib.request.urlopen(address, timeout=SECONDS_TO_ANSWER) as answer:
            if json.loads(answer.read()).get("ready"):
                return None
            problem = "not ready"
    except (OSError, ValueError, urllib.error.URLError) as error:
        problem = str(error)
    return ("no pose service answers at %s (%s): start it with `pipeline/vitpose/.venv/bin/python -B "
            "pipeline/live/vitpose_server.py` in a terminal of its own" % (address, problem))


def missing_files_of_a_run() -> str | None:
    """Whether the models that a run starts itself are there."""
    missing = [file for file in FILES_OF_A_RUN if not (PROJECT / file).exists()]
    return "missing: %s. `python3 tools/setup/check.py` says how to get them" % ", ".join(missing) if missing else None
