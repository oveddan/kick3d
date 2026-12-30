"""Is the demo ready? python3 tools/demo/preflight.py --helper-port 8797 [--paid-check] [--stored-runs ID ID]

One line a check, "ok" or "PROBLEM: what and what to do", then READY or NOT READY. Exit code 0 only if ready.
It starts, stops and changes nothing. Only --paid-check costs anything: one small hosted Workflow call.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import struct
import sys
import time
import zlib
from typing import Any, Callable, Iterator
from urllib.parse import urljoin

sys.dont_write_bytecode = True
import demo_setup as setup  # noqa: E402

LEAST_HOURS_LEFT = 2
CALLS_FOR_TWO_RUNS = 500  # one run of the clip with its whole move takes a little over 200
HIGHEST_LOAD = 4.0
LEAST_FREE_GIGABYTES = 10
STORED_RUNS = ["20261229-162502-1ec2aa", "20261229-151627-d4c77a"]
COMPARISON_SCENES = ["compare-pulisic-one-picture", "compare-pulisic-one-model"]
STYLES = ["/style.css", "/live.css", "/live_look.css", "/show.css"]
SCRIPTS = ["/show/live_react.js", "/show/live_story.js", "/show.js"]
BUSY_PROGRAMS = re.compile(r"pipeline/workflows_run/run\.py|pipeline/whole_move/run\.py|\bpytest\b")
WORKFLOW_ADDRESS = "https://serverless.roboflow.com/workflows/run"
# The smallest definition with one paid model step (Gemini); every live run calls it.
CHEAP_WORKFLOW = setup.PROJECT / "pipeline/workflows_hosted/kick3d-contact.json"
START_AGAIN = "run tools/demo/start.py"
WEAK_EVIDENCE = ("one good call is weak evidence: on 29 December nine calls went through just before one was refused "
                 "at the credit cap")


class Problem(Exception):
    """What is wrong and what to do about it."""


class NotChecked(Exception):
    """Why a check was left out."""


# ---- the checks: each gives back the words after "ok", or raises Problem
def check_helper(port: int) -> str:
    try:
        status = setup.helper_status(port)
        roboflow, seconds_left = status["services"]["roboflow"], status["seconds_left"]
        used, limit, has_key = roboflow["calls"], roboflow["limit"], roboflow["available"]
    except (OSError, ValueError, KeyError, TypeError):
        raise Problem("no key helper answers on port %d. Start it: %s" % (port, setup.HELPER_COMMAND % port))
    about = "key helper: %s left, %d of %d calls used, no run starts above %d" % (
        setup.in_hours(seconds_left), used, limit, setup.MOST_CALLS)
    again = "Stop it (Ctrl-C in its tab) and start it again: " + setup.HELPER_COMMAND % port
    if not has_key:
        raise Problem("the key helper holds no Roboflow key. " + again)
    if seconds_left <= LEAST_HOURS_LEFT * 3600:
        raise Problem("%s; that is not more than %d hours. %s" % (about, LEAST_HOURS_LEFT, again))
    if min(limit, setup.MOST_CALLS) - used < CALLS_FOR_TWO_RUNS:
        raise Problem("%s; too few are left for two runs. %s" % (about, again))
    return about


def check_pose_service() -> str:
    server = setup.pose_service()
    if not setup.answers(server):
        raise Problem("the pose service does not answer on port %d: %s" % (server.port, START_AGAIN))
    about = setup.fetch_json(server.check_address)
    if not about.get("toes"):
        raise Problem("the pose service answers but finds no toes: %s" % about.get("note"))
    return "pose service: %s on %s" % (about.get("model"), about.get("device"))


def check_page_server(helper_port: int) -> str:
    server = setup.page_server(helper_port)
    if not setup.answers(server):
        raise Problem("the page server does not answer on port %d: %s" % (server.port, START_AGAIN))
    process = setup.find_server(server)
    if process is None:
        raise Problem("port %d answers, but not from a page server of this project folder. See: lsof -nP -iTCP:%d"
                      % (server.port, server.port))
    differing = setup.switches_that_differ(server, process.pid)
    mode = setup.fetch_json(server.check_address).get("mode")
    if mode != "live-workflows":
        differing.append("its mode is %s, not live-workflows" % mode)
    if differing:
        raise Problem("the page server (process %d) has other switches: %s. %s --restart"
                      % (process.pid, "; ".join(differing), START_AGAIN))
    return "page server: process %d, all %d switches as expected" % (process.pid, len(server.switches))


def fetch_page(path: str) -> bytes:
    try:
        body = setup.fetch(setup.PAGE_ADDRESS + path)
    except OSError as error:
        raise Problem("%s does not load (%s)" % (path, error))
    if not body:
        raise Problem("%s is empty" % path)
    return body


def scripts_with_their_parts() -> list[str]:
    """The page scripts and every script they import, each fetched once."""
    waiting, seen = list(SCRIPTS), []
    while waiting:
        path = waiting.pop()
        if path in seen:
            continue
        seen.append(path)
        text = fetch_page(path).decode("utf8", "replace")
        parts = re.findall(r"""\bfrom\s*["'](\.{1,2}/[^"']+\.js)["']|\bimport\s*["'](\.{1,2}/[^"']+\.js)["']""", text)
        waiting += [urljoin(path, part_from or part_alone) for part_from, part_alone in parts]
    return seen


def check_pages() -> str:
    for path in setup.PAGES.values():
        if b"<script" not in fetch_page(path):
            raise Problem("%s loads but is not the page" % path)
    for path in STYLES:
        fetch_page(path)
    return "pages: %d pages, %d styles and %d scripts load" % (
        len(setup.PAGES), len(STYLES), len(scripts_with_their_parts()))


def check_build() -> str:
    why = setup.stale_page_scripts()
    if why:
        raise Problem("the page scripts are out of date: %s. To build them: %s" % (why, START_AGAIN))
    return "page scripts are as new as their sources"


def check_stored_run(name: str) -> str:
    try:
        lines = fetch_page("/stored/%s.jsonl" % name).decode().splitlines()
        events = [json.loads(line) for line in lines if line.strip()]
    except ValueError:
        raise Problem("stored run %s cannot be read" % name)
    by_step = {event.get("step"): event for event in events}
    missing = [step for step in ("replay_of", "cuts", "body3d_seq", "done", "whole_done") if step not in by_step]
    if missing:
        raise Problem("stored run %s is not complete, it lacks %s. Use another run" % (name, ", ".join(missing)))
    video = by_step["replay_of"]["video"]
    if not (setup.PROJECT / video).is_file():
        raise Problem("stored run %s needs %s, which is not there" % (name, video))
    whole_scene = by_step.get("whole_scene", {}).get("address")
    if whole_scene:
        fetch_page(whole_scene)
    return "stored run %s: %d events, video%s there" % (name, len(events), " and 3D scene" if whole_scene else "")


def check_scene(name: str) -> str:
    try:
        json.loads(fetch_page("/scenes/%s.json" % name))
    except ValueError:
        raise Problem("comparison scene %s cannot be read" % name)
    return "comparison scene %s is served" % name


def check_clip() -> str:
    if not setup.CLIP.is_file() or not setup.CLIP.stat().st_size:
        raise Problem("the clip is not there: %s" % setup.CLIP)
    return "clip: %s, %.1f MB" % (setup.CLIP.relative_to(setup.PROJECT), setup.CLIP.stat().st_size / 1e6)


def named(processes: list[setup.Process]) -> str:
    """Process numbers with the start of their command lines, the project folder left out."""
    return "; ".join("%d %s" % (process.pid, process.command.replace(str(setup.PROJECT) + "/", "")[:110])
                     for process in processes)


def check_nothing_else_runs() -> str:
    busy = [process for process in setup.all_processes()
            if setup.is_python_program(process) and BUSY_PROGRAMS.search(process.command)
            and not setup.is_waiting(process)]
    if busy:
        raise Problem("the laptop is busy with a run or tests; wait or stop them: %s" % named(busy))
    return "no run and no tests are going"


def check_load() -> str:
    load = os.getloadavg()[0]
    if load > HIGHEST_LOAD:
        raise Problem("the one-minute load average is %.1f, above %g: a run will be slow. Close what is busy, wait a "
                      "minute, check again" % (load, HIGHEST_LOAD))
    return "load average over one minute: %.1f" % load


def check_no_leftovers(helper_port: int) -> str:
    """Programs of the project's two environments whose parent is gone. The two servers themselves are meant to be so."""
    servers = [setup.find_server(server) for server in (setup.pose_service(), setup.page_server(helper_port))]
    kept = {server.pid for server in servers if server}
    left_over = [process for process in setup.all_processes()
                 if process.parent == 1 and process.pid not in kept and setup.is_python_program(process)
                 and re.search(r"pipeline/(workflow|vitpose)/\.venv/", process.command)]
    if left_over:
        raise Problem("programs whose parent is gone are still running. If they are not yours to keep, kill them by "
                      "number: %s" % named(left_over))
    return "no leftover worker programs"


def check_disk() -> str:
    free = shutil.disk_usage(setup.PROJECT).free / 1e9
    if free < LEAST_FREE_GIGABYTES:
        raise Problem("only %.1f GB of disk space are free: make room" % free)
    return "disk: %.0f GB free" % free


# ---- the one paid call
def grey_picture(side: int = 64) -> bytes:
    """A small plain grey PNG."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + b"\x80" * side) * side
    header = struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def usage_figures(value: Any, name: str = "") -> Iterator[str]:
    """Every number in an answer whose name speaks of use, credits, tokens or cost."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from usage_figures(inner, "%s.%s" % (name, key) if name else str(key))
    elif isinstance(value, list):
        for inner in value:
            yield from usage_figures(inner, name)
    elif isinstance(value, (int, float)) and re.search(r"usage|credit|token|cost|quota|limit", name, re.I):
        yield "%s=%s" % (name, value)


def check_credits(helper_port: int, is_wanted: bool) -> str:
    if not is_wanted:
        raise NotChecked("Roboflow credits (add --paid-check for one small paid call)")
    setup.helper_status(helper_port)  # also tells the client which helper to ask
    picture = {"type": "base64", "value": base64.b64encode(grey_picture()).decode()}
    body = json.dumps({"specification": json.loads(CHEAP_WORKFLOW.read_text()),
                       "inputs": {"sheet": [picture], "frames": [list(range(36))]}}).encode()
    began = time.monotonic()
    # asked once and never again: a second try would be a second paid call
    status, headers, answer = setup.key_helper.request(
        "POST", WORKFLOW_ADDRESS, {"Content-Type": "application/json"}, body, timeout=90)
    seconds = time.monotonic() - began
    try:
        content = json.loads(answer)
    except ValueError:
        content = {}
    figures = list(usage_figures(content)) + list(usage_figures(headers))
    figures_in_words = "usage in the answer: %s" % (", ".join(figures) or "none given")
    if status == 402:
        raise Problem("Roboflow refused the call, HTTP 402, out of credits: raise the cap on the workspace's billing "
                      "page, or show a stored run. Its words: %s; %s" % (in_short(answer), figures_in_words))
    if status != 200:
        raise Problem("the hosted call failed, HTTP %d: %s; %s. Try once more, then show a stored run"
                      % (status, in_short(answer), figures_in_words))
    return "Roboflow credits: one hosted call went through in %.1f s. But %s; %s" % (
        seconds, WEAK_EVIDENCE, figures_in_words)


def in_short(answer: bytes) -> str:
    return " ".join(answer.decode("utf8", "replace").split())[:300]


# ---- the list
def passes(check: Callable[[], str]) -> bool:
    """Prints the line of one check. A check that breaks is a problem too, not the end of the list."""
    try:
        print("ok       " + check(), flush=True)
    except NotChecked as why:
        print("not checked: %s" % why, flush=True)
    except Problem as why:
        print("PROBLEM: %s" % why, flush=True)
        return False
    except Exception as error:  # noqa: BLE001
        print("PROBLEM: this check itself failed: %s: %s" % (type(error).__name__, error), flush=True)
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--helper-port", type=int, required=True, help="the port the key helper was started on")
    parser.add_argument("--paid-check", action="store_true", help="also make one small paid call to Roboflow")
    parser.add_argument("--stored-runs", nargs="+", default=STORED_RUNS, metavar="ID", help="the runs to fall back on")
    arguments = parser.parse_args()
    port = arguments.helper_port

    checks: list[Callable[[], str]] = [
        lambda: check_helper(port), check_pose_service, lambda: check_page_server(port), check_pages, check_build]
    checks += [lambda name=name: check_stored_run(name) for name in arguments.stored_runs]
    checks += [lambda name=name: check_scene(name) for name in COMPARISON_SCENES]
    checks += [check_clip, check_nothing_else_runs, check_load, lambda: check_no_leftovers(port), check_disk,
               lambda: check_credits(port, arguments.paid_check)]
    failed = [passes(check) for check in checks].count(False)
    print("READY" if not failed else "NOT READY (%d %s)" % (failed, "problem" if failed == 1 else "problems"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
