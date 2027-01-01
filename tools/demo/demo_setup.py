"""What start.py, preflight.py and tools/setup/check.py need: how the demo is set up, and how to find out what is running.

Nothing here starts, stops or changes anything. Standard library only.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, NamedTuple

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
EXPLORER = PROJECT / "app/explorer"
RUNS = EXPLORER / "runs"
CLIP = PROJECT / "video/4ow3pfN9g88/source.mp4"
WORKFLOW_PYTHON = "pipeline/workflow/.venv/bin/python"

sys.path.insert(0, str(PROJECT / "tools/keyhelper"))
import client as key_helper  # noqa: E402
from keyhelper import KEY_VARIABLES  # noqa: E402

PAGE_ADDRESS = "http://localhost:8781"
PAGES = {
    "live page": "/live.html?page=react&look=new",
    "3D build-up": "/live.html?page=story",
    "stored scenes": "/show.html",
}

HELPER_COMMAND = ("python3 -I -B tools/keyhelper/keyhelper.py --port %d --only roboflow "
                  "--ttl-hours 24 --cap-roboflow 30000")
# pipeline/workflows_run/run.py starts no run once the helper has counted more calls than this
MOST_CALLS = 29000
LEAST_HOURS_LEFT = 2
CALLS_FOR_TWO_RUNS = 500  # one run of the clip with its whole move takes a little over 200

NOT_SHOWN = "(a key, not shown)"

WAITING_RUN = re.compile(r"pipeline/workflows_run/run\.py --wait\b")


class Server(NamedTuple):
    """One of the two programs the demo needs, as it is started from the project folder."""
    name: str
    port: int
    check_address: str
    command: list[str]
    switches: dict[str, str]
    log_name: str
    seconds_to_start: int


class Process(NamedTuple):
    pid: int
    parent: int
    command: str


def pose_service() -> Server:
    return Server("pose service", 8782, "http://127.0.0.1:8782/",
                  [WORKFLOW_PYTHON, "-B", "pipeline/live/vitpose_server.py"],
                  {"HF_HOME": "pipeline/vitpose/hf_cache", "HF_HUB_OFFLINE": "1"},
                  "pose_service.log", 180)


def page_server(helper_port: int) -> Server:
    return Server("page server", 8781, PAGE_ADDRESS + "/api/config",
                  [WORKFLOW_PYTHON, "-B", "app/explorer/serve_live.py", "--mode", "live-workflows"],
                  {"KICK3D_POSE": "vitpose", "KICK3D_SEQUENCE": "1", "KICK3D_EARLY": "1",
                   "KICK3D_BODY_SOLVER": "hosted", "KICK3D_WHOLE_MOVE": "1", "KICK3D_WHOLE_SOLVER": "1", "KICK3D_WHOLE_FULL_STRETCH": "1", "KICK3D_WARM": "1",
                   "KICK3D_MOST_CALLS": str(MOST_CALLS),
                   "KICK3D_KEYHELPER_ROBOFLOW": "http://127.0.0.1:%d" % helper_port},
                  "page_server.log", 45)


# ---- asking over http
_without_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch(address: str, timeout: float = 10, headers: dict[str, str] | None = None) -> bytes:
    """The body of a page of this machine. Raises OSError if it does not come, also if what answers does not speak http."""
    try:
        with _without_proxy.open(urllib.request.Request(address, headers=headers or {}), timeout=timeout) as answer:
            return answer.read()
    except http.client.HTTPException as error:
        raise ConnectionError("what answers at %s does not speak http (%s)" % (address, type(error).__name__))


def fetch_json(address: str, timeout: float = 10, headers: dict[str, str] | None = None) -> Any:
    """Raises OSError or ValueError."""
    return json.loads(fetch(address, timeout, headers))


def answers(server: Server) -> bool:
    try:
        about = fetch_json(server.check_address, timeout=3)
    except (OSError, ValueError):
        return False
    if not isinstance(about, dict):
        return False
    return about.get("ready") is True if server.name == "pose service" else "live_ready" in about


# ---- what is running
def all_processes() -> list[Process]:
    listed = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,command="], stdout=subprocess.PIPE,
                            text=True, errors="replace", check=True).stdout
    processes = []
    for line in listed.splitlines():
        pid, parent, command = line.split(None, 2) if len(line.split(None, 2)) == 3 else (0, 0, "")
        if command and int(pid) != os.getpid():
            processes.append(Process(int(pid), int(parent), command))
    return processes


def is_python_program(process: Process) -> bool:
    """Not a shell or an editor whose command line only mentions one."""
    first_word = process.command.split()[0]
    is_shell = re.search(r"(^|/|-)(zsh|bash|sh|fish|tail|less|vim|nano|grep)$", first_word)
    return not is_shell and re.search(r"python[\d.]*( |$)|(^|/)pytest( |$)", process.command, re.I) is not None


def is_waiting(process: Process) -> bool:
    """A loaded run that has no video yet. Once it has one, its error messages go to the folder of that run."""
    if not WAITING_RUN.search(process.command):
        return False
    listed = subprocess.run(["lsof", "-a", "-p", str(process.pid), "-d", "2", "-Fn"], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True).stdout
    return "n%s/" % RUNS not in listed


def folder_of(pid: int) -> Path | None:
    """The folder a process runs in."""
    listed = subprocess.run(["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True).stdout
    names = [line[1:] for line in listed.splitlines() if line.startswith("n")]
    return Path(names[0]) if names else None


def find_server(server: Server) -> Process | None:
    """The running program that is this server: started from this project folder, with its own script, on its own port."""
    script = server.command[2]
    for process in all_processes():
        script_starts = re.search(r" -B (\S*/)?%s( |$)" % re.escape(script), process.command)
        port = re.search(r"--port[ =](\d+)", process.command)
        # without --port it is on the script's own port, as the demo's two servers are
        is_same_port = int(port.group(1)) == server.port if port else "--port" not in server.command
        if (script_starts and is_python_program(process) and is_same_port
                and folder_of(process.pid) == PROJECT):
            return process
    return None


def port_is_taken(port: int) -> bool:
    listed = subprocess.run(["lsof", "-nP", "-iTCP:%d" % port, "-sTCP:LISTEN", "-t"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
    return bool(listed.strip())


def switches_of(pid: int) -> dict[str, str]:
    """The KICK3D_... switches a process was started with. Nothing else of its environment is kept or shown, and no key."""
    listed = subprocess.run(["ps", "-E", "-ww", "-o", "command=", "-p", str(pid)], stdout=subprocess.PIPE,
                            text=True, errors="replace").stdout
    return {name: NOT_SHOWN if name in KEY_VARIABLES.values() else value
            for name, value in re.findall(r"(?:^|\s)(KICK3D_\w+)=(\S*)", listed)}


def switches_that_differ(server: Server, pid: int) -> list[str]:
    """One sentence for each switch that is not as the demo wants it; empty if all are."""
    found = switches_of(pid)
    differing = ["%s is %s, not %s" % (name, found.get(name, "not set"), wanted)
                 for name, wanted in server.switches.items() if found.get(name) != wanted]
    return differing + ["%s=%s is set and should not be" % (name, value)
                        for name, value in found.items() if name not in server.switches]


# ---- the key helper
def helper_status(port: int) -> dict[str, Any]:
    """What the key helper says about itself. Raises OSError or ValueError if none answers on the port."""
    os.environ[key_helper.ENV] = "http://127.0.0.1:%d" % port
    try:
        status = key_helper.status()
    except http.client.HTTPException as error:
        raise ConnectionError("what answers on port %d does not speak http (%s)" % (port, type(error).__name__))
    if not isinstance(status, dict) or status.get("keyhelper") != 1:
        raise ValueError("something else answers on this port")
    return status


class HelperState(NamedTuple):
    about: str  # how long it still runs and how many calls are left
    trouble: str | None  # why it will not do for two runs


def state_of_helper(status: dict[str, Any], most_calls: int) -> HelperState:
    """status: what it says about itself. most_calls: no run starts once it has counted more. Raises KeyError or TypeError
    if this is not a key helper's answer."""
    roboflow, seconds_left = status["services"]["roboflow"], status["seconds_left"]
    used, limit, has_key = roboflow["calls"], roboflow["limit"], roboflow["available"]
    about = "%s left, %d of %d calls used, no run starts above %d" % (in_hours(seconds_left), used, limit, most_calls)
    trouble = None
    if not has_key:
        trouble = "it holds no Roboflow key"
    elif seconds_left <= LEAST_HOURS_LEFT * 3600:
        trouble = "that is not more than %d hours" % LEAST_HOURS_LEFT
    elif min(limit, most_calls) - used < CALLS_FOR_TWO_RUNS:
        trouble = "too few calls are left for two runs"
    return HelperState(about, trouble)


def in_hours(seconds: float) -> str:
    return "%d h %02d min" % (seconds // 3600, seconds % 3600 // 60)


# ---- the built page scripts
def stale_page_scripts() -> str | None:
    """Why `npm run build` is needed, or None if the built scripts are as new as their sources."""
    built = [EXPLORER / name for name in ("live.js", "show.js", "show/live_react.js", "show/live_story.js")]
    missing = [file.name for file in built if not file.is_file()]
    if missing:
        return "not built yet: %s" % ", ".join(missing)
    sources = [file for file in (EXPLORER / "src").rglob("*") if file.suffix in (".ts", ".tsx", ".css")]
    sources += [EXPLORER / "geometry.js", *PROJECT.glob("tsconfig*.json"),
                PROJECT / "vite.config.mjs", PROJECT / "package.json"]
    oldest_built = min(file.stat().st_mtime for file in built)
    newer = [file.name for file in sources if file.stat().st_mtime > oldest_built]
    if not newer:
        return None
    return "%d source files are newer than the built scripts (%s%s)" % (
        len(newer), ", ".join(sorted(newer)[:3]), ", ..." if len(newer) > 3 else "")
