"""Bring the demo up: python3 tools/demo/start.py --helper-port 8797 [--restart] [--no-build]

Checks the key helper, builds the page scripts if they are out of date, starts the pose service and the page server
if they are not up, waits until both answer, and prints what to open. Safe to run twice: what is up is left alone.
It never starts the key helper (that one asks for 1Password). Ends with exit code 1 if anything needs attention.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import demo_setup as setup  # noqa: E402

LOGS = Path(__file__).resolve().parent / "logs"
SECONDS_TO_STOP = 15
problems: list[str] = []


def say(text: str) -> None:
    print(text, flush=True)


def problem(text: str) -> None:
    problems.append(text)
    say("PROBLEM: " + text)


def check_helper(port: int) -> None:
    try:
        status = setup.helper_status(port)
        roboflow = status["services"]["roboflow"]
        hours_left = setup.in_hours(status["seconds_left"])
    except (OSError, ValueError, KeyError, TypeError):
        problem("no key helper answers on port %d. In a tab of its own, from the project folder: %s"
                % (port, setup.HELPER_COMMAND % port))
        return
    if not roboflow["available"]:
        problem("the key helper on port %d holds no Roboflow key: stop it and start it again" % port)
        return
    say("ok: key helper on port %d, %s left, %d of %d calls used"
        % (port, hours_left, roboflow["calls"], roboflow["limit"]))


def build_pages() -> None:
    why = setup.stale_page_scripts()
    if why is None:
        say("ok: page scripts are up to date")
        return
    say("building the page scripts: %s" % why)
    LOGS.mkdir(exist_ok=True)
    log = LOGS / "build.log"
    try:
        with log.open("w") as output:
            code = subprocess.run(["npm", "run", "build"], cwd=setup.PROJECT, stdin=subprocess.DEVNULL,
                                  stdout=output, stderr=subprocess.STDOUT).returncode
    except FileNotFoundError:
        problem("npm is not on the PATH, so the pages are the older build")
        return
    if code:
        problem("npm run build failed, so the pages may be the older build. Its output: %s" % log)
        say(last_lines(log))
    else:
        say("ok: page scripts built")


def last_lines(log: Path) -> str:
    return "\n".join("    " + line for line in log.read_text(errors="replace").splitlines()[-8:])


def stop(server: setup.Server) -> None:
    """Asks the server to end. Only the process found by its command line, folder and port."""
    process = setup.find_server(server)
    if process is None:
        return
    say("stopping the %s (process %d)" % (server.name, process.pid))
    os.kill(process.pid, signal.SIGTERM)
    give_up_at = time.monotonic() + SECONDS_TO_STOP
    while setup.find_server(server) or setup.port_is_taken(server.port):
        if time.monotonic() > give_up_at:
            problem("the %s did not stop within %d s. Look at process %d" % (server.name, SECONDS_TO_STOP, process.pid))
            return
        time.sleep(0.3)


def start(server: setup.Server) -> subprocess.Popen | None:
    """Starts the server detached unless it is up. -> the new process, or None if nothing was started."""
    running = setup.find_server(server)
    if running:
        say("ok: the %s is already up (process %d), left alone" % (server.name, running.pid))
        differing = setup.switches_that_differ(server, running.pid) if server.name == "page server" else []
        if differing:
            problem("the %s was started with other switches: %s. To start it as the demo wants: add --restart"
                    % (server.name, "; ".join(differing)))
        return None
    if setup.port_is_taken(server.port):
        problem("port %d is taken by another program, so the %s cannot start. See: lsof -nP -iTCP:%d -sTCP:LISTEN"
                % (server.port, server.name, server.port))
        return None
    LOGS.mkdir(exist_ok=True)
    # switches left over in this terminal must not reach the demo
    environment = {name: value for name, value in os.environ.items() if not name.startswith("KICK3D_")}
    environment.update(server.switches)
    with (LOGS / server.log_name).open("w") as log:
        started = subprocess.Popen(server.command, cwd=setup.PROJECT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    say("started the %s (process %d), log: %s" % (server.name, started.pid, LOGS / server.log_name))
    return started


def wait_until_it_answers(server: setup.Server, started: subprocess.Popen | None) -> None:
    give_up_at = time.monotonic() + server.seconds_to_start
    while not setup.answers(server):
        has_ended = started is not None and started.poll() is not None
        if has_ended or time.monotonic() > give_up_at:
            how = "ended at once" if has_ended else "does not answer after %d s" % server.seconds_to_start
            problem("the %s %s" % (server.name, how))
            if started:
                say(last_lines(LOGS / server.log_name))
            return
        time.sleep(0.5)
    say("ok: the %s answers" % server.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--helper-port", type=int, required=True, help="the port the key helper was started on")
    parser.add_argument("--restart", action="store_true",
                        help="stop and start the pose service and the page server; ends a run that is going")
    parser.add_argument("--no-build", action="store_true", help="leave the page scripts as they are")
    arguments = parser.parse_args()

    check_helper(arguments.helper_port)
    if arguments.no_build:
        say("page scripts left as they are: %s" % (setup.stale_page_scripts() or "up to date"))
    else:
        build_pages()

    servers = [setup.pose_service(), setup.page_server(arguments.helper_port)]
    if arguments.restart:
        for server in servers:
            stop(server)
    started = [start(server) for server in servers]
    for server, process in zip(servers, started):
        if process or setup.find_server(server):
            wait_until_it_answers(server, process)

    say("\nOpen:")
    for name, address in setup.PAGES.items():
        say("  %-14s %s%s" % (name, setup.PAGE_ADDRESS, address))
    say("Drop this clip:\n  %s" % setup.CLIP)
    if not setup.CLIP.is_file():
        problem("the clip is not there")
    if problems:
        say("\n%d %s above need attention" % (len(problems), "problem" if len(problems) == 1 else "problems"))
    else:
        say("\nUp. Next: python3 tools/demo/preflight.py --helper-port %d --paid-check" % arguments.helper_port)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
