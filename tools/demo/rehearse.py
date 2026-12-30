"""Does a clip go through everything? python3 tools/demo/rehearse.py [--clip VIDEO] [--port 8781] [--timeout 300]

Drops the clip on the page server the way the page does, prints a line as each part arrives, then READY or NOT READY.
Exit code 0 only if ready. It costs the same Roboflow calls as a drop on the page.
With --from-run ID it reads a stored run of app/explorer/runs/ instead: no network, no cost.
It starts one run and nothing else, stops nothing, and never touches a key.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, NamedTuple

sys.dont_write_bytecode = True
import demo_setup as setup  # noqa: E402

# Beyond these a run is still READY, with a warning.
ALL_JOINTS = 17
SHORTEST_LIMB_METRES = 0.15
LONGEST_LIMB_METRES = 0.60
LONGEST_SECONDS_TO_KICK = 120
GOALKEEPER_LATE_AFTER_SECONDS = 1.0  # he is shown this much later than the whole move first was

MILES_AN_HOUR = 2.23694  # in one metre a second
SECONDS_WITHOUT_NEWS = 30  # the server says something every 5 seconds
LIMBS = {"upper arm": ("shoulder", "elbow"), "forearm": ("elbow", "wrist"),
         "thigh": ("hip", "knee"), "shin": ("knee", "ankle")}
RUN_PROGRAMS = re.compile(r"pipeline/(workflows_run|whole_move|live)/run\.py|\byt-dlp\b")

Event = dict[str, Any]


class TimedEvent(NamedTuple):
    seconds: float  # since the drop
    event: Event


class Verdict(NamedTuple):
    failures: list[str]
    warnings: list[str]


class CannotStart(Exception):
    """Why no run was started and what to do about it."""


# ---- reading the events of a run: nothing here asks, waits or prints
def found_joints(body: Event) -> dict[str, list[float]]:
    return {name: place for name, place in zip(body.get("names") or [], body.get("joints") or []) if place}


def has_body(body: Event) -> bool:
    return body.get("verdict") != "refused" and bool(found_joints(body))


def implausible_limbs(body: Event) -> list[str]:
    joints, implausible = found_joints(body), []
    for side in ("left", "right"):
        for limb, (upper, lower) in LIMBS.items():
            ends = joints.get("%s_%s" % (side, upper)), joints.get("%s_%s" % (side, lower))
            if all(ends):
                metres = math.dist(*ends)
                if not SHORTEST_LIMB_METRES <= metres <= LONGEST_LIMB_METRES:
                    implausible.append("%s %s %.2f m" % (side, limb, metres))
    return implausible


def in_words(reasons: Any) -> str:
    return "; ".join(reasons) if isinstance(reasons, list) else str(reasons or "no reason given")


def views_in_words(event: Event) -> str:
    views = event.get("views") or []
    return "%d of %d views" % (sum(bool(view.get("used")) for view in views), len(views))


def body_line(event: Event) -> str:
    kind = "3D body, provisional" if event.get("provisional") else "3D body"
    if not has_body(event):
        return "%s: none, %s" % (kind, in_words(event.get("why")))
    return "%s: %s, %s, %d of %d joints" % (
        kind, event.get("verdict"), views_in_words(event), len(found_joints(event)), ALL_JOINTS)


def ball_line(event: Event) -> str:
    launch = event.get("launch")
    if not launch:
        return "ball: none, %s" % in_words(event.get("why"))
    return "ball: %s, %.1f mph, speed %s" % (event.get("verdict"), launch["speed_ms"] * MILES_AN_HOUR,
                                             "shown" if launch.get("use") else "NOT shown")


def done_line(earlier: list[Event]) -> str:
    """The kick with what came in for it, each shot counted once, as it was last told."""
    last_told: dict[str, dict[int, Event]] = {"pick": {}, "contact": {}, "camera": {}, "joints": {}}
    for event in earlier:
        if event["step"] in last_told:
            last_told[event["step"]][event.get("shot")] = event
    contacts = sum(event.get("frame") is not None for event in last_told["contact"].values())
    cameras = sum(bool(event.get("accepted")) for event in last_told["camera"].values())
    return "kick done: %d labels, %d contacts, %d of %d cameras accepted, joints in %d shots" % (
        len(last_told["pick"]), contacts, cameras, len(last_told["camera"]), len(last_told["joints"]))


def whole_move_line(event: Event) -> str:
    if event["step"] == "whole_refused":
        return "whole move: REFUSED, %s" % in_words(event.get("reasons"))
    parts = event.get("parts") or {}
    return "whole move: %s; %s" % (event.get("verdict"), ", ".join(
        "%s %s" % (name, parts.get(name, {}).get("verdict", "missing")) for name in ("scorer", "passer", "ball")))


def goalkeeper_line(event: Event) -> str | None:
    if event.get("state") == "shown":
        return "goalkeeper: shown, %s" % event.get("verdict")
    if event.get("state") == "left_out":
        return "goalkeeper: left out, %s" % in_words(event.get("why"))
    return None


def line_of(event: Event, earlier: list[Event]) -> str | None:
    """The words for this event if it brings a part, given the events before it; None if it does not."""
    step = event["step"]
    if step == "cuts" and not event.get("partial"):
        return "cuts: %d shots" % len(event.get("shots") or [])
    if step == "pick" and not any(past["step"] == "pick" for past in earlier):
        return "labels: the first, shot %s" % event.get("shot")
    if step == "contact" and event.get("frame") is not None and not any(
            past["step"] == "contact" and past.get("frame") is not None for past in earlier):
        return "contact: the first, shot %s" % event.get("shot")
    if step == "camera" and event.get("accepted") and not any(
            past["step"] == "camera" and past.get("accepted") for past in earlier):
        return "cameras: the first accepted, shot %s" % event.get("shot")
    if step == "joints" and not any(past["step"] == "joints" for past in earlier):
        return "joints: the first, shot %s" % event.get("shot")
    if step == "body3d":
        return body_line(event)
    if step in ("body3d_seq", "body3d_solved"):
        name = "motion" if step == "body3d_seq" else "body solver"
        return "%s: %s, %s" % (name, event.get("verdict"), views_in_words(event))
    if step == "body_solver_failed":
        return "body solver: FAILED, %s" % in_words(event.get("why"))
    if step == "ball":
        return ball_line(event)
    if step == "done":
        return done_line(earlier)
    if step in ("whole_done", "whole_refused"):
        return whole_move_line(event)
    if step == "whole_keeper":
        return goalkeeper_line(event)
    if step == "error":
        return "ERROR: %s" % event.get("message")
    return None


def part_lines(timed_events: Iterable[TimedEvent]) -> Iterator[str]:
    """One line for each part, given out as soon as its event is there."""
    earlier: list[Event] = []
    for seconds, event in timed_events:
        words = line_of(event, earlier)
        earlier.append(event)
        if words:
            yield "%6.1f s  %s" % (seconds, words)


def warnings_of(timed_events: list[TimedEvent]) -> list[str]:
    last = {event["step"]: TimedEvent(seconds, event) for seconds, event in timed_events}
    warnings = []
    if "ball" not in last:
        warnings.append("no ball at the kick arrived")
    else:
        launch = last["ball"].event.get("launch") or {}
        if not launch.get("use"):
            why = launch.get("why_not") or in_words(last["ball"].event.get("why"))
            warnings.append("the ball speed is not shown: %s" % why)
    if "body3d" in last and has_body(last["body3d"].event):
        joint_count = len(found_joints(last["body3d"].event))
        if joint_count < ALL_JOINTS:
            warnings.append("the 3D body has %d of %d joints" % (joint_count, ALL_JOINTS))
        limbs = implausible_limbs(last["body3d"].event)
        if limbs:
            warnings.append("implausible limbs in the 3D body: %s" % ", ".join(limbs))
    if "done" in last and last["done"].seconds > LONGEST_SECONDS_TO_KICK:
        warnings.append("the kick was done after %.0f s, later than %d s" % (last["done"].seconds, LONGEST_SECONDS_TO_KICK))

    first_whole_move = next((seconds for seconds, event in timed_events if event["step"] == "whole_done"), None)
    goalkeeper_shown = [seconds for seconds, event in timed_events
                        if event["step"] == "whole_keeper" and event.get("state") == "shown"]
    if not goalkeeper_shown:
        warnings.append("the goalkeeper is missing")
    elif first_whole_move is not None and goalkeeper_shown[-1] - first_whole_move > GOALKEEPER_LATE_AFTER_SECONDS:
        warnings.append("the goalkeeper came %.0f s after the whole move" % (goalkeeper_shown[-1] - first_whole_move))
    return warnings


def judge(timed_events: list[TimedEvent]) -> Verdict:
    """What would sink the demo, and what would only be seen."""
    last = {event["step"]: event for _seconds, event in timed_events}
    failures = []
    if "error" in last:
        failures.append("the run failed: %s" % last["error"].get("message"))
    elif "done" not in last:
        failures.append("the run did not finish the kick")
    if not has_body(last.get("body3d", {})):
        failures.append("no 3D body")
    whole_move_ends = [event for _seconds, event in timed_events if event["step"] in ("whole_done", "whole_refused")]
    if not whole_move_ends:
        failures.append("the whole move did not finish")
    elif whole_move_ends[-1]["step"] == "whole_refused":
        failures.append("the whole move was refused: %s" % in_words(whole_move_ends[-1].get("reasons")))
    return Verdict(failures, warnings_of(timed_events))


def solver_line(timed_events: list[TimedEvent]) -> str:
    """Whether the bodies of the whole move went through the body solver, player by player."""
    solved, unsolved = [], []
    for _seconds, event in timed_events:
        if event["step"] == "whole_bodies" or event["step"] == "whole_keeper" and event.get("state") == "body":
            (solved if event.get("solved") else unsolved).append(event.get("role", "goalkeeper"))
    if not solved:
        return "whole move without the body solver"
    return "whole move with the body solver: %s%s" % (
        ", ".join(solved), "; NOT for %s" % ", ".join(unsolved) if unsolved else "")


# ---- a stored run
def stored_events(run_id: str) -> list[TimedEvent]:
    """Its times count from the start of the run, which is a moment after the drop."""
    with (setup.RUNS / run_id / "recorded.jsonl").open() as record:
        events = [json.loads(line) for line in record if line.strip()]
    return [TimedEvent(event.get("t", 0), event) for event in events]


# ---- a run of now
def find_warm_run(port: int) -> setup.Process | None:
    """The server's loaded run that waits for a video, if any. Raises CannotStart if it has a run going: a drop
    would stop that one."""
    listed = subprocess.run(["lsof", "-nP", "-iTCP:%d" % port, "-sTCP:LISTEN", "-t"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
    servers = {int(pid) for pid in listed.split()}
    programs = [process for process in setup.all_processes()
                if process.parent in servers and RUN_PROGRAMS.search(process.command)]
    waiting = [process for process in programs if setup.is_waiting(process)]
    going = [process for process in programs if process not in waiting]
    if going:
        raise CannotStart("a run is already in progress (%s). Wait until it has ended"
                          % ", ".join("process %d" % process.pid for process in going))
    return waiting[0] if waiting else None


def check_page_server(port: int) -> None:
    try:
        about = setup.fetch_json("http://localhost:%d/api/config" % port, timeout=3)
    except (OSError, ValueError):
        about = None
    if not isinstance(about, dict) or "live_ready" not in about:
        raise CannotStart("the page server does not answer on port %d: run tools/demo/start.py" % port)


def post(port: int, path: str, body: Any, kind: str, length: int) -> dict[str, Any]:
    """The server's answer. Raises CannotStart if it refuses."""
    connection = http.client.HTTPConnection("localhost", port, timeout=60)
    try:
        connection.request("POST", path, body, {"Content-Type": kind, "Content-Length": str(length)})
        answer = json.loads(connection.getresponse().read())
    except (OSError, http.client.HTTPException, ValueError) as error:
        raise CannotStart("the page server did not take %s: %s" % (path, error or type(error).__name__))
    finally:
        connection.close()
    if "error" in answer:
        raise CannotStart("the page server refused %s: %s" % (path, answer["error"]))
    return answer


def drop(clip: Path, port: int) -> str:
    """Uploads the clip and starts its run, as the page does; gives back the run's id."""
    with clip.open("rb") as video:
        uploaded = post(port, "/api/upload?name=source%s" % clip.suffix, video, "video/mp4", clip.stat().st_size)
    print("the server uses %s" % uploaded["path"], flush=True)
    question = json.dumps({"source": uploaded["path"], "mode": "live-workflows"}).encode()
    return post(port, "/api/run", question, "application/json", len(question))["run"]


def live_events(run_id: str, port: int, dropped_at: float, timeout: float) -> Iterator[TimedEvent]:
    """The events of a run as they come. If it is cut short, the last one is an error that says why."""
    def broken(message: str) -> TimedEvent:
        return TimedEvent(time.monotonic() - dropped_at, {"step": "error", "message": message})

    connection = http.client.HTTPConnection("localhost", port, timeout=SECONDS_WITHOUT_NEWS)
    try:
        connection.request("GET", "/api/events?run=" + run_id)
        for line in connection.getresponse():
            seconds = time.monotonic() - dropped_at
            if line.startswith(b"data: "):
                event = json.loads(line[len(b"data: "):])
                yield TimedEvent(seconds, event)
                if event["step"] == "end":  # the server says so only when the whole move and its goalkeeper have ended
                    return
            if seconds > timeout:
                yield broken("not finished after %g s; it is still going on the server" % timeout)
                return
        yield broken("the server ended the events before the run was over")
    except (OSError, http.client.HTTPException, ValueError) as error:
        yield broken("the events broke off: %s" % (error or type(error).__name__))
    finally:
        connection.close()


# ---- the command
def tell(timed_events: Iterable[TimedEvent]) -> list[TimedEvent]:
    """Prints the line of each part when it is there; gives back all events."""
    kept: list[TimedEvent] = []

    def keeping() -> Iterator[TimedEvent]:
        for timed_event in timed_events:
            kept.append(timed_event)
            yield timed_event
    for line in part_lines(keeping()):
        print(line, flush=True)
    return kept


def rehearse(clip: Path, port: int, timeout: float) -> tuple[str, list[TimedEvent]]:
    if not clip.is_file():
        raise CannotStart("the clip is not there: %s" % clip)
    check_page_server(port)
    warm_run = find_warm_run(port)
    print("a warm run is waiting: process %d" % warm_run.pid if warm_run
          else "no warm run is waiting: this one has to load first", flush=True)
    print("load average over one minute: %.1f" % os.getloadavg()[0], flush=True)
    dropped_at = time.monotonic()
    run_id = drop(clip, port)
    print("run %s" % run_id, flush=True)
    return run_id, tell(live_events(run_id, port, dropped_at, timeout))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", type=Path, default=setup.CLIP, help="the video, from the project folder")
    parser.add_argument("--port", type=int, default=8781, help="the page server's port")
    parser.add_argument("--timeout", type=float, default=300, help="seconds from the drop to the end of everything")
    parser.add_argument("--from-run", metavar="ID", help="read this stored run instead; starts nothing")
    arguments = parser.parse_args()
    try:
        if arguments.from_run:
            run_id = arguments.from_run
            timed_events = tell(stored_events(run_id))
        else:
            run_id, timed_events = rehearse(setup.PROJECT / arguments.clip, arguments.port, arguments.timeout)
    except CannotStart as why:
        print("NOT READY: nothing was started, %s" % why)
        return 1
    except (OSError, ValueError) as error:
        print("NOT READY: cannot read the run: %s" % error)
        return 1

    print(solver_line(timed_events))
    verdict = judge(timed_events)
    for warning in verdict.warnings:
        print("WARNING: " + warning)
    for failure in verdict.failures:
        print("PROBLEM: " + failure)
    print("run %s" % run_id)
    print("http://localhost:%d/live.html?page=react&look=new#%s" % (arguments.port, run_id))
    print("NOT READY" if verdict.failures else "READY")
    return 1 if verdict.failures else 0


if __name__ == "__main__":
    sys.exit(main())
