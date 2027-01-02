"""The whole move from a live run, finished or still going: one command, nothing typed in about the clip.

    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B pipeline/whole_move/run.py \\
        EVENTS_FILE VIDEO NAME [--quick CUTS] [--no-goalkeeper]

EVENTS_FILE is the live run's events.jsonl. Each step starts as soon as what it needs is there:

    a view's `camera` event    its cameras (sparse_cameras.py) and its ball (ball_tiles.py)
    a view's `joints` event    his shirt there, and once it has its cameras the scorer in that view
    `body3d`                   which views to use, and once they have the scorer the clocks
    after the clocks           on one side the scorer's 3D; on the other the ball, who touched it, the
                               passer and his 3D
    also after the clocks      the goalkeeper (goalkeeper_side.py), beside both, unless --no-goalkeeper or
                               KICK3D_GOALKEEPER=0; the scene is written without him if he is refused or late
    `body3d_seq`               the check that no view is in slow motion, and the scene

--quick names the cuts of quick.py; without it those of quick.DEFAULT; "all" makes all, "none" makes none. Works in
pipeline/whole_move/out/NAME and writes pipeline/live/out/scenes/auto-NAME.json. The key helper must be up. The pose
service is started for the run (pose_server.py) and stopped after it. Seconds and paid requests of every step are in FOLDER/timing.json, and the verdict on
each part (verdicts.py) in FOLDER/summary.json. What is made is told as it is made, in lines that begin
with "EVENT " (README.md). Exit status 1 if refused.

A part that is weak or missing does not refuse the rest: what there is, is shown, and `why` of the last event
has a plain line on every part that is cut short or left out. Refused is a move without a body of the scorer,
or whose views cannot be put together. KICK3D_WHOLE_FULL_STRETCH=1: once the scene is published, it is written again with
every player for as long as two views have him (longer_players.py). KICK3D_WHOLE_STRICT=1: any refused part refuses the whole, as before.
"""
import argparse
import json
import os
import re
import pickle
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

import ball_jumps
import goalkeeper_side
import longer_players
import quick
import solver_server
from live_run import LiveRun
from setup_views import make_state, packet_times, state_of_view
from tell import FILE_NAME, LAPTOP, STARTED, STEP_STARTED, tell
from verdict_rules import OWN_MOTION, PARTS, is_strict, worst_of

HERE = Path(__file__).resolve().parent
LOOK_FOR_EVENTS = 0.1  # seconds
SAME_CAMERA = 1e-6
HIPS = [11, 12]
KEPT = ("paid.jsonl",)
NO_BALL = dict(ball=[], touches=[], quality={})  # as ball_track.py writes it
WHAT_FAILED = "refused: "
# The same as in pipeline/workflows_run/run.py, with in_plain_words below: change both together.
REFUSED_BY_ROBOFLOW = re.compile(r"\bHTTP (?:Error )?(402|429)\b")
WHY_REFUSED = {"402": "the workspace is out of credits", "429": "too many calls at once"}
POSE_PYTHON = HERE.parent / "workflow/.venv/bin/python"
POSE_SERVICE = "KICK3D_VITPOSE"  # the variable with its address, as pipeline/live/joints.py reads it
POSE_SECONDS, SECONDS_ON_CPU = "KICK3D_VITPOSE_SECONDS", "300"  # the same for the longest wait; 32 questions at once took 121 s there
LONGEST_LOADING = 300.0  # seconds; on a CPU it takes over 100
ANOTHER_MAN = 0.25  # of his height: hips further apart than this are not the same man's


class Early(NamedTuple):
    """What was started on in one view."""

    camera: dict  # the live run's event
    cameras: Future
    ball: Future | None
    scorer: Future


def in_plain_words(reason: str) -> str:
    """The reason a step ended with, as the page may show it: a refusal by Roboflow is not raw HTTP text."""
    refused = REFUSED_BY_ROBOFLOW.search(reason)
    return "Roboflow refused the call: " + WHY_REFUSED[refused.group(1)] if refused else reason


class Stopped(Exception):
    """Why nothing more is made."""


class Printer(threading.Thread):
    """Prints the events of the steps as they are written."""

    def __init__(self, file: Path) -> None:
        super().__init__(daemon=True)
        self.file, self.ended = file, threading.Event()

    def run(self) -> None:
        """Until `finish`, and once more after it."""
        read, rest = 0, ""
        last_time = False
        while not last_time:
            last_time = self.ended.wait(LOOK_FOR_EVENTS)
            if not self.file.exists():
                continue
            with open(self.file, encoding="utf-8") as events:
                events.seek(read)
                *lines, rest = (rest + events.read()).split("\n")
                read = events.tell()
            for line in lines:
                sys.stdout.write("EVENT " + line + "\n")
            sys.stdout.flush()

    def finish(self) -> None:
        """Prints what is left."""
        self.ended.set()
        self.join()


class WholeMove:
    """One run: its folder, the programs that are going, and what each took."""

    def __init__(self, events: Path, video: Path, name: str) -> None:
        self.live, self.video, self.name = LiveRun(events), video, name
        self.folder = HERE / "out" / name
        self.folder.mkdir(parents=True, exist_ok=True)
        forget_last_run(self.folder)
        self.began, self.timing, self.lock = time.time(), [], threading.Lock()
        self.going: dict[subprocess.Popen, Path] = {}  # each with the folder it works in
        self.stopped = threading.Event()
        self.pool = ThreadPoolExecutor(64)
        self.early: dict[int, Early] = {}
        self.told: dict[int, int] = {}  # {shot: how many of its events were taken over}
        os.environ.update({"KICK3D_WHOLE_MOVE": str(self.folder), STARTED: str(self.began)})
        self.goalkeeper = goalkeeper_side.GoalkeeperSide(self) if goalkeeper_side.is_wanted() else None
        if self.goalkeeper:
            self.goalkeeper.folder.mkdir(exist_ok=True)
            forget_last_run(self.goalkeeper.folder)
        self.poses = self.pool.submit(self.start_poses)
        if solver_server.is_wanted():
            self.start_solver()

    plain_reason = staticmethod(in_plain_words)

    def start_solver(self) -> None:
        """The body solver (solver_server.py). It loads for ten seconds, long before a player needs it."""
        port = free_port()
        with open(self.folder / "solver_server.txt", "w") as said:
            service = subprocess.Popen(
                [sys.executable, "-B", str(HERE / "solver_server.py"), "--port", str(port)],
                stdout=said, stderr=said)
        self.going[service] = self.folder
        os.environ[solver_server.ADDRESS] = "http://127.0.0.1:%d" % port

    def start_poses(self) -> bool:
        """Our own pose service (pose_server.py). If it does not start, the one that is up is asked.
        Whether it is ours."""
        port = free_port()
        with open(self.folder / "pose_server.txt", "w") as said:
            service = subprocess.Popen(
                [str(POSE_PYTHON), "-B", str(HERE / "pose_server.py"), "--port", str(port)],
                stdout=said, stderr=said)
        self.going[service] = self.folder
        until = time.time() + LONGEST_LOADING
        while time.time() < until and service.poll() is None and not self.stopped.is_set():
            said_so_far = (self.folder / "pose_server.txt").read_text()
            if "ready on port" in said_so_far:
                if "ready on port %d on cpu" % port in said_so_far:
                    os.environ.setdefault(POSE_SECONDS, SECONDS_ON_CPU)
                os.environ[POSE_SERVICE] = "http://127.0.0.1:%d" % port
                return True
            time.sleep(LOOK_FOR_EVENTS)
        print("pose_server.py did not start: the pose service that is up is asked", flush=True)
        return False

    # ---- running a step
    def step(self, *command: str, folder: Path | None = None, **more: str) -> dict:
        """One step in its own process. Its row in timing.json; raises Stopped if it fails."""
        folder = folder or self.folder
        started = time.time()
        if self.stopped.is_set():
            raise Stopped("stopped")
        process = subprocess.Popen(
            [sys.executable, "-B", str(HERE / "step.py"), *command], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "KICK3D_WHOLE_MOVE": str(folder),
                 STEP_STARTED: str(started), **more})
        self.going[process] = folder
        said, _ = process.communicate()
        self.going.pop(process, None)
        row = dict(step=" ".join(command), shot=folder.name if folder != self.folder else None,
                   began=round(started - self.began, 1), seconds=round(time.time() - started, 1),
                   ok=process.returncode == 0, load=round(os.getloadavg()[0], 1))
        lines = [line for line in said.splitlines() if line.strip() and not line.startswith("objc[")]
        with self.lock:
            self.timing.append(row)
            print("== %s %s: from %.1f s, %.1f s, ok %s, load %.0f" % (
                row["step"], row["shot"] or "", row["began"], row["seconds"], row["ok"], row["load"]))
            print("\n".join(line[:700] for line in lines), flush=True)
            (self.folder / "timing.json").write_text(json.dumps(self.timing, indent=1))
        if not row["ok"]:
            raise Stopped(in_plain_words((lines[-1] if lines else "no word").removeprefix(WHAT_FAILED)))
        return row

    def end_all(self) -> None:
        """Stops the programs of this run that are still going."""
        self.stopped.set()
        for process in list(self.going):
            process.terminate()

    def end_in(self, folder: Path) -> None:
        """Stops the programs that work in one folder."""
        for process, where in list(self.going.items()):
            if where == folder:
                process.terminate()

    def give_up_view(self, shot: int, folder: Path) -> None:
        """Ends the work on a view whose camera was solved again since, before its files are deleted."""
        before = self.early.pop(shot, None)
        if before:
            jobs = [job for job in (before.cameras, before.ball, before.scorer) if job]
            while wait(jobs, 0.1).not_done and not self.stopped.is_set():
                self.end_in(folder)  # again and again: the next program may just have started

    # ---- before the live run's 3D body
    def watch_cameras(self) -> dict:
        """Starts on a view at its `camera` event. Returns the `body3d` event when it comes."""
        while True:
            def anything() -> object:
                return self.live.last("body3d") or self.new_cameras()
            found = self.live.wait_for(anything, self.stopped)
            if found is None:
                raise Stopped("the live run has no 3D body of the kicker to start from")
            for event in self.new_cameras():
                self.start_view(event)
            if isinstance(found, dict):
                return found

    def new_cameras(self) -> list[dict]:
        """Accepted cameras that were not started on, or were solved again since."""
        last = {event["shot"]: event for event in self.live.events
                if event["step"] == "camera" and event.get("accepted")}
        return [event for shot, event in last.items()
                if shot not in self.early or not is_same(event, self.early[shot].camera)]

    def start_view(self, event: dict) -> None:
        """The steps that need one view alone."""
        shot, cuts = event["shot"], self.live.last("cuts")
        folder = self.folder / "views" / str(shot)
        folder.mkdir(parents=True, exist_ok=True)
        self.give_up_view(shot, folder)
        forget_last_run(folder)
        shutil.copyfile(self.folder / "pts.json", folder / "pts.json")
        (folder / "clocks.json").write_text(json.dumps({"late": {str(shot): 0.0}}))
        (folder / "state.json").write_text(json.dumps(state_of_view(
            event, cuts["shots"], cuts["frames_read"], self.frames_per_second,
            self.live.keep(folder / "live_events.jsonl"), self.video)))
        cameras = self.pool.submit(self.step, "sparse_cameras", folder=folder)
        self.early[shot] = Early(
            event, cameras,
            self.pool.submit(self.step, "ball_tiles", folder=folder) if quick.has("tiles") else None,
            self.pool.submit(self.follow_scorer, shot, folder, cameras))

    def joints_in(self, shot: int) -> dict | None:
        """The live run's `joints` event of a view."""
        return next((event for event in reversed(self.live.events)
                     if event["step"] == "joints" and event["shot"] == shot), None)

    def follow_scorer(self, shot: int, folder: Path, cameras: Future) -> None:
        """The scorer in one view, from what the live run found in that view alone."""
        self.live.wait_for(
            lambda: self.joints_in(shot) or self.live.last("body3d"), self.stopped)
        if (self.joints_in(shot) or {}).get("xy"):
            self.live.keep(folder / "live_events.jsonl")
            self.step("shirt", folder=folder)
            cameras.result()
            self.poses.result()
            self.step("scorer", folder=folder)

    def was_he_right(self, shot: int, wears_white: bool) -> bool:
        """Whether that view alone had the man and the shirt that all views together have.
        Of a view that the live run's body was made without, only the shirt is known."""
        folder = self.folder / "views" / str(shot)
        if not (folder / "long_joints.pkl").exists():
            return False
        if json.loads((folder / "state.json").read_text())["scorer_wears_white"] != wears_white:
            return False
        ours = np.array(self.joints_in(shot)["xy"], float)
        known = next((view["xy"] for view in self.live.last("body3d")["views"]
                      if view["shot"] == shot and view.get("used")), None)
        if known is None:
            return True
        theirs = np.array(known, float)
        apart = np.linalg.norm(ours[HIPS].mean(0) - theirs[HIPS].mean(0))
        return bool(apart < ANOTHER_MAN * np.ptp(theirs[:, 1]))

    def gather_scorer(self, shots: list[int]) -> None:
        """Waits for the scorer in every view, and follows him again where another man was followed."""
        for shot in shots:
            self.early[shot].scorer.result()
        wears_white = json.loads((self.folder / "state.json").read_text())["scorer_wears_white"]
        again = [shot for shot in shots if not self.was_he_right(shot, wears_white)]
        if again:
            print("another man or shirt than all views together have, so again:", again, flush=True)

        def follow_again(shot: int) -> None:
            folder = self.folder / "views" / str(shot)
            self.live.keep(folder / "live_events.jsonl")
            state = json.loads((folder / "state.json").read_text())
            (folder / "state.json").write_text(json.dumps(dict(state, scorer_wears_white=wears_white)))
            self.step("scorer", folder=folder)

        list(self.pool.map(follow_again, again))
        for name in ("long_joints.pkl", "looked.pkl"):
            whole = {}
            for shot in shots:
                file = self.folder / "views" / str(shot) / name
                whole.update(pickle.loads(file.read_bytes())["scorer"])
            (self.folder / name).write_bytes(pickle.dumps({"scorer": whole}))
        self.take_over_events(shots)

    def take_over_events(self, shots: list[int]) -> None:
        """Tells what was made in the views before it was known that they are used."""
        now = round(time.time() - self.began, 2)
        with open(self.folder / FILE_NAME, "a", encoding="utf-8") as events:
            for shot in shots:
                lines = (self.folder / "views" / str(shot) / FILE_NAME).read_text().splitlines()
                for line in lines[self.told.get(shot, 0):]:
                    event = json.loads(line)
                    events.write(json.dumps(dict(event, t=now, made=event["t"])) + "\n")
                self.told[shot] = len(lines)

    @cached_property
    def frames_per_second(self) -> float:
        """Of the video."""
        return cv2.VideoCapture(str(self.video)).get(cv2.CAP_PROP_FPS)

    # ---- after it
    def choose_views(self) -> dict:
        """The state of the whole move, and the first event."""
        state = make_state(self.live.keep(self.folder / "live_events.jsonl"), self.video)
        (self.folder / "clocks.json").write_text(json.dumps(
            {"late": {str(shot): 0.0 for shot in state["shots"]}}))
        (self.folder / "state.json").write_text(json.dumps(state, indent=1))
        tell("whole_start", LAPTOP, "The live run is read: %d views show enough before the shot."
             % len(state["shots"]), name=self.name, shots=state["shots"],
             left_out=state["left_out"], window=state["window"],
             body_solver=solver_server.is_wanted())
        return state

    def gather_cameras(self, shots: list[int]) -> None:
        """Waits for the cameras of every view that is used and puts them together."""
        cameras, facts = {}, {}
        for shot in shots:
            self.early[shot].cameras.result()
            folder = self.folder / "views" / str(shot)
            cameras.update(pickle.loads((folder / "long_cams.pkl").read_bytes()))
            facts.update(json.loads((folder / "cameras.json").read_text()))
        (self.folder / "long_cams.pkl").write_bytes(pickle.dumps(cameras))
        (self.folder / "cameras.json").write_text(json.dumps(facts, indent=1))
        self.take_over_events(shots)

    def gather_tiles(self, shots: list[int]) -> None:
        """Waits for the whole pictures of every view that is used."""
        for shot in shots:
            self.early[shot].ball.result()
            shutil.copyfile(self.folder / "views" / str(shot) / ("tiles_%d.json" % shot),
                            self.folder / ("tiles_%d.json" % shot))

    def scorer_3d(self) -> None:
        """The scorer's side. It has copies of state and clocks: the other side changes them meanwhile."""
        self.step("man", "scorer", KICK3D_WHOLE_STATE=str(self.folder / "state_scorer.json"),
                  KICK3D_WHOLE_CLOCKS=str(self.folder / "clocks_scorer.json"))

    def ball_side(self, shots: list[int]) -> None:
        """The ball and the passer; what cannot be made of them does not stop the rest, unless is_strict."""
        try:
            self.ball_and_passer(shots)
        except Stopped as reason:
            if is_strict() or self.stopped.is_set():
                raise
            self.go_on_without(str(reason))

    def go_on_without(self, reason: str) -> None:
        """Files as if the step that failed had found nothing, and why, in verdicts.json."""
        said = self.folder / "verdicts.json"
        verdicts = json.loads(said.read_text()) if said.exists() else {}
        missing = "passer" if (self.folder / "ball.json").exists() else "ball"
        for part in {"passer", missing}:
            verdicts[part] = dict(verdict="refused", why=[reason], plain=["no %s: %s" % (part, reason)],
                                  left_out=True)
        said.write_text(json.dumps(verdicts, indent=1))
        if missing == "ball":
            (self.folder / "ball.json").write_text(json.dumps(NO_BALL))
            (self.folder / "sightings.json").write_text("[]")
        state = json.loads((self.folder / "state.json").read_text())
        state.pop("pass_time", None)
        state.setdefault("touches", [])
        (self.folder / "state.json").write_text(json.dumps(state, indent=1))
        print("goes on without the %s: %s" % (missing, reason), flush=True)

    def ball_and_passer(self, shots: list[int]) -> None:
        """The ball's side."""
        if quick.has("tiles"):
            self.gather_tiles(shots)
            self.step("ball_join")
        else:
            self.step("ball_search")
        self.step("ball_track")
        self.step("who")
        if json.loads((self.folder / "state.json").read_text()).get("pass_time") is not None:
            self.step("man", "passer")

    def finish_state(self) -> None:
        """What only the live run's motion says: the kicking foot, and that no view is slowed down.
        If it has none, the scene says that the scorer's motion is ours alone (scene.py)."""
        if self.live.wait_for(lambda: self.live.last("body3d_seq") or self.live.last("done"),
                              self.stopped) is None:
            raise Stopped("the live run ended before it said whether it has a motion of the kicker")
        ours = json.loads((self.folder / "state.json").read_text())
        known = make_state(self.live.keep(self.folder / "live_events.jsonl"), self.video)
        slowed = set(known["shot_speed"]) - set(map(int, ours["shot_speed"]))
        if slowed & set(ours["shots"]):
            if is_strict():
                raise Stopped("view %s is in slow motion, which was not known in time" % min(slowed))
            ours["slowed_views"] = sorted(slowed & set(ours["shots"]))
        ours.update({key: known[key] for key in ("kicking_ankle", "live_has_no_motion")})
        (self.folder / "state.json").write_text(json.dumps(ours, indent=1))

    def make(self) -> None:
        """Everything."""
        (self.folder / "pts.json").write_text(json.dumps(packet_times(self.video)))
        self.watch_cameras()
        state = self.choose_views()
        shirt = self.pool.submit(self.step, "shirt")
        self.gather_cameras(state["shots"])
        shirt.result()
        self.gather_scorer(state["shots"])
        self.step("clocks_agree")
        shots = json.loads((self.folder / "state.json").read_text())["shots"]
        for name in ("state", "clocks"):
            shutil.copyfile(self.folder / (name + ".json"), self.folder / (name + "_scorer.json"))
        if self.goalkeeper:
            self.goalkeeper.start()
        sides = [self.pool.submit(self.scorer_3d), self.pool.submit(self.ball_side, shots)]
        for side in sides:
            side.result()
        self.finish_state()
        ball_jumps.note_turns(self.folder)
        with_goalkeeper = self.goalkeeper is not None and self.goalkeeper.is_ready()
        self.step("scene", *(["--goalkeeper"] if with_goalkeeper else []))


def free_port() -> int:
    """A port of this laptop that nobody uses."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


def is_same(event: dict, other: dict) -> bool:
    """Whether two camera events of a view say the same."""
    place, other_place = event["camera"]["position"], other["camera"]["position"]
    return event["frame"] == other["frame"] and all(
        abs(one - two) < SAME_CAMERA for one, two in zip(place, other_place))


def forget_last_run(folder: Path) -> None:
    """Deletes what an earlier run here made. The answers that were paid for are kept."""
    for file in folder.iterdir():
        if file.is_file() and file.name not in KEPT:
            file.unlink()


def paid_so_far(folder: Path) -> int:
    """Paid requests written down for this folder and its views."""
    return sum(len(file.read_text().splitlines()) for file in folder.rglob("paid.jsonl"))


def summary(move: WholeMove, paid: int, why_stopped: str | None) -> dict:
    """The verdicts, with a reason for every part that was not reached; also in summary.json."""
    file = move.folder / "verdicts.json"
    parts = json.loads(file.read_text()) if file.exists() else {}
    for part in PARTS:
        if why_stopped and part not in parts:
            parts[part] = dict(verdict="refused", why=[why_stopped])
    verdict = "refused" if why_stopped else worst_of([part["verdict"] for part in parts.values()])
    why = [each for part in parts.values() for each in part["why"] if each.startswith(OWN_MOTION)]
    why += [line for part in parts.values() for line in part.pop("plain", [])]
    whole = dict(verdict=verdict, why=why, parts=parts, stopped=why_stopped,
                 seconds=round(time.time() - move.began, 1), paid=paid, steps=move.timing)
    if move.goalkeeper:
        whole["goalkeeper"] = move.goalkeeper.tell_end(verdict == "refused")
    (move.folder / "summary.json").write_text(json.dumps(whole, indent=1))
    return whole


def add_late_goalkeeper(move: WholeMove, whole: dict, paid: int) -> dict:
    """The goalkeeper, after the whole move was published without him. Then the end is told once more, as the
    last event must be an end; `seconds` stays when the rest was there, `keeper_seconds` is when he was."""
    if whole["verdict"] == "refused":
        move.goalkeeper.stop()
        return whole
    try:
        if not move.goalkeeper.add_late():
            return whole
    except Stopped as reason:
        print("the late goalkeeper was not added:", reason, flush=True)
        return whole
    whole = dict(whole, goalkeeper=move.goalkeeper.tell_end(), paid=paid_so_far(move.folder) - paid,
                 keeper_seconds=round(time.time() - move.began, 1), steps=move.timing)
    (move.folder / "summary.json").write_text(json.dumps(whole, indent=1))
    tell_end(whole)
    return whole


def add_longer_players(move: WholeMove, whole: dict) -> dict:
    """Every player for as long as two views have him, after the scene is published (longer_players.py). It is written
    again under another name and the end is told once more, as after a late goalkeeper; `seconds` stays."""
    if whole["verdict"] == "refused":
        return whole
    has_goalkeeper = whole.get("goalkeeper", {}).get(goalkeeper_side.IN_SCENE)
    roles = [role for role in ("scorer", "passer") if (move.folder / ("bodies_%s.json" % role)).exists()]
    looks = [move.pool.submit(move.step, "longer_players", role, **(dict(
        KICK3D_WHOLE_STATE=str(move.folder / "state_scorer.json"),
        KICK3D_WHOLE_CLOCKS=str(move.folder / "clocks_scorer.json")) if role == "scorer" else {})) for role in roles]
    if has_goalkeeper:
        looks.append(move.pool.submit(move.step, "longer_players", longer_players.KEEPER,
                                      folder=goalkeeper_side.folder_of(move.folder)))
    for look in looks:
        if error := look.exception():
            print("a player is not shown for longer:", error, flush=True)
    try:
        move.step("longer_players", "scene")
    except Stopped as reason:
        print("the players are not shown for longer:", reason, flush=True)
        return whole
    whole = dict(whole, longer_seconds=round(time.time() - move.began, 1), steps=move.timing)
    (move.folder / "summary.json").write_text(json.dumps(whole, indent=1))
    tell_end(whole)
    return whole


def tell_end(whole: dict) -> None:
    """The last event."""
    fields = {key: whole[key] for key in ("verdict", "why", "parts", "seconds", "paid", "goalkeeper",
                                       "keeper_seconds", "longer_seconds")
              if key in whole}
    if whole["verdict"] == "refused":
        reasons = sorted({"%s: %s" % (part, why) for part, said in whole["parts"].items()
                          if said["verdict"] == "refused" for why in said["why"]
                          if why != whole["stopped"]})
        if whole["stopped"]:
            reasons.append(whole["stopped"])
        tell("whole_refused", LAPTOP, "The whole move is not shown.", **fields, reasons=reasons)
    else:
        tell("whole_done", LAPTOP, "The whole move is finished.", **fields)


def main() -> None:
    """Makes it, and says how it went."""
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("events", type=Path)
    options.add_argument("video", type=Path)
    options.add_argument("name")
    options.add_argument("--quick", default=quick.DEFAULT)
    options.add_argument("--no-goalkeeper", action="store_true")
    asked = options.parse_args()
    if asked.no_goalkeeper:
        os.environ[goalkeeper_side.SWITCH] = "0"
    os.environ[quick.VARIABLE] = "" if asked.quick == "none" else asked.quick
    move = WholeMove(asked.events.resolve(), asked.video.resolve(), asked.name)
    printer, paid = Printer(move.folder / FILE_NAME), paid_so_far(move.folder)
    printer.start()
    why = None
    try:
        move.make()
    except (Stopped, SystemExit) as error:
        why = str(error) or type(error).__name__
    except Exception as error:  # noqa: BLE001  the page must still be told
        traceback.print_exc()
        why = "%s: %s" % (type(error).__name__, error)
    if why or not (longer_players.is_wanted() or move.goalkeeper and move.goalkeeper.is_late):
        move.end_all()
    whole = summary(move, paid_so_far(move.folder) - paid, why)
    tell_end(whole)
    if move.goalkeeper and move.goalkeeper.is_late:
        whole = add_late_goalkeeper(move, whole, paid)
    if longer_players.is_wanted():
        whole = add_longer_players(move, whole)
    move.end_all()
    printer.finish()
    print("TOTAL %.1f s, %d paid. The whole move: %s" % (
        whole["seconds"], whole["paid"], whole["verdict"].upper()))
    for part, said in whole["parts"].items():
        print("  %s: %s. %s" % (part, said["verdict"], "; ".join(said["why"])))
    if "goalkeeper" in whole:
        print("  goalkeeper: %s. %s" % (whole["goalkeeper"]["verdict"], "; ".join(whole["goalkeeper"]["why"])))
    if why:
        print("  it stopped before the end:", why)
    sys.exit(1 if whole["verdict"] == "refused" else 0)


if __name__ == "__main__":
    main()
