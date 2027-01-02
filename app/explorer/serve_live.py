"""pipeline/workflow/.venv/bin/python -B app/explorer/serve_live.py [--mode replay|cuts-live|live|live-workflows] [--speed 1]  -> http://localhost:8781/live.html

Takes a video (a dropped file, a path, or a YouTube link), starts one run on it, and streams the run's events to the page.
A run is a subprocess whose stdout lines are events (app/explorer/README.md has the format). This machine only.
Needs OpenCV, hence the project's venv.
"""
import argparse
import ast
import filecmp
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import cv2

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve  # noqa: E402  the explorer's server: its file sending, with Range
import stored_runs  # noqa: E402  the stored runs, for show.html

ROOT, VIDEOS, DROPPED, RUNS, REPLAYS = HERE.parents[1], HERE.parents[1] / "video", HERE.parents[1] / "video/_dropped", HERE / "runs", HERE / "replays"
PORT, MAX_UPLOAD = 8781, 4 << 30
LIVE = ROOT / "pipeline/live/run.py"
WORKFLOWS = ROOT / "pipeline/workflows_run/run.py"      # the same chain with every step a Workflow definition
WORKFLOW_RUNS = ROOT / "pipeline/workflows_run/out/run4"      # its stored runs: ?replay=wf-NAME
STORED = (ROOT / "pipeline/live/out", ROOT / "pipeline/live/out/all-clips", ROOT / "pipeline/live/out/cam-diagnosis/body-after")      # where ?replay=NAME looks for NAME/events.jsonl, in this order
SCENES = ROOT / "pipeline/live/out/scenes"
WHOLE_MOVE = ROOT / "pipeline/whole_move/run.py"      # what follows a live run, on its events: the ball from the pass into the goal, the passer and the scorer
WHOLE_MOVE_ON = os.environ.get("KICK3D_WHOLE_MOVE") == "1"      # off unless asked for
WARM_ON = os.environ.get("KICK3D_WARM") == "1"      # one Workflow run waits with everything loaded, for the next video
CODE_OF_WORKFLOWS = ("pipeline/workflows_run/*.py", "pipeline/workflows_run/local/*.json", "pipeline/workflows_hosted/*.json", "pipeline/workflows_hosted/*/*.json",
                     "pipeline/live/*.py", "pipeline/live/cam/*.py", "pipeline/body_solver/*.py")      # a waiting run that is older than any of these is not used
MODES = ("replay", "cuts-live", "live", "live-workflows")
POSES = {"vitpose": "ViTPose", "rfdetr": "RF-DETR stock", "ours": "RF-DETR Pose, fine-tuned"}      # what draws the joints in a live run: run.py --pose
KINDS = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm", ".mkv": "video/x-matroska"}
PAGES = {"/live.html": "text/html; charset=utf-8", "/live.js": "text/javascript; charset=utf-8", "/live.css": "text/css; charset=utf-8",
         "/geometry.js": "text/javascript; charset=utf-8", "/contact.html": "text/html; charset=utf-8", "/style.css": "text/css; charset=utf-8", "/data.json": "application/json",
         "/show.html": "text/html; charset=utf-8", "/show.css": "text/css; charset=utf-8", "/show.js": "text/javascript; charset=utf-8",
         "/live_look.css": "text/css; charset=utf-8"}
YOUTUBE = re.compile(r"(?:https?://)?(?:www\.|m\.)?(?:youtube\.com/(?:watch\?(?:[^#]*&)?v=|shorts/|live/|embed/)|youtu\.be/)([\w-]{11})(?![\w-])")
FORMAT = "bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080]"
OPT = argparse.Namespace(mode="replay", speed=1.0, live_python=sys.executable, port=PORT, pose=os.environ.get("KICK3D_POSE") if os.environ.get("KICK3D_POSE") in POSES else "rfdetr")


class Files:
    """What the page may fetch: a few files of this folder, and videos under video/. Stands in for serve.FILES."""
    def get(self, url, default=None):
        url = unquote(url)
        if url == "/":
            url = "/live.html"
        if url in PAGES:
            return HERE / url[1:], PAGES[url]
        if m := re.fullmatch(r"/scenes/([A-Za-z0-9-]+)\.json", url):      # a stored scene: ?scene=NAME
            return SCENES / f"{m[1]}.json", "application/json"
        if module := re.fullmatch(r"/(show|live)/([a-z0-9_]+)\.js", url):      # the parts of show.js and live.js
            return HERE / module[1] / f"{module[2]}.js", "text/javascript; charset=utf-8"
        if (m := re.fullmatch(r"/stored/([\w-]+)\.jsonl", url)) and (f := stored_runs.file_of_run(m[1])):      # a stored run: show.html?run=NAME
            return f, "application/x-ndjson; charset=utf-8"
        if url.startswith("/video/"):
            p = (ROOT / url[1:]).resolve()
            if p.is_relative_to(VIDEOS) and p.suffix.lower() in KINDS:
                return p, KINDS[p.suffix.lower()]
        return default


serve.FILES = Files()


class Refused(Exception):
    """A reason to show on the screen"""


def probe(path):
    if path.suffix.lower() not in KINDS:
        raise Refused("Not a video file")
    cap = cv2.VideoCapture(str(path))
    try:
        ok = cap.isOpened() and cap.read()[0]
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    finally:
        cap.release()
    if not ok or fps <= 0 or n <= 0:
        raise Refused("Cannot open this video")
    return dict(fps=fps, frames=n, size=size)


def copy_name(name, size):
    p = Path(name)
    return DROPPED / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', p.stem)[:80].lstrip('.') or 'video'}-{size}{p.suffix.lower()}"


def helper_of_workflows():
    return os.environ.get("KICK3D_KEYHELPER_ROBOFLOW") or os.environ.get("KICK3D_KEYHELPER")


def end_group(program):
    """Ends a program started with a session of its own, and all that it started."""
    if program and program.poll() is None:
        try:
            os.killpg(program.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


class WarmRunner:
    """One pipeline/workflows_run/run.py that has loaded everything and waits for a video (its --wait), so that a run need not wait for the loading."""
    def __init__(self):
        self.program, self.started_at, self.lock = None, 0, threading.Lock()

    def start(self):
        """Starts one, unless one waits already or there is no helper to ask."""
        with self.lock:
            if WARM_ON and helper_of_workflows() and not (self.program and self.program.poll() is None):
                self.started_at = time.time()
                self.program = subprocess.Popen([OPT.live_python, "-B", "-u", str(WORKFLOWS), "--wait"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, errors="replace", bufsize=1,
                                                cwd=ROOT, start_new_session=True, env={**os.environ, "KICK3D_KEYHELPER": helper_of_workflows()})

    def is_older_than_code(self):
        return any(f.stat().st_mtime > self.started_at for pattern in CODE_OF_WORKFLOWS for f in ROOT.glob(pattern))

    def hand_over(self, path, out, errors, asked_at):
        """The waiting program, now at work on this video; None if there is none that can be used."""
        with self.lock:
            program, self.program = self.program, None
        if not program or program.poll() is not None:
            return None
        if self.is_older_than_code():
            end_group(program)
            return None
        errors.touch()
        try:
            program.stdin.write(json.dumps(dict(video=str(path), out=str(out), errors=str(errors), asked_at=asked_at)) + "\n")
            program.stdin.close()
        except OSError:      # it ended just now
            return None
        return program

    def stop(self):
        with self.lock:
            program, self.program = self.program, None
        end_group(program)


WARM = WarmRunner()


def check_helper(address):
    """Say it now if the key helper is not there or cannot call Roboflow, not after the first steps."""
    if not address:
        raise Refused("No key helper: start this server with KICK3D_KEYHELPER_ROBOFLOW set to its address")
    try:
        ask = urllib.request.Request(address + "/status", headers={"X-Keyhelper": "1", "Content-Type": "application/json"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(ask, timeout=5) as r:
            has = json.loads(r.read())["services"]["roboflow"]["available"]
    except (OSError, ValueError, KeyError, TypeError):
        raise Refused(f"The Roboflow key helper does not answer at {address}") from None
    if not has:
        raise Refused(f"The key helper at {address} has no Roboflow key")


def definitions(out):
    """An event that names every Workflow definition a Workflow run called: some (the pictures round contact) are named in no event of the run itself."""
    f, steps = out / "requests.jsonl", {}
    if not f.is_file():
        return None
    for q in map(json.loads, f.read_text().splitlines()):
        s = steps.setdefault(q["workflow"], dict(where=q["where"], times=0, failed=0, first_start=q["start"], last_end=0))
        s["times"] += 1
        s["failed"] += bool(q["error"])
        s["first_start"] = min(s["first_start"], q["start"])      # seconds, as `t` of the run's events; as add_up_timings in pipeline/workflows_run/run.py
        s["last_end"] = round(max(s["last_end"], q["start"] + q["seconds"]), 1)
    return dict(step="definitions", steps=steps) if steps else None


def own_times(e):
    """A recorded event of the whole move as pipeline/whole_move/README.md has it: `t` since the whole move started, `run_t` since the live run started. Any other event as it is."""
    return {**{k: v for k, v in e.items() if k != "whole_t"}, "t": e["whole_t"], "run_t": e["t"]} if "whole_t" in e else e


class Run:
    def __init__(self, source, mode, speed, pose):
        self.id = time.strftime("%Y%m%d-%H%M%S-") + os.urandom(3).hex()
        self.source, self.mode, self.speed, self.pose = source, mode, speed, pose
        self.dir, self.events, self.news = RUNS / self.id, [], threading.Condition()
        self.proc, self.stopped, self.over, self.t0 = None, False, False, None
        self.beside, self.beside_reader, self.recording = None, None, threading.Lock()      # the whole move's program, next to the live run's

    def tell(self, **e):
        with self.news:
            self.events.append(json.dumps(e))
            self.over = self.over or e["step"] == "end"
            self.news.notify_all()

    def start(self):
        threading.Thread(target=self.go, daemon=True).start()

    def go(self):
        try:
            self.dir.mkdir(parents=True)
            if self.source.startswith("replay:"):
                return self.stored(self.source[len("replay:"):])
            replay = self.find_replay(None) if self.mode == "replay" and not self.source else None
            path = ROOT / replay[1]["video"] if replay else self.fetch()
            about = probe(path)
            self.tell(step="video", url="/" + path.relative_to(ROOT).as_posix(), **about)
            if self.mode == "replay":
                replay = replay or self.find_replay(about)
                self.replay(replay)
            elif self.mode == "cuts-live":
                self.cuts(path, about)
            elif self.mode == "live-workflows":
                self.workflows(path, about)
            else:
                self.live(path, about)
        except Refused as e:
            self.tell(step="error", message=str(e))
        except Exception as e:      # say it on the screen rather than fail silently
            self.tell(step="error", message=f"{type(e).__name__}: {str(e)[:120]}")
        finally:
            self.kill(self.beside)      # still going only if the live run failed
            self.tell(step="end")
            if self.mode == "live-workflows" and not self.stopped:      # a run that was stopped made way for another, which starts the next one when it ends
                WARM.start()

    # ---- getting the video
    def fetch(self):
        m = YOUTUBE.match(self.source)
        if m:
            return self.youtube(m[1])
        if re.match(r"[a-z]+://", self.source, re.I):
            raise Refused("Only YouTube links")
        p = Path(self.source).expanduser()
        p = (p if p.is_absolute() else ROOT / p).resolve()
        if not p.is_file():
            raise Refused("No such file")
        probe(p)
        if p.is_relative_to(VIDEOS):
            return p
        DROPPED.mkdir(parents=True, exist_ok=True)      # only video/ is served, so a file from elsewhere is copied in
        to = copy_name(p.name, p.stat().st_size)
        if not to.exists():
            shutil.copyfile(p, to)
        return to

    def youtube(self, vid):
        folder = VIDEOS / vid
        have = lambda: sorted(p for p in folder.glob("*") if p.suffix.lower() in KINDS)  # noqa: E731
        if have():
            self.tell(step="download", percent=100, saved=True)
            return have()[0]
        self.tell(step="download", percent=0)
        # --ignore-config: nobody's own settings, so no cookies and no sign-in can come in that way
        self.spawn(["uvx", "yt-dlp", "--ignore-config", "-f", FORMAT, "--no-playlist", "--newline",
                    "--progress-template", "download:PCT %(progress.downloaded_bytes)s %(progress.total_bytes,progress.total_bytes_estimate)s",
                    "-o", str(folder / "source.f%(format_id)s.%(ext)s"), "--", f"https://www.youtube.com/watch?v={vid}"])
        shown = 0
        for line in self.proc.stdout:
            m = re.match(r"PCT (\d+) (\d+)", line)
            if m and int(m[2]) and (pct := min(100, 100 * int(m[1]) // int(m[2]))) > shown:
                shown = pct
                self.tell(step="download", percent=pct)
        self.finish("Download failed")
        if not have():
            raise Refused("Download failed")
        self.tell(step="download", percent=100)
        return have()[0]

    # ---- the three ways to get events
    def find_replay(self, about):
        """The stored run made on this same video; with no video given, the first stored run."""
        for f in sorted(REPLAYS.glob("*.jsonl")):
            head = json.loads(f.open().readline())
            if head.get("step") == "replay_of" and (about is None or (head["frames"] == about["frames"] and abs(head["fps"] - about["fps"]) < 0.01)):
                return f, head
        raise Refused("No stored run for this video")

    def replay(self, found):
        f, head = found
        self.begin(timing=head.get("timing"), recorded=head.get("recorded"))
        self.spawn([sys.executable, str(HERE / "replay.py"), str(f), "--speed", str(self.speed)])
        self.pass_through(None)

    def stored(self, name):
        """Hand over the events a finished run left in a folder: under pipeline/live/out, then wf-NAME of the Workflow runs, then a run made from this page by its id. Nothing is computed, no network."""
        places = [*(d / name / "events.jsonl" for d in STORED), *([WORKFLOW_RUNS / name[3:] / "events.jsonl"] if name.startswith("wf-") else []), RUNS / name / "recorded.jsonl"]
        found = [f for f in places if re.fullmatch(r"[\w-]+", name) and f.is_file()]
        if not found:
            raise Refused("No stored run of this name")
        events = [json.loads(x) for x in found[0].read_text().splitlines() if x.strip()]
        head = events.pop(0) if events and events[0].get("step") == "replay_of" else {}
        calls_in = found[0].parent if found[0].parent.parent == WORKFLOW_RUNS else RUNS / name / "out" if found[0].parent.parent == RUNS else None
        if calls_in and (more := definitions(calls_in)):      # made fresh: what an older run recorded has no times
            events = [*(e for e in events if e.get("step") != "definitions"), more]
        cuts = [e for e in events if e.get("step") == "cuts" and "fps" in e]
        if not cuts:
            raise Refused("The stored run has no cuts")
        # the events do not name the video: it is the one with the same number of frames and frame rate
        for path in [ROOT / head["video"]] if head else sorted([*VIDEOS.glob("*.mp4"), *VIDEOS.glob("*/source*.mp4")]):
            if path.parent.name == "_screen":
                continue
            try:
                about = probe(path)
            except Refused:
                continue
            if about["frames"] == cuts[-1]["frames_read"] and abs(about["fps"] - cuts[-1]["fps"]) < 0.01:
                break
        else:
            raise Refused("The video of this stored run is not under video/")
        t = 0
        for e in events:      # some stored runs have cameras solved again later, stamped 1.0 s: a time never goes back
            if e.get("step") == "definitions":      # the server's own, without a time
                e["t"] = t
            if e.get("t", 0) < t:
                e["time_unsure"] = True
            e["t"] = t = max(t, e.get("t", 0))
        f = self.dir / "replay.jsonl"
        f.write_text("".join(json.dumps(e) + "\n" for e in events))
        self.tell(step="video", url="/" + path.relative_to(ROOT).as_posix(), **about)
        self.replay((f, dict(timing="recorded", recorded=found[0].stat().st_mtime)))

    def live(self, path, about):
        if not LIVE.is_file():
            raise Refused("pipeline/live/run.py is not there yet")
        self.begin()
        record = self.recorder(path, about)
        self.spawn([OPT.live_python, "-u", str(LIVE), str(path), "--out", str(self.dir), "--pose", self.pose])
        self.start_whole_move(path, self.dir / "events.jsonl", os.environ.get("KICK3D_KEYHELPER_ROBOFLOW") or os.environ.get("KICK3D_KEYHELPER"))
        self.pass_through(record)
        self.wait_for_whole_move()

    def workflows(self, path, about):
        """Every step a Workflow, hosted or on this laptop. It asks a helper that holds the Roboflow key; the laptop chain asks another one, hence the second name."""
        if not WORKFLOWS.is_file():
            raise Refused("pipeline/workflows_run/run.py is not there")
        helper, asked_at = helper_of_workflows(), time.time()
        self.begin()
        check_helper(helper)
        out = self.dir / "out"      # the runner empties its folder first
        record = self.recorder(path, about)
        self.proc = WARM.hand_over(path, out, self.dir / "stderr.txt", asked_at)
        if self.proc and self.stopped:      # stop() came in meanwhile
            self.kill(self.proc)
        if not self.proc:
            self.spawn([OPT.live_python, "-B", "-u", str(WORKFLOWS), str(path), "--out", str(out)], KICK3D_KEYHELPER=helper)
        self.start_whole_move(path, out / "events.jsonl", helper)
        self.pass_through(record, self.whole_lines(out))
        self.wait_for_whole_move()

    def start_whole_move(self, path, events, helper):
        """If KICK3D_WHOLE_MOVE=1: pipeline/whole_move/run.py starts with the live run and reads its events as they are written, so that it is nearly done when the live run is.
        Its events (pipeline/whole_move/README.md) are handed on as they come, between those of the live run. In the recording `t` is the time since the live run started, as for every
        other event, and `whole_t` the event's own; `own_times` turns it back."""
        if not WHOLE_MOVE_ON:
            return
        paid_for = dict(KICK3D_KEYHELPER=helper) if helper else {}
        self.beside = self.program([OPT.live_python, "-B", "-u", str(WHOLE_MOVE), str(events), str(path), self.id], **paid_for)
        self.beside_reader = threading.Thread(target=self.pass_whole_move, args=(self.beside, round(time.monotonic() - self.t0, 2)), daemon=True)
        self.beside_reader.start()

    def pass_whole_move(self, program, began):
        """Hands its events on until it ends."""
        last = None

        def hand_on(e):
            kept = dict(e, t=round(began + e["t"], 2), whole_t=e["t"])
            with self.recording, (self.dir / "recorded.jsonl").open("a") as record:
                record.write(json.dumps(kept) + "\n")
            self.tell(**own_times(kept))
        for line in program.stdout:
            if line.startswith("EVENT "):
                last = json.loads(line[len("EVENT "):])
                hand_on(last)
        program.wait()
        if not self.stopped and not self.over and (not last or last["step"] not in ("whole_done", "whole_refused")):      # it broke off: the page must still learn that nothing more comes
            seconds = round(time.monotonic() - self.t0 - began, 1)
            hand_on(dict(t=seconds, step="whole_refused", where="This laptop, local code", what="The whole move is not shown.", verdict="refused", parts={},
                         reasons=["the program stopped before it was finished"], seconds=seconds, paid=None))

    def wait_for_whole_move(self):
        """The live run is over: the run ends when the whole move does."""
        if self.beside:
            self.beside_reader.join()
            if self.stopped:
                raise Refused("Stopped")

    def whole_lines(self, out):
        """The runner prints only the start of each event; the whole one is in events.jsonl by then."""
        f, rest = None, ""
        for _ in self.proc.stdout:
            f = f or ((out / "events.jsonl").open() if (out / "events.jsonl").is_file() else None)
            *lines, rest = (rest + (f.read() if f else "")).split("\n")
            yield from (x + "\n" for x in lines)
        if f:
            *lines, rest = (rest + f.read()).split("\n")
            yield from (x + "\n" for x in lines)
            f.close()
        if more := definitions(out):
            yield json.dumps(more) + "\n"

    def cuts(self, path, about):
        self.begin()
        self.spawn([sys.executable, "-B", str(ROOT / "pipeline/cuts_cloud/run_cloud.py"), str(path), "--local", "--out", str(self.dir / "cuts.json")])
        shots, timing = [], None
        for line in self.proc.stdout:
            if m := re.match(r"shot \d+: frames (\d+)-(\d+) ?(\w*)", line):
                shots.append([int(m[1]), int(m[2]), m[3] or "start"])
            elif line.startswith("{"):
                timing = ast.literal_eval(line)
        self.finish("The cut detector failed")
        if not shots:
            raise Refused("The cut detector gave no shots")
        t, record = round(time.monotonic() - self.t0, 2), self.recorder(path, about)
        for e in (dict(t=t, step="cuts", shots=shots, partial=False, timing=timing), dict(t=t, step="done", seconds=t, cost_usd=0, usable_shots=None)):
            record.write(json.dumps(e) + "\n")
            self.tell(**e)
        record.close()

    # ---- shared
    def begin(self, **more):
        self.t0 = time.monotonic()
        self.tell(step="started", mode=self.mode, **more)

    def recorder(self, path, about):      # move this file into replays/ to be able to replay the run
        f = (self.dir / "recorded.jsonl").open("a", buffering=1)      # the whole move adds its own lines
        f.write(json.dumps(dict(t=0, step="replay_of", video=path.relative_to(ROOT).as_posix(), frames=about["frames"], fps=about["fps"], timing="recorded")) + "\n")
        return f

    def pass_through(self, record, lines=None):
        finished = False
        for line in lines or self.proc.stdout:
            try:
                e = json.loads(line)
            except ValueError:
                continue      # a stray print
            if not isinstance(e, dict) or "step" not in e or e["step"] in ("end", "video", "started", "replay_of"):
                continue
            finished, e = finished or e["step"] == "done", own_times(e)
            if record:
                with self.recording:
                    record.write(line)
            self.tell(**e)
        if record:
            record.close()
        self.finish("The run failed")
        if not finished:
            raise Refused("The run stopped early")

    def spawn(self, cmd, **env):
        self.proc = self.program(cmd, **env)

    def program(self, cmd, **env):
        if self.stopped:
            raise Refused("Stopped")
        with (self.dir / "stderr.txt").open("a") as err:
            program = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, errors="replace", bufsize=1, cwd=ROOT, start_new_session=True,
                                       env={**os.environ, "KICK3D_KEYHELPER": os.environ.get("KICK3D_KEYHELPER", "http://127.0.0.1:8798"), **env})   # the local key helper the live chain asks for model calls
        if self.stopped:      # stop() came in while the program was starting
            self.kill(program)
        return program

    def finish(self, what):
        code = self.proc.wait()
        if self.stopped:
            raise Refused("Stopped")
        if code:
            lines = (self.dir / "stderr.txt").read_text(errors="replace").strip().splitlines()
            raise Refused(f"{what}: {lines[-1].replace(str(ROOT), '')[:120] if lines else f'code {code}'}")

    def stop(self):
        self.stopped = True
        self.kill(self.proc)
        self.kill(self.beside)

    def kill(self, program):
        end_group(program)


ALL, LOCK = {}, threading.Lock()


def known_clip(video):
    """The clip under video/ that is this very file, byte for byte; None if there is none. Copies of earlier drops, screen recordings and versions with sound do not count."""
    clips = [*sorted(VIDEOS.glob("[!_]*/source*.mp4")), *sorted(VIDEOS.glob("*.mp4"))]
    size = video.stat().st_size
    return next((c for c in clips if ".sound" not in c.suffixes and c.stat().st_size == size and filecmp.cmp(video, c, shallow=False)), None)


def new_run(source, mode, speed, pose):
    with LOCK:
        for r in ALL.values():      # one live run at a time; opening a stored run costs nothing and stops nothing
            if mode != "replay" and r.mode != "replay" and not r.over:
                r.stop()
        run = Run(source, mode, speed, pose)
        ALL[run.id] = run
    run.start()
    return run


class Handler(serve.Handler):
    def ours(self):
        """Only this page may talk to us: not another site open in the same browser."""
        hosts = {f"localhost:{OPT.port}", f"127.0.0.1:{OPT.port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

    def do_GET(self, body=True):
        if not self.ours():
            return self.answer(403)
        url = urlsplit(self.path)
        if url.path == "/api/config":
            return self.json(dict(mode=OPT.mode, modes=MODES, speed=OPT.speed, pose=OPT.pose, poses=POSES, live_ready=LIVE.is_file()))
        if url.path == "/api/stored":
            return self.json(dict(runs=stored_runs.list_stored_runs(), scenes=stored_runs.scene_dates()))
        if url.path == "/api/show-changed":      # show.html reloads itself when this grows
            return self.json(stored_runs.newest_page_change())
        if url.path == "/api/events":
            return self.stream(ALL.get(parse_qs(url.query).get("run", [""])[0]))
        super().do_GET(body)

    def do_POST(self):
        self.close_connection = True
        if not self.ours():
            return self.answer(403)
        url, n = urlsplit(self.path), int(self.headers.get("Content-Length") or 0)
        try:
            if url.path == "/api/upload":
                return self.json(dict(path=self.upload(parse_qs(url.query).get("name", [""])[0], n)))
            if url.path == "/api/run" and n < 1 << 16:
                q = json.loads(self.rfile.read(n))
                mode, speed, pose = q.get("mode") or OPT.mode, float(q.get("speed") or OPT.speed), q.get("pose") or OPT.pose
                if mode not in MODES or pose not in tuple(POSES) or not 0.1 <= speed <= 100:
                    raise Refused("Unknown setting")
                source = str(q.get("source") or "").strip().strip("'\"")
                if source.startswith("replay:"):
                    mode = "replay"
                if not source and mode != "replay":
                    raise Refused("No video given")
                return self.json(dict(run=new_run(source, mode, speed, pose).id))
        except Refused as e:
            return self.json(dict(error=str(e)), 400)
        except (ValueError, AttributeError):
            return self.json(dict(error="Bad request"), 400)
        self.answer(404)

    def upload(self, name, n):
        if Path(name).suffix.lower() not in KINDS:
            raise Refused("Not a video file")
        if not 0 < n <= MAX_UPLOAD:
            raise Refused("File too big or empty")
        DROPPED.mkdir(parents=True, exist_ok=True)
        to = copy_name(name, n)
        part = DROPPED / f".{os.urandom(4).hex()}{to.suffix}"
        try:
            with part.open("wb") as f:
                left = n
                while left and (chunk := self.rfile.read(min(left, 1 << 20))):
                    f.write(chunk)
                    left -= len(chunk)
            if left:
                raise Refused("Upload was cut off")
            probe(part)
            known = known_clip(part)
            if known:      # its own place has what belongs to it: the version with sound
                print(f"dropped {name!r}: the same file as {known.relative_to(ROOT)}, which is used", flush=True)
                return known.relative_to(ROOT).as_posix()
            part.replace(to)
        finally:
            part.unlink(missing_ok=True)
        return to.relative_to(ROOT).as_posix()

    def json(self, d, code=200):
        data = json.dumps(d).encode()
        self.answer(code, {"Content-Type": "application/json", "Cache-Control": "no-store"}, len(data))
        self.wfile.write(data)

    def stream(self, run):
        if not run:
            return self.answer(404)
        self.close_connection = True
        self.send_response(200)
        for k, v in {"Content-Type": "text/event-stream", "Cache-Control": "no-store", "Connection": "close"}.items():
            self.send_header(k, v)
        self.end_headers()
        last = self.headers.get("Last-Event-ID", "")
        i = int(last) + 1 if last.isdigit() else 0
        try:
            while True:
                with run.news:
                    if i >= len(run.events) and not run.over:
                        run.news.wait(5)
                    new, over = run.events[i:], run.over
                for e in new:
                    self.wfile.write(f"id: {i}\ndata: {e}\n\n".encode())
                    i += 1
                if not new:
                    if over:
                        return
                    self.wfile.write(b": still here\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES, default="replay", help="what the page starts with")
    ap.add_argument("--speed", type=float, default=1.0, help="replay only: 2 is twice as fast")
    ap.add_argument("--live-python", default=sys.executable, help="the Python that runs pipeline/live/run.py")
    ap.add_argument("--port", type=int, default=PORT)
    ap.parse_args(namespace=OPT)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"http://localhost:{OPT.port}/live.html   mode: {OPT.mode}", flush=True)
    WARM.start()
    try:
        ThreadingHTTPServer(("127.0.0.1", OPT.port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        WARM.stop()
        for r in ALL.values():
            r.stop()
