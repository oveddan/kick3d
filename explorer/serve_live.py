"""workflow/.venv/bin/python -B explorer/serve_live.py [--mode replay|cuts-live|live] [--speed 1]  -> http://localhost:8781/live.html

Takes a video (a dropped file, a path, or a YouTube link), starts one run on it, and streams the run's events to the page.
A run is a subprocess whose stdout lines are events (explorer/README.md has the format). This machine only.
Needs OpenCV, hence the project's venv.
"""
import argparse
import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import cv2

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve  # noqa: E402  the explorer's server: its file sending, with Range

ROOT, VIDEOS, DROPPED, RUNS, REPLAYS = HERE.parent, HERE.parent / "video", HERE.parent / "video/_dropped", HERE / "runs", HERE / "replays"
PORT, MAX_UPLOAD = 8781, 4 << 30
LIVE = ROOT / "live/run.py"
MODES = ("replay", "cuts-live", "live")
POSES = {"vitpose": "ViTPose", "rfdetr": "RF-DETR stock", "ours": "RF-DETR Pose, fine-tuned"}      # what draws the joints in a live run: run.py --pose
KINDS = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm", ".mkv": "video/x-matroska"}
PAGES = {"/live.html": "text/html; charset=utf-8", "/live.js": "text/javascript; charset=utf-8", "/live.css": "text/css; charset=utf-8",
         "/geometry.js": "text/javascript; charset=utf-8", "/style.css": "text/css; charset=utf-8", "/data.json": "application/json"}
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


class Run:
    def __init__(self, source, mode, speed, pose):
        self.id = time.strftime("%Y%m%d-%H%M%S-") + os.urandom(3).hex()
        self.source, self.mode, self.speed, self.pose = source, mode, speed, pose
        self.dir, self.events, self.news = RUNS / self.id, [], threading.Condition()
        self.proc, self.stopped, self.over, self.t0 = None, False, False, None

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
            replay = self.find_replay(None) if self.mode == "replay" and not self.source else None
            path = ROOT / replay[1]["video"] if replay else self.fetch()
            about = probe(path)
            self.tell(step="video", url="/" + path.relative_to(ROOT).as_posix(), **about)
            if self.mode == "replay":
                replay = replay or self.find_replay(about)
                self.replay(replay)
            elif self.mode == "cuts-live":
                self.cuts(path, about)
            else:
                self.live(path, about)
        except Refused as e:
            self.tell(step="error", message=str(e))
        except Exception as e:      # say it on the screen rather than fail silently
            self.tell(step="error", message=f"{type(e).__name__}: {str(e)[:120]}")
        finally:
            self.tell(step="end")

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
        DROPPED.mkdir(exist_ok=True)      # only video/ is served, so a file from elsewhere is copied in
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
        self.begin(timing=head.get("timing"), speed=self.speed)
        self.spawn([sys.executable, str(HERE / "replay.py"), str(f), "--speed", str(self.speed)])
        self.pass_through(None)

    def live(self, path, about):
        if not LIVE.is_file():
            raise Refused("live/run.py is not there yet")
        self.begin()
        self.spawn([OPT.live_python, "-u", str(LIVE), str(path), "--out", str(self.dir), "--pose", self.pose])
        self.pass_through(self.recorder(path, about))

    def cuts(self, path, about):
        self.begin()
        self.spawn([sys.executable, "-B", str(ROOT / "cuts_cloud/run_cloud.py"), str(path), "--local", "--out", str(self.dir / "cuts.json")])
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
        f = (self.dir / "recorded.jsonl").open("w", buffering=1)
        f.write(json.dumps(dict(t=0, step="replay_of", video=path.relative_to(ROOT).as_posix(), frames=about["frames"], fps=about["fps"], timing="recorded")) + "\n")
        return f

    def pass_through(self, record):
        finished = False
        for line in self.proc.stdout:
            try:
                e = json.loads(line)
            except ValueError:
                continue      # a stray print
            if not isinstance(e, dict) or "step" not in e or e["step"] in ("end", "video", "started", "replay_of"):
                continue
            finished = finished or e["step"] == "done"
            if record:
                record.write(line)
            self.tell(**e)
        if record:
            record.close()
        self.finish("The run failed")
        if not finished:
            raise Refused("The run stopped early")

    def spawn(self, cmd):
        if self.stopped:
            raise Refused("Stopped")
        with (self.dir / "stderr.txt").open("a") as err:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, errors="replace", bufsize=1, cwd=ROOT, start_new_session=True,
                                         env={**os.environ, "KICK3D_KEYHELPER": os.environ.get("KICK3D_KEYHELPER", "http://127.0.0.1:8798")})   # the local key helper the live chain asks for model calls
        if self.stopped:      # stop() came in while the program was starting
            self.kill()

    def finish(self, what):
        code = self.proc.wait()
        if self.stopped:
            raise Refused("Stopped")
        if code:
            lines = (self.dir / "stderr.txt").read_text(errors="replace").strip().splitlines()
            raise Refused(f"{what}: {lines[-1].replace(str(ROOT), '')[:120] if lines else f'code {code}'}")

    def stop(self):
        self.stopped = True
        self.kill()

    def kill(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


ALL, LOCK = {}, threading.Lock()


def new_run(source, mode, speed, pose):
    with LOCK:
        for r in ALL.values():      # one run at a time
            if not r.over:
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
    ap.add_argument("--live-python", default=sys.executable, help="the Python that runs live/run.py")
    ap.add_argument("--port", type=int, default=PORT)
    ap.parse_args(namespace=OPT)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"http://localhost:{OPT.port}/live.html   mode: {OPT.mode}", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", OPT.port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for r in ALL.values():
            r.stop()
