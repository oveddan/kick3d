#!/usr/bin/env python3
"""Video in; shots, kick shots, contact frames, cameras, the kicker's joints and one 3D body (and a short 3D sequence) out, one JSON line each, as soon as each is known.

    KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python pipeline/live/run.py VIDEO [--out DIR] [--contact direct|hybrid|decision|v2]
    KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python pipeline/live/run.py --from-run DIR --out NEWDIR      only joints and 3D, from a stored run
    ... --sequence              step 7 too: the 3D body through the kick (needs pipeline/live/vitpose_server.py)
    ... --motion-pose ours      step 7's joints from our hosted model instead of ViTPose, whatever --pose is; ours-c: a later training of it (motion_pose.md)
    ... --sides window          step 7 settles left and right from all views over the whole window (motion_sides.md)
    ... --before 0.9 --after 0.25   step 7: the window, seconds of real time either side of contact (default 0.5 and 0.25)
    ... --ball / --no-ball      step 8: the ball in 3D (SAM 3 at Roboflow, through the key helper); on with --sequence
    ... --ball-finder both      who looks for the ball: sam3 (default), detector (ours, quicker), or both: the detector, then SAM 3 where it fails (ball_finder.md)
    ... --ball-centre circle    the ball's place from a circle on the edge of its mask, instead of the middle of the mask (default: centroid; ball_centre.md)
    ... --cam-parallel          the camera step splits its work over the same 14 workers: the same cameras, sooner (README.md)
    ... --other-frames          repairs the camera search in other frames of a refused shot, which otherwise always fails here (README.md): can add cameras
    ... --cam-markings midfield the camera's paint check also knows the halfway line and the centre circle; all: corner arcs and the far half too (cam_midfield.md)
    ... --pose vitpose          joints from ViTPose+ huge; first start pipeline/live/vitpose_server.py (see README.md)
    ... --pose ours             joints from our fine-tuned RF-DETR Pose, hosted at Roboflow (see pose_models.md); toes still need that service

Events go to stdout and DIR/events.jsonl. See README.md for the format.
"""
import time
T0 = time.time()
import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

sys.dont_write_bytecode = True
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"          # the camera workers are one process per core already
os.environ["OPENBLAS_NUM_THREADS"] = "1"            # the same on Linux
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(HERE / "cam")]
import elsewhere  # noqa: E402
import nets  # noqa: E402  (light: torch is only loaded inside its process)
import solve as cam  # noqa: E402

CAMERA_WORKERS = 14
POSES = ("rfdetr", "vitpose", "ours")       # joints.py
SETTLED = 1.0               # seconds behind the reading position after which a cut can no longer change


class Events:
    def __init__(self, path):
        self.file, self.lock = open(path, "w"), threading.Lock()

    def emit(self, step, **data):
        with self.lock:
            line = json.dumps({"t": round(time.time() - T0, 2), "step": step, **data})
            print(line, flush=True)
            self.file.write(line + "\n")
            self.file.flush()


def find_cuts(hist, grey, fps):
    """The cut detector: fingerprints of every frame -> [[start, end, kind]], end inclusive. Swap this one function to use another."""
    from cut_clip import find_shots
    return [[int(a), int(b), k] for a, b, k in find_shots(hist, grey, fps)[0]]


class Run:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        (self.out / "sheets").mkdir(parents=True, exist_ok=True)
        for old in list(self.out.glob("*.jpg")) + list((self.out / "sheets").glob("*.jpg")) + [self.out / "calls.jsonl"]:
            old.unlink(missing_ok=True)
        self.events = Events(self.out / "events.jsonl")
        self.cams = ProcessPoolExecutor(CAMERA_WORKERS, initializer=cam.warm)
        self.net = ProcessPoolExecutor(1)
        self.warm = [self.net.submit(nets.load)] + [self.cams.submit(cam.warm) for _ in range(CAMERA_WORKERS)]
        if args.cam_parallel:
            import parallel_run
            self.cams = parallel_run.Cores(self.cams, CAMERA_WORKERS)
        import contact
        import contact_sheets
        import cv2
        import finish
        import label_shots
        import rank
        from models import Models
        from video import Video
        cv2.setNumThreads(2)
        self.contact, self.cs, self.cv2, self.ls, self.rank = contact, contact_sheets, cv2, label_shots, rank
        contact_sheets.SHEETS = self.out
        self.models = Models(args.cap, self.out / "calls.jsonl")
        self.video = Video(args.video)
        self.pool, self.describing, self.jobs, self.labels, self.usable, self.accepted = ThreadPoolExecutor(48), [], [], {}, [], {}
        self.last = {}
        self.finish = finish.Finish(self.note, args.pose, args.motion_pose, args.sides, (args.before, args.after))

    def go(self):
        shots, launched = [], 0
        for hist, grey in self.video.scan():
            read = len(hist)
            found = find_cuts(hist, grey, self.video.fps)
            settled = [s for s in found[:-1] if s[1] < read - SETTLED * self.video.fps]
            if settled[:launched] != shots[:launched]:
                raise RuntimeError("a settled cut changed: %s, now %s" % (shots[:launched], settled[:launched]))
            if len(settled) > launched:
                shots = settled
                self.events.emit("cuts", partial=True, shots=shots, frames_read=read)
                for n in range(launched, len(shots)):
                    self.start(n, shots[n])
                launched = len(shots)
        if found[:launched] != shots:
            raise RuntimeError("a settled cut changed at the end")
        shots = found
        self.events.emit("cuts", partial=False, shots=shots, frames_read=len(hist), fps=self.video.fps)
        for n in range(launched, len(shots)):
            self.start(n, shots[n])
        self.shots, self.grey = shots, grey
        described = [j.result() for j in self.describing]
        doubtful = [n for n, picked in enumerate(described) if not picked]
        if doubtful:
            self.consolidate(doubtful)
        for j in self.jobs:         # contact, camera and joints of each shot, added by the picker
            j.result()
        self.finish.body()
        seq = self.finish.sequence(self.video, shots, self.cams) if self.args.sequence else None
        if self.args.ball:
            self.finish.ball(self.video, seq, self.args.ball_finder, self.args.ball_centre)
        self.events.emit("done", seconds=round(time.time() - T0, 1), cost_usd=round(self.models.spent, 4), calls=self.models.calls,
                         usable_shots=sorted(self.usable), last_event_of_step=self.last)

    def start(self, n, shot):
        self.describing.append(self.pool.submit(self.describe, n, shot))

    # ---- picker: the prompts and rules of pipeline/step1/pick
    def describe(self, n, shot):
        """One call on six tiles of the shot. A shot in which a kick is seen is picked at once: rank.py keeps those whatever the
        whole-video call says. Returns False if that call is still needed."""
        cs, ls = self.cs, self.ls
        tiles, sample = cs.spread(shot[0], shot[1], cs.TILES), cs.spread(shot[0], shot[1], cs.LINE_SAMPLES)
        row = {"n": n, "start": shot[0], "end": shot[1], "seconds": round((shot[1] - shot[0] + 1) / self.video.fps, 2), "tile_frames": tiles}
        label = None
        try:
            pictures = self.video.grab(tiles + sample, 960)
            sheet = cs.grid([cs.tile(pictures[f], cs.TILE_W, "tile %d  frame %d" % (k + 1, f)) for k, f in enumerate(tiles)], 2)
            self.cv2.imwrite(str(self.out / "sheets" / ("shot_%d.jpg" % n)), sheet, [self.cv2.IMWRITE_JPEG_QUALITY, 85])
            lines = sorted(cs.pitch_lines(pictures[f]) for f in sample)
            row.update(green=sum((cs.green_mask(pictures[f]) > 0).mean() for f in sample) / len(sample), line_length=sorted(x[1] for x in lines)[len(lines) // 2])
            label = self.models.ask(ls.SHOT_PROMPT, [sheet], "s%d_describe" % n, ls.check_label, max_tokens=6000, **self.contact.LOW)
        except Exception as error:  # noqa: BLE001
            row["error"] = str(error)[:200]
        self.labels[n] = (row, label)
        if label and (label["kick_visible"] or label["contact_tile"] is not None):
            self.picked(n, shot, True, label["kind"], label["description"], "a kick is seen in the shot")
            return True
        return False

    def picked(self, n, shot, yes, kind, description, why):
        self.note("pick", shot=n, picked=yes, kind=kind, description=description, why=why)
        if yes:
            self.jobs.append(self.pool.submit(self.kick, n, shot, description))

    def consolidate(self, doubtful):
        """Shots without a visible kick: the whole-video call decides, by rank.py's rule (left out only on a confident no)."""
        ls, rows, labels = self.ls, [self.labels[n][0] for n in range(len(self.shots))], {n: x[1] for n, x in self.labels.items()}
        verdict = None
        try:
            self.cs.video_sheet("sheets", rows)
            prompt = ls.CONSOLIDATE_PROMPT % ls.shot_lines(rows, {ls.span(r): labels[r["n"]] for r in rows if labels[r["n"]]}, self.video.fps)
            verdict = self.models.ask(prompt, [self.cv2.imread(str(self.out / "sheets" / "video.jpg"))], "consolidate",
                                      ls.check_consolidation({r["n"] for r in rows}), max_tokens=16000)
        except Exception as error:  # noqa: BLE001
            print("whole-video call failed: %s" % error, file=sys.stderr)
        for n in doubtful:
            row, label = self.labels[n]
            if not label:
                self.picked(n, self.shots[n], False, None, None, "the picker gave no answer: %s" % row.get("error"))
                continue
            v = dict(verdict["shots"][str(n)], number=n, main_shots=verdict["main_shots"]) if verdict else None
            no = v is not None and self.rank.confident_no({"facts": label, "verdict": v}, self.rank.measure_score(row))
            self.picked(n, self.shots[n], not no, v["kind"] if v else label["kind"], label["description"],
                        v["reason"] if v else "no answer from the whole-video call: kept")

    # ---- contact frame, camera and joints of one shot
    def kick(self, n, shot, about):
        trace = {}
        try:
            c = self.contact.find(self.args.contact, self.video, self.models, shot, n, trace, about)
        except Exception as error:  # noqa: BLE001
            c = {"frame": None, "confidence": None, "method": self.args.contact, "why": "failed: %s" % str(error)[:200]}
        (self.out / ("trace_%d.json" % n)).write_text(json.dumps(trace))
        self.note("contact", shot=n, **c)
        if c["frame"] is None:
            return self.note("camera", shot=n, frame=None, accepted=False, camera=None, score=None, why=["no contact frame"])
        try:
            picture = self.camera(n, shot, c["frame"])
        except Exception as error:  # noqa: BLE001
            self.note("camera", shot=n, frame=c["frame"], accepted=False, camera=None, score=None, why=["failed: %s" % str(error)[:200]])
            return
        if picture is not None:
            self.finish.joints(n, shot, self.video.fps, c["frame"], picture, trace, self.accepted[n])

    def camera(self, n, shot, frame):
        """Learned start first (quick). If refused: the classical search on this frame and, meanwhile, the learned one on other frames of the shot, carried
        here (cam/elsewhere.py). The classical answer wins if accepted. Returns the picture of the contact frame if a camera was accepted."""
        picture = self.video.grab([frame])[frame]
        self.cv2.imwrite(str(self.out / ("contact_%d.jpg" % n)), picture, [self.cv2.IMWRITE_JPEG_QUALITY, 88])
        name = str(self.out / ("camera_%d_%d_%%s.jpg" % (n, frame)))

        def look(im):
            return self.net.submit(nets.look, self.full(im)).result()

        def row(r):
            return {"frame": frame, **{k: r[k] for k in ("kind", "score", "why", "seconds")}}

        def accept(r, tried, **more):
            self.usable.append(n)
            self.accepted[n] = dict(frame=frame, camera=r["camera"], score=r["score"])
            self.note("camera", shot=n, frame=frame, accepted=True, camera=r["camera"], score=r["score"], from_contact=0, tried=tried, **more)
            return picture

        own = self.cams.submit(cam.solve, "learned", picture, look(picture), name % "learned").result()
        if own["accepted"]:
            return accept(own, [row(own)], method="learned", choice=own["choice"])
        job = self.cams.submit(cam.solve, "classical", picture, None, name % "classical")
        try:
            other = elsewhere.find(self.video, shot, frame, picture, own, look, lambda im, rec: self.cams.submit(cam.solve, "learned", im, rec),
                                   lambda im, c: self.cams.submit(elsewhere.settle, im, c), stop=lambda: job.done() and job.result()["accepted"],
                                   **(dict(ask=lambda f, *a: self.cams.submit(f, *a).result()) if getattr(getattr(self, "args", None), "other_frames", False) else {}))      # a Run made without args (the hosted runner) keeps the old behaviour
        except Exception as error:  # noqa: BLE001            never at the cost of the classical answer
            other = dict(accepted=False, score=None, why=["other frames failed: %s" % str(error)[:200]], tried=[])
        r = job.result()
        tried = [row(own), row(r)] + other["tried"]
        if r["accepted"]:
            return accept(r, tried, method="classical", choice=r["choice"])
        if other["accepted"]:
            self.cams.submit(cam.sketch, picture, other["camera"], name % "carried")
            return accept(other, tried, method="carried", choice=other["place"], solved_at=other["solved_at"])
        best = max((own, r), key=lambda x: x["score"] or 0)
        self.note("camera", shot=n, frame=frame, accepted=False, camera=None, score=best["score"], why=best["why"] + other["why"], tried=tried)

    def full(self, im):
        return im if im.shape[:2] == (1080, 1920) else self.cv2.resize(im, (1920, 1080))

    def note(self, step, **data):
        self.last[step] = round(time.time() - T0, 1)
        self.events.emit(step, **data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path, nargs="?")
    ap.add_argument("--from-run", type=Path, help="run only joints and 3D, on what this earlier run stored")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--contact", default="direct", choices=("direct", "hybrid", "decision", "v2"))
    ap.add_argument("--cap", type=float, default=1.5, help="stop asking outside models after this many dollars")
    ap.add_argument("--pose", default=os.environ.get("KICK3D_POSE", "rfdetr"), choices=POSES, help="which model draws the joints (or set KICK3D_POSE)")
    ap.add_argument("--motion-pose", default="vitpose", choices=("vitpose", "ours", "ours-c"), help="step 7: which model draws the joints of the motion (ours: run C; ours-c: the later training c)")
    ap.add_argument("--motion-model", metavar="ID", help="step 7: any other hosted model with the same 17 joints, by its Roboflow id (workspace/model); instead of --motion-pose")
    ap.add_argument("--sides", default=None, choices=("view", "window"), help="step 7: left and right settled view by view, or from all views over the whole window (motion_sides.md). Left out: view with ViTPose, window when our model draws the motion")
    ap.add_argument("--sequence", action=argparse.BooleanOptionalAction, default=os.environ.get("KICK3D_SEQUENCE", "") == "1", help="step 7: a 3D sequence through the kick (or set KICK3D_SEQUENCE=1)")
    ap.add_argument("--before", type=float, default=0.5, metavar="SECONDS", help="step 7: how long before contact the motion starts, real time (default 0.5)")
    ap.add_argument("--after", type=float, default=0.25, metavar="SECONDS", help="step 7: how long after contact it ends (default 0.25)")
    ap.add_argument("--ball", action=argparse.BooleanOptionalAction, default=None, help="step 8: the ball at contact and how fast it leaves (or set KICK3D_BALL=1 or 0); on if --sequence is on")
    ap.add_argument("--ball-finder", default="sam3", choices=("sam3", "detector", "both"), help="step 8: who looks for the ball: SAM 3, our own detector, or the detector with SAM 3 as a backup")
    ap.add_argument("--ball-centre", default="centroid", choices=("centroid", "circle"), help="step 8: the ball's place in a picture: the middle of its mask, or of a circle on the mask's edge")
    ap.add_argument("--cam-parallel", action="store_true", help="split each camera's work over the camera workers: the same cameras, sooner")
    ap.add_argument("--other-frames", action="store_true", help="let the camera search in other frames of a refused shot work (it fails without this): can add cameras")
    ap.add_argument("--cam-markings", default=os.environ.get("KICK3D_CAM_MARKINGS") or "goal", choices=("goal", "midfield", "all"), help="which markings the camera's paint check looks for: those near the goal (default), or the halfway line and centre circle too, or also corner arcs and the far half (or set KICK3D_CAM_MARKINGS)")
    args = ap.parse_args()
    os.environ["KICK3D_CAM_MARKINGS"] = args.cam_markings       # the camera workers inherit it: cam/paint.py
    if not (0.1 <= args.before <= 5 and 0.1 <= args.after <= 5):
        ap.error("--before and --after want 0.1 to 5 seconds")
    if args.motion_model:
        if "/" not in args.motion_model:
            ap.error("--motion-model wants workspace/model")
        args.motion_pose = args.motion_model
    if args.sides is None:       # our model needs the window naming (14 of 46 instants exchanged on the unseen clip without it); ViTPose keeps the old way until the bar in motion_sides.md is met
        args.sides = "view" if args.motion_pose == "vitpose" else "window"
    if args.ball is None:
        args.ball = os.environ["KICK3D_BALL"] == "1" if os.environ.get("KICK3D_BALL") else args.sequence
    if args.pose not in POSES:          # argparse does not check a default
        ap.error("KICK3D_POSE must be one of " + ", ".join(POSES))
    if args.from_run:
        import finish
        finish.from_run(args.from_run, args.out or HERE / "out" / ("from_" + args.from_run.name), args.pose, args.sequence, args.video, args.ball, args.ball_finder, args.ball_centre, args.motion_pose, args.sides, (args.before, args.after))
        return
    if not args.video or not args.video.is_file():
        ap.error("no such video: %s" % args.video)
    args.out = (args.out or HERE / "out" / (args.video.parent.name if args.video.stem.startswith("source") else args.video.stem)).resolve()
    sys.path[:0] = [str(ROOT / "workflow" / "cuts"), str(ROOT / "step1" / "pick")]
    run = Run(args)
    failed = 0
    try:
        run.go()
    except BaseException as error:
        traceback.print_exc()
        run.events.emit("done", seconds=round(time.time() - T0, 1), cost_usd=round(run.models.spent, 4), usable_shots=sorted(run.usable), error=str(error)[:300])
        failed = 1
    for pool in (run.cams, run.net):            # searches nobody waits for any more are stopped, not waited for
        for p in list(pool._processes.values()):
            p.kill()
    if args.cam_parallel:
        run.cams.close()
    os._exit(failed)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")  # the default on a Mac; on Linux a worker would otherwise copy this process, threads and all
    main()
