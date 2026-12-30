"""Video in; the kicker's 3D motion and the ball's speed out, with a hosted Roboflow Workflow for every step that has one. Nothing is read from a stored run.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/e2e/run.py VIDEO --out DIR

On this machine: reading the video, the cuts, cutting pictures out, the cameras (pipeline/live/cam, and following them from picture to picture). Everything else: see README.md.
DIR gets events.jsonl, contact_N.jpg, camera_*.jpg, trace_N.json and sheets/ as pipeline/live/run.py writes them, and requests.jsonl, timing.json, motion.json of its own.
"""
import argparse
import importlib.util
import json
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(name, path):
    found = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(found)
    sys.modules[name] = module
    found.loader.exec_module(module)
    return module


live = load("live_run", ROOT / "live/run.py")          # its camera step is used as it is; it also puts pipeline/live/ and pipeline/live/cam on the path
EXACT_BACK, EXACT_AHEAD = 2.2, 0.6                      # seconds round the coarse frame: contact_exact/designs.py BACK, AHEAD
EXACT_SIZES, EXACT_MOST = ((1280, 80), (1280, 60), (960, 80), (960, 60)), 14e6      # contact_exact/run_exact.py
SPREAD, SAMPLE = 36, 5                                  # clips.py: tiles of the coarse sheet; frames measured for the picker's rule
RINGS = (6, 18, 36, 60, 90, 130, 200)                   # pictures from contact: each ring's crops are placed by the joints found in the one inside it
MOST_CALLS = 5500                                       # of the 6,000 allowed for the whole job


class Refused(Exception):
    """The key helper would not send a call. Not tried again and not sent another way."""


class Run(live.Run):
    def __init__(self, video, out):
        self.t0 = live.T0 = time.time()
        self.out = out
        (out / "sheets").mkdir(parents=True, exist_ok=True)
        for old in [*out.glob("*.jpg"), *out.glob("*.json*"), *(out / "sheets").glob("*.jpg")]:
            old.unlink()
        self.events = live.Events(out / "events.jsonl")
        self.cams = ProcessPoolExecutor(live.CAMERA_WORKERS, initializer=live.cam.warm)
        self.net = ProcessPoolExecutor(1)
        self.warm = [self.net.submit(live.nets.load)] + [self.cams.submit(live.cam.warm) for _ in range(live.CAMERA_WORKERS)]
        import contact_sheets
        import cv2
        import numpy as np
        import sequence
        from video import Video
        sys.path += [str(HERE.parent), str(HERE.parent / "motion"), str(ROOT.parent / "tools/keyhelper")]
        import client
        import hosted
        self.hosted, self.client = hosted, client
        self.motion_run = load("motion_run", HERE.parent / "motion/run.py")
        cv2.setNumThreads(2)
        self.cs, self.cv2, self.np, self.sequence, self.video = contact_sheets, cv2, np, sequence, Video(video)
        self.requests, self.spans, self.lock = open(out / "requests.jsonl", "w"), {}, threading.Lock()
        self.first_calls = self.count()
        self.stop, self.sent = None, set()
        emit, tell = self.events.emit, load("where", HERE / "where.py").where
        self.events.emit = lambda step, **data: emit(step, **{**data, **tell(step, data, self.sent)})
        real = hosted.run
        hosted.run = lambda name, inputs, timeout=300, tries=2: self.send(real, name, inputs, timeout, tries)       # motion/run.py calls it too
        self.pool, self.drawing, self.cutting = ThreadPoolExecutor(64), threading.Semaphore(6), threading.Semaphore(6)
        self.usable, self.accepted, self.last, self.views, self.sheets = [], {}, {}, {}, {}

    # ---- asking and timing
    def count(self):
        return self.client.status()["services"]["roboflow"]["calls"]

    def send(self, real, name, inputs, timeout, tries):
        """One request through /workflows/run with the definition as saved in the repository."""
        if self.stop:
            raise Refused(self.stop)
        t, error = time.time(), None
        self.sent.add(name.split("/")[-1])
        try:
            for last in (False, True):
                try:
                    return real(name, inputs, timeout, tries)
                except self.client.KeyHelperError as e:
                    if e.refused:
                        self.stop = "the key helper refused POST %s: %s" % (self.hosted.URL, e)
                        raise Refused(self.stop)
                    if last:                # it was sent and got no answer
                        raise
        except Exception as e:
            error = str(e)[:600]
            raise
        finally:
            with self.lock:
                self.requests.write(json.dumps(dict(workflow=name.split("/")[-1], start=round(t - self.t0, 2), seconds=round(time.time() - t, 2), error=error)) + "\n")
                self.requests.flush()

    def ask(self, name, inputs):
        return self.hosted.run(name, inputs)[0]

    def timed(self, step, f, *a):
        t = time.time()
        try:
            return f(*a)
        finally:
            with self.lock:
                self.spans.setdefault(step, []).append((round(t - self.t0, 2), round(time.time() - self.t0, 2)))

    def jpg(self, im, quality):
        return self.cv2.imencode(".jpg", im, [self.cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()

    # ---- the run
    def go(self):
        shots, jobs, t = [], [], time.time()
        for hist, grey in self.video.scan():            # as pipeline/live/run.py: a shot is started on as soon as its end can no longer change
            found = live.find_cuts(hist, grey, self.video.fps)
            settled = [s for s in found[:-1] if s[1] < len(hist) - live.SETTLED * self.video.fps]
            if settled[:len(shots)] != shots:
                raise RuntimeError("a settled cut changed")
            for n in range(len(shots), len(settled)):
                jobs.append(self.pool.submit(self.start, n, settled[n]))
            shots = settled
        if found[:len(shots)] != shots:
            raise RuntimeError("a settled cut changed at the end")
        for n in range(len(shots), len(found)):
            jobs.append(self.pool.submit(self.start, n, found[n]))
        self.shots = shots = found
        self.spans["cuts (laptop)"] = [(round(t - self.t0, 2), round(time.time() - self.t0, 2))]
        self.events.emit("cuts", partial=False, shots=shots, frames_read=len(hist), fps=self.video.fps)
        rows = [j.result() for j in jobs]
        # the coarse contact frame does not wait for the pick: that is a few calls too many and about ten seconds less
        coarse = [self.pool.submit(self.timed, "kick3d-contact", self.coarse, n, r["frames"]) for n, r in enumerate(rows)]
        picks = self.timed("kick3d-pick", self.ask, "kick3d-pick", dict(sheets=[self.hosted.image(self.sheets[n][0]) for n in range(len(rows))],
                           shots=[{k: v for k, v in r.items() if k != "frames"} for r in rows], fps=self.video.fps))[0]["picks"]
        jobs = []
        for p in picks:
            self.note("pick", **p)
            if p["picked"]:
                jobs.append(self.pool.submit(self.kick, p["shot"], shots[p["shot"]], p["description"], coarse[p["shot"]]))
        for j in jobs:
            j.result()
        self.finish3d()

    def start(self, n, shot):
        """The six-tile and the 36-tile sheet of a shot, drawn as pipeline/workflows_hosted/clips.py `prepare` draws them, and what the picker's rule measures."""
        with self.drawing:
            return self.timed("sheets (laptop)", self.draw, n, shot)

    def draw(self, n, shot):
        cs, cv2, np, (a, b) = self.cs, self.cv2, self.np, shot[:2]
        six, tiles, sample = cs.spread(a, b, cs.TILES), cs.spread(a, b, SPREAD), cs.spread(a, b, SAMPLE)
        g = self.video.grab(six + tiles + sample)
        seen = {f: cv2.resize(g[f], (960, round(g[f].shape[0] * 960 / g[f].shape[1])), interpolation=cv2.INTER_AREA) for f in {*six, *sample}}
        drawn = []
        for k, f in enumerate(tiles):
            p = cv2.resize(g[f], (476, 266), interpolation=cv2.INTER_AREA)
            cv2.rectangle(p, (0, 0), (44, 24), (0, 0, 0), -1)
            cv2.putText(p, str(k + 1), (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
            drawn.append(cv2.copyMakeBorder(p, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        self.sheets[n] = (self.jpg(cs.grid([cs.tile(seen[f], cs.TILE_W, "tile %d  frame %d" % (k + 1, f)) for k, f in enumerate(six)], 2), 85),
                          self.jpg(np.vstack([np.hstack(drawn[j:j + 6]) for j in range(0, SPREAD, 6)]), 88))
        for name, data in zip(("shot", "coarse"), self.sheets[n]):
            (self.out / "sheets" / ("%s_%d.jpg" % (name, n))).write_bytes(data)
        lines = sorted(cs.pitch_lines(seen[f]) for f in sample)
        return dict(n=n, start=a, end=b, seconds=round((b - a + 1) / self.video.fps, 2), green=sum(float((cs.green_mask(seen[f]) > 0).mean()) for f in sample) / len(sample),
                    line_length=float(sorted(x[1] for x in lines)[len(lines) // 2]), frames=tiles)

    def coarse(self, n, frames):
        return self.ask("kick3d-contact", dict(sheet=[self.hosted.image(self.sheets[n][1])], frames=[frames]))[0]["frame"]

    # ---- one picked shot: contact, camera, joints; no shot waits for another
    def kick(self, n, shot, about, coarse):
        box = None
        try:
            c, box = self.exact(n, shot, about, coarse.result())
        except Exception as error:  # noqa: BLE001
            c = dict(frame=None, confidence=None, why="failed: %s" % str(error)[:300])
        self.note("contact", shot=n, method="kick3d-contact-exact", **c)
        if c["frame"] is None:
            return self.note("camera", shot=n, frame=None, accepted=False, camera=None, score=None, why=["no contact frame"])
        import contact
        (self.out / ("trace_%d.json" % n)).write_text(json.dumps(dict(centre=c["frame"], box=[box] * len(contact.BOX_AT), coarse=c["coarse"], note="one box, at the contact frame, repeated")))
        try:
            picture = self.timed("cameras (laptop)", self.camera, n, shot, c["frame"])
        except Exception as error:  # noqa: BLE001
            return self.note("camera", shot=n, frame=c["frame"], accepted=False, camera=None, score=None, why=["failed: %s" % str(error)[:200]])
        if picture is None:
            return
        h, w = picture.shape[:2]
        box = [box[1] * w / 1000, box[0] * h / 1000, box[3] * w / 1000, box[2] * h / 1000]
        self.views[n] = v = dict(shot=n, contact=c["frame"], camera=self.accepted[n]["camera"], score=self.accepted[n]["score"], box=[box[0] * 1920 / w, box[1] * 1080 / h, box[2] * 1920 / w, box[3] * 1080 / h])
        job = self.pool.submit(self.still, v, box, w, h)
        try:
            self.moving(v, shot)
        except Exception as error:  # noqa: BLE001
            v["failed"] = "%s" % str(error)[:300]
            self.note("following", shot=n, failed=v["failed"])
        job.result()

    def exact(self, n, shot, about, coarse):
        if coarse is None:
            return dict(frame=None, confidence=None, why="kick3d-contact named no tile", coarse=None), None
        with self.cutting:
            def put():
                keep = lambda f: int(min(max(round(f), shot[0]), shot[1]))      # noqa: E731
                numbers = list(range(keep(coarse - EXACT_BACK * self.video.fps), keep(coarse + EXACT_AHEAD * self.video.fps) + 1))
                g = self.video.grab(numbers, EXACT_SIZES[0][0])
                for width, quality in EXACT_SIZES:
                    pictures = [self.jpg(g[f] if g[f].shape[1] <= width else self.cv2.resize(g[f], (width, round(width * g[f].shape[0] / g[f].shape[1])), interpolation=self.cv2.INTER_AREA), quality) for f in numbers]
                    if sum(map(len, pictures)) <= EXACT_MOST:
                        break
                return numbers, pictures
            numbers, pictures = self.timed("frames cut for contact (laptop)", put)
        r = self.timed("kick3d-contact-exact", self.ask, "contact_exact/kick3d-contact-exact", dict(frames=[self.hosted.image(p) for p in pictures], numbers=numbers, words=about or ""))[0]
        return dict(frame=r["frame"], confidence=r["confidence"], why=r["why"], coarse=coarse), r["kicker_box"]

    def still(self, v, box, w, h):
        """Joints and ball in the contact picture (kick3d-picture), for the one body at contact and the page."""
        n, np = v["shot"], self.np
        try:
            r = self.timed("kick3d-picture", self.ask, "kick3d-picture", dict(image=[self.hosted.image(self.out / ("contact_%d.jpg" % n))], kicker_box=[box]))[0]
        except Exception as error:  # noqa: BLE001
            r = dict(people=[], ball=None, why="failed: %s" % str(error)[:200])
        k = np.array([1920 / w, 1080 / h])
        v["still"] = [dict(p, xy=(np.array(p["xy"]) * k).tolist()) for p in r["people"]]
        best = r["people"][0] if r["people"] else {}
        self.note("joints", shot=n, frame=v["contact"], pose="ours", pose_name="RF-DETR Pose, fine-tuned", pose_note="kick3d-picture, hosted", xy=best.get("xy"), conf=best.get("conf"), score=best.get("score"), turn=best.get("turn"),
                  crop=None, people=len(r["people"]), why=None if best else r.get("why", "nobody found where the kicker should be"), left_toe=None, right_toe=None, toe_conf=None, toe_note="this model has no toes", ball_in_picture=r["ball"])

    # ---- the pictures round contact
    def moving(self, v, shot):
        s = v["track"] = self.sequence.Shot(self.video, dict(shot=v["shot"], frame=v["contact"], range=shot[:2], camera=v["camera"], score=v["score"]), self.np.zeros((17, 3)), self.video.fps, self.cams)
        s.box, v["people"], v["at"], v["asked"] = self.np.array(v["box"]), {}, {}, set()
        self.reach(v, -round(self.sequence.BEFORE * self.video.fps), round(self.sequence.AFTER * self.video.fps))

    def reach(self, v, back, ahead):
        """Cameras out to these offsets (pipeline/live/sequence.py Shot.look), then his joints there (kick3d-motion-joints), ring by ring."""
        s = v["track"]
        wanted = self.sequence.offsets(max(back, s.lo), min(ahead, s.hi))
        self.timed("cameras followed (laptop)", s.look, back, ahead, set(wanted))
        if s.failed:
            raise RuntimeError(s.failed)
        todo = [k for k in wanted if k in s.cams and k in s.keep and k not in v["asked"]]
        for lo, hi in zip((-1, *RINGS), (*RINGS, 10 ** 6)):
            ring = [k for k in todo if lo < abs(k) <= hi]
            if ring:
                self.timed("kick3d-motion-joints", self.ring, v, ring)

    def ring(self, v, ks):
        s, np, rows, corners, boxes = v["track"], self.np, [], [], {}
        for k in ks:
            b = boxes[k] = self.expect(v, k)
            x, y, half = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(2.2 * max(b[2] - b[0], b[3] - b[1]) / 2, 40) + 2         # as motion/run.py
            if not (0 < x < 1919 and 0 < y < 1079):
                continue
            jpg, at = self.motion_run.cut(s.keep[k], [x - half, y - half, x + half, y + half])
            corners.append((k, at))
            rows.append(dict(image=jpg, kicker_box=[float(b[0] - at[0]), float(b[1] - at[1]), float(b[2] - at[0]), float(b[3] - at[1])]))
        v["asked"].update(ks)
        if not rows:
            return
        for (k, at), o in zip(corners, self.motion_run.send("kick3d-motion-joints", rows, [], "joints")):
            v["people"][str(k)] = people = [dict(p, xy=(np.array(p["xy"]) + at).round(2).tolist()) for p in o["people"]]
            best = self.him(people, boxes[k])
            if best is not None:
                s.joints[k] = (np.array(best["xy"], float), np.array(best["conf"], float))
                v["at"][k] = self.sequence.around(*s.joints[k])

    def him(self, people, b):
        """Who is nearest to where he should be, by the rule of pipeline/live/joints.py `look`. Only places the next crops and the patch the clock looks at; the Workflow follows him by itself."""
        np, best = self.np, (None, -9)
        c, tall = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), max(b[2] - b[0], b[3] - b[1])
        for p in people:
            q = np.array(p["xy"], float)[5:]
            far, size = np.linalg.norm(np.median(q, 0) - c) / tall, np.linalg.norm(np.ptp(q, axis=0)) / tall
            if p["score"] >= 0.05 and far <= 0.6 and 0.45 < size < 1.9 and p["score"] - 0.8 * far > best[1]:
                best = p, p["score"] - 0.8 * far
        return best[0]

    def expect(self, v, k):
        """Where he should be in picture k: his place in the pictures nearer to contact, moved on at his pace, both against the still background."""
        import ptz_track as track
        s, np = v["track"], self.np
        side = 1 if k > 0 else -1
        have = {m: b for m, b in v["at"].items() if m * side >= 0} or {0: np.array(v["box"])}

        def steady(m):
            b = have[m]
            return track.transfer(s.cams[m], s.cams[0], np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]]))[0]
        a = min(have, key=lambda m: abs(m - k))
        size = np.array([have[a][2] - have[a][0], have[a][3] - have[a][1]])
        c = steady(a)
        others = [m for m in have if 4 <= abs(m - a) <= 12]
        if others and a != k:
            m = max(others, key=lambda m: abs(m - a))
            go = (c - steady(m)) / (a - m) * (k - a)
            most = size.max() * s.cams[0].focal / s.cams[a].focal
            c = c + go * min(1, most / max(np.linalg.norm(go), 1e-6))
        c = track.transfer(s.cams[0], s.cams[k], c[None])[0]
        half = size * s.cams[k].focal / s.cams[a].focal / 2
        return np.array([*(c - half), *(c + half)])

    # ---- all views together
    def numbers(self, v):
        """One view as kick3d-motion wants it (motion/feed.py `views`)."""
        import ptz_track as track
        pack = lambda c: [float(x) for x in (*c["position"], *self.np.ravel(c["rotation"]), c["focal"], c["k1"])]      # noqa: E731
        s, row = v.get("track"), dict(shot=v["shot"], contact=v["contact"], score=v["score"], camera=pack(v["camera"]), box=[float(x) for x in v["box"]])
        if v.get("failed") or not s:
            return dict(row, cameras={"0": row["camera"]}, clock={"0": 0}, people=v.get("people") or {})
        if not s.joints:
            b = v["box"]
            s.joints[0] = (self.np.array([[b[0], b[1]], [b[2], b[3]]]), None)
        clock, same = s.clock()
        cams = s.settled()[0]
        return dict(row, cameras={str(k): pack(track.to_json(c)) for k, c in sorted(cams.items())}, clock={str(k): int(n) for k, n in clock.items()}, repeated=sorted(int(k) for k in same),
                    people={k: p for k, p in v["people"].items() if int(k) in cams})

    def finish3d(self):
        views = [self.views[n] for n in sorted(self.views)]
        fps = self.video.fps
        none = dict(verdict="refused", names=self.sequence.NAMES, times=[], joints=None, views=[], checks={})
        if not views:
            why = ["no view with a camera"]
            self.note("body3d", **{**none, "why": why})
            self.note("body3d_seq", **{**none, "why": why})
            return self.note("ball", verdict="refused", why=why, contact=None, launch=None, track=[], views=[], checks={})
        still = self.pool.submit(self.one_body, views)
        self.note("body3d_seq_started")
        t, twice, r = time.time(), False, None
        try:
            given = self.timed("numbers for the motion (laptop)", lambda: list(self.pool.map(self.numbers, views)))
            o = self.timed("kick3d-motion", self.ask, "motion/kick3d-motion", dict(views=given, fps=fps, sides="window", body={}))[0]
            # pipeline/live/sequence.py: a replay that runs slower is looked at further out, once
            back, ahead, more = -round(self.sequence.BEFORE * fps), round(self.sequence.AFTER * fps), {}
            for q in o["motion"]["views"]:
                if q.get("speed") and q["speed"] < 0.85:
                    more[q["shot"]] = round(back / q["speed"] + q["shift"]), round(ahead / q["speed"] + q["shift"])
            if more:
                twice = True
                list(self.pool.map(lambda n: self.reach(self.views[n], *more[n]), more))
                given = self.timed("numbers for the motion (laptop)", lambda: list(self.pool.map(self.numbers, views)))
                o = self.timed("kick3d-motion", self.ask, "motion/kick3d-motion", dict(views=given, fps=fps, sides="window", body={}))[0]
            r = dict(motion=o["motion"], body=o["body"], looks=o["ball_looks"], ball=None, further_out=more)
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            r = dict(motion=dict(none, why=["failed: %s" % str(error)[:300]]), body=None, looks=[], ball=None)
        self.note("body3d_seq", **{**r["motion"], "seconds": round(time.time() - t, 2), "motion_pose": dict(pose="ours-c", pose_name="RF-DETR Pose, fine-tuned (training c)", toes_from=None), "looked_further_out": twice})
        t = time.time()
        try:
            if r["looks"]:
                self.timed("ball: kick3d-ball-pictures, kick3d-ball, kick3d-ball-streaks", self.ball, r, given)
            b = r["ball"] or dict(verdict="refused", why=["no place to look for the ball: no motion or fewer than 2 views"], contact=None, launch=None, track=[], views=[], checks={})
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            b = dict(verdict="refused", why=["failed: %s" % str(error)[:300]], contact=None, launch=None, track=[], views=[], checks={})
        self.note("ball", **{**b, "finder": "both", "seconds": round(time.time() - t, 2)})
        still.result()
        (self.out / "motion.json").write_text(json.dumps(dict(r, given=given if r["body"] is not None else None)))

    def one_body(self, views):
        t = time.time()
        try:
            b = self.timed("kick3d-body", self.ask, "kick3d-body", dict(views=[dict(shot=v["shot"], camera=v["camera"], score=v["score"], people=v.get("still") or []) for v in views]))[0]["body"]
        except Exception as error:  # noqa: BLE001
            b = dict(verdict="refused", why=["failed: %s" % str(error)[:300]], names=self.sequence.NAMES, joints=None, views=[], checks={})
        k = self.np.array(self.video.size) / [1920, 1080]
        for row in b["views"]:
            row["frame"] = self.views[row["shot"]]["contact"]
            if row.get("xy"):
                row["xy"] = (self.np.array(row["xy"]) * k).round(1).tolist()
        self.note("body3d", **{**b, "pose": "ours", "pose_name": "RF-DETR Pose, fine-tuned", "seconds": round(time.time() - t, 2)})

    def ball(self, r, given):
        """motion/run.py `ball`, fed with the pictures of this run."""
        film, contact = {}, {v["shot"]: v for v in self.views.values()}
        for v in contact.values():
            if v.get("track"):
                film.update({v["contact"] + k: im for k, im in v["track"].keep.items()})

        def read(frames):
            groups = []
            for f in sorted(set(frames) - set(film)):
                if groups and f - groups[-1][-1] < 60:
                    groups[-1].append(f)
                else:
                    groups.append([f])
            for got in self.pool.map(self.video.grab, groups):
                film.update({f: self.full(im) for f, im in got.items()})
        self.motion_run.ball(r, given, dict(fps=self.video.fps), film, read, [], {})


def no_stored_runs(out):
    """Stops the program if this process opens a file of any earlier run or an answer key (Python's own open; the camera workers only get pictures)."""
    kept = [str(ROOT.parent / p) for p in ("pipeline/live/out", "pipeline/live/checked", "pipeline/workflows_hosted", "training/labels", "experiments/fresh", "pipeline/step1/testset", "handmarks", "scene")]

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.abspath(os.fsdecode(args[0]))
            if p.startswith(tuple(kept)) and not p.startswith(str(out)) and not re.fullmatch(r".*\.(py|pyc)|.*/kick3d-[a-z-]+\.json", p):
                raise RuntimeError("opened a file of a stored run: " + p)
    sys.addaudithook(hook)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not a.video.is_file():
        ap.error("no such video: %s" % a.video)
    no_stored_runs(a.out.resolve())
    # pipeline/live/cam and pipeline/step1/pick each have a file named common.py. In pipeline/live/run.py the second one wins, and the search for a camera in other frames then fails; here each gets its own
    import judge, learned_solve, ptz_track      # noqa: F401,E401
    sys.modules.pop("common", None)
    sys.path[:0] = [str(ROOT / "workflow/cuts"), str(ROOT / "step1/pick")]
    run, failed = Run(a.video, a.out.resolve()), None
    try:
        if run.first_calls > MOST_CALLS:
            raise RuntimeError("the key helper has counted %d Roboflow calls already" % run.first_calls)
        run.go()
    except BaseException as error:  # noqa: BLE001
        traceback.print_exc()
        failed = str(error)[:400]
    seconds, calls = round(time.time() - run.t0, 1), run.count() - run.first_calls
    run.events.emit("done", seconds=seconds, cost_usd=None, calls=calls, usable_shots=sorted(run.usable), last_event_of_step=run.last, **({"error": failed} if failed else {}))
    steps = {k: dict(times=len(x), first_start=min(p[0] for p in x), last_end=max(p[1] for p in x), longest=round(max(p[1] - p[0] for p in x), 1), added_up=round(sum(p[1] - p[0] for p in x), 1)) for k, x in run.spans.items()}
    (a.out / "timing.json").write_text(json.dumps(dict(seconds=seconds, calls=calls, steps=steps), indent=1))
    for pool in (run.cams, run.net):
        for p in list(pool._processes.values()):
            p.kill()
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
