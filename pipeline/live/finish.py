"""Steps 5 to 8 of a run: joints in each usable view, one 3D body, a short 3D sequence round it, and the ball. Used by run.py, live and from a stored run."""
import json
import threading
import time
from pathlib import Path

import numpy as np

import body3d
import joints

BALL_WAIT = 30              # seconds: a ball that is not there by then is given up, so that the run can end


class Finish:
    def __init__(self, note, pose="rfdetr", motion="vitpose", sides="view", window=None):
        """`pose`: which model draws the joints at contact (see joints.py); `motion`: which draws those of step 7, "vitpose", "ours" or "ours-c";
        `window`: (seconds before, seconds after contact) of step 7, or None for its own."""
        self.window = window
        self.motion, self.sides = motion, sides          # sides: how step 7 settles left and right (sequence.build)
        self.pose, self.asked = pose, []
        self.note, self.views, self.left_out, self.lock = note, [], [], threading.Lock()

    def joints(self, n, shot, fps, frame, picture, trace, camera):
        """Step 5 for one shot with an accepted camera. `camera` is that shot's camera event. Never raises."""
        t = time.time()
        h, w = picture.shape[:2]
        people, crop, why, seen, model, note, no_toes = [], None, None, 0, self.pose, None, None
        box = None
        try:
            box = joints.box_at(trace, shot, frame, fps, (w, h))
            got = joints.look_with(self.pose, picture, box)
            people, crop, seen, model, note = got["people"], got["crop"], got["seen"], got["pose"], got["note"]
            if not people:
                why = "nobody found where the kicker should be (%d people seen in the crop, all elsewhere or of the wrong size)" % seen
        except Exception as error:  # noqa: BLE001
            why = "failed: %s" % str(error)[:200]
        if people:                                          # never at the cost of the joints
            t1 = time.time()
            try:
                feet = joints.toes([(picture, box, None)])[0]
                for p in people:
                    p["toes"], p["toe_conf"] = joints.own_toes(p["xy"], p["conf"], feet)
            except Exception as error:  # noqa: BLE001
                no_toes = str(error)[:200]
            toe_seconds = round(time.time() - t1, 2)
        best = people[0] if people else None
        tips = {n: body3d.seen_toe(best, k) if best else None for k, n in enumerate(joints.TOE_NAMES)}
        if best:
            tips.update(toe_conf=np.round(best["toe_conf"], 3).tolist() if "toe_conf" in best else None, toe_note=no_toes, toe_seconds=toe_seconds)
        self.asked.append(model)
        self.note("joints", shot=n, frame=frame, pose=model, pose_name=joints.LABEL[model], pose_note=note, xy=np.round(best["xy"], 1).tolist() if best else None, conf=np.round(best["conf"], 3).tolist() if best else None,
                  score=round(best["score"], 3) if best else None, turn=best["turn"] if best else None, crop=crop, people=len(people), why=why, **tips, seconds=round(time.time() - t, 2))
        if camera["frame"] != frame:
            with self.lock:
                self.left_out.append({"shot": n, "used": False, "why": "its camera is for another frame (%d, contact is %d)" % (camera["frame"], frame)})
            return
        k = np.array([1920 / w, 1080 / h])                  # cameras are for a 1920x1080 picture
        with self.lock:
            self.views.append(dict(shot=n, frame=frame, camera=camera["camera"], score=camera["score"], k=k, people=[dict(p, xy=p["xy"] * k, **({"toes": p["toes"] * k} if "toes" in p else {})) for p in people]))

    def body(self):
        """Step 6. Always emits one body3d event."""
        t = time.time()
        views = sorted(self.views, key=lambda v: v["shot"])
        try:
            r = body3d.solve(views)
        except Exception as error:  # noqa: BLE001
            r = body3d.refuse("failed: %s" % str(error)[:200], [])
        for row in r["views"]:                              # back to pixels of the video
            v = next(v for v in views if v["shot"] == row["shot"])
            row["frame"] = v["frame"]
            if row.get("xy"):
                row["xy"] = np.round(np.array(row["xy"]) / v["k"], 1).tolist()
            for n in joints.TOE_NAMES:
                if row.get(n):
                    row[n] = np.round(np.array(row[n]) / v["k"], 1).tolist()
        r["views"] += self.left_out
        used = sorted(set(self.asked))
        self.note("body3d", **r, pose=used[0] if len(used) == 1 else used, pose_name=" and ".join(joints.LABEL[m] for m in used), seconds=round(time.time() - t, 2))
        self.found = r
        return r

    def sequence(self, video, shots, pool):
        """Step 7, after `body`. `shots`: [start, end, ...] of every shot; `pool`: camera workers. Always emits one body3d_seq event. Never raises.
        The joints come from ViTPose whatever model step 5 used, unless `motion` is "ours" or "ours-c" (motion_pose.md)."""
        t = time.time()
        self.note("body3d_seq_started")
        try:
            import sequence
            views = [dict(shot=v["shot"], frame=v["frame"], range=shots[v["shot"]][:2], camera=v["camera"], score=v["score"]) for v in self.views]
            r = sequence.build(video, views, self.found, pool, motion=self.motion, sides=self.sides, **(dict(zip(("before", "after"), self.window)) if self.window else {}))
        except Exception as error:  # noqa: BLE001
            r = dict(verdict="refused", why=["failed: %s" % str(error)[:200]], names=joints.NAMES, times=[], joints=None, views=[], checks={})
        self.note("body3d_seq", **{**r, "seconds": round(time.time() - t, 2)})
        return r


    def ball(self, video, seq=None, finder="sam3", centre="centroid"):
        """Step 8, after `sequence` (or after `body`, then for the contact only). Always emits one ball event. Never raises, never takes over BALL_WAIT.
        `finder`: who looks for the ball, `centre`: how its middle is taken; see ball.place."""
        t, box = time.time(), {}

        def work():
            try:
                import ball
                box["r"] = beside_foot(ball.place(video.grab, list(self.views), self.found, seq, video.fps, finder=finder, centre=centre), self.found, seq)
            except Exception as error:  # noqa: BLE001
                box["why"] = "failed: %s" % str(error)[:200]
        job = threading.Thread(target=work, daemon=True)
        job.start()
        job.join(BALL_WAIT)
        none = dict(verdict="refused", why=[box.get("why") or "not found within %d s" % BALL_WAIT], contact=None, launch=None, track=[], views=[], checks={}, finder=finder)
        r = box.get("r") or none
        self.note("ball", **{**r, "seconds": round(time.time() - t, 2)})
        return r


def beside_foot(r, body, seq):
    """Adds to contact: how far the ball's centre is from the kicking toe and ankle, cm, and which is nearer. Changes nothing else.
    The sequence often lacks the kicking toe at the very instant of contact (blur); then the foot of the one body at contact is put on that ankle."""
    c, foot = r.get("contact"), r.get("kicking_foot")
    if not c:
        return r
    c.update(from_ankle_cm=round(100 * c["from_ankle_m"], 1), from_toe_cm=None, nearer=None, toe_from=None)
    if foot:
        q, source = None, "sequence"
        if seq and seq.get("joints"):
            q = (seq.get(foot.replace("ankle", "toe")) or [None] * len(seq["times"]))[int(np.argmin(np.abs(seq["times"])))]
        if not q and body and body.get("joints"):
            own = [(a, body.get(n)) for a, n in zip(body["joints"][15:17], joints.TOE_NAMES) if a]
            a, tip = min(own, key=lambda x: np.linalg.norm(np.subtract(x[0], r["ankle"])), default=(None, None))      # by place: the two steps may name left and right differently
            if tip and np.linalg.norm(np.subtract(a, r["ankle"])) < 0.15:
                q, source = np.add(r["ankle"], np.subtract(tip, a)), "body at contact"
        if q is not None:
            c["toe_from"] = source
            c["from_toe_cm"] = round(100 * float(np.linalg.norm(np.subtract(c["position"], q))), 1)
            c["nearer"] = "toe" if c["from_toe_cm"] < c["from_ankle_cm"] else "ankle"
    return r


def stored_video(path):
    """A Video that can `grab` at once: the time stamps are read without decoding."""
    import av
    from video import Video
    v = Video(path)
    with av.open(str(path)) as c:
        v.pts = sorted(p.pts for p in c.demux(video=0) if p.pts is not None)
    return v


def from_run(folder, out, pose="rfdetr", sequence=False, video=None, ball=False, ball_finder="sam3", ball_centre="centroid", motion="vitpose", sides="view", window=None):
    """Only steps 5 to 8, on the pictures, boxes and cameras a finished run left in `folder`. Costs nothing on the outside models
    (the ball asks SAM 3, our detector or both at Roboflow, through the key helper). Steps 7 and 8 need the video too: `video`, or the one named in the run's recorded.jsonl."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    folder, out = Path(folder), Path(out)
    if folder.resolve() == out.resolve():
        raise SystemExit("--out must be another folder than the stored run")
    old = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    old = [e for e in old if e["step"] not in ("joints", "body3d", "body3d_seq", "body3d_seq_started", "ball")]
    done = next(e for e in old if e["step"] == "done")
    old = [e for e in old if e["step"] != "done"]
    out.mkdir(parents=True, exist_ok=True)
    workers = None
    if sequence or ball:
        head = folder / "recorded.jsonl"
        video = video or (head.is_file() and Path(__file__).resolve().parents[2] / json.loads(head.open().readline())["video"])
        if not video or not Path(video).is_file():
            raise SystemExit("--sequence and --ball need the video: name it before --from-run")
    if sequence:
        import sys
        from concurrent.futures import ProcessPoolExecutor
        sys.path.append(str(Path(__file__).resolve().parent / "cam"))
        import solve as cam
        workers = ProcessPoolExecutor(4, initializer=cam.warm)
        for _ in range(4):
            workers.submit(cam.warm)
    lock, t0, start = threading.Lock(), max(e["t"] for e in old), time.time()
    with open(out / "events.jsonl", "w") as f:
        def emit(step, **data):
            with lock:
                line = json.dumps({"t": round(t0 + time.time() - start, 2), "step": step, **data})
                print(line, flush=True)
                f.write(line + "\n")
        for e in old:
            f.write(json.dumps(e) + "\n")
        cuts = [e for e in old if e["step"] == "cuts"][-1]
        contact = {e["shot"]: e["frame"] for e in old if e["step"] == "contact"}
        finish = Finish(emit, pose, motion, sides, window)
        with ThreadPoolExecutor(16) as pool:
            for e in [e for e in old if e["step"] == "camera" and e["accepted"]]:
                n = e["shot"]
                pool.submit(finish.joints, n, cuts["shots"][n], cuts["fps"], contact[n], cv2.imread(str(folder / ("contact_%d.jpg" % n))),
                            json.loads((folder / ("trace_%d.json" % n)).read_text()), e)
        finish.body()
        film, seq = stored_video(video) if sequence or ball else None, None
        if sequence:
            seq = finish.sequence(film, cuts["shots"], workers)
            workers.shutdown(wait=False, cancel_futures=True)
        if ball:
            finish.ball(film, seq, ball_finder, ball_centre)
        emit("done", **{**{k: v for k, v in done.items() if k not in ("t", "step")}, "seconds": round(t0 + time.time() - start, 1)},
             from_run=folder.name, added_seconds=round(time.time() - start, 2))
