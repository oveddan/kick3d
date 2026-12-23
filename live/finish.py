"""Steps 5 to 7 of a run: joints in each usable view, one 3D body, and a short 3D sequence round it. Used by run.py, live and from a stored run."""
import json
import threading
import time
from pathlib import Path

import numpy as np

import body3d
import joints


class Finish:
    def __init__(self, note, pose="rfdetr"):
        """`pose`: which model draws the joints, "rfdetr" or "vitpose" (see joints.py)."""
        self.pose, self.asked = pose, []
        self.note, self.views, self.left_out, self.lock = note, [], [], threading.Lock()

    def joints(self, n, shot, fps, frame, picture, trace, camera):
        """Step 5 for one shot with an accepted camera. `camera` is that shot's camera event. Never raises."""
        t = time.time()
        h, w = picture.shape[:2]
        people, crop, why, seen, model, note = [], None, None, 0, self.pose, None
        try:
            got = joints.look_with(self.pose, picture, joints.box_at(trace, shot, frame, fps, (w, h)))
            people, crop, seen, model, note = got["people"], got["crop"], got["seen"], got["pose"], got["note"]
            if not people:
                why = "nobody found where the kicker should be (%d people seen in the crop, all elsewhere or of the wrong size)" % seen
        except Exception as error:  # noqa: BLE001
            why = "failed: %s" % str(error)[:200]
        best = people[0] if people else None
        self.asked.append(model)
        self.note("joints", shot=n, frame=frame, pose=model, pose_name=joints.LABEL[model], pose_note=note, xy=np.round(best["xy"], 1).tolist() if best else None, conf=np.round(best["conf"], 3).tolist() if best else None,
                  score=round(best["score"], 3) if best else None, turn=best["turn"] if best else None, crop=crop, people=len(people), why=why, seconds=round(time.time() - t, 2))
        if camera["frame"] != frame:
            with self.lock:
                self.left_out.append({"shot": n, "used": False, "why": "its camera is for another frame (%d, contact is %d)" % (camera["frame"], frame)})
            return
        k = np.array([1920 / w, 1080 / h])                  # cameras are for a 1920x1080 picture
        with self.lock:
            self.views.append(dict(shot=n, frame=frame, camera=camera["camera"], score=camera["score"], k=k, people=[dict(p, xy=p["xy"] * k) for p in people]))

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
        r["views"] += self.left_out
        used = sorted(set(self.asked))
        self.note("body3d", **r, pose=used[0] if len(used) == 1 else used, pose_name=" and ".join(joints.LABEL[m] for m in used), seconds=round(time.time() - t, 2))
        self.found = r
        return r

    def sequence(self, video, shots, pool):
        """Step 7, after `body`. `shots`: [start, end, ...] of every shot; `pool`: camera workers. Always emits one body3d_seq event. Never raises.
        The joints come from ViTPose whatever model step 5 used."""
        t = time.time()
        self.note("body3d_seq_started")
        try:
            import sequence
            views = [dict(shot=v["shot"], frame=v["frame"], range=shots[v["shot"]][:2], camera=v["camera"], score=v["score"]) for v in self.views]
            r = sequence.build(video, views, self.found, pool)
        except Exception as error:  # noqa: BLE001
            r = dict(verdict="refused", why=["failed: %s" % str(error)[:200]], names=joints.NAMES, times=[], joints=None, views=[], checks={})
        self.note("body3d_seq", **{**r, "seconds": round(time.time() - t, 2)})
        return r


def stored_video(path):
    """A Video that can `grab` at once: the time stamps are read without decoding."""
    import av
    from video import Video
    v = Video(path)
    with av.open(str(path)) as c:
        v.pts = sorted(p.pts for p in c.demux(video=0) if p.pts is not None)
    return v


def from_run(folder, out, pose="rfdetr", sequence=False, video=None):
    """Only steps 5 to 7, on the pictures, boxes and cameras a finished run left in `folder`. Costs nothing on the outside models.
    Step 7 needs the video too: `video`, or the one named in the run's recorded.jsonl."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    folder, out = Path(folder), Path(out)
    if folder.resolve() == out.resolve():
        raise SystemExit("--out must be another folder than the stored run")
    old = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    old = [e for e in old if e["step"] not in ("joints", "body3d", "body3d_seq", "body3d_seq_started")]
    done = next(e for e in old if e["step"] == "done")
    old = [e for e in old if e["step"] != "done"]
    out.mkdir(parents=True, exist_ok=True)
    workers = None
    if sequence:
        head = folder / "recorded.jsonl"
        video = video or (head.is_file() and Path(__file__).resolve().parent.parent / json.loads(head.open().readline())["video"])
        if not video or not Path(video).is_file():
            raise SystemExit("--sequence needs the video: name it before --from-run")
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
        finish = Finish(emit, pose)
        with ThreadPoolExecutor(16) as pool:
            for e in [e for e in old if e["step"] == "camera" and e["accepted"]]:
                n = e["shot"]
                pool.submit(finish.joints, n, cuts["shots"][n], cuts["fps"], contact[n], cv2.imread(str(folder / ("contact_%d.jpg" % n))),
                            json.loads((folder / ("trace_%d.json" % n)).read_text()), e)
        finish.body()
        if sequence:
            finish.sequence(stored_video(video), cuts["shots"], workers)
            workers.shutdown(wait=False, cancel_futures=True)
        emit("done", **{**{k: v for k, v in done.items() if k not in ("t", "step")}, "seconds": round(t0 + time.time() - start, 1)},
             from_run=folder.name, added_seconds=round(time.time() - start, 2))
