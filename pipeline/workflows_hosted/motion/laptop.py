"""The laptop side: runs the live motion step again on the stored live runs, exactly as pipeline/live/run.py does, and keeps what went into it.
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/motion/laptop.py vitpose|c|c-ball [clip ...]
vitpose  the live default (ViTPose, `--sides view`); asks only the ViTPose service on this machine. Keeps out/given/CLIP.json: per view the pictures looked at,
         their cameras, clock, joints and toes. The stored runs do not hold these. Everything hosted is fed from this file.
c        the fair reference for "all hosted": the same pictures, `--motion-model` training c, `--sides window`. Calls the hosted pose model, four times a picture.
c-ball   the live ball step with `--ball-finder both` (the detector, SAM 3 as a backup) on the motion of `c`: out/laptop/CLIP-c-ball.json. About 60 calls a clip.
The first two keep the resulting event in out/laptop/CLIP-HOW.json."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent), str(ROOT / "live"), str(ROOT / "live/cam"), str(ROOT.parent / "tools/keyhelper")]
import clips  # noqa: E402

OUT = HERE / "out"
MODEL = "3d-sports/kick-pose-v10-2-rfdetr-keypoint-two-stage-t1"


def stored(clip):
    """What the stored live run holds: (views with a camera at contact, body event, motion event, video path, fps)"""
    ev = clips.events(clip, True)
    last = {e["step"]: e for e in ev}
    frame = {e["shot"]: e["frame"] for e in ev if e["step"] == "contact"}
    views = [dict(shot=e["shot"], frame=e["frame"], range=last["cuts"]["shots"][e["shot"]][:2], camera=e["camera"], score=e["score"]) for e in ev
             if e["step"] == "camera" and e["accepted"] and e["frame"] == frame[e["shot"]]]
    return sorted(views, key=lambda v: v["shot"]), last["body3d"], last.get("body3d_seq"), ROOT.parent / "video" / clips.FILM[clip], last["cuts"]["fps"]


def ball_of(want):
    import ball
    import finish
    for clip in want or clips.NAME:
        views, body, _, film, fps = stored(clip)
        seq = json.loads((OUT / "laptop" / (clip + "-c.json")).read_text())
        r = ball.place(finish.stored_video(film).grab, views, body, seq, fps, finder="both")
        (OUT / "laptop" / (clip + "-c-ball.json")).write_text(json.dumps(r))
        print(clip, r["verdict"], (r["contact"] or {}).get("from_ankle_m"), (r["launch"] or {}).get("speed_ms"), r["calls"], "calls", r["seconds"], "s", flush=True)


def main(how, want):
    import finish
    import numpy as np
    import sequence
    import solve
    import ptz_track as track
    seen, real = [], sequence.Shot.__init__

    def init(self, *a, **k):
        real(self, *a, **k)
        seen.append(self)
    sequence.Shot.__init__ = init
    asked, odd = sequence.pose.ask, []

    def ask(*a, **k):           # the hosted pose model once answered with a person without a confidence, on which pipeline/live/joints.py `look` stops with a TypeError: he is left out here
        found = asked(*a, **k)
        odd.extend(p for p in found if p.get("confidence") is None)
        return [p for p in found if p.get("confidence") is not None]
    sequence.pose.ask = ask
    sequence.HOSTED_WAIT = 300.0        # no picture may go to ViTPose for want of time: that would not be the hosted model's answer
    (OUT / "laptop").mkdir(parents=True, exist_ok=True)
    (OUT / "given").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4, initializer=solve.warm) as pool:
        list(pool.map(abs, range(8)))
        for clip in want or clips.NAME:
            views, body, old, film, fps = stored(clip)
            seen.clear()
            t = time.time()
            r = sequence.build(finish.stored_video(film), views, body, pool, motion="vitpose" if how == "vitpose" else MODEL, sides="view" if how == "vitpose" else "window")
            r["seconds_here"] = round(time.time() - t, 1)
            (OUT / "laptop" / ("%s-%s.json" % (clip, how))).write_text(json.dumps(r))
            print(clip, how, r["verdict"], len(r["times"]), r.get("kicking_foot"), r.get("peak_foot_speed"), "stored:", old["verdict"], len(old["times"]), old.get("kicking_foot"), old.get("peak_foot_speed"), r["seconds_here"], "s", r.get("motion_pose"), "people without a confidence so far: %d" % len(odd), str(odd[:1])[:300], flush=True)
            if how != "vitpose":
                continue
            rows = []
            for s in seen:
                cams = s.settled()[0] if s.joints else {}
                rows.append(dict(shot=s.shot, contact=s.contact, score=s.v["score"], camera=s.v["camera"], looked=sorted(s.keep), cameras={k: track.to_json(c) for k, c in sorted(cams.items())},
                                 clock=s.clock()[0] if s.joints else {}, joints={k: [np.asarray(a).tolist() for a in v] for k, v in sorted(s.joints.items())},
                                 toes={k: [np.where(np.isnan(np.asarray(a, float)), None, np.asarray(a, float)).tolist() for a in v] for k, v in sorted(s.toes.items())}))
            (OUT / "given" / (clip + ".json")).write_text(json.dumps(dict(clip=clip, fps=fps, film=str(film.relative_to(ROOT.parent)), body=body, contact_views=views, views=rows)))


if __name__ == "__main__":
    ball_of(sys.argv[2:]) if sys.argv[1] == "c-ball" else main(sys.argv[1], sys.argv[2:])
