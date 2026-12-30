#!/usr/bin/env python3
"""Step 7 with today's naming of left and right (`--sides view`) beside the one over all views and the whole window (`--sides window`), on the SAME
single-picture answers. Scoring only; needs pipeline/live/vitpose_server.py running.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/live/motion_sides_check.py record MODEL RUN [clip ...]    ask the hosted model, keep every answer
    pipeline/workflow/.venv/bin/python -B pipeline/live/motion_sides_check.py score [--only MODEL,...] [clip ...]       both ways, for ViTPose and for every recorded run; asks nobody at Roboflow

MODEL: ours, ours-c, or NAME=ID for any other hosted model (its Roboflow id, workspace/model); NAME is what the tables call it.

Everything starts from ViTPose's contact body, but for one run of Lamine Yamal ("1-own-body"). A recorded run is a folder pipeline/live/out/motion-sides/answers/MODEL-RUN/ (one file per crop); run C's first run is the
one motion_pose_check.py kept. The time limit of the hosted model is off here, so that no picture goes to ViTPose for want of time.
Results: pipeline/live/out/motion-sides/result.json and one *.seq.json a run.
"""
import hashlib
import json
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import motion_pose_check as M  # noqa: E402
from motion_pose_check import joints, sequence  # noqa: E402

OUT = M.HERE / "out/motion-sides"
ASK, LOCK, NEW = joints.ask, threading.Lock(), [0]
MOST = 1500                                 # calls to Roboflow in one recording
at = dict(folder=None, may_ask=False)


def kept(picture, timeout=20, tries=2, model=joints.MODEL, score=joints.SCORE):
    f = at["folder"] / (hashlib.sha1(("%s %s %s" % (model, score, picture.shape)).encode() + picture.tobytes()).hexdigest() + ".json")
    if f.is_file():
        return json.loads(f.read_text())
    if not at["may_ask"]:
        raise joints.PoseError("not recorded")
    with LOCK:
        if NEW[0] >= MOST or at.get("stop"):
            raise joints.PoseError(at.get("stop") or "no calls left")
        NEW[0] += 1
    try:
        r = ASK(picture, timeout, tries, model, score)
    except joints.PoseError as error:
        if "HTTP 402" in str(error):            # out of credits: ask nothing more
            at["stop"] = str(error)
        raise
    f.write_text(json.dumps(r))
    return r


def start(clip, body="vitpose"):
    if clip == "pulisic-hand":          # the five views with their hand-solved cameras
        views = json.loads((M.ROOT.parent / "experiments/ball/ball_track/cameras.json").read_text())["views"]
        views = [dict(shot=v, frame=es["0"]["frame"], range=[es["0"]["frame"] - 120, es["0"]["frame"] + 90], camera=es["0"]["camera"], score=0.7) for v, es in views.items()]
        return M.score3d.hand("vitpose"), views, M.ROOT.parent / "video" / M.CLIPS["pulisic"][1]
    folder, film, _ = M.CLIPS[clip]
    c, shots = M.contact(M.RUNS / folder, body)
    return c.found, [dict(shot=v["shot"], frame=v["frame"], range=shots[v["shot"]][:2], camera=v["camera"], score=v["score"]) for v in c.views], M.ROOT.parent / "video" / film


def record(model, run, clips):
    model, _, id_ = model.partition("=")
    at.update(folder=M.OUT / "answers" if (model, run) == ("ours", "1") else OUT / "answers" / ("%s-%s" % (model, run)), may_ask=True)
    at["folder"].mkdir(parents=True, exist_ok=True)
    if id_:
        (at["folder"] / "model.txt").write_text(id_)
    joints.ask, sequence.HOSTED_WAIT = kept, 200.0
    with ProcessPoolExecutor(4, initializer=M.solve.warm) as pool:
        list(pool.map(abs, range(8)))
        for clip in clips or M.CLIPS:
            body, views, film = start(clip)
            r = sequence.build(M.finish.stored_video(film), views, body, pool, motion=id_ or model)
            m = r["motion_pose"]
            print(clip, model, run, r["verdict"], len(r["times"]), r.get("kicking_foot"), r.get("seconds"), {k: m[k] for k in ("calls", "calls_failed", "pictures", "from_vitpose", "vitpose_why")}, "asked so far", NEW[0], flush=True)
            if at.get("stop"):
                sys.exit("stopped: " + at["stop"])
            if m["calls_failed"] > m["calls"] / 4:
                sys.exit("too many calls failed: stopped")


def told(J, times):
    """In place of sides.settle: every picture named by a given motion (perfect naming, as far as that motion is right). What is still off then is no naming error."""
    def settle(T, at_, instants, fps, near, groups, *_):
        for t, (s, o) in zip(T, at_):
            x = (t.c - o) * s / fps
            for g, pairs in groups.items():
                which = np.zeros(len(t.k), bool)
                for n, c in enumerate(t.cam):
                    m = int(np.argmin(np.abs(times - x[n])))
                    i, k = [p[0] for p in pairs], [p[1] for p in pairs]
                    q = c.px(J[m])
                    e = [np.nansum(np.linalg.norm(q[i + k] - t.xy[n][w], axis=1)) for w in (i + k, k + i)]
                    which[n] = e[1] < e[0]
                t.swap(g, which)
        return {}
    return settle


HOWS = ("view", "window", "told")


def runs():
    return [("vitpose", "1", None), ("ours", "1", M.OUT / "answers"), ("ours", "1-own-body", M.OUT / "answers"), *((*d.name.rsplit("-", 1), d) for d in sorted((OUT / "answers").iterdir()))]


def score(clips):
    only = clips[1].split(",") if clips[:1] == ["--only"] else None
    clips = clips[2:] if only else clips
    joints.ask, sequence.HOSTED_WAIT = kept, 600.0
    sequence.Track.steady, sequence.name, truth = M.steady, M.name, M.score_seq.hand_body()
    f, real, array = OUT / "result.json", sequence.window.settle, lambda r: np.array([[[np.nan] * 3 if p is None else p for p in P] for P in r["joints"]], float)
    with ProcessPoolExecutor(4, initializer=M.solve.warm) as pool:
        list(pool.map(abs, range(8)))
        for clip in clips or [*(c for c in M.CLIPS if c != "vinicius"), "pulisic-hand"]:
            body, views, film = start(clip)
            by = json.loads((M.OUT / ("%s-from-vitpose-vitpose.seq.json" % clip)).read_text())
            both = body, views
            for model, run, folder in runs():
                if only and model not in only:
                    continue
                id_ = folder / "model.txt" if folder else None
                id_ = id_.read_text() if id_ and id_.is_file() else model
                if model != "vitpose":
                    at.update(folder=folder, may_ask=False)
                body, views = both
                if run == "1-own-body":         # run C's stored answers from its own contact body: there it named the wrong foot
                    if clip != "yamal":
                        continue
                    body, views, _ = start(clip, "ours")
                for how in HOWS:
                    if how == "told" and not by["joints"]:
                        continue
                    if how == "told":
                        x = np.array(by["times"])
                        B = np.array([np.vstack([np.full((5, 3), np.nan), truth(t)]) for t in x]) if clip.startswith("pulisic") else array(by)
                        sequence.window.settle = told(B, x)
                    try:
                        r = sequence.build(M.finish.stored_video(film), views, body, pool, motion=id_, sides="view" if how == "view" else "window")
                    finally:
                        sequence.window.settle = real
                    if model != "vitpose" and r["motion_pose"]["vitpose_why"].get("not recorded"):
                        break           # this clip was not recorded in this run
                    p = M.by_person(clip, r) if clip in M.CLIPS else []
                    row = dict(M.summary(r, M.seen.get("sides")), exchanged=M.exchanged(r, by), between=M.between(by, r), person=[sum(x["right"] for x in p), len(p)], person_wrong=[x for x in p if not x["right"]],
                               settled=r.get("sides"), by_hand=M.against_hand(r, truth) if clip.startswith("pulisic") else None)
                    (OUT / ("%s-%s-%s-%s.seq.json" % (clip, model, run, how))).write_text(json.dumps(r))
                    f.write_text(json.dumps({**(json.loads(f.read_text()) if f.is_file() else {}), "%s %s %s %s" % (clip, model, run, how): row}, indent=1))
                    print("%-10s %-7s %s %-6s %-7s %2d %-11s %5s m/s drift %s | %s X %d | person %d/%d | ankles %s | %s %s" % (clip, model, run, how, r["verdict"], len(r["times"]), r.get("kicking_foot"), row["peak"], row["drift_cm"], row["exchanged"],
                          row["exchanged"].count("X"), *row["person"], row["between"] and row["between"]["ankles_as_named"], row["by_hand"] or "", (r.get("sides") or {}).get("doubtful") or ""), flush=True)


if __name__ == "__main__":
    record(sys.argv[2], sys.argv[3], sys.argv[4:]) if sys.argv[1] == "record" else score(sys.argv[2:])
