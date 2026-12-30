"""(b) contact, (c) motion, (d) dropping, on the stored runs; one row a clip and arm. Needs local_stock.py and pipeline/live/vitpose_server.py (toes) running.
    pipeline/workflow/.venv/bin/python -B pipeline/live/covariance/compare.py contact|motion [clip ...] [--few]
    pipeline/workflow/.venv/bin/python -B pipeline/live/covariance/compare.py unchanged | unchanged-motion           the wrapped plain arm against the untouched code"""
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import cov
from cov import body3d, joints, sequence

sys.path.insert(0, str(cov.LIVE))
import motion_pose_check as M  # noqa: E402

OUT, ROOT, TAG = cov.HERE / "work", M.ROOT, "stock"
RUNS = M.HERE / "out"
CLIPS = {"yamal": ("cam-check-yamal", "cam-check-yamal"), **{c: ("cam-diagnosis/body-after/" + c, "cam-diagnosis/new/" + c) for c in ("pulisic", "ronaldo", "seriea", "bellingham", "debruyne", "vinicius")}}
ARMS = [("plain", 0), ("flat", 0), ("cov", 0), ("cov-all", 0), ("drop", 0), ("shuffled", 0), ("shuffled", 1), ("shuffled", 2)]


# the background following and its line checks are the same in every arm: worked out once
MEMO, LOCK, follow, anchor = {}, threading.Lock(), sequence.track.follow, sequence.track.anchor


def once(greys, start, box, *a, **k):
    h = hashlib.sha1(b"".join([greys[0].tobytes(), greys[-1].tobytes(), str(len(greys)).encode(), json.dumps(sequence.track.to_json(start), default=float).encode(), np.round(box, 3).tobytes()])).hexdigest()
    if h not in MEMO:
        MEMO[h] = follow(greys, start, box, *a, **k)
    return MEMO[h]


class Pool:
    def __init__(self, pool):
        self.pool = pool

    def submit(self, f, picture, camera):
        h = hashlib.sha1(picture.tobytes() + json.dumps(camera, default=float).encode()).hexdigest()
        with LOCK:
            if h not in MEMO:
                MEMO[h] = self.pool.submit(f, picture, camera)
            return MEMO[h]


def views_of(clip):
    """Steps 5's people for every accepted view of the stored run, as Finish makes them. -> (views, shots, film)"""
    events, pictures = (RUNS / x for x in CLIPS[clip])
    old = [json.loads(x) for x in (events / "events.jsonl").read_text().splitlines()]
    cuts = [e for e in old if e["step"] == "cuts"][-1]
    frame = {e["shot"]: e["frame"] for e in old if e["step"] == "contact"}
    f = M.finish.Finish(lambda step, **data: None, "rfdetr")
    for e in sorted((e for e in old if e["step"] == "camera" and e["accepted"]), key=lambda e: e["shot"]):
        n = e["shot"]
        f.joints(n, cuts["shots"][n], cuts["fps"], frame[n], cv2.imread(str(pictures / ("contact_%d.jpg" % n))), json.loads((pictures / ("trace_%d.json" % n)).read_text()), e)
    assert set(f.asked) == {"rfdetr"}
    for v in f.views:
        cov.register(v["people"], v["k"])
    return f.views, cuts["shots"], ROOT.parent / "video" / M.CLIPS[clip][1]


def hand_views():
    """Pulisic, five views with hand-solved cameras."""
    v = M.score3d.hand_views()
    for x in v:
        x["people"] = joints.look(x["picture"], x["box"])["people"]
        h = json.loads((ROOT.parent / "experiments/ball/ball_track/cameras.json").read_text())["views"][x["shot"]]["0"]["frame"]
        x.update(frame=h, range=[h - 120, h + 90])
    return v, None, ROOT.parent / "video" / M.CLIPS["pulisic"][1]


def start(clip):
    with cov.arm("plain"):
        return hand_views() if clip == "pulisic-hand" else views_of(clip)


def body_row(clip, r):
    used = [v for v in r["views"] if v["used"]]
    row = dict(verdict=r["verdict"], views=len(used), doubtful=len(r["doubtful"]), miss_pct=[v["miss_pct"] for v in used], renamed=sum(bool(v["swapped"]) for v in used), missing=[n for n, p in zip(r["names"][5:], (r["joints"] or [None] * 17)[5:]) if p is None])
    if clip.startswith("pulisic") and r["joints"]:
        T = M.score3d.truth()
        e = {n: 100 * float(np.linalg.norm(np.subtract(p, T[n]))) for n, p in zip(r["names"][5:], r["joints"][5:]) if p}
        row.update(middle_cm=round(float(np.median(list(e.values()))), 1), worst_cm=round(max(e.values()), 1), kicking_ankle_cm=round(e["right_ankle"], 1) if "right_ankle" in e else None, planted_ankle_cm=round(e["left_ankle"], 1) if "left_ankle" in e else None)
    return row


def moved(a, b, body=slice(5, 17)):
    """How far the joints went from arm a to arm b, cm: middle and most."""
    d = [100 * float(np.linalg.norm(np.subtract(p, q))) for p, q in zip((a["joints"] or [])[body], (b["joints"] or [])[body]) if p and q]
    return [round(float(np.median(d)), 1), round(max(d), 1)] if d else None


def save(name, key, row):
    f = cov.HERE / name
    f.write_text(json.dumps({**(json.loads(f.read_text()) if f.is_file() else {"model": "STOCK RF-DETR keypoint preview, local; not our fine-tune"}), key: row}, indent=1))


def contact(clips):
    for clip in clips:
        views, _, _ = start(clip)
        first = None
        for a, seed in ARMS:
            with cov.arm(a, seed):
                r = body3d.solve(views)
            first = first or r
            row = dict(body_row(clip, r), moved_from_plain_cm=moved(first, r))
            save("contact_%s.json" % TAG, "%s %s %d" % (clip, a, seed), row)
            print("%-12s %-8s %d" % (clip, a, seed), json.dumps(row), flush=True)


def motion(clips, arms=ARMS):
    sequence.track.follow, sequence.HOSTED_WAIT, truth = once, 1e4, M.score_seq.hand_body()
    with ProcessPoolExecutor(4, initializer=M.solve.warm) as pool:
        list(pool.map(abs, range(8)))
        for clip in clips:
            t0 = time.time()
            views, shots, film = start(clip)
            with cov.arm("plain"):
                body = body3d.solve(views)
            if not body["joints"]:
                save("motion_%s.json" % TAG, clip, dict(verdict="refused", why=body["why"]))
                print(clip, "refused:", body["why"], flush=True)
                continue
            V = [dict(shot=v["shot"], frame=v["frame"], range=v["range"] if shots is None else shots[v["shot"]][:2], camera=v["camera"], score=v["score"]) for v in views]
            where = np.nanmean(np.array([[np.nan] * 3 if p is None else p for p in body["joints"]], float)[5:], 0)
            for a, seed in arms:
                try:
                    with cov.arm(a, seed, where):
                        r = sequence.build(M.finish.stored_video(film), V, body, Pool(pool), motion="ours", sides="window")
                except KeyError as error:           # finish.py turns any failure of step 7 into "refused"
                    save("motion_%s.json" % TAG, "%s %s %d" % (clip, a, seed), dict(verdict="refused", why=["failed: %s" % error]))
                    print("%-12s %-8s %d refused, failed: %s" % (clip, a, seed, error), flush=True)
                    continue
                s = M.summary(r, None)
                p = M.by_person(clip, r) if clip in M.CLIPS else []
                row = dict(verdict=r["verdict"], instants=len(r["times"]), foot=r.get("kicking_foot"), fastest=s["peak"], drift_cm=s["drift_cm"], miss_cm=[v["miss_cm"] for v in s["views"] if v["used"]], shake=s["shake"], found=s["found"],
                           person="%d of %d" % (sum(x["right"] for x in p), len(p)), by_hand=M.against_hand(r, truth) if clip.startswith("pulisic") else None, from_vitpose=r.get("motion_pose", {}).get("from_vitpose"), why=[w[:140] for w in r["why"]], toe_note=r.get("toe_note"))
                (OUT / ("%s-%s-%d-%s.seq.json" % (clip, a, seed, TAG))).write_text(json.dumps(r, default=float))
                save("motion_%s.json" % TAG, "%s %s %d" % (clip, a, seed), row)
                print("%-12s %-8s %d" % (clip, a, seed), json.dumps({k: v for k, v in row.items() if k != "why"}), flush=True)
            print(clip, "took", round(time.time() - t0), "s", flush=True)


def unchanged_motion(clip="seriea"):
    """The same for the motion: only the pose model replaced, against the whole wrapper with arm plain."""
    sequence.track.follow, sequence.HOSTED_WAIT = once, 1e4
    views, shots, film = start(clip)
    body = body3d.solve(views)
    V = [dict(shot=v["shot"], frame=v["frame"], range=shots[v["shot"]][:2], camera=v["camera"], score=v["score"]) for v in views]
    where = np.nanmean(np.array([[np.nan] * 3 if p is None else p for p in body["joints"]], float)[5:], 0)
    got = []
    with ProcessPoolExecutor(4, initializer=M.solve.warm) as pool:
        for bare in (True, False):
            with cov.arm("plain", 0, where):
                if bare:
                    body3d.joint, body3d.View.__init__, body3d.View.scale = (cov.real[k] for k in ("joint", "view", "scale"))
                    sequence.Track.__init__, sequence.Track.swap, sequence.settle, sequence.camera_at = (cov.real[k] for k in ("track", "swap", "settle", "camera_at"))
                r = sequence.build(M.finish.stored_video(film), V, body, Pool(pool), motion="ours", sides="window")
            got.append(json.dumps([r["times"], r["joints"], r["verdict"], r["checks"]], default=float))
    print("motion", clip, "same" if got[0] == got[1] else "DIFFERENT")


def unchanged():
    """The wrapper with arm plain gives what the untouched code gives: contact on all clips."""
    for clip in [*CLIPS, "pulisic-hand"]:
        views, _, _ = start(clip)
        a = body3d.solve(views)             # untouched
        with cov.arm("plain"):
            b = body3d.solve(views)
        print(clip, "same" if json.dumps(a, default=float) == json.dumps(b, default=float) else "DIFFERENT")


if __name__ == "__main__":
    few = "--few" in sys.argv         # 5 arms instead of 8
    sys.argv = [a for a in sys.argv if a != "--few"]
    what, clips = sys.argv[1], sys.argv[2:] or [*CLIPS, "pulisic-hand"]
    unchanged_motion() if what == "unchanged-motion" else unchanged() if what == "unchanged" else motion(clips, [a for a in ARMS if a[0] != "cov-all" and a[1] == 0] if few else ARMS) if what == "motion" else contact(clips)
