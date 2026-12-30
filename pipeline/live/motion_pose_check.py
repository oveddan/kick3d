#!/usr/bin/env python3
"""The motion step with ViTPose's joints and with those of our hosted model, side by side, on the stored runs of all seven clips. Scoring only.

    KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python -B pipeline/live/motion_pose_check.py [clip ...]       needs pipeline/live/vitpose_server.py running
    pipeline/workflow/.venv/bin/python -B pipeline/live/motion_pose_check.py --person       the stored motions against the pictures in which a person settled left and right (training/labels/); asks nobody
    ... pipeline/live/motion_pose_check.py --fresh ours-c 1 [clip ...]             run 1 of that model from ViTPose's contact body, asking everything anew (no stored answers); all to fresh.json

Both start from the same cameras, contact frames and 3D body at contact. All of it twice: from the contact body of `--pose vitpose` and from that of
`--pose ours`, because where the motion starts from matters too. Pulisic once more with the hand-solved cameras (and true times: pulisic-true).
The hosted model's answers are kept in pipeline/live/out/motion-pose/answers/, so a second run asks nobody and its seconds mean nothing; the seconds and
calls of the first run stay in pipeline/live/out/motion-pose/first.json. Results: pipeline/live/out/motion-pose/result.json.
"""
import hashlib
import json
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(HERE / "cam")]
import finish  # noqa: E402
import joints  # noqa: E402
import score3d  # noqa: E402
import score_seq  # noqa: E402
import sequence  # noqa: E402
import solve  # noqa: E402

OUT = HERE / "out/motion-pose"
RUNS = HERE / "out/all-clips"
CLIPS = {"yamal": ("yamal-ours", "7fq5-PfVlCg/source.f299.mp4", "left"), "pulisic": ("pulisic", "pulisic-bicycle-kick.mp4", "right"),
         "ronaldo": ("ronaldo", "Nt8198a0acA/source.f616.mp4", "right"), "seriea": ("seriea-clean", "4ow3pfN9g88/source.mp4", None),
         "bellingham": ("bellingham-run1", "yfbTTmvIGG0/source.mp4", None), "debruyne": ("debruyne-clean", "RNVDMLhgVbk/source.f137.mp4", None),
         "vinicius": ("vinicius-clean", "PfofPAS4M2I/source.mp4", None)}
ASK, LOCK, NEW = joints.ask, threading.Lock(), [0]
seen = {}


def kept(picture, timeout=20, tries=2, model=joints.MODEL, score=joints.SCORE):
    f = OUT / "answers" / (hashlib.sha1(("%s %s %s" % (model, score, picture.shape)).encode() + picture.tobytes()).hexdigest() + ".json")
    if f.is_file():
        return json.loads(f.read_text())
    with LOCK:
        NEW[0] += 1
    r = ASK(picture, timeout, tries, model, score)
    f.write_text(json.dumps(r))
    return r


def steady(self, real=sequence.Track.steady):
    real(self)
    self.jumps = {g: int(x.sum()) for g, x in self.swapped.items()}


def name(T, at, times, fps, J, real=sequence.name):
    J, k, says = real(T, at, times, fps, J)
    whole = {"arms": bool(k[5] == 6), "legs": bool(k[11] == 12)}
    seen["sides"] = {str(t.shot): dict(pictures=len(t.k), steady=t.jumps, **{g: int((t.swapped[g] ^ whole[g]).sum()) for g in whole}) for t in T}
    return J, k, says


def contact(folder, start):
    """Steps 5 and 6 of a stored run with --pose `start`. -> (Finish, shots)"""
    old = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    cuts = [e for e in old if e["step"] == "cuts"][-1]
    frame = {e["shot"]: e["frame"] for e in old if e["step"] == "contact"}
    f = finish.Finish(lambda step, **data: None, start)
    for e in sorted((e for e in old if e["step"] == "camera" and e["accepted"]), key=lambda e: e["shot"]):
        n = e["shot"]
        f.joints(n, cuts["shots"][n], cuts["fps"], frame[n], cv2.imread(str(folder / ("contact_%d.jpg" % n))), json.loads((folder / ("trace_%d.json" % n)).read_text()), e)
    assert set(f.asked) <= {start}, f.asked
    f.body()
    return f, cuts["shots"]


def summary(r, sides):
    checks = r["checks"]
    limbs = [x for v in checks.get("limbs keep their length", {}).get("value", {}).values() for x in v if x]
    out = dict(verdict=r["verdict"], instants=len(r["times"]), why=[w[:160] for w in r["why"]], foot=r.get("kicking_foot"), peak=r.get("peak_foot_speed"), sides=sides,
               drift_cm=round(float(np.mean([x[1] for x in limbs])), 1) if limbs else None, drift_pct=round(float(np.median([x[1] / x[0] for x in limbs])), 1) if limbs else None,
               views=[dict(shot=v["shot"], used=v["used"], why=v.get("why"), miss_cm=v.get("miss_cm"), speed=v.get("speed"), stopped=v.get("stopped"), joints=v.get("pictures_with_joints")) for v in r["views"]],
               found=checks.get("joints found", {}).get("value"), shake=checks.get("shaking before smoothing, cm", {}).get("value"), says=checks.get("left is left", {}).get("value"),
               same_body=checks.get("same body as at contact", {}).get("value"), motion_pose=r.get("motion_pose"), seconds=r.get("seconds"), spent=r.get("spent"), crops=r.get("crops"))
    return out


def between(a, b):
    """Ankles and knees of two motions, cm apart at the instants both have: as named, and with the legs of one exchanged if that is nearer (over the whole window)."""
    if not a["joints"] or not b["joints"]:
        return None
    A, B = ({round(t, 3): np.array([[np.nan] * 3 if p is None else p for p in q], float) for t, q in zip(r["times"], r["joints"])} for r in (a, b))
    ts = sorted(set(A) & set(B))
    if not ts:
        return None
    out = dict(instants=len(ts))
    for n, i in (("ankles", [15, 16]), ("knees", [13, 14])):
        for how, k in (("as_named", i), ("legs_exchanged", i[::-1])):
            e = 100 * np.linalg.norm(np.array([A[t][i] for t in ts]) - np.array([B[t][k] for t in ts]), axis=2)
            out["%s_%s" % (n, how)] = [round(float(f(e)), 1) for f in (np.nanmedian, lambda x: np.nanpercentile(x, 90), np.nanmax)] if (~np.isnan(e)).any() else None
    return out


def against_hand(r, truth):
    """The hand-marked Pulisic body: 12 joints, and the kicking (right) ankle."""
    if not r["joints"]:
        return None
    J = np.array([[[np.nan] * 3 if p is None else p for p in P[5:]] for P in r["joints"]], float)
    B = np.array([truth(t) for t in r["times"]])
    e, t = 100 * np.linalg.norm(J - B, axis=2), np.array(r["times"])[1:]
    v = np.linalg.norm(np.diff(J[:, 11], axis=0), axis=1) * 60
    a, q = e[:, 11], lambda f, x: round(float(f(x)), 1)
    return dict(middle=q(np.nanmedian, e), nine_in_ten=round(float(np.nanpercentile(e, 90)), 1), worst=q(np.nanmax, e), ankle_middle=q(np.nanmedian, a), ankle_worst=q(np.nanmax, a),
                ankle_missing=int(np.isnan(a).sum()), fastest=q(np.nanmax, np.where((t > -0.10) & (t <= 0.02), v, np.nan)))


def by_person(clip, r):
    """The 3D legs drawn into each picture whose left and right a person settled (training/labels/track_check): do left knee and ankle lie on his left ones?"""
    names = {"yamal": "yamal", "pulisic": "pulisic", "ronaldo": "ronaldo", "seriea": "seriea", "bellingham": "yfb", "debruyne": "rnvd", "vinicius": "pfof"}
    pictures = {p["id"]: p for p in json.loads((ROOT.parent / "training/labels/pictures.json").read_text())["pictures"]}
    settled = json.loads((ROOT.parent / "training/labels/track_check/results.json").read_text())["truth"]
    cap = cv2.VideoCapture(str(ROOT.parent / "video" / CLIPS[clip][1]))
    k, rows = np.array([1920 / cap.get(3), 1080 / cap.get(4)]), []
    for i in sorted(settled):
        p = pictures[i]
        if p["clip"] != names[clip] or "legs" not in settled[i] or not r["joints"]:
            continue
        for v in r["views"]:
            near = [(abs(x - p["frame"]), n) for n, x in enumerate(v.get("frames") or []) if x is not None]
            if not near or min(near)[0] > 1:
                continue
            n = min(near)[1]
            c, mark = v["cameras"][n], json.loads((ROOT.parent / "training/labels/corrections" / (i + ".json")).read_text())["joints"]
            view = sequence.body3d.View(dict(shot="", people=[], camera=dict(position=c[:3], rotation=np.reshape(c[3:12], (3, 3)), focal=c[12], k1=c[13])))
            e = np.zeros(2)
            for l, q in ((13, "knee"), (15, "ankle")):
                a, b = r["joints"][n][l], r["joints"][n][l + 1]
                x, y = (mark.get(side + q, {}).get("xy") for side in ("left_", "right_"))
                if a and b and x and y:
                    z, x, y = view.px(np.array([a, b], float)), np.array(x) * k, np.array(y) * k
                    e += np.linalg.norm(z[0] - x) + np.linalg.norm(z[1] - y), np.linalg.norm(z[0] - y) + np.linalg.norm(z[1] - x)
            if e.any():
                rows.append(dict(picture=i, t=r["times"][n], right=bool(e[0] < e[1]), as_named_px=round(e[0]), exchanged_px=round(e[1])))
    return rows


def person():
    out = {}
    for clip in CLIPS:
        for f in sorted(OUT.glob("%s-from-*.seq.json" % clip)):
            rows = out[f.name[:-9]] = by_person(clip, json.loads(f.read_text()))
            print(f.name[:-9], "%d of %d" % (sum(x["right"] for x in rows), len(rows)), "wrong:", [(x["picture"], x["t"], x["as_named_px"], x["exchanged_px"]) for x in rows if not x["right"]])
    (OUT / "person.json").write_text(json.dumps(out, indent=1))


def exchanged(r, by):
    """One sign per instant: X if the ankles lie nearer to the other leg's of the motion `by`, = if not, . if either lacks one."""
    A, B = ({round(t, 3): np.array([[np.nan] * 3 if p is None else p for p in q], float) for t, q in zip(x["times"], x["joints"] or [])} for x in (r, by))
    out = ""
    for t in sorted(set(A) & set(B)):
        a, b = (np.linalg.norm(A[t][[15, 16]] - B[t][k], axis=1).mean() for k in ([15, 16], [16, 15]))
        out += "." if np.isnan([a, b]).any() else "X" if b < a else "="
    return out


def fresh(motion, run, want):
    """A run of a hosted model from ViTPose's contact body, beside the stored ViTPose motion from the same body."""
    f = OUT / "fresh.json"
    sequence.Track.steady, sequence.name, truth = steady, name, score_seq.hand_body()
    with ProcessPoolExecutor(4, initializer=solve.warm) as pool:
        list(pool.map(abs, range(8)))
        for clip in want or CLIPS:
            folder, film, _ = CLIPS[clip]
            c, shots = contact(RUNS / folder, "vitpose")
            views = [dict(shot=v["shot"], frame=v["frame"], range=shots[v["shot"]][:2], camera=v["camera"], score=v["score"]) for v in c.views]
            seen.pop("sides", None)
            r = sequence.build(finish.stored_video(ROOT.parent / "video" / film), views, c.found, pool, motion=motion)
            by = json.loads((OUT / ("%s-from-vitpose-vitpose.seq.json" % clip)).read_text())
            row = dict(summary(r, seen.get("sides")), exchanged=exchanged(r, by), between=between(by, r))
            if clip == "pulisic":
                row["hand"] = against_hand(r, truth)
            (OUT / ("%s-from-vitpose-%s-%s.seq.json" % (clip, motion, run))).write_text(json.dumps(r))
            f.write_text(json.dumps({**(json.loads(f.read_text()) if f.is_file() else {}), "%s %s %s" % (clip, motion, run): row}, indent=1))
            m = r["motion_pose"]
            print(clip, motion, run, r["verdict"], len(r["times"]), r.get("kicking_foot"), row["peak"], row["drift_cm"], row["exchanged"], r.get("seconds"), m, flush=True)
            if m["calls_failed"] > m["calls"] / 4:
                sys.exit("too many calls failed: stopped")


def main():
    (OUT / "answers").mkdir(parents=True, exist_ok=True)
    joints.ask, sequence.Track.steady, sequence.name = kept, steady, name
    load = lambda n: json.loads((OUT / n).read_text()) if (OUT / n).is_file() else {}       # noqa: E731
    result, first, truth = load("result.json"), load("first.json"), score_seq.hand_body()
    want = sys.argv[1:] or [*CLIPS, "pulisic-hand", "pulisic-true"]
    with ProcessPoolExecutor(4, initializer=solve.warm) as pool:
        list(pool.map(abs, range(8)))
        for clip, start in ((c, s) for c in want for s in ("vitpose", "ours")):
            if clip in CLIPS:
                folder, film, foot = CLIPS[clip]
                f, shots = contact(RUNS / folder, start)
                views = [dict(shot=v["shot"], frame=v["frame"], range=shots[v["shot"]][:2], camera=v["camera"], score=v["score"]) for v in f.views]
                body, true = f.found, None
            else:
                film, foot = CLIPS["pulisic"][1:]
                data = json.loads((ROOT.parent / "experiments/ball/ball_track/cameras.json").read_text())["views"]
                body = score3d.hand(start)
                views = [dict(shot=v, frame=es["0"]["frame"], range=[es["0"]["frame"] - 120, es["0"]["frame"] + 90], camera=es["0"]["camera"], score=0.7) for v, es in data.items()]
                true = {v: {int(k): (e["camera"], e["real_offset"]) for k, e in es.items()} for v, es in data.items()} if clip == "pulisic-true" else None
            row, got = dict(contact_body=body["verdict"], cameras=len(views), foot_truth=foot), {}
            for motion in ("vitpose", "ours"):
                seen.pop("sides", None)
                NEW[0] = 0
                r = got[motion] = sequence.build(finish.stored_video(ROOT.parent / "video" / film), views, body, pool, true=true, motion=motion)
                row[motion] = summary(r, seen.get("sides"))
                if clip.startswith("pulisic"):
                    row[motion]["hand"] = against_hand(r, truth)
                key = "%s from %s, %s" % (clip, start, motion)
                if key not in first:
                    first[key] = dict(seconds=r.get("seconds"), new_calls=NEW[0], motion_pose=r.get("motion_pose"), spent=r.get("spent"))
                (OUT / ("%s-from-%s-%s.seq.json" % (clip, start, motion))).write_text(json.dumps(r))
                print(clip, "from", start, "|", motion, json.dumps({k: v for k, v in row[motion].items() if k not in ("why", "spent")}), "new calls", NEW[0], flush=True)
            row["between"] = between(got["vitpose"], got["ours"])
            print(clip, "from", start, "| between", row["between"], flush=True)
            result["%s from %s" % (clip, start)] = row
            (OUT / "result.json").write_text(json.dumps(result, indent=1))
            (OUT / "first.json").write_text(json.dumps(first, indent=1))


if __name__ == "__main__":
    person() if sys.argv[1:] == ["--person"] else fresh(sys.argv[2], sys.argv[3], sys.argv[4:]) if sys.argv[1:2] == ["--fresh"] else main()
