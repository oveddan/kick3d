"""What each kick shot shows, without any camera: his joints at contact and through the motion, the background's homographies, and the clock.
    pipeline/workflow/.venv/bin/python -B pipeline/live/cam_from_body/collect.py [clip ...]        (ViTPose service on 8782; answers kept in work/looks/)
The box is the contact step's own (trace_<shot>.json), so no camera is needed to pick the kicker."""
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
import fit  # noqa: E402,F401  (the frozen chain on the path)
import joints as pose  # noqa: E402
import ptz_track as track  # noqa: E402
import sequence  # noqa: E402
from finish import stored_video  # noqa: E402

OUT = ROOT / "live/out"
RUN = {"yamal": OUT / "cam-check-yamal", **{c: OUT / "cam-diagnosis/body-after" / c for c in ("pulisic", "ronaldo", "seriea", "bellingham", "debruyne")}}
TRACE = {"yamal": OUT / "cam-check-yamal", "pulisic": OUT / "all-clips/pulisic", "ronaldo": OUT / "all-clips/ronaldo", **{c: OUT / "all-clips" / (c + "-clean") for c in ("seriea", "bellingham", "debruyne")}}
VIDEO = {"yamal": "7fq5-PfVlCg/source.f299.mp4", "pulisic": None, "ronaldo": None, "seriea": None, "bellingham": None, "debruyne": None}
LOOKS = HERE / "work/looks"


def videos():
    shots = json.loads((ROOT.parent / "training/labels/shots.json").read_text())["clips"]
    key = dict(seriea="seriea", bellingham="yfb", debruyne="rnvd", pulisic="pulisic", ronaldo="ronaldo", yamal="yamal")
    return {c: ROOT.parent / shots[k]["video"] for c, k in key.items()}


def events(clip):
    return [json.loads(x) for x in (RUN[clip] / "events.jsonl").read_text().splitlines()]


def stored(clip):
    E = events(clip)
    cam = {e["shot"]: e for e in E if e["step"] == "camera"}
    return dict(contact={e["shot"]: e["frame"] for e in E if e["step"] == "contact" and e["frame"] is not None}, cams={n: e for n, e in cam.items() if e["accepted"]}, cuts=[e for e in E if e["step"] == "cuts"][-1],
                body=[e for e in E if e["step"] == "body3d"][-1], seq=[e for e in E if e["step"] == "body3d_seq"][-1])


def background(greys, box):
    """ptz_track.follow without a camera: {offset index: homography from the first picture}, until the background is lost."""
    A = track
    key, p, base = greys[0], A.corners(greys[0], box), np.eye(3)
    H, last, last_H, first, out = np.eye(3), greys[0], np.eye(3), len(p), [np.eye(3)]
    for n, g in enumerate(greys[1:], 1):
        for again in (False, True):
            if len(p) < A.LEAST:
                return out, "too few points to follow"
            guess = cv2.perspectiveTransform(p[None], H)[0].astype(np.float32)
            q, ok, _ = cv2.calcOpticalFlowPyrLK(key, g, p, guess.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **A.FLOW)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(g, key, q, p.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **A.FLOW)
            good = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(back - p, axis=1) < 1.0) & (q > 3).all(1) & (q[:, 0] < 1916) & (q[:, 1] < 1076)
            h = inl = None
            if good.sum() >= A.LEAST:
                h, inl = cv2.findHomography(p[good], q[good], cv2.RANSAC, A.AGREE)
            count = 0 if h is None else int(inl.sum())
            if (count >= A.LEAST and count >= A.RENEW * first) or again or key is last:
                break
            key, base, p, H = last, last_H, A.corners(last, box), np.eye(3)
            first = len(p)
        if count < max(A.LEAST, A.SHARE * good.sum()):
            return out, "the background was lost %d pictures from contact" % n
        H, last, last_H = h, g, h @ base
        out.append(last_H)
    return out, None


def look(video, shot, frame, trace, reach=(0.5, 0.25)):
    """One shot -> joints at contact (people), the motion (offset: 19 x 2, 19), homographies {offset: 3 x 3 from the contact picture}, clock"""
    fps, (a, b) = video.fps, shot[:2]
    back, ahead = max(a - frame, -round(reach[0] * fps)), min(b - frame, round(reach[1] * fps))
    pics = {}
    ks = list(range(back, ahead + 1))
    for i in range(0, len(ks), 40):
        got = video.grab([frame + k for k in ks[i:i + 40]])
        for f, im in got.items():
            pics[f - frame] = im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    r = dict(frame=frame, back=back, ahead=ahead, size=video.size)
    box = pose.box_at(trace, shot, frame, fps, (1920, 1080))
    r["box"] = box
    people = pose.look_vitpose(pics[0], box)["people"]
    feet = pose.toes([(pics[0], box, None)])[0]
    for p in people:
        p["toes"], p["toe_conf"] = pose.own_toes(p["xy"], p["conf"], feet)
    r["people"] = people
    got, turns, stops = {}, {}, []
    order = sequence.offsets(back, ahead)
    first, start = None, box
    for part in ([k for k in reversed(order) if k <= 0], [k for k in order if k > 0]):
        if part and part[0] > 0 and 0 in got:
            first, start = got[0][0], sequence.around(*got[0])
        o, why = sequence.follow(pics, part, start, first, turns=turns)
        got.update(o)
        if why:
            stops.append(why)
    ks2 = sorted(got)
    r["toe"] = {}
    if ks2:
        tips = [t for i in range(0, len(ks2), 12) for t in pose.toes([(pics[k], sequence.around(*got[k]), turns[k]) for k in ks2[i:i + 12]])]       # large pictures: a few at a time
        for k, seen in zip(ks2, tips):
            r["toe"][k] = pose.own_toes(*got[k], seen)
    r["motion"], r["stops"] = got, stops
    grey = {k: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for k, im in pics.items()}
    m = 0.4 * max(box[2] - box[0], box[3] - box[1])
    wide = np.array(box) + [-m, -m, m, m]
    H = {0: np.eye(3)}
    r["background"] = []
    for side in (-1, 1):
        line = list(range(0, (back if side < 0 else ahead) + side, side))
        hs, why = background([grey[k] for k in line], wide)
        H.update(dict(zip(line, hs)))
        if why:
            r["background"].append(why)
    r["H"] = H
    change, near = {}, sorted(got)
    for k in range(back + 1, ahead + 1):
        if not near:
            break
        q = got[min(near, key=lambda n: abs(n - k))][0]
        lo, hi = q.min(0), q.max(0)
        g = 0.4 * (hi - lo).max()
        x0, y0, x1, y1 = (int(z) for z in np.clip([*(lo - g), *(hi + g)], 0, [1919, 1079] * 2))
        change[k] = float(cv2.absdiff(grey[k][y0:y1 + 1, x0:x1 + 1], grey[k - 1][y0:y1 + 1, x0:x1 + 1]).mean())
    r["clock"], r["same"] = sequence.clock(change) if change else ({0: 0}, set())
    return r


def main():
    LOOKS.mkdir(parents=True, exist_ok=True)
    V = videos()
    for c in sys.argv[1:] or RUN:
        s, video = stored(c), stored_video(V[c])
        for n, f in sorted(s["contact"].items()):
            for tag, reach in (("", (0.5, 0.25)), ("_long", (2.0, 1.0))):        # long: for slow replays
                path = LOOKS / ("%s_%d%s.pkl" % (c, n, tag))
                if path.exists():
                    continue
                t = time.time()
                trace = json.loads((TRACE[c] / ("trace_%d.json" % n)).read_text())
                assert abs(trace["centre"] - f) < 2 * video.fps, (c, n, trace["centre"], f)
                try:
                    r = look(video, s["cuts"]["shots"][n], f, trace, reach)
                except Exception as error:  # noqa: BLE001
                    r = dict(frame=f, failed=repr(error)[:300])
                path.write_bytes(pickle.dumps(dict(r, clip=c, shot=n, fps=video.fps, camera=n in s["cams"])))
                print(c, n, tag, "camera" if n in s["cams"] else "REFUSED", r.get("failed") or "size %s, joints in %d pictures, background %d of %d, %s %s, score %.2f" % (r["size"], len(r["motion"]), len(r["H"]), r["ahead"] - r["back"] + 1, r["stops"], r["background"], r["people"][0]["score"]), "%.0f s" % (time.time() - t), flush=True)


if __name__ == "__main__":
    main()
