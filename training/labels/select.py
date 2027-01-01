"""Pick the pictures. From the project folder, with ViTPose's environment (offline, free):

    pipeline/workflow/.venv/bin/python -B training/labels/select.py track     # follow the kicker through every shot of shots.json -> work/tracks.json, work/track_*.jpg
    pipeline/workflow/.venv/bin/python -B training/labels/select.py pick      # choose the pictures -> pictures.json, crops/

Following: ViTPose is asked on his last box moved along by the picture's own motion; its points give the next box. No other player is ever looked for,
so a wrong player can only come in through a crossing: work/track_*.jpg are there to be looked at, and `skip` / `keep` in shots.json cut such stretches.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]      # this file's name would hide Python's own "select"
import json  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.append(str(HERE / "lib"))
ROOT = HERE.parents[1]
BACK, AHEAD = 2.4, 1.2          # seconds followed before and after contact
LOST = 5                        # frames in a row without a believable body: stop
MIN_TALL = 60
PER_CLIP = {"yamal": 44, "seriea": 95, "pulisic": 65, "ronaldo": 52, "yfb": 80, "pfof": 48, "rnvd": 48}
TEST_NEAR = 2                   # frames this close to a held-out frame are held out too

D = json.loads((HERE / "shots.json").read_text())


def frames(video, a, b):
    """{number: picture}, counted by reading from the start, so the numbers are exact"""
    c = cv2.VideoCapture(str(ROOT / video))
    for _ in range(a):
        assert c.grab()
    out = {}
    for f in range(a, b + 1):
        ok, im = c.read()
        if not ok:
            break
        out[f] = im
    return out


def body_box(xy, s, last):
    good = s > 0.3
    if good.sum() < 7:
        return None
    lo, hi = xy[good].min(0), xy[good].max(0)
    pad = 0.08 * max(hi - lo)
    b = np.r_[lo - pad, hi + pad]
    size, was = max(b[2:] - b[:2]), max(last[2:] - last[:2])
    move = np.linalg.norm((b[:2] + b[2:] - last[:2] - last[2:]) / 2)
    return b if 0.6 * was < size < 1.6 * was and move < 0.35 * was else None


def shift(grey0, grey1, box):
    """how the player's box moved between two frames, by optical flow of points in it"""
    x0, y0, x1, y1 = [int(v) for v in box]
    m = np.zeros_like(grey0)
    m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 255
    p = cv2.goodFeaturesToTrack(grey0, 60, 0.01, 3, mask=m)
    if p is None:
        return np.zeros(2)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(grey0, grey1, p, None, winSize=(21, 21), maxLevel=4)
    d = (q - p)[ok.ravel() == 1].reshape(-1, 2)
    return np.median(d, 0) if len(d) > 4 else np.zeros(2)


def track():
    from pose import Pose, ask
    pose, out = Pose(), {}
    (HERE / "work").mkdir(exist_ok=True)
    only = sys.argv[2:]
    path = HERE / "work/tracks.json"
    if only and path.exists():
        out = json.loads(path.read_text())
    for s in D["shots"]:
        if only and s["id"] not in only:
            continue
        clip = D["clips"][s["clip"]]
        fps, c = clip["fps"], s["contact"]
        c0, start = s.get("anchor", [c, s["box"]])            # where the following starts: another frame if he is hidden at contact
        a, b = max(s["range"][0], c - round(BACK * fps)), min(s["range"][1], c + round(AHEAD * fps))
        im = frames(clip["video"], a, b)
        grey = {f: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for f, x in im.items()}
        row = {}
        jump = 2 if fps > 40 else 1
        for step in (-jump, jump):
            box, last, lost = np.array(start, float), c0, 0
            f = c0
            while a <= f <= b and f in im and lost < LOST:
                if f != last:
                    d = shift(grey[last], grey[f], box)
                    box = box + np.r_[d, d]
                rgb = im[f][:, :, ::-1]
                turn, xy, conf = ask(pose, rgb, box)
                new = body_box(xy, conf, box)
                if f == c0:                                    # the drawn box is rough: look twice
                    if new is not None:
                        box = new
                    turn, xy, conf = ask(pose, rgb, box)
                    new = body_box(xy, conf, box)
                lost = 0 if new is not None else lost + 1
                if new is not None:
                    box = 0.3 * box + 0.7 * new if f != c0 else new
                    row[f] = dict(box=np.round(new, 1).tolist(), xy=np.round(xy, 1).tolist(), conf=round(float(conf.mean()), 3), turn=turn)
                last, f = f, f + step
        row = dict(sorted(row.items()))
        out[s["id"]] = row
        ks = list(row)
        print(s["id"], "contact", c, "followed", (ks[0], ks[-1]) if ks else None, len(ks), "tall", round(np.median([max(r["box"][3] - r["box"][1], r["box"][2] - r["box"][0]) for r in row.values()])) if ks else 0, flush=True)
        path.write_text(json.dumps(out))
        # strip: 14 moments
        tiles = []
        for f in [ks[i] for i in sorted(set(np.linspace(0, len(ks) - 1, 14).round().astype(int)))] if ks else []:
            r = row[f]; b4 = r["box"]; h = 0.85 * max(b4[2] - b4[0], b4[3] - b4[1]); k = 80 / h
            cx, cy = (b4[0] + b4[2]) / 2, (b4[1] + b4[3]) / 2
            t = cv2.warpAffine(im[f], np.float32([[k, 0, 80 - k * cx], [0, k, 80 - k * cy]]), (160, 160))
            for p in ((np.array(r["xy"]) - [cx, cy]) * k + 80).astype(int)[5:]:
                cv2.circle(t, tuple(int(v) for v in p), 2, (0, 255, 255), -1)
            cv2.putText(t, "%+d %.2f" % (f - c, r["conf"]), (3, 13), 0, .42, (255, 255, 255), 1)
            tiles.append(t)
        tiles += [np.zeros((160, 160, 3), np.uint8)] * (14 - len(tiles))
        strip = np.hstack(tiles)
        cv2.putText(strip, s["id"], (3, 155), 0, .5, (0, 255, 0), 1)
        cv2.imwrite(str(HERE / "work" / f"track_{s['id']}.jpg"), strip)


def change(row, ks):
    """how much his pose has changed up to each followed frame: running sum of the middle joint's movement against his own middle, in body sizes"""
    ks = np.array(ks)
    P = np.array([row[str(k)]["xy"] for k in ks], float)[:, 5:]
    size = np.median([max(row[str(k)]["box"][2] - row[str(k)]["box"][0], row[str(k)]["box"][3] - row[str(k)]["box"][1]) for k in ks])
    P = P - np.median(P, axis=1, keepdims=True)
    step = np.median(np.linalg.norm(np.diff(P, axis=0), axis=2), axis=1) / size
    step = np.convolve(np.pad(step, 1, mode="edge"), np.ones(3) / 3, "valid") if len(step) > 2 else step
    return np.r_[0, np.cumsum(step)]


def held_out():
    """{clip: frames used as test pictures before}: the 36 hand-marked Pulisic pictures and Ronaldo's 25"""
    marked = json.loads((ROOT / "handmarks/frames.json").read_text())["frames"]
    return {"pulisic": [f["frame"] for f in marked], "ronaldo": json.loads((ROOT / "training/pose_finetunes/v1/manifest.json").read_text())["ronaldo_test_frames_held_out"]}


def choose(s, row, fps):
    """frames of one shot, best spread first: [(frame, run-up?)]"""
    lo, hi = s.get("keep", [0, 10 ** 9])
    ks = [int(k) for k in row if lo <= int(k) <= hi and max(row[k]["box"][2] - row[k]["box"][0], row[k]["box"][3] - row[k]["box"][1]) / 1.16 >= MIN_TALL]
    if len(ks) < 5:
        return [], None
    c, at = s["contact"], change(row, ks)
    ks = np.array(ks)
    here = float(np.interp(c, ks, at))
    # live, his pose changes by about LIVE in the half second before contact; a slow replay needs longer for the same change
    t = np.arange(0.5, BACK, 0.05)
    need = [here - float(np.interp(c - x * fps, ks, at)) >= LIVE for x in t]
    back = float(t[need.index(True)]) if True in need else BACK
    slow = back / 0.5
    a, b = c - back * fps, min(c + min(0.3 * slow, AHEAD) * fps, ks[-1])
    a = max(a, ks[0])
    inside = (ks >= a) & (ks <= b)
    u = np.linspace(at[inside][0], at[inside][-1], KICK)
    near = [int(ks[inside][np.argmin(np.abs(at[inside] - x))]) for x in u]
    near[int(np.argmin([abs(n - c) for n in near]))] = int(ks[np.argmin(np.abs(ks - c))])
    gap = 4 if fps > 40 else 1                             # closer ones are near-copies and would waste his time
    kept = [min(near, key=lambda n: abs(n - c))]
    for n in sorted(set(near), key=lambda n: abs(n - c)):
        if all(abs(n - k) >= gap for k in kept):
            kept.append(n)
    near = sorted(kept)
    far = [int(round(a - x * slow * fps)) for x in (0.25, 0.5, 0.8)]
    far = [int(ks[np.argmin(np.abs(ks - f))]) for f in far if f >= ks[0]]
    return sorted({(f, False) for f in near} | {(f, True) for f in far if f not in near}), slow


LIVE, KICK = 0.55, 11


def cut_out(im, box):
    x0, y0, x1, y1 = box
    m = 0.35 * max(x1 - x0, y1 - y0) + 6
    a, b, d, e = int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(im.shape[1], x1 + m)), int(min(im.shape[0], y1 + m))
    cut = im[b:e, a:d]
    k = min(1.0, 640 / max(cut.shape[:2]))
    if k < 1:
        cut = cv2.resize(cut, (round(cut.shape[1] * k), round(cut.shape[0] * k)), interpolation=cv2.INTER_AREA)
    return [a, b, d, e], cut


def around(video, pics):
    """the same cut-out a few frames earlier and later, for the page"""
    want = {}
    for p in pics:
        s = next(s for s in D["shots"] if s["id"] == p["shot"])
        n = 2 if D["clips"][p["clip"]]["fps"] > 40 else 1
        p["near"] = [d for d in (-2 * n, -n, n, 2 * n) if s["range"][0] <= p["frame"] + d <= s["range"][1]]
        for d in p["near"]:
            want.setdefault(p["frame"] + d, []).append((p, d))
    c = cv2.VideoCapture(str(ROOT / video))
    for f in range(max(want) + 1):
        assert c.grab()
        for p, d in want.get(f, []):
            cv2.imwrite(str(HERE / "crops/near" / ("%s%+d.jpg" % (p["id"], d))), cut_out(c.retrieve()[1], p["box"])[1], [cv2.IMWRITE_JPEG_QUALITY, 85])


def pick():
    import random
    rng = random.Random(20261223)
    T, held, out = json.loads((HERE / "work/tracks.json").read_text()), held_out(), []
    per = {}
    for s in D["shots"]:
        if s.get("skip"):
            continue
        got, slow = choose(s, T[s["id"]], D["clips"][s["clip"]]["fps"])
        if got:
            per.setdefault(s["clip"], []).append([s, got, slow])
        else:
            print(s["id"], "no usable frames")
    for clip, shots in per.items():
        # share the clip's places over its shots; drop from the crowded shots first, keeping contact and an even spread
        room = PER_CLIP[clip]
        want = {x[0]["id"]: len(x[1]) for x in shots}
        while sum(want.values()) > room:
            want[max(want, key=lambda k: want[k])] -= 1
        for s, got, slow in shots:
            n = want[s["id"]]
            contact = min(range(len(got)), key=lambda i: abs(got[i][0] - s["contact"]))
            keep = set(np.linspace(0, len(got) - 1, n).round().astype(int).tolist())
            if contact not in keep:
                keep.remove(min(keep, key=lambda i: abs(i - contact)))
                keep.add(contact)
            for i in sorted(keep):
                f, run = got[i]
                r = T[s["id"]][str(f)]
                near = [h for h in held.get(clip, []) if abs(h - f) <= TEST_NEAR]
                test = bool(D["clips"][clip].get("test") or s.get("test") or near)
                out.append(dict(id="%s_%05d" % (s["id"], f), clip=clip, shot=s["id"], view=s["view"], video=D["clips"][clip]["video"], frame=f,
                                offset=f - s["contact"], run_up=run, slow=round(slow, 1), box=r["box"], split="test" if test else "train"))
    (HERE / "crops/near").mkdir(parents=True, exist_ok=True)
    for old in list((HERE / "crops").glob("*.png")) + list((HERE / "crops/near").glob("*.jpg")):
        old.unlink()
    by = {}
    for p in out:
        by.setdefault(p["video"], {}).setdefault(p["frame"], []).append(p)
    for video, want in by.items():
        around(video, [p for v in want.values() for p in v])
        c = cv2.VideoCapture(str(ROOT / video))
        for f in range(max(want) + 1):
            assert c.grab()
            for p in want.get(f, []):
                im = c.retrieve()[1]
                p["crop"], cut = cut_out(im, p["box"])
                p["scale"], p["sent"] = cut.shape[1] / (p["crop"][2] - p["crop"][0]), [cut.shape[1], cut.shape[0]]
                cv2.imwrite(str(HERE / "crops" / (p["id"] + ".png")), cut)
    (HERE / "pictures.json").write_text(json.dumps(dict(note="Made by select.py pick. Frames count from 0; box and crop are video pixels; scale = crop picture pixels per video pixel; "
        "slow = how much slower than live his pose changes, estimated.", pictures=out), indent=0) + "\n")
    n = {}
    for p in out:
        n.setdefault(p["clip"], {}).setdefault(p["split"], []).append(p["shot"])
    for clip, d in n.items():
        print(clip, {k: (len(v), "from %d shots" % len(set(v))) for k, v in d.items()})
    print(len(out), "pictures")


if __name__ == "__main__":
    {"track": track, "pick": pick}[sys.argv[1]]()
