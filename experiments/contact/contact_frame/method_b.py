"""Method B (probe): contact frame from the ball's motion, no outside model and no hand input. Pulisic only (yellow ball).

    uv run python experiments/contact/contact_frame/method_b.py

Per shot: camera motion from background feature matches; yellow blobs (experiments/ball/ball_track/detect.py score) as candidates; candidates
linked into constant-velocity tracks in camera-compensated coordinates; the answer is the frame with the largest change of
velocity (straight fits to the 6 frames before and after, across tracks that may break at the hit).
"""
import json
import sys

sys.dont_write_bytecode = True
import cv2
import numpy as np

from common import ROOT, VIDEOS, WORK, shots


W, GATE, MIN_LEN, MIN_MOVE = 6, 45.0, 8, 80.0


def score_map(im):
    """Ball-yellow score, copied from experiments/ball/ball_track/detect.py (importing it would clash with experiments/contact/contact_frame/common.py)."""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    a = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)[..., 1]
    return (np.exp(-0.5 * ((h - 28) / 6) ** 2) * np.clip((s - 70) / 120, 0, 1) * np.clip((v - 110) / 100, 0, 1)
            * np.clip((a - 100) / 18, 0, 1))


def scan(shot):
    """[(candidates in shot-start coordinates, their pixel positions)] per frame."""
    cap = cv2.VideoCapture(str(ROOT / VIDEOS[shot["video"]]))
    orb = cv2.ORB_create(1500)
    match = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    to_first, prev, out = np.eye(3), None, []
    i = 0
    while i <= shot["end"] and cap.grab():
        if i >= shot["start"]:
            im = cap.retrieve()[1]
            small = cv2.cvtColor(cv2.resize(im, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY)
            kp, de = orb.detectAndCompute(small, None)
            placed = prev is None   # is this frame registered to the first one?
            if prev is not None and de is not None and prev[1] is not None:
                m = match.match(de, prev[1])
                if len(m) >= 12:
                    a = np.float32([kp[x.queryIdx].pt for x in m]) * 2
                    b = np.float32([prev[0][x.trainIdx].pt for x in m]) * 2
                    h, _ = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
                    if h is not None:
                        to_first = to_first @ h
                        placed = True
            if placed:   # after a failed estimate the next frame is matched to the last registered one
                prev = (kp, de)
            mask = (score_map(im) > 0.35).astype(np.uint8)
            n, _, stats, cent = cv2.connectedComponentsWithStats(mask)
            px = [cent[j] for j in range(1, n)
                  if 8 <= stats[j, 4] <= 4000 and max(stats[j, 2], stats[j, 3]) <= 4 * min(stats[j, 2], stats[j, 3])]
            px = np.float64(px if placed else []).reshape(-1, 2)
            world = cv2.perspectiveTransform(px[None], to_first)[0] if len(px) else px
            out.append((world, px))
        i += 1
    return out


def link(frames):
    """Greedy constant-velocity tracks: [{frame offset: point}]."""
    live, done = [], []
    for t, (pts, _) in enumerate(frames):
        used = set()
        for tr in sorted(live, key=len, reverse=True):
            ks = sorted(tr)
            v = (tr[ks[-1]] - tr[ks[-2]]) / (ks[-1] - ks[-2]) if len(ks) > 1 else 0
            pred = tr[ks[-1]] + v * (t - ks[-1])
            if len(pts):
                d = np.linalg.norm(pts - pred, axis=1)
                for j in np.argsort(d):
                    if d[j] > (GATE if len(ks) > 1 else 2 * GATE):
                        break
                    if j not in used:
                        tr[t] = pts[j]
                        used.add(j)
                        break
        done += [tr for tr in live if t - max(tr) > 3]
        live = [tr for tr in live if t - max(tr) <= 3] + [{t: p} for j, p in enumerate(pts) if j not in used]
    keep = []
    for tr in done + live:
        p = np.array(list(tr.values()))
        if len(tr) >= MIN_LEN and np.linalg.norm(p.max(0) - p.min(0)) >= MIN_MOVE:
            keep.append(tr)
    return keep


def fit(points):
    """Velocity and line of [(t, p)]."""
    t = np.array([x[0] for x in points], float)
    p = np.array([x[1] for x in points])
    c = np.linalg.lstsq(np.column_stack([t, np.ones_like(t)]), p, rcond=None)[0]
    rms = np.sqrt(((np.column_stack([t, np.ones_like(t)]) @ c - p) ** 2).sum(1).mean())
    return c, rms


def strike(tracks):
    """(change of velocity px/frame, frame offset) maximised over moving pieces that meet in space and time."""
    before, after = {}, {}
    for tr in tracks:
        for t in tr:
            b = [(k, tr[k]) for k in range(t - W, t + 1) if k in tr]
            a = [(k, tr[k]) for k in range(t, t + W + 1) if k in tr]
            for store, seg in ((before, b), (after, a)):
                if len(seg) >= 5:
                    c, rms = fit(seg)
                    if rms < 4.0 and np.linalg.norm(c[0]) > 4.0:
                        store.setdefault(t, []).append(c)
    best = (0.0, None)
    for t in sorted(set(before) & set(after)):
        for b in before[t]:
            for a in after[t]:
                if np.linalg.norm((t * b[0] + b[1]) - (t * a[0] + a[1])) < 30:
                    dv = float(np.linalg.norm(a[0] - b[0]))
                    if dv > best[0]:
                        best = (dv, t)
    return best


def main():
    out = {}
    for s in shots():
        if s["video"] != "pulisic-bicycle-kick":
            continue
        frames = scan(s)
        tracks = link(frames)
        dv, t = strike(tracks)
        frame = None if t is None else s["start"] + t
        out[s["name"]] = {"frame": frame, "delta_v_px": round(dv, 1), "tracks": len(tracks),
                          "candidates_per_frame": round(float(np.mean([len(f[0]) for f in frames])), 1),
                          "candidates_max": max(len(f[0]) for f in frames)}
        print(s["name"], out[s["name"]], "hand", s["hand"], flush=True)
    WORK.mkdir(exist_ok=True)
    (WORK / "method_b.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
