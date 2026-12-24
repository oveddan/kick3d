#!/usr/bin/env python3
"""Step 8: the ball round the kick, in 3D. One `ball` event out.

    KICK3D_KEYHELPER=http://127.0.0.1:8797 workflow/.venv/bin/python live/ball.py RUN_DIR [--finder sam3|detector|both] [--video FILE] [--out FILE] [--cache DIR]

1. look      In every view with a camera, pictures from 4 before to 12 after contact: a crop round the kicking foot goes to SAM 3 ("soccer ball"),
             or to our own small ball detector, or to the detector first and to SAM 3 where that is not good enough (`back_up`).
2. sort out  Masks of the wrong size for a ball there are dropped, and so is whatever stays in one place after the kick (a spare ball, the spot).
3. contact   The point near the kicking foot that most views agree on.
4. flight    One launch speed and direction that the most masks after contact agree with (gravity, no drag). SAM 3 misses most blurred balls, so
             streaks along that rough flight are then looked for in the pictures themselves (what moved, no model), and the flight is worked
             out again. Then each shared instant on its own.
5. checks    Miss per view, how much the answer moves without each view, and a verdict: good, rough or refused.
See ball.md. Never raises from `place`: it refuses.
"""
import argparse
import base64
import hashlib
import itertools
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tools" / "keyhelper")]
import client  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import ball_centre  # noqa: E402
import body3d  # noqa: E402

URL, PROMPT, ASK = "https://serverless.roboflow.com/sam3/concept_segment", "soccer ball", 0.1
BEFORE, AFTER = 4, 12           # pictures of real time looked at round contact
BALL = 0.22                     # metres across
SMALL, LARGE = 0.45, 1.8        # a mask's narrow side, in balls
FASTEST, SLOWEST = 45.0, 4.0    # m/s after the kick
NEAR = 0.60                     # metres from the ankle to the ball centre at contact, at most
AGREE = 0.15                    # metres: a view further off than this disagrees at contact
AGREE_FLIGHT = 0.25             # the same in flight: a third of a picture of clock error is already 0.15 m at 25 m/s
BOOT = 0.32                     # metres: a mask this close to an ankle, from 2 pictures after contact on, is taken for his boot
STILL = 3                       # pictures after the kick with something in the same place: it is not the ball
AT_ONCE = 32
GRAVITY = np.array([0, 0, -9.81])
DETECTOR, SURE_ENOUGH = "3d-sports/kick-pose-v9-ball-2-rfdetr-small-t1", 0.3      # our RF-DETR Small and its cut-off, from ball_detector/README.md
FINDERS = ("sam3", "detector", "both")
CENTRES = ("centroid", "circle")
JUST_AFTER = 2                  # the backup looks at the picture at contact and this many after it (the 3D step uses no mask from before contact)


# ---- SAM 3
class Sam:
    """Calls through the key helper. `cache`: a folder for the answers, so a second run makes no calls."""
    name, side = "SAM 3", 1008          # side: the crop is resized to this

    def __init__(self, cache=None):
        self.cache, self.calls, self.lock = Path(cache) if cache else None, 0, threading.Lock()
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def masks(self, picture):
        """[(outline in pixels of `picture`, confidence)]"""
        ok, jpg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 93])
        kept = self.cache and self.cache / (hashlib.sha1(jpg.tobytes()).hexdigest()[:20] + ".json")
        if kept and kept.is_file():
            return json.loads(kept.read_text())
        body = json.dumps({"image": {"type": "base64", "value": base64.b64encode(jpg.tobytes()).decode()}, "model_id": "sam3/sam3_final",
                           "prompts": [{"type": "text", "text": PROMPT}], "output_prob_thresh": ASK, "format": "polygon"}).encode()
        for last in (False, True):
            with self.lock:
                self.calls += 1
            try:
                status, _, raw = client.request("POST", URL, {"Content-Type": "application/json", "Accept": "application/json"}, body, 30)
            except client.KeyHelperError as error:
                if error.refused or last:
                    raise RuntimeError("POST /sam3/concept_segment: %s" % error)
                continue
            if status == 200:
                break
            if last or (400 <= status < 500 and status != 429):
                raise RuntimeError("POST /sam3/concept_segment: HTTP %d" % status)
            time.sleep(1)
        out = []
        for p in (p for r in json.loads(raw)["prompt_results"] for p in r["predictions"]):
            rings = [m for m in p.get("masks") or [] if len(m) >= 3]
            if rings:
                out.append((max(rings, key=lambda m: cv2.contourArea(np.array(m, np.float32))), float(p["confidence"])))
        if kept:
            kept.write_text(json.dumps(out))
        return out


class Detector:
    """Our fine-tuned RF-DETR in SAM 3's place: the same answer, with the four corners of each box as the outline. Gets the crop at its own size."""
    name, side = "the detector", None

    def __init__(self, cache=None, lenient=False):
        """`lenient`, when there is a backup: a call that fails or takes over 10 s gives None and is counted in `failed`, instead of ending the step."""
        self.cache, self.calls, self.failed, self.lenient, self.lock = Path(cache) if cache else None, 0, 0, lenient, threading.Lock()
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def masks(self, picture):
        jpg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        kept = self.cache and self.cache / ("detector_%s.json" % hashlib.sha1(jpg).hexdigest()[:20])
        if kept and kept.is_file():
            return json.loads(kept.read_text())
        try:
            found = self.ask(base64.b64encode(jpg))
        except RuntimeError:
            if not self.lenient:
                raise
            with self.lock:
                self.failed += 1
            return None
        out = []
        for p in found:
            x, y, w, h = p["x"], p["y"], p["width"] / 2, p["height"] / 2
            out.append(([[x - w, y - h], [x + w, y - h], [x + w, y + h], [x - w, y + h]], float(p["confidence"])))
        if kept:
            kept.write_text(json.dumps(out))
        return out

    def ask(self, body):
        """The helper's route for our own projects' models, as in joints.ask."""
        base = client._base()
        if base is None:
            raise RuntimeError("no key helper: set KICK3D_KEYHELPER")
        url = "%s/sdk/serverless.roboflow.com/%s?confidence=%d&overlap=50" % (base, DETECTOR, round(100 * SURE_ENOUGH))
        for last in (True,) if self.lenient else (False, True):
            with self.lock:
                self.calls += 1
            try:
                with client._OPENER.open(urllib.request.Request(url, body, {"X-Keyhelper": "1", "Content-Type": "application/x-www-form-urlencoded"}), timeout=10 if self.lenient else 30) as r:
                    return json.loads(r.read())["predictions"]
            except urllib.error.HTTPError as error:
                if last or error.code < 500 and error.code != 429:
                    raise RuntimeError("the ball detector: HTTP %d %s" % (error.code, error.read()[:120].decode("utf-8", "replace")))
            except (OSError, ValueError, KeyError) as error:
                if last:
                    raise RuntimeError("the ball detector: %s" % str(error)[:150])
            time.sleep(1)


# ---- views and pictures
def camera_view(shot, camera, score):
    if not isinstance(camera, dict):        # as body3d_seq packs it: position 3, rotation 9, focal, k1
        camera = dict(position=camera[:3], rotation=np.reshape(camera[3:12], (3, 3)), focal=camera[12], k1=camera[13])
    return body3d.View(dict(shot=shot, camera=camera, people=[], score=score))


def looks(contact_views, seq, fps):
    """Which pictures to look at: [{shot, frame, t, n, view}]. t: real seconds from contact; n: the instant, in pictures of real time.
    A view the sequence did not use has a camera for its contact picture only."""
    out, rows = [], {v["shot"]: v for v in (seq or {}).get("views", []) if v.get("used") and v.get("cameras")}
    times = (seq or {}).get("times") or []
    for v in contact_views:
        row = rows.get(v["shot"])
        if row is None:
            out.append(dict(shot=v["shot"], frame=v["frame"], t=0.0, n=0, view=camera_view(v["shot"], v["camera"], v["score"])))
            continue
        best = {}
        for x, frame, camera in zip(times, row["frames"], row["cameras"]):
            n = round(x * fps)
            if frame is None or not -BEFORE <= n <= AFTER:
                continue
            t = x if row.get("repeated") else (frame - row["contact"] - row["shift"]) * row["speed"] / fps
            if frame not in best or abs(t - x) < best[frame][0]:
                best[frame] = abs(t - x), dict(shot=v["shot"], frame=frame, t=float(t), n=n, view=camera_view(v["shot"], camera, v["score"]))
        out += [one for _, one in best.values()]
    return out


def window(look, foot, size):
    """The crop (x0, y0, x1, y1) in pixels of a 1920x1080 picture: 2 m round the foot, growing as fast as a hard shot."""
    look["view"].scale(foot)
    half = max(100.0, look["view"].ppm * (2 + 30 * max(0.0, look["t"])))
    x, y = look["view"].px(foot)
    box = [max(0, x - half), max(0, y - half), min(size[0], x + half), min(size[1], y + half)]
    return [int(round(b)) for b in box] if box[2] - box[0] > 32 and box[3] - box[1] > 32 else None


def find(look, picture, foot, sam):
    """Fills look["found"]: every mask that could be a ball by size, and look["seen"]: how many masks came back. `sam`: a Sam or a Detector."""
    h, w = picture.shape[:2]
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    look["grey"] = grey if (w, h) == (1920, 1080) else cv2.resize(grey, (1920, 1080))
    look["crop"], look["scale"], look["part"] = window(look, foot, (1920, 1080)), (w / 1920, h / 1080), None
    if look["crop"]:
        (x0, y0, x1, y1), (kx, ky) = look["crop"], look["scale"]
        look["part"] = picture[int(y0 * ky):int(y1 * ky), int(x0 * kx):int(x1 * kx)].copy()
    look["found"], look["seen"], look["by"] = *ask(look, sam), sam.name


def ask(look, sam):
    """-> (the masks in this look's crop that could be a ball by size, how many masks came back)"""
    part, found, seen = look["part"], [], 0
    if part is None:
        return found, seen
    (x0, y0, _, _), (kx, ky), grow = look["crop"], look["scale"], 1
    if sam.side:
        grow = sam.side / max(part.shape[:2])
        part = cv2.resize(part, None, fx=grow, fy=grow, interpolation=cv2.INTER_CUBIC if grow > 1 else cv2.INTER_AREA)
    ppm, V = look["view"].ppm, look["view"]
    answer = sam.masks(part)
    look["unanswered"] = answer is None
    for ring, conf in answer or []:
        seen += 1
        ring = (np.array(ring, float) / grow + [int(x0 * kx), int(y0 * ky)]) / [kx, ky]
        m = cv2.moments(ring.astype(np.float32))
        if m["m00"] <= 0:
            continue
        xy = np.array([m["m10"], m["m01"]]) / m["m00"]
        short, long = sorted(cv2.minAreaRect(ring.astype(np.float32))[1])
        streak = 0.7 if look["t"] > 0 else 0.15             # metres the ball may move while the shutter is open
        if SMALL * BALL * ppm <= short <= LARGE * BALL * ppm + 1 and long <= (LARGE * BALL + streak) * ppm + 1:
            found.append(dict(xy=xy, ray=V.ray(xy), conf=conf, short=short / (BALL * ppm), long=long / (BALL * ppm), still=False, look=look, ring=ring if sam.side else None))
    return found, seen


def mark_still(all_looks):
    """Whatever is in the same direction from a camera (they turn, they do not move) in several pictures well after the kick is not the ball."""
    for shot in {k["shot"] for k in all_looks}:
        mine = [k for k in all_looks if k["shot"] == shot]
        late = [k for k in mine if k["n"] >= 3]
        for k in mine:
            for c in k["found"]:
                same = 0
                for other in late:
                    if other is not k and other["found"]:
                        p = other["view"].px(other["view"].pos + 50 * c["ray"])
                        same += min(np.linalg.norm(p - d["xy"]) for d in other["found"]) < 0.4 * BALL * other["view"].ppm + 1
                c["still"] = same >= STILL


def mark_boots(all_looks, seq):
    """SAM 3 often calls the kicking boot a ball, and a boot flies well too. Needs the ankles through the kick, from the sequence."""
    if not seq or not seq.get("joints"):
        return
    ankles = [seq["names"].index(n) for n in ("left_ankle", "right_ankle")]
    for k in all_looks:
        if k["n"] >= 2:
            J = seq["joints"][int(np.argmin(np.abs(np.array(seq["times"]) - k["t"])))]
            for p in [k["view"].px(J[j]) for j in ankles if J[j]]:
                for c in k["found"]:
                    c["still"] = c["still"] or bool(np.linalg.norm(p - c["xy"]) < BOOT * k["view"].ppm)


def streaks(look, others, X0, v):
    """Blurred balls near a rough flight: what is in this picture and not in those 3 before and after (turned to match), narrow as a ball, long as the
    ball moves in one picture at most, and pointing along the flight. -> masks like SAM 3's, confidence 0.4 (ours, not a model's)."""
    V, t = look["view"], look["t"]
    X = path(X0, v, t)
    V.scale(X)
    p, ahead = V.px(X), V.px(X + 0.01 * v) - V.px(X - 0.01 * v)
    if np.linalg.norm(ahead) < 0.15 * V.ppm * 0.02 * np.linalg.norm(v):
        return []                       # flies straight at the camera or away from it: no streak
    ahead = ahead / np.linalg.norm(ahead)
    gate = (0.5 + 5 * t) * V.ppm
    x0, y0 = np.maximum(0, p - gate - V.ppm).astype(int)
    x1, y1 = np.minimum([1920, 1080], p + gate + V.ppm).astype(int)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return []
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    here = cv2.GaussianBlur(look["grey"][y0:y1, x0:x1], (3, 3), 0).astype(np.float32)
    change = None
    for o in others:
        M = cv2.getPerspectiveTransform(o["view"].px(o["view"].pos + 50 * V.ray(corners)).astype(np.float32), (corners - [x0, y0]).astype(np.float32))
        d = np.abs(here - cv2.GaussianBlur(cv2.warpPerspective(o["grey"], M, (int(x1 - x0), int(y1 - y0))), (3, 3), 0))
        change = d if change is None else np.minimum(change, d)
    if change is None:
        return []
    out, wide, step = [], BALL * V.ppm, np.linalg.norm(V.px(X + v / 120) - V.px(X - v / 120))
    for level in (40, 24, 15, 9):           # the clearest first: at a low level a streak runs into the players it passes
        on = cv2.morphologyEx((change > level).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        for ring in cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if len(ring) < 5:
                continue
            ring = ring[:, 0].astype(np.float32) + np.float32([x0, y0])
            (cx, cy), sides, _ = cv2.minAreaRect(ring)
            short, long = min(sides) + 1, max(sides) + 1
            if not 0.4 * wide <= short <= 1.7 * wide or not 1.6 * short <= long <= wide + 2.2 * step or cv2.contourArea(ring) < 0.42 * short * long:
                continue
            axis, xy = np.linalg.svd(ring - ring.mean(0), full_matrices=False)[2][0], np.array([cx, cy], float)
            if abs(axis @ ahead) < np.cos(np.radians(25)) or np.linalg.norm(xy - p) > gate:
                continue
            same = [c for c in out if np.linalg.norm(c["xy"] - xy) < wide]
            if same and same[0]["long"] * wide >= long:
                continue
            out = [c for c in out if not any(c is d for d in same)]
            out.append(dict(xy=xy, ray=V.ray(xy), conf=0.4, short=short / wide, long=long / wide, still=False, streak=True, look=look))
    return out


# ---- 3D
def off(c, X):
    return float(np.linalg.norm(c["look"]["view"].px(X) - c["xy"]) / c["look"]["view"].ppm)


def together(found):
    """One point from one mask per view: body3d's weighing of the lines of sight -> (point, masks used)."""
    X, used = body3d.joint([(c["look"]["view"], c["xy"], c["ray"], c["conf"] * c["look"]["view"].score) for c in found])
    if X is None:
        return None, []
    views = {id(u[0]) for u in used}
    return X, [c for c in found if id(c["look"]["view"]) in views]


def at_contact(all_looks, feet):
    """The point by the foot that most views agree on -> (point, masks used)."""
    here = {}
    for k in all_looks:
        if k["n"] == 0:
            here.setdefault(k["shot"], []).extend(c for c in k["found"] if not c["still"])
    best = (0.0, None, [])
    for a, b in itertools.combinations(sorted(here), 2):
        for c, d in itertools.product(here[a], here[b]):
            X = body3d.meet(c["look"]["view"].pos, c["ray"], d["look"]["view"].pos, d["ray"])
            far = min(np.linalg.norm(X - f) for f in feet)
            if far > NEAR or X[2] < -0.1:
                continue
            chosen = [min(found, key=lambda e: off(e, X)) for found in here.values() if found]
            chosen = [e for e in chosen if off(e, X) < AGREE]
            value = sum(1 + e["conf"] - (off(e, X) / AGREE) ** 2 for e in chosen) - far
            if len(chosen) >= 2 and value > best[0]:
                best = value, X, chosen
    return together(best[2]) if best[2] else (None, [])


def path(X0, v, t):
    return X0 + v * t + GRAVITY * t * t / 2


def fit(chosen, start=None):
    """Start point and speed from lines of sight at their own times; each says two things, so this is linear. `start`: (point, metres sure)."""
    A, b = np.zeros((6, 6)), np.zeros(6)
    for c in chosen:
        P = np.eye(3) - np.outer(c["ray"], c["ray"])
        t, w = c["look"]["t"], c["conf"] / (1 + (c.get("miss", 0.0) / 0.08) ** 2)
        H = np.hstack([P, P * t])
        A += w * H.T @ H
        b += w * H.T @ (P @ (c["look"]["view"].pos - GRAVITY * t * t / 2))
    if start is not None:
        w = (0.1 / start[1]) ** 2
        A[:3, :3] += w * np.eye(3)
        b[:3] += w * start[0]
    s = np.linalg.solve(A + 1e-9 * np.eye(6), b)
    return s[:3], s[3:]


def flight(all_looks, start):
    """The launch most masks after contact agree with -> (start, speed, masks used)."""
    after = [k for k in all_looks if k["n"] >= 1]
    by = {}
    for k in after:
        by.setdefault(k["n"], []).append([c for c in k["found"] if not c["still"]])

    def support(X0, v, limit):
        chosen = []
        for k in after:
            found = [c for c in k["found"] if not c["still"]]
            if found:
                X = path(X0, v, k["t"])
                c = min(found, key=lambda c: off(c, X))
                c["miss"] = off(c, X)
                if c["miss"] < limit:
                    chosen.append(c)
        return chosen, sum(c["conf"] + 0.5 - 0.5 * (c["miss"] / limit) ** 2 for c in chosen)
    best = (0.0, None)
    for n, lists in by.items():
        if n < 2:
            continue
        for l1, l2 in itertools.combinations(lists, 2):
            for c, d in itertools.product(l1, l2):
                X = body3d.meet(c["look"]["view"].pos, c["ray"], d["look"]["view"].pos, d["ray"])
                t = (c["look"]["t"] + d["look"]["t"]) / 2
                v = (X - start - GRAVITY * t * t / 2) / t
                if not SLOWEST < np.linalg.norm(v) < FASTEST or X[2] < -0.2:
                    continue
                chosen, value = support(start, v, 2 * AGREE_FLIGHT)
                if value > best[0] and len({c["look"]["shot"] for c in chosen}) >= 2:
                    best = value, (start, v)
    if best[1] is None:
        return None, None, []
    X0, v = best[1]
    for limit in (2 * AGREE_FLIGHT, 1.5 * AGREE_FLIGHT, AGREE_FLIGHT, AGREE_FLIGHT, AGREE_FLIGHT):
        chosen, _ = support(X0, v, limit)
        if len({c["look"]["shot"] for c in chosen}) < 2 or len(chosen) < 4:
            return None, None, []
        X0, v = fit(chosen, (start, 0.15))
    chosen, _ = support(X0, v, AGREE_FLIGHT)
    return X0, v, chosen


# ---- SAM 3 as a backup for the detector
def back_up(todo, feet, seq, sam, pool):
    """After the detector: SAM 3 is asked for the pictures the detector gave no answer for (a failed call), and then, round contact, in each view that
    has no ball there or one that the other views do not agree with. Its masks are added to the detector's. If then fewer than two views agree, SAM 3
    does it all, as if there were no detector.
    -> {fired, views: those asked about because of their ball, everything, failed: why SAM 3 gave nothing, or None}"""
    def agreeing():
        mark_still(todo)
        mark_boots(todo, seq)
        return {c["look"]["shot"] for c in at_contact(todo, feet)[1]}

    def ask_sam(looks):
        new = [k for k in looks if "sam3" not in k]
        for k, answer in zip(new, list(pool.map(lambda k: ask(k, sam), new))):
            k["sam3"] = answer
            k.update(found=k["found"] + answer[0], seen=k["seen"] + answer[1], by="the detector and SAM 3")
    lost = [k for k in todo if k.get("unanswered")]
    out = dict(fired=bool(lost), views=[], everything=False, failed=None)
    try:
        ask_sam(lost)
        out["views"] = sorted({k["shot"] for k in todo if k["n"] == 0 and k["crop"]} - agreeing())
        if out["views"]:
            out["fired"] = True
            ask_sam([k for k in todo if k["shot"] in out["views"] and 0 <= k["n"] <= JUST_AFTER])
            if len(agreeing()) < 2:
                ask_sam(todo)
                for k in todo:
                    k.update(found=k["sam3"][0], seen=k["sam3"][1], by=sam.name)
                out["everything"] = True
    except RuntimeError as error:           # what the detector found still stands
        out["failed"] = str(error)[:200]
    return out


# ---- the centre of the whole ball
def feet_at(look, seq):
    """[(ankle, toe)] in this picture, for the feet the sequence has then; the ankle twice where there is no toe."""
    out = []
    if seq:
        i = int(np.argmin(np.abs(np.array(seq["times"]) - look["t"])))
        for side in ("left", "right"):
            ankle, toe = seq["joints"][i][seq["names"].index(side + "_ankle")], (seq.get(side + "_toe") or [None] * len(seq["times"]))[i]
            if ankle:
                a = look["view"].px(ankle)
                out.append((a, look["view"].px(toe) if toe else a))
    return out


def recentre(todo, feet, seq):
    """A first pass with the centroids says how far off the ball is, so how large it must look; then the masks from contact on get the centre of the circle that
    fits their edge, where one does (ball_centre.py). A box of the detector has no edge: its middle stays. Leaves in each mask `centre`: circle, or why not."""
    mark_still(todo)
    mark_boots(todo, seq)
    X, _ = at_contact(todo, feet)
    start = X if X is not None else np.mean(feet, 0)
    X0, v, _ = flight(todo, start)
    for k in todo:
        P, V = path(X0, v, k["t"]) if v is not None and k["n"] >= 1 else start, k["view"]
        R, legs = BALL / 2 * V.f / max(1.0, float(V.R[2] @ (P - V.pos))), feet_at(k, seq)
        for c in k["found"] if k["n"] >= 0 else []:
            fit = ball_centre.circle(c["ring"], R, legs) if c["ring"] is not None else dict(why="a box has no edge")
            c.update(centre=fit["why"] or "circle", circle=fit, expected=R, centroid=c["xy"])
            if not fit["why"]:
                c.update(xy=fit["centre"], ray=V.ray(fit["centre"]))


def centres_of(r, used, chosen):
    """Adds to each view: which centre the ball at contact has, and how many of the positions used there and in flight are circles, or why not."""
    for row in r["views"]:
        mine = [c for c in used + chosen if c["look"]["shot"] == row["shot"] and not c.get("streak")]
        hit = next((c for c in used if c["look"]["shot"] == row["shot"]), None)
        kept = [c["centre"] for c in mine if c["centre"] != "circle"]
        row["centre"] = dict(at_contact=hit and hit["centre"], circles=len(mine) - len(kept), centroids={w: kept.count(w) for w in sorted(set(kept))},
                             moved_px=round(float(np.linalg.norm(hit["xy"] - hit["centroid"])), 1) if hit else None, expected_radius_px=round(hit["expected"], 1) if hit else None,
                             fitted_radius_px=round(hit["circle"]["r"], 1) if hit and hit["circle"].get("r") else None)
    return r


# ---- the whole step
def rounded(x, n=3):
    return None if x is None else [round(float(a), n) for a in x]


def refused(why, **more):
    return dict(verdict="refused", why=[why], contact=None, launch=None, track=[], views=[], checks={}, **more)


def place(grab, contact_views, body, seq, fps, cache=None, finder="sam3", centre="centroid"):
    """The `ball` event (plain dict). Never raises. finder: "sam3", "detector", or "both" (the detector, then SAM 3 where that is not good enough).
    grab: frame numbers -> {frame: picture}. contact_views: [{shot, frame, camera, score}], the views with an accepted camera at their contact frame.
    body, seq: the body3d and body3d_seq events (seq may be None: then contact only)."""
    # centre: "centroid" of the mask, or "circle": the middle of the whole ball, from the edge of the mask (ball_centre.md)
    t0 = time.time()
    sam, detector = Sam(cache), Detector(cache, lenient=finder == "both")
    try:
        r = work(grab, contact_views, body, seq, fps, sam if finder == "sam3" else detector, sam if finder == "both" else None, centre)
    except Exception as error:  # noqa: BLE001
        r = refused("failed: %s" % str(error)[:200])
    r = json.loads(json.dumps(r, default=lambda x: x.item()))           # numpy numbers to plain ones
    if finder == "both":
        r["backup"] = dict(r.get("backup") or dict(fired=False, views=[], everything=False, failed=None), detector_failed=detector.failed)
    return dict(r, finder=finder, calls=sam.calls + detector.calls, detector_calls=detector.calls, sam3_calls=sam.calls, seconds=round(time.time() - t0, 2))


def feet_of(body, seq):
    """-> (kicking ankle's name or None, [where it may be at contact], ankle by time)"""
    if seq and seq.get("joints") and seq.get("kicking_foot"):
        j = seq["names"].index(seq["kicking_foot"])
        i = int(np.argmin(np.abs(seq["times"])))
        if seq["joints"][i][j]:
            return seq["kicking_foot"], [np.array(seq["joints"][i][j])]
    if body and body.get("joints"):
        feet = [np.array(body["joints"][body["names"].index(n)]) for n in ("left_ankle", "right_ankle") if body["joints"][body["names"].index(n)]]
        return None, feet
    return None, []


def work(grab, contact_views, body, seq, fps, sam, backup=None, centre="centroid"):
    """sam: who is asked for every picture, a Sam or a Detector. backup: a Sam to ask where that is not good enough, or None."""
    name, feet = feet_of(body, seq)
    if not feet:
        return refused("no 3D foot to look round")
    same = {v["shot"] for v in (seq or {}).get("views", []) if str(v.get("why")).startswith("the same camera")}
    contact_views = sorted((v for v in contact_views if v["shot"] not in same), key=lambda v: v["shot"])      # one camera twice places nothing
    if len(contact_views) < 2:
        return refused("fewer than 2 views with a camera")
    foot = np.mean(feet, 0)
    seq = seq if seq and seq.get("joints") else None
    todo, t0, read = looks(contact_views, seq, fps), time.time(), {}
    with ThreadPoolExecutor(AT_ONCE) as pool, ThreadPoolExecutor(6) as readers:
        shots = {k["shot"] for k in todo}

        def one_shot(shot):
            mine = [k for k in todo if k["shot"] == shot]
            pictures = grab([k["frame"] for k in mine])
            read[shot] = round(time.time() - t0, 2)
            return [pool.submit(find, k, pictures[k["frame"]], foot, sam) for k in mine]
        for job in [j for jobs in readers.map(one_shot, shots) for j in jobs]:
            job.result()
        t1 = time.time()
        spent = {"pictures read": max(read.values()), "pictures and %s" % sam.name: round(t1 - t0, 2)}
        backed = back_up(todo, feet, seq, backup, pool) if backup else None
        if backup:
            spent["backup"], t1 = round(time.time() - t1, 2), time.time()
    if centre == "circle":
        recentre(todo, feet, seq)
    r = solve(todo, contact_views, name, feet, seq)
    if centre == "circle":
        r["centre"] = centre
    return dict(r, spent=dict(spent, **{"3D": round(time.time() - t1, 2)}), **({"backup": backed} if backup else {}))


def solve(todo, contact_views, name, feet, seq):
    mark_still(todo)
    mark_boots(todo, seq)
    X, used = at_contact(todo, feet)
    foot = feet[0] if X is None else min(feet, key=lambda f: np.linalg.norm(f - X))
    start = X if X is not None else foot
    X0, v, chosen = flight(todo, start)
    for _ in range(2 if v is not None else 0):
        for k in todo:
            if k["n"] >= 2:
                near = [o for o in todo if o["shot"] == k["shot"] and abs(o["frame"] - k["frame"]) == 3]
                k["found"] = [c for c in k["found"] if not c.get("streak")] + streaks(k, near, X0, v)
        mark_boots(todo, seq)
        again = flight(todo, start)
        if again[1] is None:
            break
        X0, v, chosen = again
    contact = None
    if X is not None:
        contact = dict(position=rounded(X), from_ankle_m=round(float(np.linalg.norm(X - foot)), 3), from_ankle=rounded(X - foot), n_views=len(used),
                       miss_cm=round(100 * float(np.median([off(c, X) for c in used])), 1))
    track, launch = [], None
    if v is not None:
        for n in sorted({c["look"]["n"] for c in chosen}):
            here = [c for c in chosen if c["look"]["n"] == n]
            P, seen = together(here) if len({c["look"]["shot"] for c in here}) >= 2 else (None, [])
            if P is not None:
                track.append(dict(n=int(n), t=round(float(np.mean([c["look"]["t"] for c in seen])), 4), position=rounded(P), shots=[c["look"]["shot"] for c in seen]))
        launch = dict(launched(X0, v, chosen, start, track), ankle_peak_ms=(seq or {}).get("peak_foot_speed"))
    r = report(todo, contact_views, name, foot, X, used, contact, X0, v, chosen, launch, track)
    return centres_of(r, used, chosen) if any("centre" in c for k in todo for c in k["found"]) else r


def launched(X0, v, chosen, start, track):
    """The speed, and three ways to doubt it: without each view, without the later half, and from the separately placed points alone."""
    speed = float(np.linalg.norm(v))
    others = {}
    shots = sorted({c["look"]["shot"] for c in chosen})
    for s in shots if len(shots) > 2 else []:
        rest = [c for c in chosen if c["look"]["shot"] != s]
        others["without shot %d" % s] = float(np.linalg.norm(fit(rest, (start, 0.15))[1]))
    early = [c for c in chosen if c["look"]["n"] <= AFTER // 2]
    if len(early) >= 4 and len({c["look"]["shot"] for c in early}) >= 2:
        others["first half only"] = float(np.linalg.norm(fit(early, (start, 0.15))[1]))
    if len(track) >= 3:
        t = np.array([p["t"] for p in track])
        P = np.array([p["position"] for p in track]) - GRAVITY * t[:, None] ** 2 / 2
        others["points one by one"] = float(np.linalg.norm(np.polyfit(t, P, 1)[0]))
    give = max([abs(o - speed) for o in others.values()] or [float("inf")])
    flat = float(np.hypot(v[0], v[1]))
    # where the straight line on reaches the goal line, to say where it was going: no drag, no curl
    return dict(speed_ms=round(speed, 1), speed_kmh=round(3.6 * speed), give_ms=round(give, 1) if np.isfinite(give) else None, velocity=rounded(v, 2), start=rounded(X0),
                up_deg=round(float(np.degrees(np.arctan2(v[2], flat))), 1), from_straight_at_goal_deg=round(float(np.degrees(np.arctan2(v[1], -v[0]))), 1),
                instants=len(track), pictures=len(chosen), shots=shots, other_ways={k: round(o, 1) for k, o in others.items()})


SURE = 0.15                     # of the speed: the most another way of working it out may differ, for the number to be shown
NOT_GOOD = {"miss at contact, cm": "the views disagree on where the ball is at contact", "ankle to ball centre, m": "the ball is not where a foot would meet it",
            "ball not in the grass, m": "the ball comes out under the grass", "instants in flight": "too few moments of flight seen",
            "ball faster than the ankle, m/s": "the ball comes out slower than the foot", "flight starts at the ball, m": "the flight does not start at the ball"}


def speed_use(verdict, contact, launch, checks):
    """Is the launch speed safe to show as a number? -> (use, why not or None). Reads only what a stored `ball` event holds."""
    if not contact:
        return False, "no ball placed at contact"
    if contact["n_views"] < 3:
        return False, "only %d views see the ball at contact" % contact["n_views"]
    if launch["give_ms"] is None or launch["give_ms"] > SURE * launch["speed_ms"]:
        return False, "the speed is too uncertain"
    if verdict != "good":
        return False, next((NOT_GOOD[n] for n, c in checks.items() if c["ok"] is False and n in NOT_GOOD), "the checks did not all pass")
    return True, None


def report(todo, contact_views, name, foot, X, used, contact, X0, v, chosen, launch, track):
    table = []
    for shot in [c["shot"] for c in contact_views]:
        mine = [k for k in todo if k["shot"] == shot]
        at0 = next((k for k in mine if k["n"] == 0), None)
        hit = next((c for c in used if c["look"]["shot"] == shot), None)
        fly = [c for c in chosen if c["look"]["shot"] == shot]
        why = None
        if hit is None:
            could = [c for c in at0["found"] if not c["still"]] if at0 else []
            why = ("no picture at contact" if at0 is None else "%s saw no ball" % at0["by"] if not at0["seen"] else "nothing of a ball's size" if not at0["found"]
                   else "only things that stay put" if not could else "no other view agrees" if X is None else "%.0f cm from where the others put it" % (100 * min(off(c, X) for c in could)))
        table.append(dict(shot=shot, frame=at0["frame"] if at0 else None, at_contact=hit is not None, why=why, xy=rounded(hit["xy"], 1) if hit else None, conf=round(hit["conf"], 2) if hit else None,
                          size_in_balls=[round(hit["short"], 2), round(hit["long"], 2)] if hit else None, miss_px=round(float(np.linalg.norm(hit["look"]["view"].px(X) - hit["xy"])), 1) if hit else None,
                          miss_cm=round(100 * off(hit, X), 1) if hit else None, pictures=len(mine), pictures_in_flight=len(fly), streaks=sum(bool(c.get("streak")) for c in fly), flight_miss_cm=round(100 * float(np.median([c["miss"] for c in fly])), 1) if fly else None,
                          flight=[dict(frame=c["look"]["frame"], xy=rounded(c["xy"], 1)) for c in fly], left_out_as_still=sum(c["still"] for k in mine for c in k["found"])))
    checks = {}

    def check(what, ok, value, limit):
        checks[what] = dict(ok=None if ok is None else bool(ok), value=value, limit=limit)
    if contact:
        check("views at contact", contact["n_views"] >= 3, contact["n_views"], "3 or more")
        check("miss at contact, cm", max(r["miss_cm"] for r in table if r["at_contact"]) <= 8, [r["miss_cm"] for r in table if r["at_contact"]], "8 at most")
        check("ankle to ball centre, m", 0.12 <= contact["from_ankle_m"] <= 0.42, contact["from_ankle_m"], "0.12 to 0.42: a ball's radius and up to a boot's length")
        check("ball not in the grass, m", X[2] >= 0.03, round(float(X[2]), 2), "centre at 0.03 or higher")
    if launch:
        check("instants in flight", launch["instants"] >= 3, launch["instants"], "3 or more seen by 2 views")
        check("speed holds up, m/s", launch["give_ms"] is not None and launch["give_ms"] <= SURE * launch["speed_ms"], launch["give_ms"], "every other way of working it out within 15%")
        if launch["ankle_peak_ms"]:
            check("ball faster than the ankle, m/s", launch["speed_ms"] >= launch["ankle_peak_ms"], [launch["speed_ms"], launch["ankle_peak_ms"]], "a slower one may be the boot, or a soft pass")
        if X is not None:
            ts = np.linspace(-0.01, 0.03, 81)
            gap = float(min(np.linalg.norm(path(X0, v, t) - X) for t in ts))
            check("flight starts at the ball, m", gap <= 0.25, round(gap, 2), "0.25 at most")
    why = ["%s: %s (should be %s)" % (n, c["value"], c["limit"]) for n, c in checks.items() if c["ok"] is False]
    if not contact:
        why.insert(0, "no two views agree on a ball by the foot at contact")
    if not launch:
        why.append("no launch speed: the views do not agree on one flight")
    verdict = "refused" if not contact else "good" if not why else "rough"
    if launch:
        launch["use"], why_not = speed_use(verdict, contact, launch, checks)
        if why_not:
            launch["why_not"] = why_not
    return dict(verdict=verdict, why=why, kicking_foot=name, ankle=rounded(foot), radius=BALL / 2, contact=contact, launch=launch, track=track, views=table, checks=checks)


# ---- from a stored run
def video_of(folder, events):
    """The video a stored run was made from: named in recorded.jsonl, or the one under video/ with as many frames and the same contact picture."""
    from finish import stored_video
    root, head = HERE.parent, folder / "recorded.jsonl"
    if head.is_file():
        return root / json.loads(head.open().readline())["video"]
    frames = [e["frames_read"] for e in events if e["step"] == "cuts"][-1]
    shot, frame = next((e["shot"], e["frame"]) for e in events if e["step"] == "camera" and e["accepted"])
    kept = folder / ("contact_%d.jpg" % shot)
    kept = cv2.imread(str(kept)) if kept.is_file() else None
    for p in sorted((root / "video").glob("*.mp4")) + sorted((root / "video").glob("*/source*.mp4")):
        v = stored_video(p)
        if len(v.pts) == frames:
            seen = v.grab([frame])[frame] if kept is not None else None
            if seen is None or (seen.shape == kept.shape and cv2.absdiff(seen, kept).mean() < 6):
                return p
    raise SystemExit("name the video with --video")


def stored(folder, video=None):
    """What `place` needs, from a stored run."""
    from finish import stored_video
    folder = Path(folder)
    events = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    last = {e["step"]: e for e in events}
    contact = {e["shot"]: e["frame"] for e in events if e["step"] == "contact"}
    views = [dict(shot=e["shot"], frame=e["frame"], camera=e["camera"], score=e["score"]) for e in events if e["step"] == "camera" and e["accepted"] and e["frame"] == contact[e["shot"]]]
    v = stored_video(video or video_of(folder, events))
    return dict(grab=v.grab, contact_views=views, body=last.get("body3d"), seq=last.get("body3d_seq"), fps=v.fps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--video", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--finder", default="sam3", choices=FINDERS, help="who looks for the ball: SAM 3, our detector, or the detector with SAM 3 as a backup")
    ap.add_argument("--centre", default="centroid", choices=CENTRES, help="the ball's place in a picture: the middle of the mask, or of a circle on its edge")
    ap.add_argument("--cache", type=Path, help="keep SAM 3's answers here; a rerun then makes no calls")
    args = ap.parse_args()
    line = json.dumps({"step": "ball", **place(**stored(args.run, args.video), cache=args.cache, finder=args.finder, centre=args.centre)})
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(line + "\n")
    print(line)


if __name__ == "__main__":
    main()
