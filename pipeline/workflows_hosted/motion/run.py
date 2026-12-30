"""The moving sequence and the ball of one or more clips, by the hosted Workflows of this folder. A thin script: it cuts pictures, sends numbers on, and joins nothing in 3D.
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/motion/run.py hosted|joints [clip ...] [--again]
hosted   all of it: our RF-DETR Pose finds the joints (kick3d-motion-joints). No toes: that model has none.
joints   the joints and toes are given: those ViTPose found on the laptop (out/given).
Order: joints of every picture -> `kick3d-motion`, one request, numbers only, the whole window -> the ball in every picture -> `kick3d-ball`, one request, numbers only
-> twice: `kick3d-ball-streaks` along the flight found, and `kick3d-ball` again with those (as pipeline/live/ball.py does).
Writes out/MODE/CLIP.json. A clip that is there already is left alone unless --again."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import feed
import hosted
import numpy as np

MOST_BYTES, MOST_PICTURES = 13_500_000, 40     # of pictures in one request: the service takes about 20 MB of body, and base64 adds a third (probe.py). 100 pictures go in one request too, but three side by side are quicker


def cut(im, box):
    """The part of a picture that is sent: JPEG bytes and its corner. Cut from the video's own picture, encoded once."""
    x0, y0, x1, y1 = (int(v) for v in np.clip([box[0], box[1], box[2] + 0.999, box[3] + 0.999], 0, [im.shape[1], im.shape[0]] * 2))
    return cv2.imencode(".jpg", im[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, feed.QUALITY])[1].tobytes(), (x0, y0)


def send(name, rows, log, key):
    """rows: [{input: value}], one a picture, `image` as JPEG bytes. As few requests as fit, side by side. -> the outputs in order"""
    parts, size = [[]], 0
    for r in rows:
        if parts[-1] and (size + len(r["image"]) > MOST_BYTES or len(parts[-1]) >= MOST_PICTURES):
            parts.append([])
            size = 0
        parts[-1].append(r)
        size += len(r["image"])

    def one(part):
        return ask(name, {n: [hosted.image(r[n]) if n == "image" else r[n] for r in part] for n in part[0]}, log, key, pictures=len(part), sent_mb=round(sum(len(r["image"]) for r in part) / 1e6, 1))
    with ThreadPoolExecutor(4) as pool:
        return [o for out in pool.map(one, parts) for o in out]


def ask(name, inputs, log, key, **about):
    out, seconds = hosted.run("motion/" + name, inputs, timeout=600)
    log.append(dict(step=key, workflow=name, seconds=round(seconds, 1), sent_bytes=len(json.dumps(inputs)), got_bytes=len(json.dumps(out)), **about))
    return out


def run(clip, mode):
    g, log, t0 = feed.given(clip), [], time.time()
    hosted.calls.clear()
    views = feed.views(g, mode == "joints")
    contact, film = {v["shot"]: v["contact"] for v in views}, {}
    import finish
    video = finish.stored_video(feed.ROOT.parent / g["film"])

    def read(frames):
        groups = []
        for f in sorted(set(frames) - set(film)):
            if groups and f - groups[-1][-1] < 60:
                groups[-1].append(f)
            else:
                groups.append([f])
        for fs in groups:
            film.update(video.grab(fs))
    spent = {}
    if mode == "hosted":
        want = feed.looked(g, views)
        read(contact[s] + k for s, k in want)
        rows, corners = [], []
        for s, k in want:
            b = feed.boxes(clip, s, [contact[s] + k])[contact[s] + k]
            x, y, half = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(2.2 * max(b[2] - b[0], b[3] - b[1]) / 2, 40) + 2
            jpg, at = cut(film[contact[s] + k], [x - half, y - half, x + half, y + half])
            corners.append(at)
            rows.append(dict(image=jpg, kicker_box=[b[0] - at[0], b[1] - at[1], b[2] - at[0], b[3] - at[1]]))
        spent["read and cut"] = round(time.time() - t0, 1)
        t = time.time()
        for (s, k), at, o in zip(want, corners, send("kick3d-motion-joints", rows, log, "joints")):
            v = next(v for v in views if v["shot"] == s)
            v.setdefault("people", {})[str(k)] = [dict(p, xy=(np.array(p["xy"]) + at).round(2).tolist()) for p in o["people"]]
        spent["joints"] = round(time.time() - t, 1)
    t = time.time()
    o = ask("kick3d-motion", dict(views=views, fps=g["fps"], sides="window" if mode == "hosted" else "view", body=g["body"] if mode == "joints" else {}), log, "motion 3D")[0]
    spent["motion 3D"] = round(time.time() - t, 1)
    r = dict(clip=clip, mode=mode, people={v["shot"]: v["people"] for v in views} if mode == "hosted" else None, motion=o["motion"], body=o["body"], looks=o["ball_looks"], ball=None, requests=log, spent=spent)
    if o["ball_looks"]:
        ball(r, views, g, film, read, log, spent)
    r["calls"] = [c[1] for c in hosted.calls]            # HTTP status of every request, repeats included
    r["seconds"] = round(time.time() - t0, 1)
    return r


def ball(r, views, g, film, read, log, spent):
    looks, t = r["looks"], time.time()
    read(k["frame"] for k in looks)
    rows, corners = [], []
    for k in looks:
        jpg, at = cut(film[k["frame"]], k["crop"])
        corners.append(at)
        h, w = k["crop"][3] - k["crop"][1], k["crop"][2] - k["crop"][0]
        rows.append(dict(image=jpg, crop=[0, 0, w, h], sam3_rule="if nothing" if 0 <= k["n"] <= 2 else "never"))
    out = send("kick3d-ball-pictures", rows, log, "ball pictures")
    finds = [dict(shot=k["shot"], frame=k["frame"], finds=[dict(f, by=by, ring=(np.array(f["ring"]) + at).round(2).tolist()) for by in ("detector", "sam3") for f in o[by] or []]) for k, at, o in zip(looks, corners, out)]
    spent["ball pictures"] = round(time.time() - t, 1)
    r["finds"], r["asked_sam3"], t = finds, sum(o["sam3"] is not None for o in out), time.time()
    numbers = dict(views=views, motion=r["motion"], body=r["body"], fps=g["fps"])
    o = ask("kick3d-ball", dict(numbers, finds=finds, streaks=[]), log, "ball 3D")[0]
    r["ball_without_streaks"], r["streaks"] = o["ball"], []
    spent["ball 3D"] = round(time.time() - t, 1)
    for _ in range(2):              # as many rounds as pipeline/live/ball.py
        if not o["streak_looks"]:
            break
        t, rows = time.time(), []
        for k in o["streak_looks"]:
            jpg, at = cut(film[k["frame"]], k["crop"])
            rows.append(dict(image=jpg, look=dict(k, corner=at)))
        found = ask("kick3d-ball-streaks", dict(image=[hosted.image(q["image"]) for q in rows], look=[q["look"] for q in rows], flight=o["flight"]), log, "streaks", pictures=len(rows), sent_mb=round(sum(len(q["image"]) for q in rows) / 1e6, 1))[0]["streaks"]
        r["streaks"].append(found)
        spent["streaks"], t = round(spent.get("streaks", 0) + time.time() - t, 1), time.time()
        o = ask("kick3d-ball", dict(numbers, finds=finds, streaks=r["streaks"]), log, "ball 3D")[0]
        spent["ball 3D"] = round(spent["ball 3D"] + time.time() - t, 1)
    r["ball"] = o["ball"]


if __name__ == "__main__":
    a = sys.argv[1:]
    again, a = "--again" in a, [x for x in a if x != "--again"]
    folder = feed.OUT / a[0]
    folder.mkdir(parents=True, exist_ok=True)
    for clip in a[1:] or feed.clips.NAME:
        if (folder / (clip + ".json")).is_file() and not again:
            continue
        r = run(clip, a[0])
        (folder / (clip + ".json")).write_text(json.dumps(r))
        m, b = r["motion"], r["ball"] or {}
        print(clip, a[0], m["verdict"], len(m["times"]), m.get("kicking_foot"), m.get("peak_foot_speed"), "| ball", b.get("verdict"), (b.get("contact") or {}).get("from_ankle_m"), (b.get("launch") or {}).get("speed_ms"), "|", r["seconds"], "s", r["spent"],
              [(q["step"], q["seconds"], q.get("pictures"), q.get("sent_mb"), q["sent_bytes"]) for q in r["requests"]], m["why"][:2] if m["verdict"] == "refused" else "", flush=True)
