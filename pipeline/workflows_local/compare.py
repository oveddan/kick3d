"""Every hosted Workflow definition, unchanged, through the engine on this laptop and through the hosted service, with the same inputs.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_local/compare.py [yamal pulisic] [--only NAME ...]

Inputs come from a finished run of the hosted chain (pipeline/workflows_hosted/e2e/out/run1/CLIP) and the video. Answers go to out/CLIP/, numbers to results.json.
"""
import json
import sys
import time
import traceback

import engine
from engine import HERE, ROOT

sys.path[:0] = [str(ROOT / "workflows_hosted"), str(ROOT / "workflows_hosted/motion"), str(ROOT / "cuts_cloud"), str(ROOT / "live")]
import clips  # noqa: E402
import cv2  # noqa: E402
import hosted  # noqa: E402
import numpy as np  # noqa: E402
import run_cloud  # noqa: E402

RESULTS = HERE / "results.json"
LEAVE = {"seconds", "seconds_in_block", "picture", "search_sheet", "last_sheet", "detection_id", "time"}        # not compared: clocks, drawn pictures, random names


def spec(name):
    return json.loads(((ROOT / "cuts_cloud/cut_chunk.json") if name == "cut_chunk" else ROOT / "workflows_hosted" / (name + ".json")).read_text())


def diff(a, b, at=""):
    """-> (numbers compared, [(how far apart, where)], [other differences])"""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return 0, [], [] if a == b else ["%s: %s / %s" % (at, str(a)[:60], str(b)[:60])]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return 1, [(abs(a - b), at)] if a != b else [], []
    if type(a) is not type(b):
        return 0, [], ["%s: %s / %s" % (at, type(a).__name__, type(b).__name__)]
    if isinstance(a, dict):
        keys = [k for k in {**a, **b} if k not in LEAVE]
        other = ["%s.%s: only on one side" % (at, k) for k in keys if (k in a) != (k in b)]
        pairs = [(a[k], b[k], "%s.%s" % (at, k)) for k in keys if k in a and k in b]
    else:
        other = ["%s: %d / %d long" % (at, len(a), len(b))] if len(a) != len(b) else []
        pairs = [(x, y, "%s[%d]" % (at, i)) for i, (x, y) in enumerate(zip(a, b))]
    n, far = 0, []
    for x, y, w in pairs:
        m, f, o = diff(x, y, w)
        n, far, other = n + m, far + f, other + o
    return n, far, other


class Clip:
    def __init__(self, name):
        import finish
        self.name, self.run = name, ROOT / "workflows_hosted/e2e/out/run1" / name
        self.events = [json.loads(x) for x in (self.run / "events.jsonl").read_text().splitlines()]
        self.cuts = [e for e in self.events if e["step"] == "cuts"][-1]
        self.fps, self.film = self.cuts["fps"], ROOT.parent / "video" / clips.FILM[name]
        self.video, self.m = finish.stored_video(self.film), json.loads((self.run / "motion.json").read_text())
        self.given = self.m["given"]
        self.contact = {v["shot"]: v["contact"] for v in self.given}

    def still(self, v):
        """-> the contact picture's path, its size, and the kicker's box in its pixels"""
        p = self.run / ("contact_%d.jpg" % v["shot"])
        h, w = cv2.imread(str(p)).shape[:2]
        return p, (w, h), [float(a * b) for a, b in zip(v["box"], (w / 1920, h / 1080) * 2)]

    def camera(self, shot):
        e = [e for e in self.events if e["step"] == "camera" and e["shot"] == shot][-1]
        return e["camera"], e["score"]

    # ---- name -> list of requests
    def cut_chunk(self, done):
        fps, small = run_cloud.read_small(self.film, "64x36")
        return list(run_cloud.requests_for(small, fps))

    def pick(self, done):       # green and line_length are only read after the first question, which the helper refuses here
        s = self.cuts["shots"]
        return [dict(sheets=[hosted.image(self.run / ("sheets/shot_%d.jpg" % n)) for n in range(len(s))],
                     shots=[dict(n=n, start=a[0], end=a[1], seconds=(a[1] - a[0] + 1) / self.fps, green=0.5, line_length=0.0) for n, a in enumerate(s)], fps=self.fps)]

    def coarse(self, done):
        n = self.given[0]["shot"]
        return [dict(sheet=[hosted.image(self.run / ("sheets/coarse_%d.jpg" % n))], frames=[clips.coarse_frames(*self.cuts["shots"][n][:2])])]

    def exact(self, done):
        v = self.given[0]
        a, b = self.cuts["shots"][v["shot"]][:2]
        numbers = list(range(max(a, v["contact"] - 20), min(b, v["contact"] + 12) + 1))
        g = self.video.grab(numbers, 960)
        return [dict(frames=[hosted.image(jpg(g[f], 70)) for f in numbers], numbers=numbers, words="")]

    def picture(self, done):
        return [dict(image=[hosted.image(p)], kicker_box=[box]) for p, _, box in map(self.still, self.given)]

    def body(self, done):
        views = []
        for v, rows in zip(self.given, done["kick3d-picture"]):
            _, (w, h), _ = self.still(v)
            camera, score = self.camera(v["shot"])
            views.append(dict(shot=v["shot"], camera=camera, score=score, people=[dict(p, xy=(np.array(p["xy"]) * [1920 / w, 1080 / h]).tolist()) for p in rows[0]["people"]]))
        return [dict(views=views)]

    def views_to_body(self, done):
        s = [(v["shot"], *self.still(v)) for v in self.given]
        return [dict(image=[hosted.image(p) for _, p, _, _ in s], kicker_box=[b for *_, b in s], camera=[dict(zip(("camera", "score"), self.camera(n)), shot=n, size=list(size)) for n, _, size, _ in s])]

    def motion_joints(self, done):
        """Six pictures round contact in each of two shots; the box at contact is used for all six."""
        rows = []
        for v in self.given[:2]:
            b = v["box"]
            x, y, half = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 2.2 * max(b[2] - b[0], b[3] - b[1]) / 2 + 2
            for k, im in sorted(self.video.grab([v["contact"] + k for k in range(-3, 3)]).items()):
                im, at = cut(full(im), [x - half, y - half, x + half, y + half])
                rows.append((hosted.image(im), [b[0] - at[0], b[1] - at[1], b[2] - at[0], b[3] - at[1]]))
        return [dict(image=[r[0] for r in rows], kicker_box=[r[1] for r in rows])]

    def motion(self, done):
        return [dict(views=self.given, fps=self.fps, sides="window", body={})]

    def ball_pictures(self, done):
        looks = [k for k in self.m["looks"] if -1 <= k["n"] <= 2][:20]
        rows = []
        for k in looks:
            im, _ = cut(full(self.video.grab([k["frame"]])[k["frame"]]), k["crop"])
            rows.append((hosted.image(im), [0, 0, k["crop"][2] - k["crop"][0], k["crop"][3] - k["crop"][1]], "if nothing" if k["n"] >= 0 else "never"))
        return [dict(image=[r[0] for r in rows], crop=[r[1] for r in rows], sam3_rule=[r[2] for r in rows])]

    def ball(self, done):
        given = dict(views=self.given, motion=self.m["motion"], body=self.m["body"], fps=self.fps, finds=self.m["finds"])
        return [dict(given, streaks=[]), dict(given, streaks=self.m["streaks"])]

    def ball_streaks(self, done):
        o, rows = done["motion/kick3d-ball"][0][0], []
        for k in o["streak_looks"]:
            im, at = cut(full(self.video.grab([k["frame"]])[k["frame"]]), k["crop"])
            rows.append((hosted.image(im), dict(k, corner=at)))
        return [dict(image=[r[0] for r in rows], look=[r[1] for r in rows], flight=o["flight"])]


def jpg(im, q=95):
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def full(im):
    return im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080))


def cut(im, box):
    """As pipeline/workflows_hosted/motion/run.py `cut`."""
    x0, y0, x1, y1 = (int(v) for v in np.clip([box[0], box[1], box[2] + 0.999, box[3] + 0.999], 0, [im.shape[1], im.shape[0]] * 2))
    return jpg(im[y0:y1, x0:x1]), (x0, y0)


ORDER = {"cut_chunk": "cut_chunk", "kick3d-pick": "pick", "kick3d-contact": "coarse", "contact_exact/kick3d-contact-exact": "exact", "kick3d-picture": "picture", "kick3d-body": "body",
         "kick3d-views-to-body": "views_to_body", "motion/kick3d-motion-joints": "motion_joints", "motion/kick3d-motion": "motion", "motion/kick3d-ball-pictures": "ball_pictures",
         "motion/kick3d-ball": "ball", "motion/kick3d-ball-streaks": "ball_streaks"}
GEMINI = ("kick3d-pick", "kick3d-contact", "contact_exact/kick3d-contact-exact")


def ask_hosted(name, inputs):
    if name == "cut_chunk":
        t = time.time()
        return run_cloud.hosted(spec(name))(inputs), time.time() - t
    return hosted.run(name, inputs)


def main():
    a = sys.argv[1:]
    only = a[a.index("--only") + 1:] if "--only" in a else []
    names = [x for x in (a[:a.index("--only")] if only else a)] or ["yamal", "pulisic"]
    results = json.loads(RESULTS.read_text()) if RESULTS.is_file() else {}
    for name in names:
        c, out, done = Clip(name), HERE / "out" / name, {}
        out.mkdir(parents=True, exist_ok=True)
        for w, make in ORDER.items():
            kept = out / (w.replace("/", "_") + ".json")
            if only and w.split("/")[-1] not in only:
                if kept.is_file():
                    done[w] = json.loads(kept.read_text())["hosted"]
                continue
            asked = getattr(c, make)(done)
            row = dict(requests=len(asked), pictures=max((len(v) for q in asked for v in q.values() if isinstance(v, list) and v and isinstance(v[0], dict) and v[0].get("type") == "base64"), default=0))
            here, there, model_calls, ts, tl = [], [], [], [], []
            try:
                for q in asked:
                    n = len(engine.sent)
                    try:
                        rows, s, sent = engine.run(spec(w), q)
                    finally:
                        model_calls += engine.sent[n:]
                    here.append(engine.plain(rows))
                    tl.append(s)
            except Exception as error:  # noqa: BLE001
                row["local_error"] = "%s: %s" % (type(error).__name__, str(error)[:700])
                (out / "errors.txt").open("a").write(w + "\n" + traceback.format_exc() + "\n")
            row["model_calls"], row["refused"] = len(model_calls), sorted({"%s %s: %s" % (q["method"], q["url"], q["refused"]) for q in model_calls if q["refused"]})
            row["not_200"] = [q["status"] for q in model_calls if q["status"] != 200 and not q["refused"]]
            if w not in GEMINI:             # those three have their hosted seconds from run1; asking again would only spend credits
                for q in asked:
                    rows, s = ask_hosted(w, q)
                    there.append(rows)
                    ts.append(s)
                kept.write_text(json.dumps(dict(local=here, hosted=there)))
                done[w] = there
            else:
                ts = [json.loads(x)["seconds"] for x in (c.run / "requests.jsonl").read_text().splitlines() if json.loads(x)["workflow"] == w.split("/")[-1]]
                row["hosted_seconds_from"] = "run1, middle of %d requests" % len(ts)
            row["local_s"], row["hosted_s"] = [round(x, 2) for x in tl], [round(x, 2) for x in ts] if w not in GEMINI else [round(float(np.median(ts)), 2)]
            if here and there:
                n, far, other = diff(here, there)
                far.sort(reverse=True)
                row["same"] = dict(numbers=n, different=len(far), largest=[(round(d, 6), p) for d, p in far[:4]], other=other[:6], others=len(other))
            if w == "cut_chunk" and here and there:
                row["cuts"] = {side: [[t["first"], t["type"]] for t in run_cloud.merge([x for r in rows for x in r[0]["candidates"]], c.fps)] for side, rows in (("local", here), ("hosted", there))}
            results.setdefault("workflows", {}).setdefault(w.split("/")[-1], {})[name] = row
            RESULTS.write_text(json.dumps(results, indent=1) + "\n")
            print(name, w, json.dumps(row), flush=True)
    print("connections tried past the helper:", engine.blocked)


if __name__ == "__main__":
    main()
