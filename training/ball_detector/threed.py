"""Does the detector's ball land on one 3D point? pipeline/live/ball.py's own geometry, unchanged, with the detector (whole pictures) in SAM 3's place. Reads pipeline/live/, writes nothing there.
    KICK3D_KEYHELPER=... pipeline/workflow/.venv/bin/python -B training/ball_detector/threed.py TAG name [name ...]     name: pulisic (hand cameras), or NAME=RUN_FOLDER of the chain
TAG "sam": SAM 3 itself; answers in pipeline/live/out/ball-check/cache are used, new ones are kept in work/sam3d."""
import base64, hashlib, json, os, shutil, sys, threading, time, urllib.error, urllib.request
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / "pipeline/live"), str(ROOT / "tools/keyhelper"), str(HERE)]
import cv2, numpy as np     # noqa: E402
import ball, ball_check     # noqa: E402
CUT, CROP = 0.3, False      # TAG ending in "crop": the detector gets the same crop round the foot that SAM 3 gets


class Detector:
    """Stands in for ball.Sam."""
    name, side = "the detector", None                       # pipeline/live/ball.py asks for these since 24 December
    def __init__(self, tag): self.model, self.keep, self.calls, self.lock = json.loads((HERE / "work/answers" / tag / "_model.json").read_text())["model"], HERE / "work/answers" / tag / "3d", 0, threading.Lock(); self.keep.mkdir(parents=True, exist_ok=True)
    def balls(self, picture):
        jpg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(); f = self.keep / (hashlib.sha1(jpg).hexdigest()[:20] + ".json")
        if f.exists(): return json.loads(f.read_text())
        with self.lock: self.calls += 1
        a = call(self.model, jpg); f.write_text(json.dumps(a)); return a


def call(model, jpg):
    """The hosted call, through the helper's Roboflow path for our own projects' models."""
    for k in range(4):
        try:
            q = urllib.request.Request("%s/sdk/serverless.roboflow.com/%s?confidence=5&overlap=50" % (os.environ["KICK3D_KEYHELPER"], model), base64.b64encode(jpg), {"X-Keyhelper": "1", "Content-Type": "application/x-www-form-urlencoded"}); d = json.loads(urllib.request.urlopen(q, timeout=120).read())
            return [dict(box=[p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2], conf=p["confidence"]) for p in d["predictions"]]
        except urllib.error.HTTPError as e:
            if e.code < 500: raise RuntimeError("HTTP %d %s" % (e.code, e.read()[:200]))
        except OSError: pass
        time.sleep(4 * (k + 1))
    raise RuntimeError("no answer")


def find(look, picture, foot, det):
    h, w = picture.shape[:2]; grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY); look["grey"] = grey if (w, h) == (1920, 1080) else cv2.resize(grey, (1920, 1080)); look["found"], look["seen"], look["crop"], look["by"] = [], 0, ball.window(look, foot, (1920, 1080)), det.name; V, ppm = look["view"], look["view"].ppm
    if CROP:
        if look["crop"] is None: return
        x0, y0, x1, y1 = [int(round(v * k)) for v, k in zip(look["crop"], (w / 1920, h / 1080) * 2)]; balls = [dict(d, box=[d["box"][0] + x0, d["box"][1] + y0, d["box"][2] + x0, d["box"][3] + y0]) for d in det.balls(picture[y0:y1, x0:x1])]
    else: balls = det.balls(picture)
    for d in balls:
        if d["conf"] < CUT: continue
        look["seen"] += 1; b = np.array(d["box"]) * np.array([1920 / w, 1080 / h] * 2); xy, side = (b[:2] + b[2:]) / 2, b[2:] - b[:2]; short, long = min(side), max(side)
        if ball.SMALL * ball.BALL * ppm <= short <= ball.LARGE * ball.BALL * ppm + 1 and long <= (ball.LARGE * ball.BALL + (.7 if look["t"] > 0 else .15)) * ppm + 1: look["found"].append(dict(xy=xy, ray=V.ray(xy), conf=d["conf"], short=short / (ball.BALL * ppm), long=long / (ball.BALL * ppm), still=False, look=look))


def main(tag, names):
    global CROP; CROP = tag.endswith("crop")
    out, sam_find = {}, ball.find; keep = HERE / "work/sam3d"
    if tag == "sam" and not keep.exists(): shutil.copytree(ROOT / "pipeline/live/out/ball-check/cache", keep)
    for n in names:
        name, _, folder = n.partition("="); given = ball_check.pulisic() if not folder else ball.stored(ROOT / folder); s = ball.Sam(keep) if tag == "sam" else Detector(tag); ball.find = sam_find if tag == "sam" else find; t0 = time.time()
        try: r = ball.work(given["grab"], given["contact_views"], given["body"], given["seq"], given["fps"], s)
        except Exception as e: r = ball.refused("failed: %s" % str(e)[:200])       # noqa: BLE001
        ball.find = sam_find; r = json.loads(json.dumps(r, default=lambda x: x.item())); c, l = r["contact"], r["launch"]; V = r["views"]
        out[name] = dict(verdict=r["verdict"], why=r["why"], views=len(V), views_at_contact=sum(v["at_contact"] for v in V), miss_cm=[v["miss_cm"] for v in V if v["at_contact"]], not_at_contact={v["shot"]: v["why"] for v in V if not v["at_contact"]}, from_ankle_m=c and c["from_ankle_m"], position=c and c["position"], speed_ms=l and l["speed_ms"], give_ms=l and l["give_ms"], pictures=sum(v["pictures"] for v in V), in_flight=sum(v["pictures_in_flight"] - v["streaks"] for v in V), streaks=sum(v["streaks"] for v in V), calls=s.calls, seconds=round(time.time() - t0, 1), spent=r.get("spent"))
        print(name, json.dumps(out[name]), flush=True)
    p = HERE / "work" / ("threed_%s.json" % tag); old = json.loads(p.read_text()) if p.exists() else {}; p.write_text(json.dumps(dict(old, **out), indent=1))


if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
