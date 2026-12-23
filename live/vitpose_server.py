"""ViTPose+ huge as a small service on this machine, for step 5. It has its own Python environment, so the pipeline asks it over http.

    vitpose/.venv/bin/python -B live/vitpose_server.py [--port 8782]        from the project folder; start it before the demo, stop it with Ctrl-C

GET /   -> {"ready": true, "model", "device", "load_seconds"}
POST /  {"items": [{"image": base64 png or jpg, "box": [x0, y0, x1, y1]}, ...]}
        -> {"model", "seconds", "items": [{"people": [{"xy": 17 x 2, "conf": 17, "score", "turn"}, ...], "seconds"}, ...]}
Each crop is tried upright and turned by 180 degrees. The answer the model is surer of comes first; the other is given only if it differs much.
xy are pixels of the crop sent. Joints are in COCO order. Weights come from vitpose/hf_cache; nothing is downloaded.
"""
import argparse
import base64
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.update(HF_HOME=str(HERE.parent / "vitpose" / "hf_cache"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
sys.dont_write_bytecode = True
START = time.perf_counter()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoProcessor, VitPoseForPoseEstimation  # noqa: E402

REPO, REVISION, NAME = "usyd-community/vitpose-plus-huge", "9f36d7aec1800d23e97f10c2e74393aee92aa53f", "ViTPose+ huge"
COCO = 0                    # the head trained on COCO
DIFFERENT = 0.10            # of the box: the second answer is given if a body joint moved by more than this
MOST_BYTES = 100_000_000
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class Pose:
    def __init__(self):
        path = snapshot_download(REPO, revision=REVISION, local_files_only=True, allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
        self.proc, self.lock = AutoProcessor.from_pretrained(path), threading.Lock()
        self.model = VitPoseForPoseEstimation.from_pretrained(path).to(DEVICE).eval()
        for _ in range(3):          # the first answers are slow
            self.look(np.zeros((256, 192, 3), np.uint8), [40, 40, 150, 220])
        self.load_seconds = round(time.perf_counter() - START, 1)

    def look(self, rgb, box):
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = box
        turned = [w - x1, h - y1, w - x0, h - y0]
        boxes = [[[a, b, c - a, d - b]] for a, b, c, d in (box, turned)]
        pictures = [rgb, np.ascontiguousarray(rgb[::-1, ::-1])]
        with self.lock, torch.no_grad():
            inp = self.proc(pictures, boxes=boxes, return_tensors="pt").to(DEVICE)
            out = self.model(**inp, dataset_index=torch.tensor([COCO] * 2, device=DEVICE))
            out.heatmaps = out.heatmaps.cpu()
        found = self.proc.post_process_pose_estimation(out, boxes=boxes)
        people = []
        for turn, (r,) in zip((0, 180), found):
            k = np.argsort(r["labels"].numpy())
            xy, conf = r["keypoints"].numpy()[k].astype(float), r["scores"].numpy()[k].astype(float)
            if len(k) != 17:
                raise ValueError("%d joints, not 17" % len(k))
            people.append(dict(xy=np.array([w - 1, h - 1]) - xy if turn else xy, conf=conf, score=float(conf[5:].mean()), turn=turn))
        people.sort(key=lambda p: -p["score"])
        far = np.linalg.norm(people[0]["xy"][5:] - people[1]["xy"][5:], axis=1).max() / max(x1 - x0, y1 - y0)
        return people if far > DIFFERENT else people[:1]


class Handler(BaseHTTPRequestHandler):
    pose = None

    def answer(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.answer(200, dict(ready=True, model=NAME, device=DEVICE, load_seconds=self.pose.load_seconds))

    def do_POST(self):
        t = time.perf_counter()
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MOST_BYTES:
                raise ValueError("empty or too large")
            out = []
            for item in json.loads(self.rfile.read(n))["items"]:
                t1 = time.perf_counter()
                im = cv2.imdecode(np.frombuffer(base64.b64decode(item["image"]), np.uint8), cv2.IMREAD_COLOR)
                if im is None:
                    raise ValueError("not a picture")
                people = self.pose.look(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), [float(v) for v in item["box"]])
                out.append(dict(people=[dict(p, xy=p["xy"].round(2).tolist(), conf=p["conf"].round(4).tolist()) for p in people], seconds=round(time.perf_counter() - t1, 4)))
        except Exception as error:  # noqa: BLE001
            return self.answer(400, dict(error=str(error)[:300]))
        self.answer(200, dict(model=NAME, seconds=round(time.perf_counter() - t, 4), items=out))

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8782)
    port = ap.parse_args().port
    server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)      # takes the port first: a second copy stops here, before loading
    Handler.pose = Pose()
    server.RequestHandlerClass = Handler
    print("%s ready on http://127.0.0.1:%d (%s), loaded in %.1f s, process %d" % (NAME, port, DEVICE, Handler.pose.load_seconds, os.getpid()), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
