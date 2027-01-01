"""ViTPose+ huge as a small service on this machine, for step 5. It is a program of its own, loaded once, and the pipeline asks it over http.

    pipeline/workflow/.venv/bin/python -B pipeline/live/vitpose_server.py [--port 8782] [--host 127.0.0.1]        from the project folder; start it before the demo, stop it with Ctrl-C

GET /   -> {"ready": true, "model", "device", "load_seconds", "toes": true if it can also find toes}
POST /  {"items": [{"image": base64 png or jpg, "box": [x0, y0, x1, y1]}, ...]}
        -> {"model", "seconds", "items": [{"people": [{"xy": 17 x 2, "conf": 17, "score", "turn"}, ...], "seconds"}, ...]}
POST /toes  {"items": [{"image", "box", "turn": 0 or 180, or left out}, ...]}
        -> {"model", "seconds", "items": [{"toes": [left, right], "toe_conf": 2, "ankles": [left, right], "turn"}, ...]}
Each crop is tried upright and turned by 180 degrees. The answer the model is surer of comes first; the other is given only if it differs much.
Toes are the big toe of the whole-body head (133 points) of ViTPose++ huge, run in batches on the same backbone. Left and right are that head's own
names; its ankles are given so that the caller can tell which ankle each toe belongs to. With "turn" the crop is looked at that way only; without
it both ways are tried and the surer one is given. No whole-body weights (pipeline/vitpose_wholebody/sources.md): the rest still works, "toes" is false.
xy are pixels of the crop sent. Joints are in COCO order. Weights come from pipeline/vitpose/hf_cache; nothing is downloaded.
"""
import argparse
import base64
import hashlib
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
os.environ.update(HF_HOME=str(HERE.parent / "vitpose" / "hf_cache"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
sys.dont_write_bytecode = True
START = time.perf_counter()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoProcessor, VitPoseConfig, VitPoseForPoseEstimation  # noqa: E402

REPO, REVISION, NAME = "usyd-community/vitpose-plus-huge", "9f36d7aec1800d23e97f10c2e74393aee92aa53f", "ViTPose+ huge"
COCO = 0                    # the head trained on COCO
TOES = HERE.parent / "vitpose_wholebody" / "weights" / "vitpose+_huge.pth"
TOES_SHA = "a714ae5f0b45f7a3f1a86624cf7382913454ee1d61a4ae5f06c40573d5b6a459"
TOES_NAME = "ViTPose++ huge, whole body"
WHOLE_BODY, WHOLE_BODY_HEAD, POINTS = 5, "associate_keypoint_heads.4.", 133         # as in pipeline/vitpose_wholebody/run.py
WANTED = [*range(17), 17, 20]       # of the 133: the body (it says how sure the model is), left and right big toe
HEAD_NAMES = {"deconv_layers.0.": "deconv1.", "deconv_layers.1.": "batchnorm1.", "deconv_layers.3.": "deconv2.", "deconv_layers.4.": "batchnorm2.", "final_layer.": "conv."}
BATCH = 16                  # crops at once
DIFFERENT = 0.10            # of the box: the second answer is given if a body joint moved by more than this
MOST_BYTES = 100_000_000
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class Pose:
    def __init__(self):
        path = snapshot_download(REPO, revision=REVISION, local_files_only=True, allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
        self.proc, self.lock = AutoProcessor.from_pretrained(path), threading.Lock()
        self.model = VitPoseForPoseEstimation.from_pretrained(path).to(DEVICE).eval()
        for _ in range(3):          # the first answers are slow
            self.look(np.zeros((256, 192, 3), np.uint8), [40, 40, 150, 220])
        self.toe_head, self.no_toes = None, None
        try:
            self.toe_head = self.load_toes(path)
            for _ in range(2):
                self.toes([(np.zeros((256, 192, 3), np.uint8), [40, 40, 150, 220], 0)] * BATCH)
        except Exception as error:  # noqa: BLE001
            self.toe_head, self.no_toes = None, "no toes: %s" % str(error)[:200]
        self.load_seconds = round(time.perf_counter() - START, 1)

    def load_toes(self, path):
        """The whole-body head alone. The backbone in that file equals the one already loaded, tensor for tensor (pipeline/vitpose_wholebody/sources.md)."""
        h = hashlib.sha256()
        with open(TOES, "rb") as f:
            while block := f.read(1 << 24):
                h.update(block)
        if h.hexdigest() != TOES_SHA:
            raise ValueError("the whole-body weights are not the file that was checked")
        weights = {}
        for k, v in torch.load(TOES, map_location="cpu", weights_only=True, mmap=True)["state_dict"].items():
            if k.startswith(WHOLE_BODY_HEAD):
                k = k[len(WHOLE_BODY_HEAD):]
                old = next(a for a in HEAD_NAMES if k.startswith(a))
                weights[HEAD_NAMES[old] + k[len(old):]] = v
        cfg = VitPoseConfig.from_pretrained(path)
        cfg.id2label, cfg.label2id = {i: str(i) for i in range(POINTS)}, {str(i): i for i in range(POINTS)}
        head = type(self.model.head)(cfg)
        head.load_state_dict(weights, strict=True)
        return head.to(DEVICE).eval()

    def toes(self, items):
        """items: [(rgb, box, turn: 0, 180 or None for the surer)] -> [{"toes", "toe_conf", "ankles", "turn"}]"""
        looks = [(n, t) for n, (_, _, turn) in enumerate(items) for t in ((0, 180) if turn is None else (turn,))]
        best = {}
        for a in range(0, len(looks), BATCH):
            some, pictures, boxes = looks[a:a + BATCH], [], []
            for n, turn in some:
                rgb, (x0, y0, x1, y1), _ = items[n]
                h, w = rgb.shape[:2]
                pictures.append(np.ascontiguousarray(rgb[::-1, ::-1]) if turn else rgb)
                boxes.append([[w - x1, h - y1, x1 - x0, y1 - y0] if turn else [x0, y0, x1 - x0, y1 - y0]])
            inp = self.proc(pictures, boxes=boxes, return_tensors="pt")
            with self.lock, torch.no_grad():
                out = self.model.backbone.forward_with_filtered_kwargs(inp["pixel_values"].to(DEVICE), dataset_index=torch.tensor([WHOLE_BODY] * len(some), device=DEVICE))
                size = [self.model.config.backbone_config.image_size[k] // self.model.config.backbone_config.patch_size[k] for k in (0, 1)]
                last = out.feature_maps[-1]
                maps = self.toe_head(last.permute(0, 2, 1).reshape(len(some), -1, *size).contiguous())[:, WANTED].cpu()
            found = self.proc.post_process_pose_estimation(SimpleNamespace(heatmaps=maps), boxes=boxes)
            for (n, turn), (r,) in zip(some, found):
                k = np.argsort(r["labels"].numpy())
                xy, conf = r["keypoints"].numpy()[k].astype(float), r["scores"].numpy()[k].astype(float)
                if len(k) != len(WANTED):
                    raise ValueError("%d points, not %d" % (len(k), len(WANTED)))
                if turn:
                    xy = np.array(items[n][0].shape[1::-1]) - 1 - xy
                sure = conf[:17].mean()
                if n not in best or sure > best[n][0]:
                    best[n] = sure, dict(toes=xy[17:].round(2).tolist(), toe_conf=conf[17:].round(4).tolist(), ankles=xy[15:17].round(2).tolist(), turn=turn)
        return [best[n][1] for n in range(len(items))]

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


def picture(item):
    im = cv2.imdecode(np.frombuffer(base64.b64decode(item["image"]), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("not a picture")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


THIS_MACHINE = frozenset(("127.0.0.1", "localhost"))


class Handler(BaseHTTPRequestHandler):
    pose = None

    allowed_hosts = THIS_MACHINE

    def answer(self, code, data):
        body = json.dumps(data).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            pass        # the asker did not wait, such as a health check while the model loads

    def is_refused(self, needs_json):
        """Answers 403 to what a web page could send: it always tells its Origin, cannot claim to send JSON without asking first, and one that
        points a name of its own at this machine sends that name as Host."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
        why = None
        if self.headers.get("Origin") is not None:
            why = "requests from web pages are refused"
        elif host not in self.allowed_hosts:
            why = "wrong Host header"
        elif needs_json and self.headers.get_content_type() != "application/json":
            why = "Content-Type: application/json is required"
        if why:
            self.close_connection = True
            self.answer(403, dict(error=why))
        return why is not None

    def do_GET(self):
        if self.is_refused(needs_json=False):
            return
        self.answer(200, dict(ready=True, model=NAME, device=DEVICE, load_seconds=self.pose.load_seconds, toes=self.pose.toe_head is not None, note=self.pose.no_toes))

    def do_POST(self):
        if self.is_refused(needs_json=True):
            return
        t = time.perf_counter()
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MOST_BYTES:
                raise ValueError("empty or too large")
            out, items = [], json.loads(self.rfile.read(n))["items"]
            if self.path == "/toes":
                if self.pose.toe_head is None:
                    raise ValueError(self.pose.no_toes)
                if any(item.get("turn") not in (None, 0, 180) for item in items):
                    raise ValueError("turn is 0 or 180")
                out = self.pose.toes([(picture(item), [float(v) for v in item["box"]], item.get("turn")) for item in items])
                return self.answer(200, dict(model=TOES_NAME, seconds=round(time.perf_counter() - t, 4), items=out))
            for item in items:
                t1 = time.perf_counter()
                people = self.pose.look(picture(item), [float(v) for v in item["box"]])
                out.append(dict(people=[dict(p, xy=p["xy"].round(2).tolist(), conf=p["conf"].round(4).tolist()) for p in people], seconds=round(time.perf_counter() - t1, 4)))
        except Exception as error:  # noqa: BLE001
            return self.answer(400, dict(error=str(error)[:300]))
        self.answer(200, dict(model=NAME, seconds=round(time.perf_counter() - t, 4), items=out))

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8782)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 in a container, so that its port can be published")
    ap.add_argument("--allow-host", action="append", default=[], help="a name by which others ask it, such as its container's; may be given more than once")
    arguments = ap.parse_args()
    port, host = arguments.port, arguments.host
    Handler.allowed_hosts = THIS_MACHINE | {name.lower() for name in arguments.allow_host}
    if host not in THIS_MACHINE:
        print("WARNING: with --host %s, programs on other machines may reach this service. It has no password." % host, flush=True)
    server = ThreadingHTTPServer((host, port), BaseHTTPRequestHandler)      # takes the port first: a second copy stops here, before loading
    Handler.pose = Pose()
    server.RequestHandlerClass = Handler
    print("%s ready on http://%s:%d (%s), loaded in %.1f s, process %d" % (NAME, host, port, DEVICE, Handler.pose.load_seconds, os.getpid()), flush=True)
    print(Handler.pose.no_toes or "toes: %s" % TOES_NAME, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
