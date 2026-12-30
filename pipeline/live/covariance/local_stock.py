"""STOCK RF-DETR keypoints on this laptop, with covariance, in the shape of the hosted answer. Offline; port 8791, this machine only.

    training/pose_finetunes/local/.venv/bin/python -B pipeline/live/covariance/local_stock.py          (Ctrl-C stops it)
    POST /?confidence=0.10  body: a JPEG or PNG   ->  {"predictions": [{x, y, width, height, confidence, keypoints: [{class, x, y, confidence, cov_raw}]}], "size": [w, h]}

`cov_raw` is what the package returns, untouched. What it must be multiplied by is settled in units.py."""
import http.server
import json
import os
import sys
import threading
import urllib.parse

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="1")
sys.dont_write_bytecode = True
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from rfdetr import RFDETRKeypointPreview  # noqa: E402

NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
         "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
model, lock = RFDETRKeypointPreview(), threading.Lock()


def answer(data, score):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
    with lock:
        d = model.predict(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), threshold=score, include_source_image=False)
    out = []
    for i in range(len(d.xy)):
        b = [float(v) for v in d.data["xyxy"][i]]
        k = [{"class": n, "x": float(q[0]), "y": float(q[1]), "confidence": float(c), "cov_raw": np.asarray(s, float).tolist()}
             for n, q, c, s in zip(NAMES, d.xy[i], d.keypoint_confidence[i], d.data["covariance"][i])]
        out.append(dict(x=(b[0] + b[2]) / 2, y=(b[1] + b[3]) / 2, width=b[2] - b[0], height=b[3] - b[1], confidence=float(d.detection_confidence[i]), keypoints=k))
    return dict(predictions=out, size=[im.shape[1], im.shape[0]])


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        r = json.dumps(answer(self.rfile.read(int(self.headers["Content-Length"])), float(q.get("confidence", ["0.10"])[0]))).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(r)))
        self.end_headers()
        self.wfile.write(r)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    answer(cv2.imencode(".png", np.zeros((64, 64, 3), np.uint8))[1].tobytes(), 0.5)
    print("ready", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", 8791), Handler).serve_forever()
