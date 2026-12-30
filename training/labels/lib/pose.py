"""ViTPose+ huge on one player box, in up to four turns of the picture. Used by select.py (to follow the kicker) and propose.py."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ["HF_HOME"] = str(ROOT / "pipeline/vitpose/hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
REPO, REV = "usyd-community/vitpose-plus-huge", "9f36d7aec1800d23e97f10c2e74393aee92aa53f"


class Pose:
    points, expert = 17, 0

    def __init__(self):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        self.torch, self.device = torch, "mps" if torch.backends.mps.is_available() else "cpu"
        path = snapshot_download(REPO, revision=REV, local_files_only=True, allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = VitPoseForPoseEstimation.from_pretrained(path).to(self.device).eval()

    def __call__(self, rgb, box, turns=(0,)):
        """{turn: (17 x 2 points, 17 confidences)} in the pixels of `rgb`. turn = quarter turns clockwise given to the model."""
        h, w = rgb.shape[:2]
        # work on a cut-out, so that a whole video frame need not be handled
        m = 0.8 * max(box[2] - box[0], box[3] - box[1]) + 8
        x0, y0 = int(max(0, box[0] - m)), int(max(0, box[1] - m))
        x1, y1 = int(min(w, box[2] + m)), int(min(h, box[3] + m))
        im, b = rgb[y0:y1, x0:x1], np.array(box, float) - [x0, y0, x0, y0]
        small = 384 / max(b[2] - b[0], b[3] - b[1])            # the model sees 256 x 192: shrink big players first, it is quicker
        if small < 1:
            im = cv2.resize(im, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
            b = b * small
        else:
            small = 1.0
        H, W = im.shape[:2]
        pics, boxes = [], []
        for t in turns:
            pics.append(np.ascontiguousarray(np.rot90(im, -t)))
            c = np.array([[b[0], b[1]], [b[2], b[3]]])
            c = {0: c, 1: np.stack([H - 1 - c[:, 1], c[:, 0]], 1), 2: [W - 1, H - 1] - c, 3: np.stack([c[:, 1], W - 1 - c[:, 0]], 1)}[t]
            lo, hi = c.min(0), c.max(0)
            boxes.append([[float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])]])
        inp = self.proc(pics, boxes=boxes, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inp, dataset_index=self.torch.full((len(pics),), self.expert, dtype=self.torch.long, device=self.device))
        out.heatmaps = out.heatmaps.cpu()
        got = {}
        for t, r in zip(turns, self.proc.post_process_pose_estimation(out, boxes=boxes)):
            order = np.argsort(r[0]["labels"].numpy())
            k, s = r[0]["keypoints"].numpy()[order].astype(float), r[0]["scores"].numpy()[order].astype(float)
            assert len(s) == self.points
            k = {0: k, 1: np.stack([k[:, 1], H - 1 - k[:, 0]], 1), 2: [W - 1, H - 1] - k, 3: np.stack([W - 1 - k[:, 1], k[:, 0]], 1)}[t]
            got[t] = ((k + 0.5) / small - 0.5 + [x0, y0], s)
        return got


class WholeBody(Pose):
    """The 133-point head: 0-16 body, then big toe, small toe, heel of the left foot (17-19) and of the right (20-22). Loaded by pipeline/vitpose_wholebody/run.py
    (with its hash check); that file runs itself when imported, so its last line is left out."""
    points, expert = 133, 5

    def __init__(self):
        import torch
        f = ROOT / "pipeline/vitpose_wholebody/run.py"
        source, last, _ = f.read_text().rpartition("\nmain()")
        assert last
        g = {"__file__": str(f), "__name__": "vitpose_wholebody_run"}
        exec(compile(source, str(f), "exec"), g)
        self.torch, self.device, self.proc = torch, g["DEVICE"], g["AutoProcessor"].from_pretrained(g["PORT"])
        self.model, _ = g["load"]()


def ask_feet(whole, rgb, box, turn=0):
    """-> turn, 23 points, 23 confidences: upright, upside down and the turn found for the body; the surest over the 17 body points wins"""
    got = whole(rgb, box, sorted({0, 2, turn}))
    t = max(got, key=lambda t: got[t][1][:17].mean())
    return t, got[t][0][:23], got[t][1][:23]


def lean(xy):
    """degrees of the hips-to-shoulders line from straight up; over 90 = head below hips"""
    d = (xy[5] + xy[6]) / 2 - (xy[11] + xy[12]) / 2
    return float(np.degrees(np.arctan2(d[0], -d[1])))


def ask(pose, rgb, box, always=False):
    """-> turn, points, confidences: the upright answer, unless he leans or it is unsure and a turned picture gives a surer one"""
    got = pose(rgb, box)
    xy, s = got[0]
    if always or s.mean() < 0.7 or abs(lean(xy)) > 40:
        got.update(pose(rgb, box, (1, 2, 3)))
    t = max(got, key=lambda t: got[t][1].mean() + 0.02 * (t == 0))
    return t, *got[t]
