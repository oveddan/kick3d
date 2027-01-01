"""Run ViTPose+ base and huge on the 36 hand-marked pictures. Reads no hand mark. Writes predictions.json.
    pipeline/workflow/.venv/bin/python pipeline/vitpose/run.py            (from the project folder; first run downloads the weights)

Box: the stored player box of handmarks/frames.json (his outline joined with the crop box), not taken from the marks.
Image: the lossless 256 px (or larger) crop of handmarks/crops. Points are stored as pixel index in the 1920x1080 frame.
"""
import json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ["HF_HOME"] = str(HERE / "hf_cache")
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, VitPoseForPoseEstimation

MODELS = {
    "base": ("usyd-community/vitpose-plus-base", "92be54d7a29e42fad47b6e2ca01dd9e685a61e0d"),
    "huge": ("usyd-community/vitpose-plus-huge", "9f36d7aec1800d23e97f10c2e74393aee92aa53f"),
}
FILES = ["config.json", "preprocessor_config.json", "model.safetensors"]
COCO = 0  # ViTPose+ expert / dataset index of the COCO head
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

frames = json.loads((ROOT.parent / "handmarks/frames.json").read_text())["frames"]
body = json.loads((ROOT.parent / "handmarks/score/predictions.json").read_text())["pictures"]


def lean(i):
    """Degrees of the hips-to-head line from straight up, by the fitted 3D body (not by the marks). Over 90 = head below hips."""
    b = body[i]["body"]
    hip = np.add(b["left_hip"], b["right_hip"]) / 2
    return float(abs(np.degrees(np.arctan2(b["head"][0] - hip[0], hip[1] - b["head"][1]))))


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def infer(model, proc, rgb, box):
    x0, y0, x1, y1 = box
    boxes = [[[x0, y0, x1 - x0, y1 - y0]]]  # COCO x, y, w, h
    inp = proc(rgb, boxes=boxes, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model(**inp, dataset_index=torch.tensor([COCO], device=DEVICE))
    out.heatmaps = out.heatmaps.cpu()
    res = proc.post_process_pose_estimation(out, boxes=boxes)[0][0]
    order = np.argsort(res["labels"].numpy())
    xy, s = res["keypoints"].numpy()[order], res["scores"].numpy()[order]
    assert len(s) == 17
    return xy.astype(float), s.astype(float)


def main():
    images = {}
    for f in frames:
        im = cv2.imread(str(ROOT.parent / "handmarks/crops" / f"{f['id']}.png"))
        cx, cy = f["crop"][:2]
        box = [f["box"][0] - cx, f["box"][1] - cy, f["box"][2] - cx, f["box"][3] - cy]
        # the processor widens the box to 3:4 and pads it by 1.25; note how much of that the crop does not hold
        w, h = box[2] - box[0], box[3] - box[1]
        W, H = max(w, h * 0.75) * 1.25, max(h, w / 0.75) * 1.25
        mx, my = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        out_px = max(0, W / 2 - mx, H / 2 - my, mx + W / 2 - im.shape[1], my + H / 2 - im.shape[0])
        images[f["id"]] = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB), box, np.array([cx, cy], float), round(float(out_px), 1))

    out = dict(device=DEVICE, torch=torch.__version__, coordinates="pixel index in the 1920x1080 frame",
               box="handmarks/frames.json box", upside_down=[f["id"] for f in frames if lean(f["id"]) > 90],
               turned=[f["id"] for f in frames if lean(f["id"]) >= 45],
               padded_box_outside_crop_px={i: v[3] for i, v in images.items() if v[3] > 0}, models={})
    for size, (repo, rev) in MODELS.items():
        path = Path(snapshot_download(repo, revision=rev, allow_patterns=FILES, token=False))
        proc = AutoProcessor.from_pretrained(path)
        model = VitPoseForPoseEstimation.from_pretrained(path).to(DEVICE).eval()
        rgb, box, _, _ = images[frames[0]["id"]]
        for _ in range(5):
            infer(model, proc, rgb, box)
        secs, pics = [], {}
        for f in frames:
            rgb, box, corner, _ = images[f["id"]]
            sync(); t = time.perf_counter()
            xy, s = infer(model, proc, rgb, box)
            sync(); secs.append(time.perf_counter() - t)
            pics[f["id"]] = dict(upright=dict(xy=(xy + corner).round(2).tolist(), conf=s.round(4).tolist()))
            if f["id"] in out["turned"]:
                H, W = rgb.shape[:2]
                turned_box = [W - box[2], H - box[3], W - box[0], H - box[1]]
                xy, s = infer(model, proc, np.ascontiguousarray(rgb[::-1, ::-1]), turned_box)
                back = np.array([W - 1, H - 1]) - xy
                pics[f["id"]]["rotated180"] = dict(xy=(back + corner).round(2).tolist(), conf=s.round(4).tolist())
        out["models"][size] = dict(
            repo=repo, revision=rev, files={n: (path / n).stat().st_size for n in FILES},
            seconds_per_picture_median=round(float(np.median(secs)), 4), seconds_per_picture_p90=round(float(np.percentile(secs, 90)), 4),
            pictures=pics)
        print(size, "median s/picture", out["models"][size]["seconds_per_picture_median"], "on", DEVICE, flush=True)
        del model
    (HERE / "predictions.json").write_text(json.dumps(out))
    print("upside down:", out["upside_down"], "tipped 45 or more:", len(out["turned"]))
    print("box padding outside crop:", out["padded_box_outside_crop_px"])


main()
