"""Run the ViTPose++ huge whole-body head (133 points) on the 36 hand-marked pictures. Reads no hand mark.
    pipeline/workflow/.venv/bin/python pipeline/vitpose_wholebody/run.py            (from the project folder) -> predictions.json, work/sanity.jpg

Needs pipeline/vitpose_wholebody/weights/vitpose+_huge.pth (sources.md) and the port already in pipeline/vitpose/hf_cache.
Same player box and crops as pipeline/vitpose/run.py. Points are stored as pixel index in the 1920x1080 frame.
"""
import hashlib, json, os, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoProcessor, VitPoseConfig, VitPoseForPoseEstimation

PORT = next((ROOT / "vitpose/hf_cache/hub/models--usyd-community--vitpose-plus-huge/snapshots").iterdir())
CKPT = HERE / "weights/vitpose+_huge.pth"
SHA = "a714ae5f0b45f7a3f1a86624cf7382913454ee1d61a4ae5f06c40573d5b6a459"
EXPERT, HEAD, N = 5, "associate_keypoint_heads.4.", 133  # dataset index 5 = COCO-WholeBody
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

frames = json.loads((ROOT.parent / "handmarks/frames.json").read_text())["frames"]
turned = json.loads((ROOT / "vitpose/predictions.json").read_text())["turned"]


def convert(sd, dim, head):
    """Original key names -> transformers names (the rules of convert_vitpose_to_hf.py), with `head` as the one head."""
    rules = [("patch_embed.proj", "embeddings.patch_embeddings.projection"), ("pos_embed", "embeddings.position_embeddings"),
             ("blocks", "encoder.layer"), ("attn.proj", "attention.output.dense"), ("attn", "attention.self"),
             ("norm1", "layernorm_before"), ("norm2", "layernorm_after"), ("last_norm", "layernorm"), ("final_layer", "conv"),
             (r"deconv_layers\.0\.", "deconv1."), (r"deconv_layers\.3\.", "deconv2."),
             (r"deconv_layers\.1\.", "batchnorm1."), (r"deconv_layers\.4\.", "batchnorm2.")]
    out = {}
    for k, v in sd.items():
        if k.startswith(("keypoint_head.", "associate_keypoint_heads.")):
            if not k.startswith(head):
                continue
            k = "head." + k[len(head):]
        for a, b in rules:
            k = re.sub(a, b, k)
        if ".self.qkv." in k:
            for j, part in enumerate(("query", "key", "value")):
                out[k.replace("self.qkv", f"attention.{part}")] = v[j * dim:(j + 1) * dim]
        else:
            out[k] = v
    return out


def load():
    h = hashlib.sha256()
    with open(CKPT, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    assert h.hexdigest() == SHA, "checkpoint hash differs"
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)["state_dict"]
    cfg = VitPoseConfig.from_pretrained(PORT)
    dim = cfg.backbone_config.hidden_size
    # check 1: this file's backbone + 17-point head must equal the official usyd-community port, tensor for tensor
    coco = convert(sd, dim, "keypoint_head.")
    with safe_open(PORT / "model.safetensors", framework="pt") as port:
        keys = set(port.keys())
        check = dict(tensors=len(keys), missing=sorted(keys - set(coco)), extra=sorted(set(coco) - keys),
                     different=sorted(k for k in keys & set(coco) if not torch.equal(port.get_tensor(k), coco[k])))
    print("against the port:", {k: (v if isinstance(v, int) else v[:5]) for k, v in check.items()})
    assert not (check["missing"] or check["extra"] or check["different"])
    # check 2: load with the 133-point head, nothing left at random
    cfg.id2label = {i: str(i) for i in range(N)}
    cfg.label2id = {str(i): i for i in range(N)}
    cfg.edges = []
    assert cfg.num_labels == N
    model = VitPoseForPoseEstimation(cfg)
    res = model.load_state_dict(convert(sd, dim, HEAD), strict=False)
    load_info = dict(missing_keys=list(res.missing_keys), unexpected_keys=list(res.unexpected_keys), port_check=check)
    print("missing:", res.missing_keys, "unexpected:", res.unexpected_keys)
    assert not res.missing_keys and not res.unexpected_keys
    return model.to(DEVICE).eval(), load_info


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def infer(model, proc, rgb, box):
    x0, y0, x1, y1 = box
    boxes = [[[x0, y0, x1 - x0, y1 - y0]]]
    inp = proc(rgb, boxes=boxes, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model(**inp, dataset_index=torch.tensor([EXPERT], device=DEVICE))
    out.heatmaps = out.heatmaps.cpu()
    res = proc.post_process_pose_estimation(out, boxes=boxes)[0][0]
    order = np.argsort(res["labels"].numpy())
    xy, s = res["keypoints"].numpy()[order], res["scores"].numpy()[order]
    assert len(s) == N
    return xy.astype(float), s.astype(float)


def sanity(pics):
    """3 upright pictures (approach, contact -30 frames): body dots and feet, to see that the head is loaded rightly."""
    tiles = []
    for i in ("live_-030", "side_-030", "front_-030"):
        f = next(f for f in frames if f["id"] == i)
        im = cv2.imread(str(ROOT.parent / "handmarks/crops" / f"{i}.png"))
        xy = np.array(pics[i]["upright"]["xy"]) - f["crop"][:2]
        g = 600 / im.shape[0]
        im = cv2.resize(im, None, fx=g, fy=g, interpolation=cv2.INTER_CUBIC)
        for j in range(23):
            col = (0, 255, 255) if j < 17 else ((255, 255, 0) if j < 20 else (255, 0, 255))  # body, left foot, right foot
            cv2.circle(im, tuple(np.round((xy[j] + .5) * g).astype(int)), 3, col, -1, cv2.LINE_AA)
        tiles.append(im)
    (HERE / "work").mkdir(exist_ok=True)
    cv2.imwrite(str(HERE / "work/sanity.jpg"), np.hstack(tiles))


def main():
    model, load_info = load()
    proc = AutoProcessor.from_pretrained(PORT)
    images = {}
    for f in frames:
        im = cv2.imread(str(ROOT.parent / "handmarks/crops" / f"{f['id']}.png"))
        cx, cy = f["crop"][:2]
        images[f["id"]] = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB), [f["box"][0] - cx, f["box"][1] - cy, f["box"][2] - cx, f["box"][3] - cy],
                           np.array([cx, cy], float))
    for _ in range(5):
        infer(model, proc, *images[frames[0]["id"]][:2])
    secs, pics = [], {}
    for f in frames:
        rgb, box, corner = images[f["id"]]
        sync(); t = time.perf_counter()
        xy, s = infer(model, proc, rgb, box)
        sync(); secs.append(time.perf_counter() - t)
        pics[f["id"]] = dict(upright=dict(xy=(xy + corner).round(2).tolist(), conf=s.round(4).tolist()))
        if f["id"] in turned:
            H, W = rgb.shape[:2]
            xy, s = infer(model, proc, np.ascontiguousarray(rgb[::-1, ::-1]), [W - box[2], H - box[3], W - box[0], H - box[1]])
            pics[f["id"]]["rotated180"] = dict(xy=(np.array([W - 1, H - 1]) - xy + corner).round(2).tolist(), conf=s.round(4).tolist())
    out = dict(device=DEVICE, torch=torch.__version__, coordinates="pixel index in the 1920x1080 frame", box="handmarks/frames.json box",
               point_order="COCO-WholeBody 133: 0-16 body, 17-19 left big toe/small toe/heel, 20-22 right, 23-90 face, 91-132 hands",
               turned=turned, load=load_info, seconds_per_picture_median=round(float(np.median(secs)), 4),
               seconds_per_picture_p90=round(float(np.percentile(secs, 90)), 4), pictures=pics)
    (HERE / "predictions.json").write_text(json.dumps(out))
    print("median s/picture", out["seconds_per_picture_median"], "p90", out["seconds_per_picture_p90"], "on", DEVICE)
    sanity(pics)


main()
