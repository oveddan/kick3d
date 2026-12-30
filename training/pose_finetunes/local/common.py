"""Shared by e0_start.py, train.py and report.py: where things are, how a local model is asked, and measure B (no hand marks here).

The model is asked the way the package's own validation does: stretch to 576 x 576, normalise, decode in pixels of the picture.
"""
import json, os, shutil, sys
from pathlib import Path
sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="1")      # never download weights
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; W = HERE / "work"; V1 = ROOT / "training/pose_finetunes/v1"; V2 = ROOT / "training/pose_finetunes/v2"
CKPT = Path.home() / ".cache/roboflow/models/rf-detr-keypoint-preview-xlarge.pth"
import numpy as np, torch                                    # noqa: E402
import torchvision.transforms.v2.functional as TF            # noqa: E402
from PIL import Image                                        # noqa: E402
COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
        "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
V2N = COCO + ["neck", "left_toe", "right_toe"]
V1N = ["head", "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee",
       "left_ankle", "right_ankle", "left_toe", "right_toe"]
DEVICE = os.environ.get("KPL_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
load = lambda p: json.loads(Path(p).read_text())


def dump(p, d):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d, indent=1))


def dataset(name, src=None, keep=None):
    """A copy of a dataset under work/ (the package gets our copy, never the original). keep: training pictures to keep, used for every split."""
    src = src or V2 / "work/data"; out = W / "data" / name
    if not out.exists():
        for s in ("train", "valid", "test"):
            f = src / ("train" if keep else s); d = load(f / "_annotations.coco.json"); (out / s).mkdir(parents=True)
            ims = [i for i in d["images"] if not keep or i["file_name"] in keep]; ids = {i["id"] for i in ims}
            for i in ims: shutil.copy(f / i["file_name"], out / s)
            dump(out / s / "_annotations.coco.json", dict(d, images=ims, annotations=[a for a in d["annotations"] if a["image_id"] in ids]))
    return out


def pictures(folder, names=V1N):
    """-> [{path, box, H, k: {joint: xy}}] from a COCO file. The front pictures are labelled with v1's 16 names, the training ones with v2's 20."""
    d = load(Path(folder) / "_annotations.coco.json"); an = {a["image_id"]: a for a in d["annotations"]}; out = []
    for i in d["images"]:
        a = an[i["id"]]; x, y, w, h = a["bbox"]; q = np.array(a["keypoints"], float).reshape(-1, 3)
        out.append(dict(path=Path(folder) / i["file_name"], box=[x, y, x + w, y + h], H=i["player_height_px"], k={n: v[:2] for n, v in zip(names, q) if v[2]}))
    return out


def front(): return pictures(V1 / "work/data/front")


@torch.no_grad()
def ask(net, post, images, names, device=None):
    """-> one answer per picture in the hosted service's format (so training/pose_finetunes/v2/evaluate.py can score it unchanged)."""
    device = device or next(net.parameters()).device; was = net.training; net.eval(); out = []
    for im in images:
        im = im.convert("RGB"); x = TF.to_dtype(TF.to_image(TF.resize(im, [576, 576], antialias=True)), torch.float32, scale=True)
        x = TF.normalize(x, [.485, .456, .406], [.229, .224, .225])[None].to(device)
        r = {k: v.float().cpu().numpy() for k, v in post(net(x), torch.tensor([[im.height, im.width]], device=device))[0].items()}; P = []
        slots = [i for i, n in enumerate(post.num_keypoints_per_class) if n]
        for s, l, b, k in zip(r["scores"], r["labels"], r["boxes"], r["keypoints"]):
            if s < .05 or int(l) not in slots: continue
            P.append(dict(x=float(b[0] + b[2]) / 2, y=float(b[1] + b[3]) / 2, width=float(b[2] - b[0]), height=float(b[3] - b[1]), confidence=float(s),
                          keypoints=[{"class": n, "x": float(q[0]), "y": float(q[1]), "confidence": float(q[2])} for n, q in zip(names, k)]))
        out.append(dict(predictions=P))
    net.train(was); return out


def iou(a, b):
    i = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def pick(ans, bx):
    """v1's scoring rule: the highest score among detections whose own box has IoU >= 0.3 with his box."""
    c = [p for p in ans["predictions"] if p["keypoints"] and iou([p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2], bx) >= .3]
    p = max(c, key=lambda p: p["confidence"], default=None)
    return p and (p["confidence"], {q["class"]: np.array([q["x"], q["y"]]) for q in p["keypoints"]})


def score(answers, pics):
    """Median error in % of his height, reach (his wrists and ankles from the hips, model over label) and sideways slope, against our labels."""
    E, R, SX, SY, found, conf = {}, {"wrist": [], "ankle": []}, [], [], 0, []
    for a, p in zip(answers, pics):
        g = pick(a, p["box"])
        if g is None: continue
        found += 1; conf.append(g[0]); m = g[1]; k = p["k"]
        for n in k:
            if n in m and n not in ("head", "nose") and n.split("_")[-1] not in ("eye", "ear"): E.setdefault(n.split("_")[-1], []).append(np.linalg.norm(m[n] - k[n]) / p["H"] * 100)
        if "left_hip" in k and "right_hip" in k and "left_hip" in m:
            h, hm = (k["left_hip"] + k["right_hip"]) / 2, (m["left_hip"] + m["right_hip"]) / 2
            for n in k:
                e = n.split("_")[-1]
                if e in R and n in m: R[e].append(np.linalg.norm(m[n] - hm) / np.linalg.norm(k[n] - h))
                if e in ("shoulder", "elbow", "wrist", "knee", "ankle") and n in m: SX.append((k[n][0] - h[0], m[n][0] - hm[0])); SY.append((k[n][1] - h[1], m[n][1] - hm[1]))
    body = [e for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for e in E.get(j, [])]; md = lambda v, r=1: round(float(np.median(v)), r) if len(v) else None
    slope = lambda v: round(float(np.sum(np.prod(v, 1)) / np.sum(np.array(v)[:, 0] ** 2)), 2) if len(v) else None
    return dict(pictures=len(pics), found=found, confidence=md(conf, 2), n=len(body), error=md(body), ankle_n=len(E.get("ankle", [])), ankle=md(E.get("ankle", [])), wrist=md(E.get("wrist", [])),
                toe=md(E.get("toe", [])), toe_n=len(E.get("toe", [])), reach_n=len(R["wrist"]) + len(R["ankle"]), reach=md(R["wrist"] + R["ankle"], 2), slope_x=slope(SX), slope_y=slope(SY))


def images(pics): return [Image.open(p["path"]) for p in pics]
