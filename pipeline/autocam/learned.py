"""Run the open PnLCalib networks (keypoints + line ends) on the test frames. Weights are read as plain tensors only (weights_only=True).
    uv run --no-project --python 3.12 --with torch --with numpy --with pyyaml --with opencv-python-headless --with scipy python pipeline/autocam/learned.py
Writes pipeline/autocam/work/learned.json: {weights: {clip_frame: {kp: {id: [x, y, p]}, lines: {id: [x1, y1, p1, x2, y2, p2]}}}} in 1920x1080 pixels, no threshold."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, torch, yaml
HERE = Path(__file__).resolve().parent; D = HERE / "downloads"; sys.path.append(str(D / "pnlcalib_code"))
from model.cls_hrnet import get_cls_net            # noqa: E402
from model.cls_hrnet_l import get_cls_net as get_l  # noqa: E402
from utils.utils_heatmap import get_keypoints_from_heatmap_batch_maxpool as kpf, get_keypoints_from_heatmap_batch_maxpool_l as lf  # noqa: E402
dev = "mps" if torch.backends.mps.is_available() else "cpu"
def net(make, cfg, w):
    m = make(yaml.safe_load(open(D / "pnlcalib_code/config" / cfg))); m.load_state_dict(torch.load(D / "pnlcalib_weights" / w, map_location="cpu", weights_only=True)); return m.to(dev).eval()
out = {}
for W in ("SV", "MV"):
    a, b = net(get_cls_net, "hrnetv2_w48.yaml", W + "_kp"), net(get_l, "hrnetv2_w48_l.yaml", W + "_lines"); out[W] = {}; t0 = time.time()
    todo = json.loads((HERE / "work/frames.json").read_text())
    for e in todo:
        k = f"{e['clip']}_{e['frame']}"; im = cv2.cvtColor(cv2.imread(str(HERE / f"work/frames/{k}.png")), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)).permute(2, 0, 1).float()[None].to(dev) / 255
        with torch.no_grad(): K, L = kpf(a(x)[:, :-1])[0].numpy(), lf(b(x)[:, :-1])[0].numpy()
        out[W][k] = dict(kp={i + 1: [float(v) for v in (K[i, 0, 0] * 2, K[i, 0, 1] * 2, K[i, 0, 2])] for i in range(len(K)) if K[i, 0, 2] > .02},
                         lines={i + 1: [float(v) for v in (L[i, 0, 0] * 2, L[i, 0, 1] * 2, L[i, 0, 2], L[i, 1, 0] * 2, L[i, 1, 1] * 2, L[i, 1, 2])] for i in range(len(L)) if L[i, 1, 2] > .05})
    print(W, round((time.time() - t0) / len(todo), 2), "s per frame", dev)
(HERE / "work/learned.json").write_text(json.dumps(out))
