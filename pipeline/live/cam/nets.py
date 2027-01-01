"""PnLCalib's two networks (multi-view weights), loaded once in one process. Same reading as pipeline/autocam/learned.py."""
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "autocam" / "downloads"
_nets = []


def load():
    if _nets:
        return True
    import torch
    import yaml
    sys.path.append(str(D / "pnlcalib_code"))
    from model.cls_hrnet import get_cls_net
    from model.cls_hrnet_l import get_cls_net as get_l
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    for make, cfg, w in ((get_cls_net, "hrnetv2_w48.yaml", "MV_kp"), (get_l, "hrnetv2_w48_l.yaml", "MV_lines")):
        m = make(yaml.safe_load(open(D / "pnlcalib_code/config" / cfg)))
        m.load_state_dict(torch.load(D / "pnlcalib_weights" / w, map_location="cpu", weights_only=True))
        _nets.append(m.to(dev).eval())
    import numpy as np
    look(np.zeros((1080, 1920, 3), np.uint8))       # the first call is slow: do it before a picture arrives
    return True


def look(im):
    """1920x1080 BGR -> {"kp": {id: [x, y, p]}, "lines": {id: [x1, y1, p1, x2, y2, p2]}}"""
    load()
    import cv2
    import torch
    from utils.utils_heatmap import get_keypoints_from_heatmap_batch_maxpool as kpf, get_keypoints_from_heatmap_batch_maxpool_l as lf
    a, b = _nets
    small = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (960, 540), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(small).permute(2, 0, 1).float()[None].to(next(a.parameters()).device) / 255
    with torch.no_grad():
        K, L = kpf(a(x)[:, :-1])[0].cpu().numpy(), lf(b(x)[:, :-1])[0].cpu().numpy()
    return dict(kp={i + 1: [float(v) for v in (K[i, 0, 0] * 2, K[i, 0, 1] * 2, K[i, 0, 2])] for i in range(len(K)) if K[i, 0, 2] > .02},
                lines={i + 1: [float(v) for v in (L[i, 0, 0] * 2, L[i, 0, 1] * 2, L[i, 0, 2], L[i, 1, 0] * 2, L[i, 1, 1] * 2, L[i, 1, 2])]
                       for i in range(len(L)) if L[i, 1, 2] > .05})
