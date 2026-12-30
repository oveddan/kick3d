"""How fast models OF THE SAME FAMILY run on this laptop's GPU. Not our models: their weights were refused.

    training/pose_finetunes/local/.venv/bin/python -B experiments/local_vs_hosted/standin_models.py RESULT.json

- pose: the stock RF-DETR keypoint model (preview, xlarge), whose weights are on this laptop
- detector: RF-DETR small with random weights. Its answers mean nothing, its speed does
Both run in PyTorch on `mps`. Our pose model is a two-stage one that the engine runs with ONNX, so
its speed here can differ either way.
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import rfdetr

SIDE, CALLS, WARM_UP_CALLS = 780, 32, 3     # the Workflow sends squares of 780 pixels
gpu_lock = threading.Lock()


def main() -> None:
    """Times both models, one call after another and several at once."""
    picture = Image.fromarray(np.random.default_rng(0).integers(0, 255, (SIDE, SIDE, 3), np.uint8))
    stock = str(Path.home() / ".cache/roboflow/models/rf-detr-keypoint-preview-xlarge.pth")
    models = {"pose": lambda: rfdetr.RFDETRKeypointPreview(pretrain_weights=stock, device="mps"),
              "detector": lambda: rfdetr.RFDETRSmall(pretrain_weights=None, device="mps")}
    results = {}
    for name, make in models.items():
        started = time.time()
        model = make()
        loaded = time.time() - started

        def ask(_: int, model: object = model) -> float:
            """One picture. The package is not safe for several threads, so calls take turns."""
            asked = time.time()
            with gpu_lock:
                model.predict(picture, threshold=0.05)
                torch.mps.synchronize()
            return time.time() - asked

        first = ask(0)
        for _ in range(WARM_UP_CALLS):
            ask(0)
        result = dict(load_seconds=round(loaded, 2), first_seconds=round(first, 3),
                      resolution=getattr(model.model, "resolution", None), load=os.getloadavg()[0])
        for together in (1, 4, 8):
            started = time.time()
            with ThreadPoolExecutor(together) as threads:
                seconds = sorted(threads.map(ask, range(CALLS)))
            result["together_%d" % together] = dict(
                middle=round(seconds[CALLS // 2], 3),
                per_picture=round((time.time() - started) / CALLS, 3))
        started = time.time()
        for _ in range(CALLS // 4):
            model.predict([picture] * 4, threshold=0.05)
        torch.mps.synchronize()
        result["batch_of_4_per_picture"] = round((time.time() - started) / CALLS, 3)
        results[name] = result
        print(name, json.dumps(result), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
