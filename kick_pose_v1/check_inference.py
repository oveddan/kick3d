"""Diagnosis, added after the first scoring (not a planned measure): joint error against the fit labels on every 5th training picture and on valid, test and front.
Shows whether the model learnt its own training pictures. Writes check_inference.json."""
import json, sys
from pathlib import Path
import evaluate as V, numpy as np
a = V.asker(); model = V.load(V.HERE / "run.json")["model_id"]; out = {}
G = dict(body=range(0, 12), ankles=(12, 13), toes=(14, 15))
for split in ("train", "valid", "test", "front"):
    d = V.load(V.W / f"data/{split}/_annotations.coco.json"); E = {}
    for im, an in list(zip(d["images"], d["annotations"]))[::5 if split == "train" else 1]:
        r = a(model, (V.W / "data" / split / im["file_name"]).read_bytes(), V.ANS / "new" / split / (Path(im["file_name"]).stem + ".json")); x, y, w, h = an["bbox"]; q = V.pick(r, [x, y, x + w, y + h]); g = E.setdefault(im["clip"], dict(pictures=0, missed=0, body=[], ankles=[], toes=[])); g["pictures"] += 1
        if not q: g["missed"] += 1; continue
        k = np.array(an["keypoints"], float).reshape(-1, 3)
        for n, js in G.items(): g[n] += [float(np.linalg.norm(q[1][V.NAMES[j]] - k[j, :2]) / im["player_height_px"] * 100) for j in js if k[j, 2]]
    out[split] = {c: {n: V.stats(v) if isinstance(v, list) else v for n, v in g.items()} for c, g in E.items()}
    for c, g in out[split].items(): print(split, c, g)
V.dump(V.HERE / "check_inference.json", out)
