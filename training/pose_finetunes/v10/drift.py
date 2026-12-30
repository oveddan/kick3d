"""What he changed in training/labels/corrections after build.py ran, for the pictures and joints that are in training. Read only -> drift.json"""
import json, math
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; load = lambda p: json.loads(Path(p).read_text())
P = {p["id"]: p for p in load(ROOT / "training/labels/pictures.json")["pictures"]}; Q = {q["id"]: q for q in load(ROOT / "training/labels/proposals.json")["pictures"]}; M = load(HERE / "manifest.json"); out = {}
for s in ("train", "valid"):
    d = load(HERE / "work/data" / s / "_annotations.coco.json"); ims = {i["id"]: i["file_name"][:-4] for i in d["images"]}; N = d["categories"][0]["keypoints"]
    for a in d["annotations"]:
        i = ims[a["image_id"]]; f = ROOT / "training/labels/corrections" / (i + ".json")
        if not f.exists(): continue
        c, p = load(f), P[i]; st = (c.get("sides") or {}).get("status")
        if c["status"] == "dropped" or c["status"] != "done" and st == "dropped": out[i] = "he has now left it out"; continue
        if c["status"] != "done" and st != "done": continue
        for t, n in enumerate(N):
            j = c["joints"][n]
            if n.endswith(("eye", "ear")) and j["by"] != "moved": continue
            x, y, v = a["keypoints"][3 * t:3 * t + 3]; w = {"seen": 2, "hidden": 1, "absent": 0, "unsure": 0}[j["state"]]; u = [(j["xy"][k] - p["crop"][k] + .5) * p["scale"] for k in (0, 1)]
            if not (0 <= u[0] <= p["sent"][0] and 0 <= u[1] <= p["sent"][1]): w = 0      # outside the crop: never labelled
            far = math.dist(u, (x, y)) / (Q[i]["tall"] * p["scale"]) * 100 if v and w else 0
            if v != w or far > .2: out.setdefault(i, {})[n] = dict(trained=v, now=w, moved_percent_of_height=round(far, 1))
for w, v in M["difference_from_run_C"]["left_out"].items():
    for i in v:
        if load(ROOT / "training/labels/corrections" / (i + ".json"))["status"] == "done": out[i] = "left out of training (%s), but finished by him since" % w
(HERE / "drift.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
