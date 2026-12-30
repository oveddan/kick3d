"""New file, replaces frames_list.py (which needs hand cameras). Writes work/frames.json as plan.md says and the pictures by sequential decode;
reports whether the project's own seek (shots.frame) would have given the same picture."""
import json
import cv2, numpy as np
from shots import HERE, ROOT, VID
res = json.loads((HERE / "work/../contact_work/method_a_v2.json").read_text())["shots"]
rng = {"s%d" % s["n"]: (s["start"], s["end"]) for s in json.loads((ROOT / "step1/pick/out/7fq5-PfVlCg/shots.json").read_text())["shots"]}
L = []
for shot, runs in res.items():
    found = [r["frame"] for r in runs if r["frame"] is not None]
    if not found: continue
    chosen = runs[0]["frame"]; main = chosen if chosen is not None else found[0]; a, b = rng[shot]; seen = set()
    todo = [(main, o) for o in (0, -30, -10, 10, 30)] + [(f, 0) for f in dict.fromkeys(found) if f != main]
    for c, o in todo:
        if a <= c + o <= b and c + o not in seen:
            seen.add(c + o); L.append(dict(clip="7fq5", shot=shot, off=o, frame=c + o, contact=o == 0, contact_frame=c, chosen=c == chosen))
(HERE / "work/frames").mkdir(exist_ok=True); (HERE / "work/frames.json").write_text(json.dumps(L, indent=0))
want = {e["frame"] for e in L}; cap = cv2.VideoCapture(str(VID["7fq5"])); i = 0; seek = cv2.VideoCapture(str(VID["7fq5"])); bad = []
while i <= max(want) and cap.grab():
    if i in want:
        im = cap.retrieve()[1]; cv2.imwrite(str(HERE / f"work/frames/7fq5_{i}.png"), im)
        seek.set(cv2.CAP_PROP_POS_FRAMES, i); ok, s = seek.read()
        if not ok or not np.array_equal(s, im): bad.append(i)
    i += 1
print(len(L), "frames", [(e["shot"], e["frame"], e["off"], e["chosen"]) for e in L]); print("seek differs from sequential decode at", bad)
