"""epochs_*.json -> hosted_curves.jpg: keypoint mAP50-95 per epoch. No network."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; L = lambda p: json.loads((HERE / p).read_text()); INK, SEC = "#191919", "#666666"
hosted = lambda d: [(e["epoch"] + 1, e["map50_95"]) for e in d["epochs"]]
C = [("Laptop, from pose weights", "#00b894", [(e["epoch"], 100 * e["val"]["keypoint_map_50_95"]) for e in L("../kick_pose_local/work/runs/e2/watch.json")["epochs"] if "keypoint_map_50_95" in e["val"]]),
     ("Hosted v1", "#257de0", hosted(L("epochs_v1.json"))), ("Hosted v2 (API)", "#f47230", hosted(L("epochs_v2.json"))), ("Hosted Preview (app)", "#8b3fd6", hosted(L("epochs_app.json")))]
if (HERE / "epochs_rfpose.json").exists(): C.append(("Hosted RF-DETR Pose (app)", "#c2185b", hosted(L("epochs_rfpose.json")["keypoint"])))
if (HERE / "epochs_v3.json").exists(): C.append(("Hosted v3 (our upload)", "#191919", hosted(L("epochs_v3.json"))))
if (HERE / "../kick_pose_v4/epochs.json").exists(): C.append(("Hosted COCO-17 (default)", "#b8860b", hosted(L("../kick_pose_v4/epochs.json"))))
C = [c for c in C if c[2]]; top = max(max(e for e, _ in d) for *_, d in C)
fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=150); fig.subplots_adjust(left=.07, right=.72, top=.88, bottom=.19)
for n, c, d in C:
    ax.plot(*zip(*d), color=c, lw=2, solid_capstyle="round", label=n); ax.plot(*d[-1], "o", color=c, ms=6, mec="white", mew=1.2)
ax.set_xlim(0, top + 1); ax.set_ylim(-1, 100 if max(v for *_, d in C for _, v in d) > 78 else 80); ax.set_xlabel("Epoch", color=SEC); ax.set_ylabel("Keypoint mAP50-95, %", color=SEC); ax.grid(axis="y", color="#e6e6e6", lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=SEC, length=0)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), frameon=False, fontsize=9, labelcolor=INK, labelspacing=1.1)
fig.text(.07, .93, "Hosted Preview learns at once from our uploaded pose weights, or with COCO-17 joints", fontsize=12.5, color=INK, weight="bold")
fig.text(.07, .025, "Same 21 validation pictures, one run each. v1 has 16 joints, COCO-17 has 17, the others 20. Laptop scoring tolerance is 0.05; the hosted one is not stated.\nSteps per epoch: laptop 51, hosted unknown, so epochs may not line up. RF-DETR Pose is a different model with another learning rate.", fontsize=7.4, color=SEC)
fig.savefig(HERE / "hosted_curves.jpg")
