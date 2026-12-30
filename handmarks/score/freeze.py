"""Hash every input and write the rules down, BEFORE any mark position is read. Refuses to overwrite.   uv run -q python handmarks/score/freeze.py"""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
HERE = Path(__file__).resolve().parent; HM = HERE.parent; ROOT = HM.parent; F = HERE / "frozen.json"
if F.exists(): sys.exit("frozen.json exists")
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); rel = lambda p: str(p.relative_to(ROOT))
ids = [f["id"] for f in json.loads((HM / "frames.json").read_text())["frames"]]
rules = {
 "marks_used": "blind[marks] of each file, status 'placed', for the four foot points. cant_tell and hidden-without-position are listed, never scored.",
 "error": "distance in picture pixels between the method's point and the mark; both in pixel-index coordinates of the 1920x1080 frame.",
 "percent_height": "100 x error / H, H = focal x tall / depth of the fitted hip midpoint; tall = the project's own height, head centre to mid-ankles, median of moments <= -20 (NOT standing stature).",
 "cm": "error x depth of the fitted hip midpoint / focal: distance across the picture only, depth error is invisible.",
 "statistics": "median and 90th percentile (numpy linear) over joint points; ankles and toes apart; all angles and each angle.",
 "interval": "90% bootstrap, 4000 draws, seed 20261222, whole pictures resampled with replacement inside each angle.",
 "gross": "error > 10% of H.",
 "methods": {"fit": "automatic 3D body, raw toe joint", "fit_pushed": "same, toe moved 15% of ankle->toe further, in 3D", "v1": "scene/kick.json, raw toe", "v1_pushed": "same, toe pushed 15% in 3D",
   "sam2d": "SAM 3D Body's own 2D joints, left/right as the model named them", "sam2d_pushed": "same, toe pushed 15% in 2D",
   "rf_upright/rf_turned": "stock RF-DETR keypoint preview on handmarks/crops x3 (cubic), threshold 0.05; pick = highest score among detections whose keypoint extent has IoU >= 0.3 with his box; ankles only", "rf_best": "the pick with the higher score of the two; the headline for RF-DETR"},
 "headline": "ankle: fit, v1, sam2d, rf_best. toe: the pushed version is the headline (the mark is the boot tip), raw always shown beside it.",
 "misses": "no pick = missed picture, counted, not given an error. Methods are also compared on the points they share.",
 "secondary_fixed_now": ["paired difference from fit on shared points, median with the same bootstrap", "right (kicking) and left foot; |offset| <= 6 against the rest", "pictures where exchanging left and right gives < 0.7 of the summed foot error",
   "v1 split into feet resting on by-eye marks at that time (right -10..+6; left -21..-4; both 21..30; offset 0) and the rest", "older by-eye AI marks (marks/bicycle, loaded as in feetconf/errors.py) against these marks where both exist",
   "best toe push (0..50%) read off as a description only, never used for the scores"],
 "stage2": "87 joints marked with the fitted body in view: ANCHORED, reported apart. accepted = origin 'accepted' (unchanged); moved = any other placed; distance mark to proposal.",
 "figure_pictures": "the 4 pictures with the largest mean fit_pushed foot error (%H) and the 4 closest to the median picture."}
marks = sorted((HM / "marks").glob("*.json")); assert len(marks) == 36
inp = [HERE / "predictions.json", HERE / "rfdetr.json", HERE / "predict.py", HERE / "rf_run.py", HM / "frames.json", HM / "proposals.json"] + [ROOT / p for p in ("baseline/sam3d/fit_kick/body.json", "baseline/sam3d/tri_kick/body.json", "baseline/sam3d/out_kick/index.json", "scene/kick.json", "ball/cameras.json",
      "marks/bicycle/foot_dense.json", "marks/bicycle/trail_dense.json", "marks/bicycle/legs_late_dense.json", "marks/bicycle/joints_v3.json")] + [ROOT / f"baseline/sam3d/out_kick/raw/{i}.json" for i in ids]
w = Path.home() / ".cache/roboflow/models/rf-detr-keypoint-preview-xlarge.pth"
F.write_text(json.dumps(dict(frozen_at=datetime.now(timezone.utc).isoformat(), note="Written before any mark position was read by the scorer.", rules=rules, marks={rel(p): h(p) for p in marks}, methods={rel(p): h(p) for p in inp}, rfdetr_weights={w.name: h(w)}), indent=1)); print("frozen", len(marks), len(inp))
