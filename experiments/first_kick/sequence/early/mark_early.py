"""Early batch, to run AFTER the main marking run has ended (do not run it while mark_sequence.py is running): argon marks live/side (-90 .. -40, every 5 frames) and front
(-60 .. -40; the tracker lost him in front before -60, see early/boxes_sheet.jpg). 54 calls (27 view/frame pairs x 2 variants), cap $2.
  uv run -q python experiments/first_kick/sequence/early/mark_early.py plan        # jobs and cost, no key, no network
  uv run -q python experiments/first_kick/sequence/early/mark_early.py all         # THE RUN: one key request, 3 at a time, resumable, non-zero exit if incomplete
  uv run -q python experiments/first_kick/sequence/early/mark_early.py all --dry   # fake caller
Same prompt, parsing, retries and budget logic as mark_sequence.py (it is a thin subclass); everything is written under experiments/first_kick/sequence/early/ (raw, crops, cost.log).
Then: uv run -q python experiments/first_kick/sequence/fit.py --early experiments/first_kick/sequence/early/raw ...   (adds these frames to the fit)"""
import json, sys
from pathlib import Path
import cv2
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[3] / "experiments/first_kick/consensus"))
import mark_sequence as ms
from seqcommon import CONTACT

EARLY = tuple(range(-90, -39, 5)); VIEWS3 = ("live", "side", "front")
NOSHOT_EARLY = {("front", k) for k in (-90, -85, -80, -75, -70, -65)}   # tracker lost him in the front view (set by eye from early/boxes_sheet.jpg)
COST_PER_CALL = 0.02   # the real argon cost so far (the older $0.0064 estimate was too low)


class EarlyRun(ms.Run):
    def __init__(self, **kw):
        kw.setdefault("out", HERE); kw.setdefault("models", {"argon": ms.MODELS["argon"]}); kw.setdefault("budget", 2.0)
        kw["players"] = json.load(open(HERE / "players_early.json")); kw["decisions"] = False
        super().__init__(views=VIEWS3, offsets=EARLY, **kw)

    def pairs(self): return [(v, k) for v in self.views for k in self.offsets if (v, k) not in NOSHOT_EARLY]

    def make_crop(self, v, k, rot):
        x, y, s = self.box(v, k); assert 0 <= x and 0 <= y and x + s <= 1920 and y + s <= 1080, (v, k, x, y, s)
        c = cv2.resize(cv2.imread(str(HERE / "frames" / f"{v}_{k:+d}.png"))[y:y + s, x:x + s], (ms.IMG, ms.IMG), interpolation=cv2.INTER_LANCZOS4)
        if rot: c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
        p = self.crop_path(v, k, rot); p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), c, [cv2.IMWRITE_PNG_COMPRESSION, 3]); return p

    def estimate(self):
        n = len([j for j in self.all_jobs() if not self.job_file(*j).exists()]); return {"argon": (n, n * COST_PER_CALL)}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    kw = ms.parse_args(sys.argv); kw["budget"] = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 2.0; kw.pop("views", None); kw.pop("offsets", None); kw.pop("models", None); kw.pop("decisions", None)
    run = EarlyRun(**kw)
    if cmd == "plan":
        e = run.estimate()["argon"]; print(f"{len(run.all_jobs())} calls ({len(run.pairs())} view/frame pairs x 2 variants, argon), expected ${e[1]:.2f} at ${COST_PER_CALL}/call, cap ${run.budget:.2f}")
    elif cmd == "cost": print(f"${run.total_cost():.4f}")
    elif cmd == "all": sys.exit(0 if run.run() else 1)
    else: sys.exit("commands: plan | all | cost")
