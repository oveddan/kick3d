"""Late batch, to run AFTER the main run and the early batch have ended (never while another marking process runs): argon marks the picture of each view nearest to each
moment +15 .. +93 (every 3 frames to +39, then every 6), live and side to +93, front to +39, low to +51 (the others lose him: front pans away and blurs, low follows the ball
off to the right; set by eye from late/boxes_sheet2.jpg). The 90-degree variant is dropped from +87 on (he is upright).
  uv run -q python experiments/first_kick/sequence/late/mark_late.py plan     # jobs and cost, no key, no network
  uv run -q python experiments/first_kick/sequence/late/mark_late.py all      # THE RUN: one key request before any worker, 3 at a time, finished answers kept, resumable, non-zero exit if incomplete
  uv run -q python experiments/first_kick/sequence/late/mark_late.py all --dry
Thin subclass of mark_sequence.Run (same parsing, retries, cap logic). Everything is written under experiments/first_kick/sequence/late/ (raw, crops, cost.log). Wording after the strike is neutral
about posture. Answers carry the wanted moment as `offset`; the exact time of each picture is in late/moments.json (`real_offset`, live clock)."""
import json, sys
from pathlib import Path
import cv2
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[3] / "experiments/first_kick/consensus"))
import mark_sequence as ms

VIEWS4 = ("live", "side", "front", "low"); MOMENTS = tuple(list(range(15, 40, 3)) + list(range(45, 94, 6)))
NOSHOT_LATE = {("front", w) for w in MOMENTS if w >= 45} | {("low", w) for w in MOMENTS if w >= 57}
UPRIGHT_FROM = 87         # from here the 90-degree variant is dropped
COST_PER_CALL = 0.02
OLD = "Before the kick, these are the arm and leg that will do this; if that is not clear yet, give your best guess."
assert OLD in ms.PROMPT
PROMPT_LATE = ms.PROMPT.replace(OLD, "After the kick, keep the same labels: the kicking leg is the leg that struck the ball and the reaching arm is the arm that reached toward the ground, even if he has rolled over or is lying on them. If you cannot tell, give your best guess and use the status occluded.")


def late_prompt(k):
    return PROMPT_LATE.format(doing="who has just performed a bicycle kick", phase="after the strike", state="He may be falling, lying, kneeling or standing; other players may stand close to him.")


ms.prompt_for = late_prompt   # this process only


class LateRun(ms.Run):
    def __init__(self, **kw):
        kw.setdefault("out", HERE); kw.setdefault("models", {"argon": ms.MODELS["argon"]}); kw.setdefault("budget", 3.0)
        kw["players"] = json.load(open(HERE / "players_late.json")); kw["decisions"] = False
        super().__init__(views=VIEWS4, offsets=MOMENTS, **kw)

    def pairs(self): return [(v, k) for v in self.views for k in self.offsets if (v, k) not in NOSHOT_LATE and str(k) in self.players.get(v, {})]

    def all_jobs(self): return [(m, v, k, rot) for m in self.models for v, k in self.pairs() for rot in ((0,) if k >= UPRIGHT_FROM else (0, 90))]

    def make_crop(self, v, k, rot):
        x, y, s = self.box(v, k); assert 0 <= x and 0 <= y and x + s <= 1920 and y + s <= 1080, (v, k, x, y, s)
        c = cv2.resize(cv2.imread(str(HERE / "frames" / f"{v}_{k:+d}.png"))[y:y + s, x:x + s], (ms.IMG, ms.IMG), interpolation=cv2.INTER_LANCZOS4)
        if rot: c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
        p = self.crop_path(v, k, rot); p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), c, [cv2.IMWRITE_PNG_COMPRESSION, 3]); return p

    def estimate(self):
        n = len([j for j in self.all_jobs() if not self.job_file(*j).exists()]); return {"argon": (n, n * COST_PER_CALL)}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    kw = ms.parse_args(sys.argv); kw["budget"] = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 3.0
    for k in ("views", "offsets", "models", "decisions"): kw.pop(k, None)
    run = LateRun(**kw)
    if cmd == "plan":
        e = run.estimate()["argon"]; per = {v: len([1 for (vv, k) in run.pairs() if vv == v]) for v in VIEWS4}
        print(f"{len(run.all_jobs())} calls over {len(run.pairs())} view/frame pairs {per}; expected ${e[1]:.2f} at ${COST_PER_CALL}/call; cap ${run.budget:.2f}")
    elif cmd == "cost": print(f"${run.total_cost():.4f}")
    elif cmd == "all": sys.exit(0 if run.run() else 1)
    else: sys.exit("commands: plan | all | cost")
