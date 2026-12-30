"""Models mark the 13 joints in the four frames either side of ball contact (contact-2, -1, +1, +2) in every view.

Usage (ONE process; the 1Password key is read ONCE in the main thread before any thread starts, held in memory, never written):
  uv run -q python experiments/first_kick/timing/mark_neighbours.py plan                  # job count, cost estimate, crop origins. No key, no network.
  uv run -q python experiments/first_kick/timing/mark_neighbours.py all --dry             # fake caller, writes experiments/first_kick/timing/raw_dry, no key
  uv run -q python experiments/first_kick/timing/mark_neighbours.py all                   # THE REAL RUN: 128 calls, 3 at a time, budget cap $5, resumable
  uv run -q python experiments/first_kick/timing/mark_neighbours.py cost                  # spend so far (experiments/first_kick/timing/cost.log)
Options: --models argon,astra,sol,opus   --id short=openrouter/id (repeatable, add or change a model)   --views live,side,front,low
         --offsets -2,-1,1,2   --budget 5.0   --workers 3   --out DIR

Same protocol as experiments/first_kick/consensus/mark.py (its PROMPT, JSON parsing, [x, y] 0-1000 grid, 1100 px Lanczos crops, upright and 90 degrees clockwise).
The only change to the prompt: "at the moment of ball contact" becomes "just before ball contact" (offsets < 0) or "just after ball contact".
Crop: the contact-frame crop (experiments/first_kick/consensus/mark.py CROPS) moved by the camera registration of experiments/first_kick/timing/cameras.json (where the contact crop's centre
lands in the neighbouring frame), rounded to whole pixels, same side. It never uses any earlier mark.
Failure handling is the fixed logic of mark.py: API failures (HTTP errors, timeouts, budget) are retried in the same process and are not
model failures; only unreadable replies are retried (at most twice); finished jobs are skipped on a rerun; exit code is non-zero if any job is missing.
"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "experiments/first_kick/consensus"))
sys.path.insert(0, str(HERE))
import mark  # noqa: E402  (experiments/first_kick/consensus/mark.py: PROMPT, parse_json, JOINTS, rot_back, fake_call, _ask_module)
from common import CONTACT, CROPS, OFFSETS, VIEWS  # noqa: E402

JOINTS = mark.JOINTS
SIZE = mark.SIZE
DEFAULT_MODELS = {
    "argon": "google/gemini-4-argon",
    "sol": "openai/gpt-6.2-sol",
    "astra": "openai/gpt-6.3-astra",
    "opus": "anthropic/claude-opus-5.5",
}
BUDGET = 5.0
WORKERS = 3
RETRY_MARGIN = 0.25  # stop launching new calls this far below the cap, so in-flight calls cannot push the total over it
PHRASE = "at the moment of ball contact"
assert mark.PROMPT.count(PHRASE) == 1


def prompt_for(k):
    """mark.PROMPT with the moment changed. k = frame offset from contact."""
    return mark.PROMPT.replace(PHRASE, "just before ball contact" if k < 0 else "just after ball contact")


class Run:
    """Everything a run needs; the global-free replacement of mark.py's module globals, so tests can build one."""

    def __init__(self, out=HERE, models=None, views=VIEWS, offsets=OFFSETS, budget=BUDGET, workers=WORKERS, fake=False, sleep=time.sleep,
                 cameras=None):
        self.out = Path(out)
        self.models = dict(DEFAULT_MODELS if models is None else models)
        self.views, self.offsets = tuple(views), tuple(offsets)
        self.budget, self.workers, self.fake, self.sleep = budget, workers, fake, sleep
        self.raw = self.out / ("raw_dry" if fake else "raw")
        self.cost_log = self.out / ("cost_dry.log" if fake else "cost.log")
        self.cameras = cameras or json.load(open(HERE / "cameras.json"))
        self.axis = json.load(open(ROOT / "experiments/first_kick/consensus/axis_check.json"))
        self.key = None
        self.key_requests = 0
        self.lock = threading.Lock()
        self.origins = {}

    # ------------------------------------------------------------------ crops
    def origin(self, view, k):
        """Integer top-left corner of the crop in frame contact+k: the contact crop centre carried by the camera registration."""
        ox, oy, s = CROPS[view]
        if k == 0:
            return ox, oy, s
        from pitchcam.camera import Camera
        from pitchcam.ptz import transfer
        cams = self.cameras["views"][view]
        mk = lambda f: (lambda d: Camera(d["focal"], np.array(d["rotation"]), np.array(d["position"]), tuple(d["size"]), d["k1"]))(cams[str(f)]["camera"])
        c = CONTACT[view]
        centre = np.array([[ox + s / 2, oy + s / 2]])
        new = transfer(mk(c), mk(c + k), centre)[0]
        x, y = int(round(new[0] - s / 2)), int(round(new[1] - s / 2))
        if x < 0 or y < 0 or x + s > 1920 or y + s > 1080:
            raise ValueError(f"{view} frame {c + k}: registered crop ({x},{y},{s}) leaves the frame")
        return x, y, s

    def crop_path(self, view, k, rot):
        return self.out / ("crops_dry" if self.fake else "crops") / f"{view}_{CONTACT[view] + k}_{rot}.png"

    def make_crop(self, view, k, rot):
        x, y, s = self.origin(view, k)
        img = cv2.imread(str(HERE / "frames" / f"{view}_{CONTACT[view] + k}.png"))
        c = cv2.resize(img[y:y + s, x:x + s], (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4)
        if rot:
            c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
        p = self.crop_path(view, k, rot)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), c, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        return p

    # ------------------------------------------------------------------ key and calls
    def tag(self, m, v, k, rot):
        return f"{m}__{v}__f{CONTACT[v] + k}__{rot}"

    def get_key(self):
        """The one key request of this process. Call it from the main thread before any worker starts."""
        with self.lock:
            if self.key is None:
                self.key_requests += 1
                self.key = mark._ask_module().read_key()
            return self.key

    def total_cost(self):
        return sum(json.loads(l)["cost"] for l in self.cost_log.read_text().splitlines()) if self.cost_log.exists() else 0.0

    def api_reply(self, model, prompt_text, image):
        """One chat call. API-level failures back off and retry here without counting as unreadable replies. Returns (text, cost)."""
        if self.fake:
            r = mark.fake_call(model, prompt_text)
        else:
            if self.key is None:
                raise RuntimeError("no key loaded: workers never ask for the key")  # never a second 1Password prompt
            m = mark._ask_module()
            body = m.chat_body(self.models[model], prompt_text, [Path(image)])
            r = None
            for attempt in range(10):
                if self.total_cost() >= self.budget - RETRY_MARGIN:
                    raise RuntimeError("budget reached")
                r = m.call("chat/completions", self.key, body)
                if r.get("choices"):
                    break
                msg = m.reply_text(r, self.key)
                with self.lock:
                    with open(self.out / "api_errors.log", "a") as f:
                        f.write(f"{time.strftime('%H:%M:%S')} {model} try {attempt}: {msg[:300]}\n")
                self.sleep(15 + 15 * attempt)
            if not r.get("choices"):
                raise RuntimeError("api failed")
        text = str(r["choices"][0]["message"]["content"])
        return text, float((r.get("usage") or {}).get("cost") or 0.0)

    def ask(self, model, prompt_text, image, tag):
        text, c = self.api_reply(model, prompt_text, image)
        self.raw.mkdir(parents=True, exist_ok=True)
        (self.raw / f"{tag}.txt").write_text(text + f"\n\ncost: ${c:.4f}")
        with self.lock:
            with open(self.cost_log, "a") as f:
                f.write(json.dumps({"tag": tag, "model": self.models[model], "cost": c}) + "\n")
        return text, c

    # ------------------------------------------------------------------ one job
    def parse(self, model, view, k, rot, text):
        pts = mark.parse_json(text)["points"]
        x0, y0, s = self.origin(view, k)
        out = {}
        for n in JOINTS:
            e = pts.get(n)
            if e is None:
                out[n] = {"status": "cannot_place", "xy_grid": None}
                continue
            xy, st = e.get("xy"), e.get("status", "visible")
            if xy is None or st == "cannot_place":
                out[n] = {"status": "cannot_place", "xy_grid": None}
                continue
            xy = [float(xy[0]), float(xy[1])]
            if self.axis[model]["swap"]:
                xy = xy[::-1]
            if rot:
                xy = mark.rot_back(xy)
            out[n] = {"status": st, "xy_grid": xy, "xy_frame": [x0 + xy[0] / 1000 * s, y0 + xy[1] / 1000 * s]}
        return out

    def job_file(self, m, v, k, rot):
        return self.raw / f"{self.tag(m, v, k, rot)}.json"

    def one(self, job):
        m, v, k, rot = job
        prompt = prompt_for(k)
        last = ""
        for attempt in range(3):  # retry only unreadable replies, at most twice
            tag = self.tag(m, v, k, rot) + (f"__retry{attempt}" if attempt else "")
            try:
                (self.out / ("prompts_dry" if self.fake else "prompts")).mkdir(exist_ok=True)
                (self.out / ("prompts_dry" if self.fake else "prompts") / f"{tag}.prompt.txt").write_text(prompt)
                text, c = self.ask(m, prompt, self.crop_path(v, k, rot), tag)
                pts = self.parse(m, v, k, rot, text)
                self.job_file(m, v, k, rot).write_text(json.dumps(
                    {"points": pts, "tag": tag, "attempts": attempt + 1, "frame": CONTACT[v] + k, "offset": k, "origin": list(self.origin(v, k)),
                     "model_id": self.models[m]}, indent=1))
                return m, v, k, rot, "ok"
            except RuntimeError as e:  # API/budget trouble: not the model's fault, not counted; a rerun resumes
                return m, v, k, rot, "API_PENDING " + str(e)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as e:  # the reply itself could not be read
                last = repr(e)[:200]
            except Exception as e:  # our code or the network: not the model's fault
                return m, v, k, rot, "API_PENDING " + repr(e)[:200]
        return m, v, k, rot, "UNPARSEABLE " + last

    # ------------------------------------------------------------------ the run
    def all_jobs(self):
        return [(m, v, k, rot) for v in self.views for k in self.offsets for rot in (0, 90) for m in self.models]

    def missing(self):
        return [self.tag(*j) for j in self.all_jobs() if not self.job_file(*j).exists()]

    def estimate(self):
        """Dollar estimate from the average cost per call of each model in experiments/first_kick/consensus/cost.log (the earlier five-model run)."""
        per = {}
        f = ROOT / "experiments/first_kick/consensus/cost.log"
        if f.exists():
            for l in f.read_text().splitlines():
                d = json.loads(l)
                per.setdefault(d["model"], []).append(d["cost"])
        jobs = [j for j in self.all_jobs() if not self.job_file(*j).exists()]
        by = {}
        for m, *_ in jobs:
            by[m] = by.get(m, 0) + 1
        return {m: (n, n * float(np.mean(per.get(self.models[m], [0.03])))) for m, n in by.items()}

    def run(self):
        for v in self.views:  # crops first: a bad registration fails here, before any call
            for k in self.offsets:
                for rot in (0, 90):
                    self.make_crop(v, k, rot)
        self.raw.mkdir(parents=True, exist_ok=True)
        jobs = [j for j in self.all_jobs() if not self.job_file(*j).exists()]
        total = len(self.all_jobs())
        if not jobs:
            print("nothing left to do")
            return True
        est = self.estimate()
        print(f"{len(jobs)} of {total} jobs to run, estimate ${sum(c for _, c in est.values()):.2f} "
              f"({', '.join(f'{m} {n} calls ${c:.2f}' for m, (n, c) in est.items())}); budget cap ${self.budget:.2f}, spent so far ${self.total_cost():.3f}", flush=True)
        if sum(c for _, c in est.values()) > self.budget:
            print("estimate exceeds the budget cap: not starting")
            return False
        if not self.fake:
            self.get_key()  # the one 1Password prompt: main thread, before any worker exists
        done = total - len(jobs)
        t0 = time.time()
        for round_number in range(3):  # unfinished jobs are repeated here, so a failure never needs a second key request
            results = []
            with ThreadPoolExecutor(self.workers) as pool:
                for r in pool.map(self.one, jobs):
                    done += r[4] == "ok"
                    results.append(r)
                    el = time.time() - t0
                    print(f"[{done}/{total}] {r[0]} {r[1]} frame {CONTACT[r[1]] + r[2]} rot {r[3]}: {r[4]}  total ${self.total_cost():.3f}  {el:.0f}s", flush=True)
            jobs = [j for j, r in zip(jobs, results) if r[4].startswith("API_PENDING")]
            if not jobs or self.total_cost() >= self.budget - RETRY_MARGIN:
                break
            self.sleep(0 if self.fake else 20)
        missing = self.missing()
        print(f"missing {len(missing)}: {missing}", flush=True)
        return not missing


def parse_args(argv):
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    models = dict(DEFAULT_MODELS)
    for i, a in enumerate(argv):
        if a == "--id":
            s, mid = argv[i + 1].split("=", 1)
            models[s] = mid
    if opt("--models"):
        models = {s: models[s] for s in opt("--models").split(",")}
    kw = dict(models=models, fake="--dry" in argv, budget=float(opt("--budget", BUDGET)), workers=int(opt("--workers", WORKERS)),
              views=tuple(opt("--views", ",".join(VIEWS)).split(",")), offsets=tuple(int(x) for x in opt("--offsets", ",".join(map(str, OFFSETS))).split(",")))
    if opt("--out"):
        kw["out"] = opt("--out")
    return kw


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    run = Run(**parse_args(sys.argv))
    if cmd == "plan":
        print(f"{len(run.all_jobs())} calls ({len(run.models)} models x {len(run.views)} views x {len(run.offsets)} frames x 2 variants), "
              f"{len(run.missing())} not yet done; budget cap ${run.budget:.2f}; models {run.models}")
        print("estimate per model (calls, $):", {m: (n, round(c, 2)) for m, (n, c) in run.estimate().items()})
        for v in run.views:
            print(v, {CONTACT[v] + k: run.origin(v, k) for k in (0, *run.offsets)})
    elif cmd == "cost":
        print(f"${run.total_cost():.4f}")
    elif cmd == "all":
        sys.exit(0 if run.run() else 1)
    else:
        sys.exit("commands: plan | all | cost")
