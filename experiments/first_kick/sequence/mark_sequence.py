"""Vision models mark 17 joints on crops of the 7 frames (offsets -12,-8,-4,0,+4,+8,+12 from contact) in the four views.

Usage (ONE process; the 1Password key is requested ONCE in the main thread before any worker exists, held in memory, never written):
  uv run -q python experiments/first_kick/sequence/mark_sequence.py plan             # job count, cost estimate. No key, no network.
  uv run -q python experiments/first_kick/sequence/mark_sequence.py all --dry        # fake caller, writes experiments/first_kick/sequence/raw_dry, no key
  uv run -q python experiments/first_kick/sequence/mark_sequence.py all              # THE REAL RUN: 168 calls, 3 at a time, cap $5, resumable
  uv run -q python experiments/first_kick/sequence/mark_sequence.py cost
Options: --no-decisions   --models argon,sol,astra   --views ...   --offsets ...   --budget 5   --workers 3   --out DIR

Jobs are queued model by model (argon first, then sol, then astra) so a stopped run still leaves a complete single-model set.
Prompt: the anatomical definitions of experiments/first_kick/consensus/mark.py (unchanged wording where possible), phase stated neutrally, 17 joints
(the 13 old names plus other_sho, other_elb, other_wri, neck). Answers: [x, y] on a 0-1000 grid (axis check in experiments/first_kick/consensus/axis_check.json:
all three models use [x, y]); the 90-degree variant is mapped back with mark.rot_back. Crops: experiments/first_kick/sequence/players.json boxes, 1100 px Lanczos.
API failures (HTTP errors, timeouts, budget) are retried in this process and are not model failures; unreadable replies are retried at most
twice; finished jobs are skipped on a rerun; exit code non-zero when any job is missing."""
import json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2] / "experiments/first_kick/consensus"))
from seqcommon import *
import decide
import mark  # experiments/first_kick/consensus/mark.py: parse_json, rot_back, rot_fwd, _ask_module (importing it does nothing else)

JOINTS = ["head", "neck", "reach_sho", "reach_elb", "reach_wri", "other_sho", "other_elb", "other_wri", "kick_hip", "kick_knee", "kick_ank",
          "kick_toe", "trail_hip", "trail_knee", "trail_ank", "trail_toe", "ball"]
MODELS = {"argon": "google/gemini-4-argon", "sol": "openai/gpt-6.2-sol", "astra": "openai/gpt-6.3-astra"}
BUDGET, WORKERS, RETRY_MARGIN, IMG = 5.0, 3, 0.25, 1100
DEC_CAP, DEC_EST = 0.5, 0.0005   # decisions may spend at most this of the cap; assumed cost per request until the real one is known
CONTROLS = {"ctrl-live": ("live", [1250, 600, 260]), "ctrl-side": ("side", [100, 100, 280]), "ctrl-front": ("front", [1300, 500, 300])}  # crops that do NOT contain him
REV_SUBSET = [("live", 0), ("side", 0), ("front", 0), ("low", 0), ("side", 12), ("front", 8)]  # also asked with the options in reverse order

PROMPT = """This image is a zoomed crop from a soccer broadcast replay frame. The crop may be shown rotated by 90 degrees; mark what you see in the image as shown.

It shows the player of the USA team wearing number 10 (dark navy kit) {doing}, {phase}. {state} In a bicycle kick one arm reaches down toward the ground (the "reaching arm"); the other arm is the "other arm" (it may be hidden or flung out). One leg swings up and strikes the ball (the "kicking leg"); the other leg is the "trailing leg". Before the kick, these are the arm and leg that will do this; if that is not clear yet, give your best guess. A defender or other players may overlap or hide parts of him; mark only this player.

Mark these 17 points. Definitions:
- head: centre of the head.
- neck: the base of the neck, where the neck meets the line between the shoulders.
- reach_sho, reach_elb, reach_wri: shoulder joint, elbow joint and wrist of the reaching arm.
- other_sho, other_elb, other_wri: shoulder joint, elbow joint and wrist of the other arm.
- kick_hip, trail_hip: the hip joint (centre of the femoral head, where the thigh meets the pelvis; not the edge of the shorts and not mid-thigh), of the kicking leg and of the trailing leg.
- kick_knee, trail_knee: the knee joint centre.
- kick_ank, trail_ank: the ankle joint, at the level of the ankle bones (malleoli), not the boot.
- kick_toe, trail_toe: the tip of the boot.
- ball: the centre of the ball.

""" + mark.COORD_RULE + """
Give each point a status: "visible" (you can see it), "occluded" (hidden, but you can estimate where it is; give your best estimate) or "cannot_place" (no reasonable estimate; use null for xy). Use cannot_place rather than guessing wildly.

Reply with strict JSON only, no other text, in this form:
{{"points": {{"head": {{"xy": [x, y], "status": "visible"}}, "neck": {{...}}, ... all 17 names ...}}}}"""


def prompt_for(k):
    if k < 0:
        return PROMPT.format(doing="who goes on to perform a bicycle kick", phase="before ball contact (he may be standing, running or jumping)", state="He may still be on the ground or already in the air.")
    if k == 0:
        return PROMPT.format(doing="performing a bicycle kick", phase="at the moment of ball contact", state="His body is in the air.")
    return PROMPT.format(doing="performing a bicycle kick", phase="just after ball contact", state="He is in the air and starting to fall; after contact he falls onto his back.")


class Run:
    def __init__(self, out=HERE, models=None, views=VIEWS, offsets=OFFSETS, budget=BUDGET, workers=WORKERS, fake=False, sleep=time.sleep, players=None, decisions=True):
        self.out = Path(out); self.models = dict(MODELS if models is None else models)
        self.views, self.offsets = tuple(views), tuple(offsets)
        self.budget, self.workers, self.fake, self.sleep = budget, workers, fake, sleep
        self.raw = self.out / ("raw_dry" if fake else "raw"); self.cost_log = self.out / ("cost_dry.log" if fake else "cost.log")
        self.players = players or load_players()
        self.axis = json.load(open(ROOT / "experiments/first_kick/consensus/axis_check.json"))
        self.key, self.key_requests, self.lock = None, 0, threading.Lock()
        self.decisions, self.dmodels = decisions, dict(decide.DMODELS)
        self.draw = self.out / ("raw_decisions_dry" if fake else "raw_decisions"); self._skip = None

    # ---- crops
    def box(self, v, k):
        return self.players[v][str(k)]

    def crop_path(self, v, k, rot):
        return self.out / ("crops_dry" if self.fake else "crops") / f"{v}_{k:+d}_{rot}.png"

    def make_crop(self, v, k, rot):
        x, y, s = self.box(v, k)
        assert 0 <= x and 0 <= y and x + s <= 1920 and y + s <= 1080, (v, k, x, y, s)
        c = cv2.resize(cv2.imread(str(frame_png(v, k)))[y:y + s, x:x + s], (IMG, IMG), interpolation=cv2.INTER_LANCZOS4)
        if rot: c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
        p = self.crop_path(v, k, rot); p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), c, [cv2.IMWRITE_PNG_COMPRESSION, 3]); return p

    # ---- key and calls
    def get_key(self):
        """The one key request of this process. Main thread, before any worker starts."""
        with self.lock:
            if self.key is None:
                self.key_requests += 1; self.key = mark._ask_module().read_key()
            return self.key

    def total_cost(self):
        return sum(json.loads(l)["cost"] for l in self.cost_log.read_text().splitlines()) if self.cost_log.exists() else 0.0

    def api_reply(self, model, prompt_text, image):
        if self.fake:
            r = mark.fake_call(model, prompt_text)
            pts = {n: {"xy": [500, 500], "status": "visible"} for n in JOINTS}; pts["kick_toe"] = {"xy": None, "status": "cannot_place"}
            r = {"choices": [{"message": {"content": json.dumps({"points": pts})}}], "usage": {"cost": 0.0}}
        else:
            if self.key is None: raise RuntimeError("no key loaded: workers never ask for the key")
            m = mark._ask_module(); body = m.chat_body(self.models[model], prompt_text, [Path(image)]); r = None
            for attempt in range(10):
                if self.total_cost() >= self.budget - RETRY_MARGIN: raise RuntimeError("budget reached")
                r = m.call("chat/completions", self.key, body)
                if r.get("choices"): break
                msg = m.reply_text(r, self.key)
                with self.lock, open(self.out / "api_errors.log", "a") as f:
                    f.write(f"{time.strftime('%H:%M:%S')} {model} try {attempt}: {msg[:300]}\n")
                self.sleep(15 + 15 * attempt)
            if not r.get("choices"): raise RuntimeError("api failed")
        return str(r["choices"][0]["message"]["content"]), float((r.get("usage") or {}).get("cost") or 0.0)

    def ask(self, model, prompt_text, image, tag):
        text, c = self.api_reply(model, prompt_text, image)
        self.raw.mkdir(parents=True, exist_ok=True)
        (self.raw / f"{tag}.txt").write_text(text + f"\n\ncost: ${c:.4f}")
        with self.lock, open(self.cost_log, "a") as f:
            f.write(json.dumps({"tag": tag, "model": self.models[model], "cost": c}) + "\n")
        return text, c

    # ---- one job
    def tag(self, m, v, k, rot): return f"{m}__{v}__{k:+d}__{rot}"
    def job_file(self, m, v, k, rot): return self.raw / f"{self.tag(m, v, k, rot)}.json"

    def parse(self, model, v, k, rot, text):
        pts = mark.parse_json(text)["points"]; x0, y0, s = self.box(v, k); out = {}
        for n in JOINTS:
            e = pts.get(n)
            if not isinstance(e, dict) or e.get("xy") is None or e.get("status") == "cannot_place":
                out[n] = {"status": "cannot_place", "xy_grid": None}; continue
            xy = [float(e["xy"][0]), float(e["xy"][1])]
            if self.axis[model]["swap"]: xy = xy[::-1]
            if rot: xy = mark.rot_back(xy)
            out[n] = {"status": e.get("status", "visible"), "xy_grid": xy, "xy_frame": [x0 + xy[0] / 1000 * s, y0 + xy[1] / 1000 * s]}
        return out

    def one(self, job):
        m, v, k, rot = job; prompt = prompt_for(k); last = ""
        for attempt in range(3):
            tag = self.tag(*job) + (f"__retry{attempt}" if attempt else "")
            try:
                text, c = self.ask(m, prompt, self.crop_path(v, k, rot), tag)
                pts = self.parse(m, v, k, rot, text)
                self.job_file(*job).write_text(json.dumps({"points": pts, "tag": tag, "attempts": attempt + 1, "view": v, "offset": k, "frame": frame_of(v, k),
                                                           "box": self.box(v, k), "rot": rot, "model_id": self.models[m]}, indent=1))
                return (*job, "ok")
            except RuntimeError as e: return (*job, "API_PENDING " + str(e))
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as e: last = repr(e)[:200]
            except Exception as e: return (*job, "API_PENDING " + repr(e)[:200])
        return (*job, "UNPARSEABLE " + last)

    # ---- decisions (never block marking, never ask for the key)
    def dec_image(self, v, k):
        if v in CONTROLS:
            view, (x, y, s) = CONTROLS[v]
            c = cv2.resize(cv2.imread(str(frame_png(view, 0)))[y:y + s, x:x + s], (IMG, IMG), interpolation=cv2.INTER_LANCZOS4)
            p = self.out / ("crops_dry" if self.fake else "crops") / f"{v}.png"; p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), c); return p
        return self.crop_path(v, k, 0)

    def dec_jobs(self):
        crops = self.pairs() + [(c, 0) for c in CONTROLS]
        jobs = [(m, v, k, "fwd") for m in self.dmodels for v, k in crops]
        jobs += [(m, v, k, "rev") for m in self.dmodels for v, k in REV_SUBSET if v in self.views and k in self.offsets]
        jobs += [("jev", v, k, "box") for v, k in crops if "jev" in self.dmodels]   # box questions: Jev only, own request (a request fails as a whole)
        return jobs

    def dfile(self, j): return self.draw / f"{j[0]}__{j[1]}__{j[2]:+d}__{j[3]}.json"
    def dec_cost(self):
        return sum(json.loads(l)["cost"] for l in self.cost_log.read_text().splitlines() if '"tag": "decision__' in l) if self.cost_log.exists() else 0.0
    def dlog(self, msg):
        with self.lock, open(self.out / "decisions_errors.log", "a") as f: f.write(f"{time.strftime('%H:%M:%S')} {msg[:600]}\n")

    def decide_one(self, job):
        m, v, k, var = job; tag = f"decision__{m}__{v}__{k:+d}__{var}"
        try:
            body = decide.request_body(self.dmodels[m], self.dec_image(v, k), var == "rev", "box" if var == "box" else "main")
            for attempt in range(4):
                if self.total_cost() >= self.budget - RETRY_MARGIN or self.dec_cost() >= DEC_CAP: return (*job, "cap")
                if self.fake:
                    r = {"answers": {"player_box": {"type": "box", "box": {"top": .1, "bottom": .9, "left": .2, "right": .8}}} if var == "box" else {"player_present": {"type": "noul", "noul": 0.99}, **{f"leg_{j}": {"type": "choice", "choice": "visible", "probabilities": {"visible": .8, "hidden": .15, "out_of_frame": .05}} for j in decide.LEG}}, "usage": {"cost": 0.0}}
                else:
                    if self.key is None: raise RuntimeError("no key loaded: workers never ask for the key")
                    r = mark._ask_module().call("decisions", self.key, body)
                if isinstance(r.get("answers"), dict) and r["answers"]: break
                msg = json.dumps(r.get("error", r))[:500]; self.dlog(f"{tag} try {attempt}: {msg}")
                if "HTTP 400" in msg:  # request format problem: remember, do not retry, carry on with marking
                    self.draw.mkdir(parents=True, exist_ok=True); (self.draw / (self.dfile(job).stem + ".failed")).write_text(msg); return (*job, "failed_400")
                self.sleep(10 + 10 * attempt)
            else: return (*job, "pending")
            c = float((r.get("usage") or {}).get("cost") or 0.0)
            self.draw.mkdir(parents=True, exist_ok=True)
            self.dfile(job).write_text(json.dumps({"response": r, "summary": decide.summarise(r, var == "rev"), "tag": tag, "model_id": self.dmodels[m], "cost": c}, indent=1))
            with self.lock, open(self.cost_log, "a") as f: f.write(json.dumps({"tag": tag, "model": self.dmodels[m], "cost": c}) + "\n")
            return (*job, "ok")
        except BaseException as e:  # anything at all: log and carry on
            if isinstance(e, KeyboardInterrupt): raise
            self.dlog(f"{tag} exception {e!r}"); return (*job, "error")

    def skip_marker(self, m): return self.draw / f"{m}.skipped"

    def dec_pending(self):
        """decision requests still to do: no answer yet, not remembered as a format failure, model (or Jev box) not skipped by its probe."""
        return [j for j in self.dec_jobs() if not self.dfile(j).exists() and not (self.draw / (self.dfile(j).stem + ".failed")).exists()
                and not self.skip_marker(j[0]).exists() and not (j[3] == "box" and self.skip_marker(j[0] + "-box").exists())]

    def probe(self, jobs):
        """ONE request per model first (and one box request for Jev). A model whose probe fails is logged and skipped for this and later runs
        (delete experiments/first_kick/sequence/raw_decisions/<model>.skipped to retry); marking never waits on it."""
        out = []
        for m in self.dmodels:
            for kind in ("main", "box"):
                mine = [j for j in jobs if j[0] == m and (j[3] == "box") == (kind == "box")]
                tag = m if kind == "main" else f"{m}-box"
                if not mine: continue
                if self.skip_marker(tag).exists(): continue
                if kind == "main" and any(self.dfile(j).exists() for j in mine): continue   # an earlier run already got an answer from it
                if kind == "box" and any(self.dfile(j).exists() for j in mine): continue
                r = self.decide_one(mine[0])
                if r[4] != "ok":
                    self.draw.mkdir(parents=True, exist_ok=True); self.skip_marker(tag).write_text(r[4])
                    self.dlog(f"probe for {tag} failed ({r[4]}): skipped from now on"); print(f"decisions: {tag} probe failed ({r[4]}): skipped", flush=True)
        return out

    def decision_phase(self):
        jobs = self.dec_pending()
        if jobs: self.probe(jobs)
        jobs = self.dec_pending()
        if jobs:
            print(f"decisions: {len(jobs)} requests, cap ${DEC_CAP:.2f}", flush=True)
            with ThreadPoolExecutor(self.workers) as pool:
                res = list(pool.map(self.decide_one, jobs))
            from collections import Counter
            print("decisions:", dict(Counter(r[4] for r in res)), f"spent ${self.dec_cost():.3f}", flush=True)
        self._skip = None; sk = self.skip_set()
        (self.out / "decisions_skipped.json").write_text(json.dumps(sk, indent=1))
        for name, d in sk.items(): print(f"SKIPPED (not marked): {name}  P(present) by model {d['p_present']}", flush=True)

    # ---- the run
    def pairs(self): return pairs(self.views, self.offsets)

    def skip_set(self):
        if self._skip is None:
            self._skip = decide.skipped(self.draw, self.pairs()) if self.decisions else {}
        return self._skip

    def all_jobs(self):
        sk = self.skip_set()
        return [(m, v, k, rot) for m in self.models for v, k in self.pairs() for rot in (0, 90) if f"{v}{k:+d}" not in sk]

    def missing(self): return [self.tag(*j) for j in self.all_jobs() if not self.job_file(*j).exists()]

    def estimate(self):
        per = {}
        for l in (ROOT / "experiments/first_kick/consensus/cost.log").read_text().splitlines():
            d = json.loads(l); per.setdefault(d["model"], []).append(d["cost"])
        by = {}
        for m, *_ in [j for j in self.all_jobs() if not self.job_file(*j).exists()]: by[m] = by.get(m, 0) + 1
        return {m: (n, n * float(np.mean(per.get(self.models[m], [0.03])))) for m, n in by.items()}

    def dec_estimate(self):
        return DEC_EST * len(self.dec_pending()) if self.decisions else 0.0

    def run(self):
        for v, k in self.pairs():
            for rot in (0, 90): self.make_crop(v, k, rot)  # a bad box fails here, before any call
        self.raw.mkdir(parents=True, exist_ok=True)
        if not self.fake and ((self.decisions and self.dec_pending()) or [j for j in self.all_jobs() if not self.job_file(*j).exists()]):
            self.get_key()  # the one key request, main thread, before any worker exists
        if self.decisions: self.decision_phase()
        jobs = [j for j in self.all_jobs() if not self.job_file(*j).exists()]; total = len(self.all_jobs())
        if not jobs: print("nothing left to do"); return True
        est = self.estimate(); tot = sum(c for _, c in est.values()) + self.dec_estimate()
        print(f"{len(jobs)} of {total} jobs, estimate ${tot:.2f} ({', '.join(f'{m} {n} calls ${c:.2f}' for m, (n, c) in est.items())}); cap ${self.budget:.2f}, spent ${self.total_cost():.3f}", flush=True)
        if tot > self.budget: print("estimate exceeds the cap: not starting"); return False
        done, t0 = total - len(jobs), time.time()
        for _ in range(3):
            results = []
            with ThreadPoolExecutor(self.workers) as pool:
                for r in pool.map(self.one, jobs):
                    done += r[4] == "ok"; results.append(r)
                    print(f"[{done}/{total}] {r[0]} {r[1]} {r[2]:+d} rot {r[3]}: {r[4]}  total ${self.total_cost():.3f}  {time.time() - t0:.0f}s", flush=True)
            jobs = [j for j, r in zip(jobs, results) if r[4].startswith("API_PENDING")]
            if not jobs or self.total_cost() >= self.budget - RETRY_MARGIN: break
            self.sleep(0 if self.fake else 20)
        miss = self.missing(); print(f"missing {len(miss)}: {miss}", flush=True)
        return not miss


def parse_args(argv):
    opt = lambda n, d=None: argv[argv.index(n) + 1] if n in argv else d
    models = {s: MODELS[s] for s in opt("--models", ",".join(MODELS)).split(",")}
    kw = dict(models=models, decisions="--no-decisions" not in argv, fake="--dry" in argv, budget=float(opt("--budget", BUDGET)), workers=int(opt("--workers", WORKERS)),
              views=tuple(opt("--views", ",".join(VIEWS)).split(",")), offsets=tuple(int(x) for x in opt("--offsets", ",".join(map(str, OFFSETS))).split(",")))
    if opt("--out"): kw["out"] = opt("--out")
    return kw


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"; run = Run(**parse_args(sys.argv))
    if cmd == "plan":
        print(f"{len(run.all_jobs())} calls, {len(run.missing())} not yet done; cap ${run.budget:.2f}; models {run.models}")
        print("estimate (calls, $):", {m: (n, round(c, 2)) for m, (n, c) in run.estimate().items()})
        print(f"decisions: {len(run.dec_pending())} requests, assumed ${run.dec_estimate():.2f} (cap ${DEC_CAP})")
    elif cmd == "cost": print(f"${run.total_cost():.4f}")
    elif cmd == "all": sys.exit(0 if run.run() else 1)
    else: sys.exit("commands: plan | all | cost")
