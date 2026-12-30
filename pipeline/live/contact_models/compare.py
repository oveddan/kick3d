"""The rough search for the contact frame, asked of two models; the exact step after it is pipeline/live/contact.py's own, unchanged.
    D  Gemini Decision 2, as the live chain does it        A  Gemini 4 Argon, the same frames and question in one chat request
KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python -B pipeline/live/contact_models/compare.py run CLIP[,CLIP..] RUN[,RUN..]   (RUN is 1 or 2; paid; kept answers are not asked again)
pipeline/workflow/.venv/bin/python -B pipeline/live/contact_models/compare.py table   (free)"""
import base64
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent), str(ROOT / "workflows_hosted/contact_exact"), str(ROOT / "workflows_hosted")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import clips  # noqa: E402
import contact  # noqa: E402
import models  # noqa: E402
import shots as kept_shots  # noqa: E402

OUT, RESULTS = HERE / "out", HERE / "results.json"
CAP, MOST_CALLS = 7.5, 1900         # dollars and calls over all invocations; calls already under way may still add to it (the limit set for it is 8 and 2,000)
AT_ONCE = 8
DEVELOPED_ON = ("yamal", "pulisic", "ronaldo")

# Written once, before any score was seen. The first and third sentences are contact.py's own words for the decision model.
ARGON = """Frames from one shot of a football (soccer) video, in time order. In this shot a player makes the main kick, usually a shot at goal.
The %d pictures are, in this order, frames %s.
For each frame N: in frame N, has the shot at goal (the main kick) already been struck (the kicker's foot has already hit the ball)? Give the probability that the answer is yes.
Reply with strict JSON only: {"answers": {"<frame number>": number 0..1, ...}} with one entry for every frame."""


class Stop(Exception):
    pass


class Budget:
    """Dollars and calls over every invocation, kept in out/calls.jsonl."""
    lock, stop = threading.Lock(), None

    def __init__(self):
        self.log = OUT / "calls.jsonl"
        rows = [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.is_file() else []
        self.spent, self.calls = sum(r["cost"] or 0 for r in rows), len(rows)


class Counted(models.Models):
    """pipeline/live/models.py with a common budget. One instance per shot, arm and run."""

    def __init__(self, budget):
        super().__init__(CAP)
        self.budget, self.rows = budget, []

    def _post(self, path, body, tag, timeout):
        b = self.budget
        with b.lock:
            if b.stop or b.spent >= CAP or b.calls >= MOST_CALLS:
                b.stop = b.stop or "limit reached: $%.2f, %d calls" % (b.spent, b.calls)
                raise models.ModelError(b.stop)
            b.calls += 1
        before, t, error = self.spent, time.time(), None
        try:
            return super()._post(path, body, tag, timeout)
        except (models.ModelError, OSError) as e:
            error = str(e)[:300]
            if getattr(e, "refused", False) or "HTTP 429" in error or "HTTP 402" in error:
                b.stop = "refused: POST %s: %s" % (models.API + path, error)
            raise
        finally:
            row = dict(tag=tag, model=body["model"], seconds=round(time.time() - t, 2), cost=self.spent - before, error=error)
            self.rows.append(row)
            with b.lock:
                b.spent += row["cost"]
                with open(b.log, "a") as f:
                    f.write(json.dumps(row) + "\n")


class Argon(Counted):
    """decide() answered by the chat model. contact.py calls it with the decision model's frames and questions; the pictures are taken out of them."""

    def decide(self, state, questions, tag, **_):
        pictures = [cv2.imdecode(np.frombuffer(base64.b64decode(s["image_url"]["url"].split(",", 1)[1]), np.uint8), 1) for s in state if isinstance(s, dict)]
        frames = list(questions)
        assert len(frames) == len(pictures)

        def check(d):
            p = {f: float(d["answers"][f]) for f in frames}
            if not all(0 <= v <= 1 for v in p.values()):
                raise ValueError("not a probability")
            return p
        return self.ask(ARGON % (len(frames), ", ".join(frames)), pictures, tag, check, **contact.LOW)


def one(budget, s, arm, run):
    m, trace, t = (Counted if arm == "D" else Argon)(budget), {}, time.time()
    try:
        c = contact.find("direct", kept_shots.film(s["clip"]), m, (s["a"], s["b"]), s["n"], trace, s["about"])
    except Exception as error:  # noqa: BLE001  (as pipeline/live/run.py: a shot that breaks gives no frame)
        if budget.stop:
            raise Stop(budget.stop)
        c = {"frame": None, "confidence": None, "why": "failed: %s" % str(error)[:200]}
    if budget.stop and any(r["error"] for r in m.rows):
        raise Stop(budget.stop)
    part = lambda key, rough: round(sum(r[key] for r in m.rows if r["tag"].endswith("_coarse") == rough), 6)      # noqa: E731
    reference = s["truth"]
    return dict(clip=s["clip"], n=s["n"], arm=arm, run=run, reference=reference, weak=s["clip"] in kept_shots.WEAK, developed_on=s["clip"] in DEVELOPED_ON,
                rough=trace.get("centre"), final=c["frame"], confidence=c["confidence"], why=c["why"], seconds=round(time.time() - t, 2),
                rough_seconds=part("seconds", True), cost=round(m.spent, 6), rough_cost=part("cost", True), calls=len(m.rows), failed_calls=[r["error"] for r in m.rows if r["error"]],
                answers=trace.get("coarse"))


def load():
    return json.loads(RESULTS.read_text()) if RESULTS.is_file() else []


def run(names, runs):
    OUT.mkdir(exist_ok=True)
    budget, rows = Budget(), load()
    done = {(r["clip"], r["n"], r["arm"], r["run"]) for r in rows}
    jobs = []
    for clip in names:
        kept_shots.film(clip)
        jobs += [(s, arm, k) for k in runs for s in kept_shots.shots(clip) for arm in "DA" if (clip, s["n"], arm, k) not in done]
    before = budget.spent
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for job in [pool.submit(one, budget, *j) for j in jobs]:
            try:
                rows.append(job.result())
            except Stop:
                pass
    rows.sort(key=lambda r: (list(clips.NAME).index(r["clip"]), r["n"], r["arm"], r["run"]))
    RESULTS.write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n")
    print("%d jobs, $%.3f now, $%.3f and %d calls in all%s" % (len(jobs), budget.spent - before, budget.spent, budget.calls, "; STOPPED, " + budget.stop if budget.stop else ""))


def near(a, b, d):
    return a is not None and b is not None and abs(a - b) <= d


def line(name, rows):
    out = [name]
    for arm in "DA":
        for k in sorted({r["run"] for r in rows}):
            r = [x for x in rows if x["arm"] == arm and x["run"] == k]
            ref = [x for x in r if x["reference"] is not None]
            out.append("%s%d: rough %d/%d, final %d/%d, none %d/%d, %.0f s, $%.3f" % (
                arm, k, sum(near(x["rough"], x["reference"], 10) for x in ref), len(ref), sum(near(x["final"], x["reference"], 2) for x in ref), len(ref),
                sum(x["final"] is None for x in r), len(r), statistics.median(x["seconds"] for x in r), sum(x["cost"] for x in r) / len(r)))
    at = {(x["clip"], x["n"], x["arm"], x["run"]): x["final"] for x in rows}
    def same(p, q):
        pairs = [(at[c, n, *p], at[c, n, *q]) for c, n in {k[:2] for k in at} if (c, n, *p) in at and (c, n, *q) in at]
        return "%d/%d" % (sum(near(a, b, 2) or (a is None and b is None) for a, b in pairs), len(pairs))
    out.append("agree D1-A1 %s, D2-A2 %s, D1-D2 %s, A1-A2 %s" % (same(("D", 1), ("A", 1)), same(("D", 2), ("A", 2)), same(("D", 1), ("D", 2)), same(("A", 1), ("A", 2))))
    return "\n  ".join(out)


def table():
    rows = load()
    for clip in clips.NAME:
        r = [x for x in rows if x["clip"] == clip]
        if r:
            print(line(clips.NAME[clip] + (" (developed on)" if clip in DEVELOPED_ON else ""), r))
    strong = [x for x in rows if x["reference"] is not None and not x["weak"]]
    if strong:
        print(line("All reliable reference frames", strong))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run([c for c in sys.argv[2].split(",")], [int(k) for k in sys.argv[3].split(",")])
    table()
