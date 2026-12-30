"""Second, independent marking of the Ronaldo test set by a vision model (NOT run by the agent that wrote it).

  uv run -q python training/dataset/ronaldo_test/mark_model.py plan                 # what is left and what it should cost; no key, no network
  uv run -q python training/dataset/ronaldo_test/mark_model.py run                  # THE RUN: one 1Password prompt, then one call per picture
  uv run -q python training/dataset/ronaldo_test/mark_model.py run --model google/gemini-4-argon --cap 2.00
  uv run -q python training/dataset/ronaldo_test/mark_model.py cost                 # dollars spent so far (from cost.log)
  then: uv run -q python training/dataset/ronaldo_test/compare.py

Each crop in test/ is enlarged to ~768 px on its long side and sent alone, with a prompt that defines the 16 joints and anatomical
left/right. The prompt never contains the by-eye marks. The key is read ONCE per process, inside the user's helper
(~/.claude/skills/openrouter/scripts/ask.py, read_key), kept in a variable, never printed or written; any text that is saved is
scrubbed of it. Hard cost cap: a call is only made while (spent so far in cost.log + the estimate for that call) <= --cap, so the cap
holds across reruns. Raw answers are saved per picture in model_marks/raw/<name>.json; a picture whose saved answer parsed is
skipped on a rerun (resumable). Unreadable answers are retried up to twice per run. Exit code 0 only when every picture has a mark.
Outputs (all under training/dataset/ronaldo_test/model_marks/): enlarged/*.jpg (gitignored), raw/*.json, cost.log, model_marks.json.
"""
import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ASK = Path.home() / ".claude/skills/openrouter/scripts/ask.py"
DEFAULT_MODEL = "google/gemini-4-argon"
LONG_SIDE = 768
EST_PER_CALL = 0.02     # dollars; what argon cost per picture in this project's earlier runs (experiments/first_kick/sequence/early/mark_early.py)
DEFAULT_CAP = 2.00
J = ["head", "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
     "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_toe", "right_toe"]

PROMPT = """You are marking the body pose of ONE football player in a single picture, for a pose-estimation test set.

The player to mark: the Real Madrid player in the teal / dark turquoise kit (Cristiano Ronaldo, number 7) nearest the centre of the
picture. He may be running, jumping, upside down in an overhead (bicycle) kick, falling, lying on the ground or getting up. Ignore
every other person (opponents in black-and-white stripes, team-mates in the same teal kit further from the centre, referees, crowd).

The picture is {w} pixels wide and {h} pixels tall. Give every point as pixel coordinates in THIS picture: x from 0 at the left edge
to {w} at the right edge, y from 0 at the top edge to {h} at the bottom edge.

Mark these 16 joints:
- head: the centre of the head
- neck: the base of the neck, between the shoulders
- left_shoulder, right_shoulder: the shoulder joints
- left_elbow, right_elbow
- left_wrist, right_wrist
- left_hip, right_hip: the hip joints
- left_knee, right_knee
- left_ankle, right_ankle
- left_toe, right_toe: the tip of each boot

LEFT and RIGHT mean HIS OWN anatomical left and right, not the left and right side of the picture. Work them out from which way
his face, chest or back is turned (if you see his face and chest, his right side is usually on the picture's left; if you see his
back, his right side is usually on the picture's right; when he is upside down or lying, think it through from his body, not the
picture). Do not swap a limb just because it is on the other side of the picture.

For each joint also give a visibility v:
- 2 = clearly seen
- 1 = hidden (behind his own body, another player or motion blur) but you can still infer where it is; give your best position
- 0 = cannot be placed at all (for example outside the picture); then give x and y as null

Answer with ONLY a JSON object, no other text, exactly in this form:
{{"joints": {{"head": {{"x": 0, "y": 0, "v": 2}}, "neck": {{"x": 0, "y": 0, "v": 2}}, ... all 16 names ...}}}}
"""


def ask_module():
    spec = importlib.util.spec_from_file_location("openrouter_ask", ASK)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def parse(text, scale, w, h):
    """Model JSON in enlarged-picture pixels (picture w x h) -> {joint: {"x","y","v"}} in crop pixels, or None if unreadable."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m: return None
    try: d = json.loads(m.group(0))
    except ValueError: return None
    js = d.get("joints", d)
    if not isinstance(js, dict) or not all(n in js for n in J): return None
    out = {}
    for n in J:
        p = js[n] if isinstance(js[n], dict) else {}
        try: v = int(p.get("v", 0))
        except (TypeError, ValueError): v = 0
        x, y = p.get("x"), p.get("y")
        if v not in (1, 2) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)) or not (-0.05 * w <= x <= 1.05 * w and -0.05 * h <= y <= 1.05 * h):
            out[n] = {"x": None, "y": None, "v": 0}
        else:
            out[n] = {"x": round(x / scale, 1), "y": round(y / scale, 1), "v": v}
    return out


class Run:
    def __init__(self, model=DEFAULT_MODEL, cap=DEFAULT_CAP, out=None, images=None, est=EST_PER_CALL, ask=None, log=print):
        self.model, self.cap, self.est, self.log = model, float(cap), float(est), log
        self.out = Path(out) if out else HERE / "model_marks"
        self.images = Path(images) if images else HERE / "test"
        self.raw, self.big = self.out / "raw", self.out / "enlarged"
        self._ask, self._key, self.key_reads, self.calls = ask, None, 0, 0

    # --- helper and key: loaded lazily, key read at most once per process ---
    def ask(self):
        if self._ask is None: self._ask = ask_module()
        return self._ask

    def key(self):
        if self._key is None:
            self._key = self.ask().read_key(); self.key_reads += 1
        return self._key

    def scrub(self, text):
        return text.replace(self._key, "[key]") if (self._key and isinstance(text, str)) else text

    # --- bookkeeping ---
    def pictures(self):
        return sorted(p.name for p in self.images.glob("*.jpg"))

    def done(self, name):
        f = self.raw / (Path(name).stem + ".json")
        return f.exists() and json.load(open(f)).get("ok") is True

    def todo(self):
        return [n for n in self.pictures() if not self.done(n)]

    def spent(self):
        f = self.out / "cost.log"
        return sum(json.loads(l)["cost"] for l in open(f) if l.strip()) if f.exists() else 0.0

    def enlarge(self, name):
        im = cv2.imread(str(self.images / name)); h, w = im.shape[:2]; s = LONG_SIDE / max(h, w)
        big = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        self.big.mkdir(parents=True, exist_ok=True); p = self.big / name
        cv2.imwrite(str(p), big, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return p, big.shape[1] / w, big.shape[1], big.shape[0]

    # --- one picture ---
    def one(self, name):
        p, scale, bw, bh = self.enlarge(name)
        prompt = PROMPT.format(w=bw, h=bh)
        ask = self.ask()
        for attempt in range(3):
            if self.spent() + self.est > self.cap:
                return "CAP"
            body = ask.chat_body(self.model, prompt, [p])
            t0 = time.time()
            try:
                reply = ask.call("chat/completions", self.key(), body)
            except Exception as e:     # network trouble: no answer, nothing billed that we know of
                reply = {"error": {"message": self.scrub(f"{type(e).__name__}: {e}")}}
            self.calls += 1
            cost = reply.get("usage", {}).get("cost") if isinstance(reply.get("usage"), dict) else None
            billed = float(cost) if isinstance(cost, (int, float)) else (self.est if reply.get("choices") else 0.0)
            self.out.mkdir(parents=True, exist_ok=True)
            with open(self.out / "cost.log", "a") as f:
                f.write(json.dumps({"image": name, "model": self.model, "cost": billed, "reported": cost is not None, "t": round(time.time(), 1)}) + "\n")
            text = reply["choices"][0]["message"]["content"] if reply.get("choices") else None
            pts = parse(text, scale, bw, bh) if text else None
            rec = {"ok": pts is not None, "image": name, "model": self.model, "attempt": attempt + 1, "scale": round(scale, 5),
                   "enlarged_size": [bw, bh], "seconds": round(time.time() - t0, 1), "cost": billed,
                   "answer": self.scrub(text), "error": self.scrub(json.dumps(reply.get("error"))) if reply.get("error") else None,
                   "joints": pts}
            self.raw.mkdir(parents=True, exist_ok=True)
            f = self.raw / (Path(name).stem + ".json")
            if pts is not None or not self.done(name):
                json.dump(rec, open(f, "w"), indent=1)
            if pts is not None:
                return "ok"
        return "UNREADABLE"

    def collect(self):
        res = {}
        for f in sorted(self.raw.glob("*.json")):
            d = json.load(open(f))
            if d.get("ok"): res[d["image"]] = {"model": d["model"], "joints": d["joints"]}
        json.dump({"note": "Joints placed by a vision model from the enlarged crop, mapped back to crop pixels of test/<image>.",
                   "keypoints": J, "images": res}, open(self.out / "model_marks.json", "w"), indent=1)
        return res

    def run(self):
        left = self.todo()
        if not left:
            self.log(f"nothing left to do ({len(self.pictures())} pictures marked)"); self.collect(); return True
        need = len(left) * self.est
        self.log(f"{len(left)} of {len(self.pictures())} pictures to mark with {self.model}; estimate ${need:.2f} "
                 f"(${self.est}/call), spent ${self.spent():.3f}, cap ${self.cap:.2f}")
        if self.spent() + self.est > self.cap:
            self.log(f"cost cap ${self.cap:.2f} already reached (spent ${self.spent():.3f}): nothing sent. Raise --cap to continue."); return False
        self.key()   # the one key request, before any call
        for i, name in enumerate(left, 1):
            r = self.one(name)
            self.log(f"[{i}/{len(left)}] {name}: {r}  spent ${self.spent():.3f}")
            if r == "CAP":
                self.log(f"cost cap ${self.cap:.2f} reached: stopping. Raise --cap and rerun to continue (finished pictures are kept)."); break
        self.collect()
        miss = self.todo(); self.log(f"missing {len(miss)}" + (f": {miss}" if miss else ""))
        return not miss


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "run", "cost"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--cap", type=float, default=DEFAULT_CAP, help="hard limit in dollars for everything logged in cost.log")
    ap.add_argument("--est", type=float, default=EST_PER_CALL, help="assumed dollars per call, used for the cap check")
    ap.add_argument("--out"); ap.add_argument("--images")
    a = ap.parse_args(argv)
    r = Run(model=a.model, cap=a.cap, out=a.out, images=a.images, est=a.est)
    if a.command == "plan":
        n = len(r.todo())
        print(f"{n} of {len(r.pictures())} pictures left for {a.model}; expected ${n * a.est:.2f} at ${a.est}/call "
              f"(+ retries for unreadable answers), spent so far ${r.spent():.3f}, cap ${a.cap:.2f}")
        return 0
    if a.command == "cost":
        print(f"${r.spent():.4f}"); return 0
    return 0 if r.run() else 1


if __name__ == "__main__":
    sys.exit(main())
