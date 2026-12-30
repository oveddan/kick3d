"""Score an events file against a hand-labelled answer key, by the rules of experiments/fresh/7fq5/score.py. Never used by run.py.

    python3 pipeline/live/score.py pipeline/live/out/<name>/events.jsonl experiments/fresh/<name>/truth/<name>.json
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "step1" / "bench"))
from score import match, tolerance_frames  # noqa: E402

events = [json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines()]
truth = json.loads(Path(sys.argv[2]).read_text())
last = lambda step: {e["shot"]: e for e in events if e["step"] == step}      # noqa: E731
shots = [e for e in events if e["step"] == "cuts" and not e.get("partial")][-1]["shots"]
pick, contact, camera, done = last("pick"), last("contact"), last("camera"), events[-1]

pred = [{"first": s[0], "last": s[0]} for s in shots[1:]]
m = match(truth["transitions"], pred, tolerance_frames(truth["fps"]))
print("cuts    %d of %d found, %d false alarms" % (len(m), len(truth["transitions"]), len(pred) - len(m)))


def true_shot(s):
    """The labelled shot this one overlaps most."""
    return max(range(len(truth["shots"])), key=lambda i: min(s[1], truth["shots"][i]["end"]) - max(s[0], truth["shots"][i]["start"]))


pairs = {i: true_shot(s) for i, s in enumerate(shots)}
kicks = {i for i, t in enumerate(truth["shots"]) if t["shows_kick"]}
yes = {i for i, e in pick.items() if e["picked"]}
print("picker  %d of %d kick shots picked, %d picked without a kick" % (len(kicks & {pairs[i] for i in yes}), len(kicks), sum(pairs[i] not in kicks for i in yes)))
good, given = set(), 0
for i in sorted(yes):
    t, c, k = truth["shots"][pairs[i]], contact.get(i, {}), camera.get(i, {})
    f, ref = c.get("frame"), t["contact_frame"]
    e = None if f is None or ref is None else f - ref
    given += f is not None
    if e is not None and abs(e) <= (2 if t["slow_motion"] else 1):
        good.add(i)
    print("  shot %2d %-32s kicker %4s px  contact %5s, error %4s%s  camera %s" % (
        i, (t.get("angle") or t["kind"])[:32], t.get("kicker_height_px"), f, e, " ok " if i in good else " -- ",
        "accepted %s %s at %+d" % (k["method"], k["score"], k["from_contact"]) if k.get("accepted") else "refused (%s)" % "; ".join(k.get("why") or [])[:60]))
print("contact %d of %d kick shots on target; %d frames given" % (len(good), len(kicks), given))
print("camera  %d of %d picked shots accepted (not checked for correctness)" % (sum(k["accepted"] for k in camera.values()), len(yes)))
usable = set(done["usable_shots"])
print("usable  %d shots: %s; with a contact frame on target: %d" % (len(usable), sorted(usable), len(usable & good)))
print("time %.1f s, cost $%.4f, last event of each step %s" % (done["seconds"], done["cost_usd"], done.get("last_event_of_step")))
