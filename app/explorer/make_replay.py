"""python3 app/explorer/make_replay.py  -> app/explorer/replays/7fq5.events.jsonl

Turns the stored results of one real run (experiments/fresh/7fq5/run/result.json) into the live event format.
The results are real. The TIMES ARE MADE UP: the stored run did not record when each answer arrived.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "experiments/fresh/7fq5/run/result.json"
CUTS, PICKS, CONTACTS, CAMERAS = (0.4, 8.0), (8.0, 18.0), (18.0, 28.0), (28.0, 43.0)      # seconds, staged
AT_CONTACT = 2      # frames: a shot counts as usable for 3D only if its accepted camera is this close to its contact frame


def spread(span, n):
    """n arrival times in (a, b], slightly uneven so they do not tick like a metronome"""
    a, b = span
    step = (b - a) / n
    return [round(a + step * (i + 1) - (0.35 * step if i % 3 == 1 and i < n - 1 else 0), 2) for i in range(n)]


def main():
    R = json.loads(RUN.read_text())
    frames, events = R["n_frames"], []
    shots = [[s["start"], s["end"], s["cut"]] for s in R["step1"]["shots_used"]]
    a, b = CUTS
    for i, s in enumerate(shots):      # a shot is known once the scan has passed its end
        last = i == len(shots) - 1
        events.append(dict(t=round(a + (b - a) * (s[1] + 1) / frames, 2), step="cuts", shots=shots[:i + 1], partial=not last))
    picks = R["step2"]["shots"]
    for t, p in zip(spread(PICKS, len(picks)), picks):
        events.append(dict(t=t, step="pick", shot=p["shot"], picked=p["picked"], kind=p["kind"], description=p["description"]))
    contacts = {}
    for t, s in zip(spread(CONTACTS, len(R["step3"]["shots"])), R["step3"]["shots"]):
        run = next((r for r in s["runs"] if r["frame"] is not None), None)       # run 1 is the chosen one when it answered
        contacts[s["shot"]] = run and run["frame"]
        events.append(dict(t=t, step="contact", shot=s["shot"], frame=contacts[s["shot"]], confidence=run and run["confidence"],
                           method=f"vision model, run {run['run']} of {len(s['runs'])}" if run else f"no answer in {len(s['runs'])} runs"))
    usable = []
    for t, (shot, contact) in zip(spread(CAMERAS, len(contacts)), contacts.items()):
        tries = [c for c in R["step4"] if c["shot"] == shot]
        good = [c for c in tries if c["accepted"]]
        e = dict(t=t, step="camera", shot=shot, frame=None, accepted=False, camera=None, score=None)
        if good:
            c = min(good, key=lambda c: abs(c["frame"] - contact))
            e.update(frame=c["frame"], accepted=True, camera=c["camera"], score=c["score"], method=c["method"])
            if abs(c["frame"] - contact) <= AT_CONTACT:
                usable.append(shot)
        elif tries:
            e["frame"] = contact
        else:
            e["reason"] = "not tried"
        events.append(e)
    end = CAMERAS[1] + 0.5
    events.append(dict(t=end, step="done", seconds=end, cost_usd=round(R["cost"]["step2_usd"] + R["cost"]["step3_usd"], 2), usable_shots=usable))
    head = dict(t=0, step="replay_of", video="video/7fq5-PfVlCg/source.f299.mp4", frames=frames, fps=R["fps"], timing="staged")
    out = HERE / "replays/7fq5.events.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps(e) + "\n" for e in [head] + events))
    print(out.name, len(events), "events; contacts", contacts, "; usable", usable)


if __name__ == "__main__":
    main()
