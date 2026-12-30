"""kick3d-pick and kick3d-contact (hosted) against the live chain's stored picks and contact frames, and against truth where there is one.
    KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/compare_shots.py [ask | table]"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import clips
import hosted

STORE = clips.OUT / "shots"
IN_SHOTS_JSON = {"ronaldo": "ronaldo", "pulisic": "pulisic", "seriea": "seriea", "yamal": "yamal", "bellingham": "yfb", "vinicius": "pfof"}      # De Bruyne: none (training/labels/shots.json only repeats the chain's own frames)


def truth(clip):
    """Contact frames known apart from the live chain."""
    if clip == "yamal" or clip == "seriea":
        path = {"yamal": "7fq5/truth/7fq5-PfVlCg.json", "seriea": "4ow3/truth/4ow3pfN9g88.json"}[clip]
        return [s["contact_frame"] for s in json.loads((clips.ROOT.parent / "experiments/fresh" / path).read_text())["shots"] if s.get("contact_frame") is not None]
    if clip in ("ronaldo", "pulisic"):
        return [s["contact"] for s in json.loads((clips.ROOT.parent / "training/labels/shots.json").read_text())["shots"] if s["clip"] == clip]
    return []


def ask(clip):
    d = clips.prepare(clip)
    sheets = clips.folder(clip) / "sheets"
    kept = STORE / (clip + "_pick.json")
    if not kept.is_file():
        rows, s = hosted.run("kick3d-pick", {"sheets": [hosted.image(sheets / ("shot_%d.jpg" % x["n"])) for x in d["shots"]], "shots": [{k: v for k, v in x.items() if k != "frames"} for x in d["shots"]], "fps": d["fps"]})
        kept.write_text(json.dumps(dict(rows=rows, seconds=s)))
    live = {e["shot"] for e in clips.events(clip) if e["step"] == "pick" and e["picked"]}
    here = {p["shot"] for r in json.loads(kept.read_text())["rows"] for p in r.get("picks") or [] if p["picked"]}
    print(clip, "live", sorted(live), "hosted", sorted(here), flush=True)

    def one(n):
        kept = STORE / ("%s_%d.json" % (clip, n))
        if not kept.is_file():
            rows, s = hosted.run("kick3d-contact", {"sheet": [hosted.image(clips.OUT / "sheets" / clip / ("coarse_%d.jpg" % n))], "frames": [d["shots"][n]["frames"]]})
            kept.write_text(json.dumps(dict(chat_frame=rows[0]["frame"], chat_confidence=rows[0]["confidence"], decision_frame=None, decision_jump=None, seconds=s)))      # the decision answers are from a first version of the Workflow that asked both
    with ThreadPoolExecutor(4) as pool:
        for n, job in [(n, pool.submit(one, n)) for n in sorted(live | here)]:
            try:
                job.result()
            except (RuntimeError, OSError) as error:
                print("failed", clip, n, str(error)[:300], flush=True)


def table():
    print("| Clip | shots | picked live | picked hosted | only live | only hosted | known kicks missed (live, hosted) | pick s | coarse contact, chat model: frames from truth (middle, worst), n | within one tile | decision model: same | from the live frame, chat (middle, worst), n | live chain: frames from truth | contact s |\n" + "|---" * 14 + "|")
    for clip in clips.NAME:
        d, ev = clips.prepare(clip), clips.events(clip)
        shots = d["shots"]
        live = {e["shot"] for e in ev if e["step"] == "pick" and e["picked"]}
        frame = {e["shot"]: e["frame"] for e in ev if e["step"] == "contact"}
        kept = json.loads((STORE / (clip + "_pick.json")).read_text())
        here = {p["shot"] for r in kept["rows"] for p in r.get("picks") or [] if p["picked"]}
        known = {next(s["n"] for s in shots if s["start"] <= t <= s["end"]): t for t in truth(clip)}
        got = {n: json.loads((STORE / ("%s_%d.json" % (clip, n))).read_text()) for n in live | here if (STORE / ("%s_%d.json" % (clip, n))).is_file()}
        gap = lambda n: (shots[n]["end"] - shots[n]["start"] + 1) / clips.SPREAD       # noqa: E731

        def off(key, against):
            e = [(abs(got[n][key] - t), gap(n)) for n, t in against.items() if t is not None and n in got and got[n][key] is not None]
            return ("%.0f, %.0f, n %d" % (np.median([a for a, _ in e]), max(a for a, _ in e), len(e)), "%d of %d" % (sum(a <= g for a, g in e), len(e))) if e else ("-", "-")
        fine = [abs(frame[n] - t) for n, t in known.items() if frame.get(n) is not None]
        a, b = off("chat_frame", known)
        c, e = off("decision_frame", known)
        print("| %s | %d | %d | %d | %s | %s | %s | %.0f | %s | %s | %s, %s | %s | %s | %.1f |" % (
            clips.NAME[clip], len(shots), len(live), len(here), sorted(live - here) or "-", sorted(here - live) or "-", "%s, %s" % (sorted(set(known) - live) or "none", sorted(set(known) - here) or "none") if known else "no truth",
            kept["seconds"], a, b, c, e, off("chat_frame", frame)[0], "%.0f, %.0f, n %d" % (np.median(fine), max(fine), len(fine)) if fine else "-", np.median([g["seconds"] for g in got.values()])))
        for n in sorted(got):
            print("    ", clip, n, "truth", known.get(n), "live", frame.get(n), "chat", got[n]["chat_frame"], got[n]["chat_confidence"], "decision", got[n]["decision_frame"], got[n]["decision_jump"], "tile %.0f" % gap(n), file=sys.stderr)


if __name__ == "__main__":
    STORE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["table"]:
        table()
    else:
        for c in clips.NAME:
            try:
                ask(c)
            except (RuntimeError, OSError) as error:
                print("failed", c, str(error)[:900], flush=True)
