"""How many of our frames have a camera the live chain accepted, to make pitch labels from. Reads stored runs only.   python3 -B count_frames.py"""
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "live/out"
runs = sorted(OUT.glob("**/events.jsonl"))
clip_of = lambda p: next((c for c in ("yamal", "pulisic", "ronaldo", "seriea", "bellingham", "debruyne", "vinicius") if c in str(p.relative_to(OUT)).lower()), str(p.relative_to(OUT).parent))      # noqa: E731
named = {c: (OUT / "cam-check-yamal" if c == "yamal" else OUT / "cam-diagnosis/body-after" / c) for c in ("yamal", "pulisic", "ronaldo", "seriea", "bellingham", "debruyne", "vinicius")}


def read(folder):
    rows = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines() if x.strip()]
    cams = {e["shot"]: e for e in rows if e.get("step") == "camera"}
    return {s: (e["frame"], e.get("method")) for s, e in cams.items() if e.get("accepted")}, len(cams), rows


out = {}
for c, f in named.items():
    good, n, rows = read(f)
    out[c] = {"shots_tried": n, "accepted": {s: list(v) for s, v in good.items()}, "steps_in_file": sorted({str(e.get("step")) for e in rows})}
every = defaultdict(set)
for p in runs:
    try:
        good, _, _ = read(p.parent)
    except (ValueError, KeyError):
        continue
    for s, (frame, method) in good.items():
        every[clip_of(p)].add((s, frame, method))
for c, v in every.items():
    out.setdefault(c, {})["frames_in_any_stored_run"] = len({(f) for _, f, _ in v}); out[c]["shots_in_any_stored_run"] = len({s for s, _, _ in v})
(HERE / "out/count_frames.json").write_text(json.dumps(out, indent=1))
for c, v in out.items():
    print(c, v.get("shots_tried"), "accepted", len(v.get("accepted", {})), v.get("accepted"), "any run: frames", v.get("frames_in_any_stored_run"), "shots", v.get("shots_in_any_stored_run"))
