"""work/report_*.json and work/threed_*.json -> results.json, and the README's table on the screen.   pipeline/workflow/.venv/bin/python -B training/ball_detector/results.py"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = HERE / "work"; load = lambda p: json.loads(p.read_text())
ROWS = [("Serie A", "seriea", "f1b"), ("Bellingham", "yfb", "f1b"), ("Pulisic", "pulisic", "f1b"), ("Vinicius", "pfof", "f2b"), ("De Bruyne", "rnvd", "f2b"), ("Ronaldo", "ronaldo", "f2b"), ("Yamal", "yamal", "all")]
sam = load(W / "report_sam.json"); out = dict(cut=.5, picture="square crop round the kicker", rows=[], all_scores={}, threed={}, training=[])
for name, c, tag in ROWS:
    a, s = load(W / ("report_%s_crop.json" % tag))[c], sam[c]; d, q = a["0.5"], s["0.5"]; share, con = d["found"] / d["pictures"], d["contact_found"] / d["contact"]
    row = dict(clip=name, model=tag, detector=d, at_03=a["0.3"], sam3=q, seconds=a["seconds_median"], holds_but_for_false_alarms=share >= .73 and con >= .8, holds=share >= .73 and con >= .8 and d["with_false_alarm"] <= q["with_false_alarm"]); out["rows"].append(row)
    print("| %s | %d | %d of %d | %d of %d (%d%%) | %d | %d of %d, %d of %d, %d | %s |" % (name, d["pictures"], d["contact_found"], d["contact"], d["found"], d["pictures"], round(100 * share), d["with_false_alarm"], q["contact_found"], q["contact"], q["found"], q["pictures"], q["with_false_alarm"], row["holds"] or ("but for false alarms" if row["holds_but_for_false_alarms"] else "no")))
for f in sorted(W.glob("report_*.json")): out["all_scores"][f.stem[7:]] = {c: {k: v for k, v in d.items() if k in ("0.3", "0.5", "0.7", "seconds_median")} for c, d in load(f).items()}
for f in sorted(W.glob("threed_*.json")): out["threed"][f.stem[7:]] = load(f)
out["training"] = [{k: t.get(k) for k in ("fold", "version", "model", "epochs", "augmentation", "started", "status", "models")} for t in load(HERE / "run.json")["trainings"]]
out["sam3_calls"] = dict(labels=sum(1 for _ in (W / "sam_calls.jsonl").open()), three_d=len(list((W / "sam3d").iterdir())) - len(list((HERE.parents[1] / "pipeline/live/out/ball-check/cache").iterdir())))
(HERE / "results.json").write_text(json.dumps(out, indent=1)); print(out["sam3_calls"])
