"""Last night's models (v9) beside the ones trained on redrawn boxes (v10) -> results_v10.json, and the README's tables on the screen.   pipeline/workflow/.venv/bin/python -B training/ball_detector/results_v10.py"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = HERE / "work"; load = lambda p: json.loads(p.read_text())
ROWS = [("Serie A", "seriea", "f1b"), ("Bellingham", "yfb", "f1b"), ("Pulisic", "pulisic", "f1b"), ("Vinicius", "pfof", "f2b"), ("De Bruyne", "rnvd", "f2b"), ("Ronaldo", "ronaldo", "f2b"), ("Yamal", "yamal", "all")]
NEW = dict(f1b="f1v10", f2b="f2v10", all="allv10"); out = dict(cut=.5, rows=[], threed=[], training=load(HERE / "run_v10.json")["trainings"])
RUNS = [("Yamal, run 1", "yamal", "all"), ("Yamal, run 2", "yamal_ours", "all"), ("Ronaldo", "ronaldo", "f2b"), ("Serie A, `seriea_seq`", "seriea", "f1b"), ("Serie A, `all-clips/seriea`", "seriea_all", "f1b"), ("Bellingham, `bellingham-run1`", "bellingham", "f1b"), ("Pulisic, hand-checked cameras", "pulisic", "f1b"), ("De Bruyne, `debruyne-clean`", "debruyne_clean", "f2b")]
rep = lambda tag, ref: load(p) if (p := W / ("report_%s%s.json" % (tag, ref))).exists() else {}
for ref in ("", "_ref2"):
    print("\nreferences:", "last night's" if not ref else "redrawn"); sam = rep("sam", ref)
    for name, c, tag in ROWS:
        a, b, s = rep(tag + "_crop", ref).get(c), rep(NEW[tag] + "_crop", ref).get(c), sam.get(c)
        if not a or not b: continue
        cell = lambda d: "%d of %d, %d of %d, %d" % (d["contact_found"], d["contact"], d["found"], d["pictures"], d["with_false_alarm"]); print("| %s | %s | %s | %s |  near %d/%d -> %d/%d; at 0.3: %s -> %s" % (name, cell(a["0.5"]), cell(b["0.5"]), cell(s["0.5"]), a["0.5"]["near_found"], a["0.5"]["near"], b["0.5"]["near_found"], b["0.5"]["near"], cell(a["0.3"]), cell(b["0.3"])))
        out["rows"].append(dict(clip=name, references="last night" if not ref else "redrawn", old={k: a[k] for k in ("0.3", "0.5", "0.7", "seconds_median")}, new={k: b[k] for k in ("0.3", "0.5", "0.7", "seconds_median")}, sam3=s["0.5"]))
print()
T = {t: load(p) if (p := W / ("threed_%s.json" % t)).exists() else {} for t in ["sam", *(x + "_crop" for k in NEW.items() for x in k)]}
for name, run, tag in RUNS:
    g = [T["sam"].get(run), T[tag + "_crop"].get(run), T[NEW[tag] + "_crop"].get(run)]; cell = lambda d: "-" if not d else "%d of %d%s, %s m/s" % (d["views_at_contact"], d["views"], " (%s cm)" % ", ".join("%.0f" % m for m in d["miss_cm"]) if d["miss_cm"] else "", d["speed_ms"]); print("| %s | %s | %s | %s |" % (name, *map(cell, g))); out["threed"].append(dict(run=name, sam3=g[0], old=g[1], new=g[2]))
out["repeat_of_f1"] = dict(what="the f1 training run a second time, same data and settings: how much is chance", scores={c: {k: d[k] for k in ("0.3", "0.5", "0.7")} for c, d in rep("f1v10r_crop", "").items()}, threed=load(W / "threed_f1v10r_crop.json"))
out["eye_check_of_boxes"] = dict(judge="an AI, on work/redraw_check.jpg", looked_at=60, right=57, not_right=dict(pfof_5_02598="too big, runs below the ball", seriea_5_02305="too big, runs above the ball", seriea_11_04883="ball too blurred to say"), wrong_further_from_contact=dict(pfof_0_00258="too big", seriea_7_03083="takes in the foot", pfof_4_02332="on a boot, as last night", seriea_5_02205="half hidden, not redrawn", pfof_4_02322="half hidden, not redrawn"))
(HERE / "results_v10.json").write_text(json.dumps(out, indent=1))
