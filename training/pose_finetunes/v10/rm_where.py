#!/usr/bin/env python3
"""Where RM loses on Pulisic's front view (31 pictures, 324 labelled joints from shoulders to ankles; a joint counts as wrong when it is over 10% of his height off).
No network; the same pictures, labels and rule as r2_score.py.   training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v10/rm_where.py   -> rm_where.json"""
import collections, json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.argv = ["evaluate.py", "score"]
g = dict(__file__=str(HERE / "evaluate.py"), __name__="part"); exec(compile((HERE / "evaluate.py").read_text().split("\nif __name__ ==")[0], "evaluate.py", "exec"), g); E = g["E"]
load, dump, ROOT, NAMES = E.load, E.dump, HERE.parents[2], E.NAMES
D = load(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json"); J = [n for n in NAMES if n not in ("head", "neck", "left_toe", "right_toe")]; other = lambda n: n.replace("left", "@").replace("right", "left").replace("@", "right")
M = ["runC", "a", "b", "c", "d", "c2", "c3", "c4", "R1", "R2", "R3", "M1", "M2", "RM1", "RM2", "L1", "L2", "X1", "X2", "E1", "E2", "K1", "K2", "H1", "H2"]; rows = []; leans = {}
for im, an in zip(D["images"], D["annotations"]):
    s = Path(im["file_name"]).stem; k = {n: q for n, q in zip(NAMES, np.array(an["keypoints"], float).reshape(-1, 3))}; x, y, w, h = an["bbox"]; hip = (k["left_hip"] + k["right_hip"])[:2] / 2; leans[s] = round(float(abs(np.degrees(np.arctan2(k["head"][0] - hip[0], hip[1] - k["head"][1])))))
    for m in M:
        q = E.pick(load(E.ANS["v7" if m == "runC" else m] / "front" / (s + ".json")) if ("v7" if m == "runC" else m) in E.ANS else load(HERE / "work" / m / "answers/front" / (s + ".json")), [x, y, x + w, y + h])
        for n in J:
            if k[n][2]: e = [float(np.linalg.norm(q[1][z] - k[n][:2]) / im["player_height_px"] * 100) for z in (n, other(n))]; rows.append(dict(model=m, picture=s, joint=n, off=e[0], off_if_other_side=e[1]))
out = dict(leans=leans, models={})
for m in M:
    r = [x for x in rows if x["model"] == m]; bad = [x for x in r if x["off"] > 10]; part = lambda f: dict(sorted(collections.Counter(f(x) for x in bad).items(), key=lambda z: -z[1]))
    out["models"][m] = dict(n=len(r), over10=len(bad), by_joint=part(lambda x: x["joint"].split("_")[1]), naming=sum(x["off_if_other_side"] <= 10 for x in bad), placement=sum(x["off_if_other_side"] > 10 for x in bad), over_40=[sum(leans[x["picture"]] > 40 for x in bad), sum(leans[x["picture"]] > 40 for x in r)], rest=[sum(leans[x["picture"]] <= 40 for x in bad), sum(leans[x["picture"]] <= 40 for x in r)], pictures=part(lambda x: x["picture"]), naming_in=dict(collections.Counter(x["picture"] for x in bad if x["off_if_other_side"] <= 10)), joints_in={p: [x["joint"] for x in bad if x["picture"] == p] for p in {x["picture"] for x in bad}})
    v = out["models"][m]; print(m, v["over10"], "of", v["n"], v["by_joint"], "| naming", v["naming"], "placement", v["placement"], "| lean over 40", v["over_40"], "rest", v["rest"], "|", len(v["pictures"]), "pictures", list(v["pictures"].items())[:7])
dump(HERE / "rm_where.json", out)
