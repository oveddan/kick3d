"""Chosen AFTER seeing the scores: which pictures c's fewer big misses (over 10 %) come from. No network -> big_misses.json
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v10/big_misses.py [d]"""
import collections, json, sys
D = sys.argv[1:] == ["d"]; sys.argv = ["checked.py", "score", "his", "d" if D else "c"]; from pathlib import Path
HERE = Path(__file__).resolve().parent; s = (HERE / "checked.py").read_text().split("\nif __name__ ==")[0]; g = dict(__file__=str(HERE / "checked.py"), __name__="chk"); exec(compile(s, "checked.py", "exec"), g)
np, load, answer, P, Q, J, W, ROOT = (g[k] for k in ("np", "load", "answer", "P", "Q", "J", "W", "ROOT")); M = ["runC", "a", "b", "c"] + (["d"] + ["d2"] * (W / "d2").exists() if D else []); LAST = "d" if D else "c"; out = {}


def tell(name, per):
    r = dict(pictures=len(per), over10={m: sum(v[m] for v in per.values()) for m in M}, pictures_with_one={m: sum(v[m] > 0 for v in per.values()) for m in M}); r[LAST + "_against"] = {m: dict(fewer=[i for i, v in per.items() if v[LAST] < v[m]], more=[i for i, v in per.items() if v[LAST] > v[m]]) for m in M[:4 if D else 3]}
    out[name] = r; print(name, r["over10"], r["pictures_with_one"], {m: (len(v["fewer"]), len(v["more"])) for m, v in r[LAST + "_against"].items()}); return r


per = {}
for i in g["DONE"]:
    if P[i]["clip"] != "yamal": continue
    H = Q[i]["tall"] * P[i]["scale"]; c = g["COR"][i]["joints"]; t = {n: (np.array(c[n]["xy"]) - P[i]["crop"][:2] + .5) * P[i]["scale"] for n in J if c[n]["state"] == "seen"}; per[i] = {m: sum(np.linalg.norm(answer(m, W / m / (i + ".json"), g["box"](i))[n] - t[n]) / H * 100 > 10 for n in t) for m in M}
tell("yamal_25_his_labels", per); two = {"yamal_6_03083", "yamal_8_03741"}; tell("yamal_25_without_the_two_swapped_pictures", {i: v for i, v in per.items() if i not in two})
per = {}
for i, f in g["HM"].items():
    K, H = load(ROOT / "handmarks/marks" / (i + ".json"))["blind"]["marks"], g["HP"][i]["H_px"]; t = {n: np.array([q["x"], q["y"]]) - f["crop"][:2] + .5 for n, q in K.items() if q["status"] == "placed" and n.endswith("ankle")}; per[i] = {m: sum(np.linalg.norm(answer(m, W / m / "hand" / (i + ".json"), g["hbox"](i))[n] - t[n]) / H * 100 > 10 for n in t) for m in M}
tell("pulisic_36_ankles_marked_from_nothing", per)
rows = load(HERE / "work/points.json")["B"]; per = collections.defaultdict(lambda: dict.fromkeys(M, 0))
for r in rows:
    if r["joint"] in ("head", "neck", "left_toe", "right_toe"): continue
    for m in M: per[r["id"]][m] += (r["v7" if m == "runC" else m] or 0) > 10
tell("pulisic_front_31_our_labels", dict(per)); (HERE / ("big_misses_d.json" if D else "big_misses.json")).write_text(json.dumps(out, indent=1, default=int))
print(out["yamal_25_his_labels"][LAST + "_against"], out["pulisic_36_ankles_marked_from_nothing"][LAST + "_against"])
