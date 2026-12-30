"""Why v5 is far off on Yamal: are left and right exchanged? Written AFTER seeing the results, to explain them; no score uses it.
    sides.py ask      the stock model on all 321 pictures of kick-pose-v5, hosted
    sides.py          no network -> sides.json"""
import collections, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; what = (sys.argv + [""])[1]; sys.argv = ["evaluate.py", "none"]
src = (HERE / "evaluate.py").read_text().split("if __name__ ==")[0]; g = dict(__file__=str(HERE / "evaluate.py"), __name__="v5"); exec(compile(src, "evaluate.py", "exec"), g)
E, ROOT, YA, np = g["E"], g["ROOT"], g["YA"], g["np"]
P = {p["id"]: p for p in E.load(ROOT / "training/labels/pictures.json")["pictures"]}; Q = {q["id"]: q for q in E.load(ROOT / "training/labels/proposals.json")["pictures"]}
J = [s + "_" + j for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("left", "right")]; other = lambda n: n.replace("left", "X").replace("right", "left").replace("X", "right")
TR = [i for i in P if P[i]["clip"] in ("seriea", "rnvd") and P[i]["split"] == "train"]
ALL = [i for i in P if P[i]["split"] == "train"]
if what == "ask": E.run("sides_stock", E.STOCK, [((HERE / "work/export/train" / (i + ".jpg")).read_bytes(), HERE / "work/stock_train" / (i + ".json")) for i in ALL]); raise SystemExit

def look(ids, folder):
    n, own, free, by = [], [], [], collections.defaultdict(lambda: [0, 0])
    for i in ids:
        p, q = P[i], Q[i]["joints"]; c, z = np.array(p["crop"][:2]), p["scale"]; got = E.pick(E.load(folder / (i + ".json")), ((np.array(p["box"]).reshape(2, 2) - c) * z).ravel())
        if not got: continue
        t = {k: (np.array(q[k]["xy"]) - c + .5) * z for k in J if q[k]["conf"] >= .5}; e = lambda k, m: float(np.linalg.norm(got[1][m] - t[k]) / (Q[i]["tall"] * z) * 100); a, b = [e(k, k) for k in t], [e(k, other(k)) for k in t]; s = sum(b) < .7 * sum(a)
        back = q["left_shoulder"]["xy"][0] < q["right_shoulder"]["xy"][0]; w = by["seen from behind" if back else "seen from the front"]; w[0] += s; w[1] += 1
        if s: n.append(i)
        own += a; free += b if s else a
    return dict(pictures=len(ids), left_right_exchanged=len(n), exchanged_by_view={k: "%d of %d" % tuple(v) for k, v in by.items()}, median=round(float(np.median(own)), 1), median_if_exchanged_names_are_forgiven=round(float(np.median(free)), 1), over10_forgiven=int(sum(x > 10 for x in free)), points=len(own), which=n)
out = dict(note="exchanged = the other side's names fit ViTPose's points at least 30 % better. View from ViTPose's own shoulders.", yamal={m: look([i for i in P if P[i]["clip"] == "yamal"], YA / m) for m in ("v5", "v3", "v4", "pose17", "stock")})
if (HERE / "work/stock_train").exists():
    for c in ("seriea", "rnvd"): out["training_labels_against_stock_" + c] = look([i for i in TR if P[i]["clip"] == c], HERE / "work/stock_train")
out["training_views"] = {c: "%d of %d seen from behind" % (sum(Q[i]["joints"]["left_shoulder"]["xy"][0] < Q[i]["joints"]["right_shoulder"]["xy"][0] for i in v), len(v)) for c in ("seriea", "yfb", "rnvd", "pfof", "pulisic", "ronaldo") for v in [[i for i in P if P[i]["clip"] == c and P[i]["split"] == "train"]]}
E.dump(HERE / "sides.json", out)
for k, v in out.items(): print(k, {a: ({x: y for x, y in b.items() if x != "which"} if isinstance(b, dict) else b) for a, b in v.items()} if isinstance(v, dict) else v)
