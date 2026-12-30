"""Are left and right the wrong way round in the 321 training pictures of kick-pose-v5?  Writes sides_all.json and sides_fix.json. No network.
Run: training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v5/sides_all.py   (needs work/stock_train from `sides.py ask`)

View rule, fixed before the counts and using no left/right name from the labels:
  side-on  = the label's shoulder and hip lines are, on average, narrower than FLAT of his trunk length;
  behind   = otherwise, stock's mean confidence in nose and eyes is under LOW;  front = over HIGH;  between = unclear.
Exchanged = the other side's names fit at least 30% better (the rule in sides.py). Arms and legs are also judged apart."""
import collections, json, sys
from pathlib import Path
import numpy as np
import view3d as V
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; LOW, HIGH, FLAT = .3, .7, .2
sys.argv = ["evaluate.py", "none"]; g = dict(__file__=str(HERE / "evaluate.py"), __name__="v5"); exec(compile((HERE / "evaluate.py").read_text().split("if __name__ ==")[0], "evaluate.py", "exec"), g); E = g["E"]
P = {p["id"]: p for p in json.loads((ROOT / "training/labels/pictures.json").read_text())["pictures"]}; Q = {q["id"]: q for q in json.loads((ROOT / "training/labels/proposals.json").read_text())["pictures"]}
J = V.J; O = [J.index(n.replace("left", "X").replace("right", "left").replace("X", "right")) for n in J]; ARM, LEG, ALL = range(6), range(6, 12), range(12)
CLIPS = [("seriea", "Serie A"), ("yfb", "Bellingham"), ("rnvd", "De Bruyne"), ("pfof", "Vinicius"), ("pulisic", "Pulisic"), ("ronaldo", "Ronaldo")]

def swapped(L, T, ix, sure=None):
    """Label L against reference T, joints the label is at least 0.5 sure of (sides.py's rule): True when the reference's exchanged names fit at least 30% better."""
    ix = [k for k in ix if sure is None or sure[k]]; a, b = (np.linalg.norm(L[ix] - X[ix], axis=1).sum() for X in (T, T[O])); return bool(ix) and bool(b < .7 * a)

def turn(L):
    """Signed width / trunk length: + his left is where it is seen from the front, - as seen from behind. Works for a player upside down."""
    d = (L[0] - L[1] + L[6] - L[7]) / 2; u = (L[0] + L[1] - L[6] - L[7]) / 2; return float((d[1] * u[0] - d[0] * u[1]) / (u @ u))

rows = []
for i, p in P.items():
    if p["split"] != "train": continue
    q = Q[i]; sure = [q["joints"][n]["conf"] >= .5 for n in J]; L = np.array([q["joints"][n]["xy"] for n in J], float); c = np.array(p["crop"][:2]); z = p["scale"]
    r = dict(id=i, clip=p["clip"], turn=round(turn(L), 2), upright=bool((L[[0, 1]] - L[[6, 7]]).mean(0)[1] < -.7 * np.linalg.norm((L[[0, 1]] - L[[6, 7]]).mean(0))))
    got = E.pick(json.loads((HERE / f"work/stock_train/{i}.json").read_text()), ((np.array(p["box"]).reshape(2, 2) - c) * z).ravel(), scores=True)
    if got:
        S = np.array([got[1][n] for n in J]) / z + c - .5; r["face"] = round(float(np.mean([got[2][n] for n in ("nose", "left_eye", "right_eye")])), 2)
        r["stock"] = {k: swapped(L, S, ix, sure) for k, ix in (("all", ALL), ("arms", ARM), ("legs", LEG))}
        r["view"] = "side-on" if abs(r["turn"]) < FLAT else "behind" if r["face"] < LOW else "front" if r["face"] > HIGH else "unclear"
        if r["view"] in ("behind", "front"): r["view_disagrees"] = (r["turn"] > 0) != (r["view"] == "front")
    else: r["view"] = "not found"
    if p["clip"] in ("pulisic", "ronaldo"):
        b = V.body(p["clip"], p["shot"].split("_", 1)[1], p["frame"])
        if isinstance(b, str): r["truth"] = b
        else:
            T = V.project(b[1], b[0]); r["truth"] = {k: swapped(L, T, ix, sure) for k, ix in (("all", ALL), ("arms", ARM), ("legs", LEG))}; r["truth_turn"] = round(turn(T), 2); r["facing"] = round(V.facing(b[0], b[1]), 2); r["camera"] = b[2]
            if got: r["stock_truth"] = swapped(S, T, ALL)
    rows.append(r)

n = lambda R, f: sum(bool(f(r)) for r in R); T = {}
for c, name in CLIPS:
    R = [r for r in rows if r["clip"] == c]; s = [r for r in R if isinstance(r.get("truth"), dict)]; f = [r for r in R if "stock" in r]; w = lambda v: [r for r in R if r["view"] == v]
    T[name] = dict(pictures=len(R), behind=len(w("behind")), behind_upright=n(w("behind"), lambda r: r["upright"]), front=len(w("front")), side_on=len(w("side-on")), unclear=len(w("unclear")), not_found=len(w("not found")),
        label_turn_behind=n(R, lambda r: r["turn"] < -FLAT), stock_n=len(f), stock_all=n(f, lambda r: r["stock"]["all"]), stock_part=n(f, lambda r: not r["stock"]["all"] and (r["stock"]["arms"] or r["stock"]["legs"])),
        view_n=len(w("behind") + w("front")), view_disagrees=n(R, lambda r: r.get("view_disagrees")), behind_disagrees=n(w("behind"), lambda r: r["view_disagrees"]),
        truth_n=len(s), truth_all=n(s, lambda r: r["truth"]["all"]), truth_part=n(s, lambda r: not r["truth"]["all"] and (r["truth"]["arms"] or r["truth"]["legs"])))
settled = [r for r in rows if "facing" in r]; chk = [r for r in settled if r["view"] in ("behind", "front")]; pickd = [settled[k] for k in np.linspace(0, len(settled) - 1, 20).astype(int)]
ok = lambda r: (r["facing"] > 0) == (r["view"] == "front")
rule = dict(low=LOW, high=HIGH, flat=FLAT, spot=dict(n=len(pickd), decided=n(pickd, lambda r: r in chk), right=n(pickd, lambda r: r in chk and ok(r)), ids=[(r["id"], r["view"], r["facing"], r.get("face")) for r in pickd]), every=dict(n=len(settled), decided=len(chk), right=n(chk, ok)))
(HERE / "sides_all.json").write_text(json.dumps(dict(rule=rule, clips=T, pictures=rows), indent=1) + "\n")
up = [r for r in chk if r["upright"]]; print("rule on standing settled", len(up), n(up, ok)); print("settled mean", collections.Counter((r["clip"], r["upright"], r["view"]) for r in settled))
for k, v in T.items(): print(k, v)
print(json.dumps(rule))
for r in rows:
    t = r.get("truth"); t = t if isinstance(t, dict) else {}
    if any(t.values()) or any(r.get("stock", {}).values()) or r.get("view_disagrees"): print(r["id"], r["view"], r.get("face"), "turn", r["turn"], "truth", r.get("truth"), r.get("facing"), "stock", r.get("stock"), "stock wrong", r.get("stock_truth"), "viewdis", r.get("view_disagrees"))

# the pictures whose names the solved 3D body says are exchanged; knees and below only, or everything with a left and right
LEGS = [s + j for j in ("knee", "ankle", "big_toe", "small_toe", "heel") for s in ("left_", "right_")]
fix = [dict(id=r["id"], swap="all" if r["truth"]["all"] else "legs", split="train" if r["clip"] != "pfof" else "valid") for r in rows if isinstance(r.get("truth"), dict) and (r["truth"]["all"] or r["truth"]["legs"])]
un = [r["id"] for r in rows if r.get("stock", {}).get("all") and not isinstance(r.get("truth"), dict)]
(HERE / "sides_fix.json").write_text(json.dumps(dict(note="Not applied. Exchange left_ and right_ names in these pictures. Settled by the solved 3D body, not by a person.", all_means="every joint with a left and a right, face included", legs_means=LEGS, count=len(fix), pictures=fix,
    not_settled=dict(note="Label and stock disagree on the whole body and no 3D body can settle it. Look at these; do not swap them blindly: where 3D could settle such a case, the label was right 2 times of 2.", ids=un)), indent=1) + "\n")
print(len(fix), fix, un)
