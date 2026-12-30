"""Mirror test on the 44 Yamal pictures, and v5's exchanged pictures by shot -> flip.json.   flip.py ask | score
A mirrored picture shows a mirrored player: seen from behind, his left is still on the picture's left. So a model that reads the body correctly must CHANGE the name of each limb when the picture is
mirrored ("follows the picture"). Keeping the name on the same limb ("stays with the limb") means the two answers contradict each other: one of them is wrong."""
import collections, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; argv, sys.argv = sys.argv, ["evaluate.py", "none"]
h = dict(__file__=str(HERE / "evaluate.py"), __name__="v6"); exec(compile((HERE / "evaluate.py").read_text().split("\nif __name__ ==")[0], "evaluate.py", "exec"), h); E, np, cv2, P, Q, J, other = (h[k] for k in ("E", "np", "cv2", "P", "Q", "J", "other"))
MODEL = dict(v5="3d-sports/kick-pose-v5-2-rfdetr-keypoint-preview-t1", v3="3d-sports/kick-pose-v2-4-rfdetr-keypoint-preview-t2", stock=E.STOCK); OUT = HERE / "work/flip"

def ask():
    E.HERE, E.W, E.CALLS = HERE, HERE / "work", HERE / "work/calls.json"; one = E.asker(); E.asker = lambda: one
    for m, model in MODEL.items(): E.run("flip_" + m, model, [(E.enc(cv2.flip(cv2.imread(str(ROOT / "training/labels/crops" / (i + ".png"))), 1)), OUT / m / (i + ".json")) for i in P])

def score():
    out = {}; S = {s["id"]: s for s in E.load(ROOT / "training/labels/shots.json")["shots"]}; allp = E.load(ROOT / "training/labels/pictures.json")["pictures"]
    for m in MODEL:
        c, w = collections.defaultdict(collections.Counter), {}
        for i, p in P.items():
            o, z = np.array(p["crop"][:2]), p["scale"]; W = cv2.imread(str(ROOT / "training/labels/crops" / (i + ".png"))).shape[1]; b = ((np.array(p["box"]).reshape(2, 2) - o) * z).ravel(); q = Q[i]["joints"]; view = "behind" if q["left_shoulder"]["xy"][0] < q["right_shoulder"]["xy"][0] else "front"
            a = E.pick(E.load(h["YA"][m] / (i + ".json")), b); f = E.pick(E.load(OUT / m / (i + ".json")), [W - b[2], b[1], W - b[0], b[3]]); c[view]["n"] += 1
            if not a or not f: c[view]["not found"] += 1; continue
            back = {k: np.array([W - 1 - v[0], v[1]]) for k, v in f[1].items()}; use = [k for k in J if q[k]["conf"] >= .5]; d = lambda x, y, g: sum(float(np.linalg.norm(x[k] - y[g(k)])) for k in use); same = lambda k: k; t = {k: (np.array(q[k]["xy"]) - o + .5) * z for k in J}
            keep, change = d(a[1], back, same), d(a[1], back, other); r = "follows the picture" if change < .7 * keep else "stays with the limb" if keep < .7 * change else "unclear"; c[view][r] += 1; w[i] = r
            c[view]["original exchanged"] += d(t, a[1], other) < .7 * d(t, a[1], same); c[view]["mirrored exchanged"] += d(t, back, same) < .7 * d(t, back, other)      # in the mirror the right names are the other ones
        out[m] = dict({v: dict(x) for v, x in c.items()}, all=dict(sum(c.values(), collections.Counter())), pictures=w)
    y = h["yamal"](h["OLD"], "v5"); bad = y["exchanged_which"]["v5"]; back = lambda p: Q[p["id"]]["joints"]["left_shoulder"]["xy"][0] < Q[p["id"]]["joints"]["right_shoulder"]["xy"][0]; Q.update({q["id"]: q for q in E.load(ROOT / "training/labels/proposals.json")["pictures"]})
    shots = {s: dict(view=S[s].get("view"), pictures=len(L), exchanged=sum(p["id"] in bad for p in L), from_behind=sum(map(back, L)), median_height_px=round(float(np.median([Q[p["id"]]["tall"] for p in L])))) for s in dict.fromkeys(p["shot"] for p in P.values()) for L in [[p for p in P.values() if p["shot"] == s]]}
    train = collections.defaultdict(list); [train[p["shot"]].append(p) for p in allp if p["split"] == "train"]
    tr = {s: dict(view=(S.get(s) or {}).get("view"), split="validation" if L[0]["clip"] == "pfof" else "train", pictures=len(L), from_behind=sum(map(back, L)), median_height_px=round(float(np.median([Q[p["id"]]["tall"] for p in L])))) for s, L in train.items()}
    E.dump(HERE / "flip.json", dict(flip=out, v5_exchanged_by_shot=shots, training_shots=tr)); [print(m, {k: v for k, v in x.items() if k != "pictures"}) for m, x in out.items()]; [print(s, v) for s, v in shots.items()]; [print("   ", s, v) for s, v in tr.items()]

dict(ask=ask, score=score)[argv[1]]()
