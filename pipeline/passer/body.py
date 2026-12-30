"""Question 5: one body at the pass from the four camera places, with the chain's own step 6 (pipeline/live/body3d.py), and how far each view is from it.
Also the track of question 4 view against view, and the comparison of the repeated recordings. Writes out/body.json."""
import itertools
import json
import pickle

from shared import OUT, np, video, cv2
import body3d
import ptz_track as track
from cameras import PASS
from joints import NAMES

if __name__ == "__main__":
    P = {p["shot"]: p for p in pickle.load(open(OUT / "people.pkl", "rb"))}
    out = {}
    for label, use in (("four places", (0, 2, 3, 9)), ("the repeats instead", (0, 8, 6, 9)), ("without 0", (2, 3, 9)), ("without 2", (0, 3, 9)), ("without 3", (0, 2, 9)), ("without 9", (0, 2, 3))):
        b = body3d.solve([P[s] for s in use])
        J = np.array([[np.nan] * 3 if q is None else q for q in b["joints"]], float) if b.get("joints") else None
        out[label] = dict(verdict=b["verdict"], why=b["why"], joints=None if J is None else np.round(J, 3).tolist())
        print(label, b["verdict"], b["why"], None if J is None else int((~np.isnan(J[:, 0])).sum()))
    J = np.array(out["four places"]["joints"], float)
    print("body, m:", {n: np.round(p, 2).tolist() for n, p in zip(NAMES, J)})
    miss = {}
    for s in (0, 2, 3, 9, 6, 8):        # left and right as named by each view, and the nearer naming
        V = body3d.View(P[s])
        V.scale(np.nanmean(J, 0))
        q = V.k[0]
        e = np.linalg.norm(V.px(J) - q, axis=1) / V.ppm
        w = np.linalg.norm(V.px(J) - q[body3d.order(1, 1)], axis=1) / V.ppm
        miss[s] = dict(cm=np.round(100 * e, 1).tolist(), middle_cm=round(100 * float(np.nanmedian(e)), 1), if_mirrored_cm=round(100 * float(np.nanmedian(w)), 1), px_per_m=round(V.ppm, 1))
        print(s, miss[s])
    base = J
    drop = {k: np.round(100 * np.linalg.norm(np.array(o["joints"], float) - base, axis=1), 1).tolist() for k, o in out.items() if o["joints"] and k != "four places"}
    for k, d in drop.items():
        print("moved without/with, cm", k, "middle", np.nanmedian(d), "worst", np.nanmax(d), NAMES[int(np.nanargmax(d))])
    pairs = {}                          # joint by joint: how far apart the lines of sight of two views pass
    for a, b in itertools.combinations((0, 2, 3, 9), 2):
        A, B = body3d.View(P[a]), body3d.View(P[b])
        n = np.cross(A.rays[0], B.rays[0])
        angle = np.degrees(np.arccos(np.clip((A.rays[0] * B.rays[0]).sum(1).mean(), -1, 1)))
        d = np.abs((n * (B.pos - A.pos)).sum(1)) / np.linalg.norm(n, axis=1)
        pairs["%d-%d" % (a, b)] = dict(angle_deg=round(float(angle)), cm=np.round(100 * d, 1).tolist(), middle_cm=round(100 * float(np.median(d)), 1), worst_cm=round(100 * float(d.max()), 1))
        print(a, b, pairs["%d-%d" % (a, b)])
    T = json.loads((OUT / "person.json").read_text())
    tracks = {}
    for a, b in itertools.combinations(("0", "2", "3", "6", "8", "9"), 2):
        x, y = ({r["k"]: np.array(r["hips"]) for r in T[s]["track"] if r["k"] <= 0} for s in (a, b))
        both = sorted(set(x) & set(y))
        d = [float(np.linalg.norm(x[k] - y[k])) for k in both]
        tracks["%s-%s" % (a, b)] = dict(n=len(both), middle_m=round(float(np.median(d)), 2), worst_m=round(max(d), 2))
    print(tracks)
    v = video()                          # is it the same recording?
    same = {}
    for a, b in ((3, 6), (2, 8), (0, 2)):
        best = {}
        for shift in range(-3, 4):
            e = []
            for k in (0, 40, 100, 150):
                A, B = v.grab([PASS[a] + k])[PASS[a] + k], v.grab([PASS[b] + k + shift])[PASS[b] + k + shift]
                e.append(float(cv2.absdiff(cv2.resize(A, (480, 270)), cv2.resize(B, (480, 270))).mean()))
            best[shift] = round(float(np.mean(e)), 2)
        same["%d-%d" % (a, b)] = best
    print("mean picture difference by shift", same)
    (OUT / "body.json").write_text(json.dumps(dict(bodies=out, miss=miss, pairs=pairs, moved_cm=drop, tracks=tracks, same=same), indent=1))
