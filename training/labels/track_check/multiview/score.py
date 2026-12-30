"""Left and right from the chain's 3D body, projected into each view, against his answers. Reads stored runs only; writes results.json here.
    pipeline/workflow/.venv/bin/python -B training/labels/track_check/multiview/score.py [folder of answers]"""
import datetime, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "pipeline/live"), str(ROOT / "pipeline/live/cam")]
import body3d
from joints import NAMES
J = lambda p: json.loads(Path(p).read_text())
S = J(HERE / "settings.json")
ANS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "training/labels/corrections"
RUN = {"yamal": "pipeline/live/out/cam-check-yamal", **{c: "pipeline/live/out/cam-diagnosis/body-after/" + d for c, d in dict(seriea="seriea", yfb="bellingham", rnvd="debruyne", pfof="vinicius", pulisic="pulisic", ronaldo="ronaldo").items()}}
CLIPS, PAIRS = list(RUN), {"legs": [(13, 14), (15, 16)], "hips": [(11, 12)], "arms": [(5, 6), (7, 8), (9, 10)]}
PARTS = {"legs": ["knee", "ankle", "big_toe", "heel"], "hips": ["hip"], "arms": ["shoulder", "elbow", "wrist"]}
pics = {p["id"]: p for p in J(ROOT / "training/labels/pictures.json")["pictures"]}
prop = {p["id"]: p for p in J(ROOT / "training/labels/proposals.json")["pictures"]}
by_ai = {(a["picture"], a["joint"]) for a in J(ROOT / "training/labels/work/review_2026-12-24/applied.json")}
SWAP = np.array([*body3d.order(1, 1), 18, 17])          # 17 joints, then left and right toe


def truth():            # the rule of ../score.py
    T, unsure, left_out, C = {}, [], [], {}
    for f in sorted(ANS.glob("*.json")):
        c = J(f)
        C[c["id"]], side = c, (c.get("sides") or {}).get("status")
        if side == "dropped":
            unsure.append(c["id"])
        elif c["status"] == "done" or c["status"] == "open" and side == "done":
            T[c["id"]] = {}
            for g, parts in PARTS.items():
                v = []
                for n in parts:
                    a, b, x, y = (np.array(q[k + n]["xy"], float) for q in (c["joints"], prop[c["id"]]["joints"]) for k in ("left_", "right_"))
                    same, other = np.linalg.norm(a - x) + np.linalg.norm(b - y), np.linalg.norm(a - y) + np.linalg.norm(b - x)
                    if abs(same - other) > 1e-6:
                        v.append(bool(other < same))
                if v and 2 * sum(v) != len(v):
                    T[c["id"]][g] = 2 * sum(v) > len(v)
        else:
            left_out.append(c["id"])
    return T, unsure, left_out, C


def arr(js, n=17):
    return np.array([[np.nan] * 3 if p is None else p for p in js], float)


def cam(position, rotation, focal, k1):
    return body3d.View(dict(shot=0, people=[], camera=dict(position=position, rotation=np.reshape(rotation, (3, 3)), focal=focal, k1=k1)))


class Clip:
    def __init__(self, name):
        E = [json.loads(x) for x in (ROOT / RUN[name] / "events.jsonl").read_text().splitlines()]
        self.body, self.seq = ([e for e in E if e["step"] == s][-1] for s in ("body3d", "body3d_seq"))
        self.X = self.B = None
        if self.seq.get("joints"):
            self.X = np.array([np.vstack([arr(j), arr([l, r])]) for j, l, r in zip(self.seq["joints"], self.seq["left_toe"], self.seq["right_toe"])])
        if self.body.get("joints"):
            self.B = np.vstack([arr(self.body["joints"]), arr([self.body.get("left_toe"), self.body.get("right_toe")])])
        self.cams = {(e["shot"], e["frame"]): e["camera"] for e in E if e["step"] == "camera" and e.get("camera")}
        self.foot = {"motion": (self.seq.get("kicking_foot") or "none").split("_")[0], "contact": None}
        if self.X is not None and self.B is not None:
            z = int(np.argmin(np.abs(self.seq["times"])))
            k = 15 + (self.foot["motion"] == "right")
            d = np.linalg.norm(self.B[15:17] - self.X[z, k], axis=1)
            self.foot["contact"], self.foot["contact_cm"] = ("left", "right")[int(np.argmin(d))], np.round(100 * d).tolist()
        self.motion = [v for v in self.seq.get("views", []) if v.get("used") and self.X is not None]

    def at(self, frame):
        """-> (19 x 2 pixels, how, the view) or None"""
        for v in self.motion:
            F = [(n, f) for n, f in enumerate(v["frames"]) if f is not None]
            clock = lambda n: v["contact"] + self.seq["times"][n] * self.seq["fps"] / v["speed"] + v["shift"]
            px = lambda n: cam(*(lambda c: (c[:3], c[3:12], c[12], c[13]))(v["cameras"][n])).px(self.X[n])
            hit = [n for n, f in F if f == frame]
            if hit:
                return px(min(hit, key=lambda n: abs(clock(n) - frame))), "motion", v["shot"]
            lo, hi = [x for x in F if x[1] < frame], [x for x in F if x[1] > frame]
            if lo and hi and hi[0][1] - lo[-1][1] <= 10:
                w = (frame - lo[-1][1]) / (hi[0][1] - lo[-1][1])
                return (1 - w) * px(lo[-1][0]) + w * px(hi[0][0]), "between", v["shot"]
        for v in self.body.get("views", []):
            if v.get("used") and self.B is not None and abs(v["frame"] - frame) <= 1:
                c = self.cams.get((v["shot"], v["frame"]))
                if c is None:
                    missing.append((v["shot"], v["frame"]))
                    continue
                return cam(c["position"], c["rotation"], c["focal"], c.get("k1") or 0).px(self.B), "contact" if v["frame"] == frame else "contact, next frame", v["shot"]
        return None


def named(q, m, g, tall):
    """-> (exchange?, clear?, better sum per joint in % of height) or None"""
    a = b = n = 0
    for l, r in PAIRS[g]:
        if np.isnan(q[[l, r]]).any():
            continue
        n += 1
        a += np.linalg.norm(q[l] - m[l]) + np.linalg.norm(q[r] - m[r])
        b += np.linalg.norm(q[l] - m[r]) + np.linalg.norm(q[r] - m[l])
    if not n:
        return None
    a, b = 100 * a / n / tall, 100 * b / n / tall
    return bool(b < a), abs(a - b) >= 4 and min(a, b) / 2 <= 10, min(a, b) / 2


missing = []
T, unsure, left_out, C = truth()
K = {c: Clip(c) for c in CLIPS}
known = S["mirror"]["known_kicking_foot"]
got = {}
for i, p in pics.items():
    r = K[p["clip"]].at(p["frame"])
    if r is None:
        continue
    q, how, shot = r
    m, tall = np.array([prop[i]["joints"][n]["xy"] for n in NAMES], float), prop[i]["tall"]
    foot = K[p["clip"]].foot["contact" if how.startswith("contact") else "motion"]
    flip = p["clip"] in known and foot != known[p["clip"]]
    got[i] = dict(q=q, how=how, view=shot, flip=flip, plain={g: named(q, m, g, tall) for g in PAIRS}, one={g: named(q[SWAP] if flip else q, m, g, tall) for g in PAIRS})
res = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), settings_sha256=hashlib.sha256((HERE / "settings.json").read_bytes()).hexdigest(), answers=str(ANS), truth=T, cannot_tell=unsure, left_out=left_out,
           coverage={}, naming={}, positions={}, feet={c: dict(verdict_motion=K[c].seq["verdict"], verdict_contact=K[c].body["verdict"], **K[c].foot, known=known.get(c)) for c in CLIPS}, pictures={}, bar={})
print("truth", len(T), "swapped legs", [i for i in T if T[i].get("legs")], "\nhips", [i for i in T if T[i].get("hips")], "arms", [i for i in T if T[i].get("arms")], "\ncannot tell", len(unsure), "left out", left_out)
print("\nclip | labelled | in 3D | truth | truth in 3D: motion between contact next | his swaps, in 3D")
for c in [*CLIPS, "all"]:
    L = [i for i in pics if c in ("all", pics[i]["clip"])]
    t = [i for i in L if i in T]
    h = [got[i]["how"] for i in t if i in got]
    res["coverage"][c] = r = dict(labelled=len(L), in_3d=sum(i in got for i in L), truth=len(t), truth_in_3d=len(h), **{k: h.count(k) for k in ("motion", "between", "contact", "contact, next frame")}, swaps=sum(T[i].get("legs", False) for i in t), swaps_in_3d=sum(T[i].get("legs", False) for i in t if i in got), cannot_tell_in_3d=sum(i in got for i in L if i in unsure))
    print(c, *r.values())
for g in PAIRS:
    print("\n==", g, "| truth in 3D, he swapped | forced: caught missed wrongly | clear only: caught missed wrongly right-left-alone, unclear | one correction, forced c m w | clear c m w | nothing right")
    for c in [*CLIPS, "all"]:
        L = [i for i in T if g in T[i] and i in got and got[i]["plain"][g] and c in ("all", pics[i]["clip"])]
        row = dict(n=len(L), swapped=sum(T[i][g] for i in L), nothing=sum(not T[i][g] for i in L))
        for k in ("plain", "one"):
            for m, M in (("forced", L), ("clear", [i for i in L if got[i][k][g][1]])):
                row[k + " " + m] = dict(n=len(M), caught=[i for i in M if T[i][g] and got[i][k][g][0]], missed=[i for i in M if T[i][g] and not got[i][k][g][0]], wrongly=[i for i in M if not T[i][g] and got[i][k][g][0]])
        res["naming"].setdefault(g, {})[c] = row
        f = lambda k: "%d/%d/%d of %d" % (len(row[k]["caught"]), len(row[k]["missed"]), len(row[k]["wrongly"]), row[k]["n"])
        print("%-8s %d %d | %s | %s | %s | %s | %d" % (c, row["n"], row["swapped"], f("plain forced"), f("plain clear"), f("one forced"), f("one clear"), row["nothing"]))
    a = res["naming"][g]["all"]
    print("missed", a["plain forced"]["missed"], "wrongly", a["plain forced"]["wrongly"], "| after one correction: missed", a["one forced"]["missed"], "wrongly", a["one forced"]["wrongly"])
# positions
print("\npositions, % of height: median (n), over 10%")
err = []
for i, r in got.items():
    c = C.get(i)
    if not c or c["status"] != "done" or r["how"] not in ("motion", "contact") or not r["plain"]["legs"]:
        continue
    his = lambda n: c["joints"][n]
    legs = [(13, "knee"), (15, "ankle"), (17, "big_toe")]
    d = {}
    for x in (0, 1):
        d[x] = {(s, n): 100 * np.linalg.norm(r["q"][k + (s ^ x)] - np.array(his(("left_", "right_")[s] + n)["xy"], float)) / prop[i]["tall"] for k, n in legs for s in (0, 1)}
    x = min((0, 1), key=lambda x: np.nansum([v for (s, n), v in d[x].items() if n != "big_toe"]))
    for (s, n), v in d[x].items():
        name = ("left_", "right_")[s] + n
        if not np.isnan(v) and his(name)["state"] in ("seen", "hidden") and (i, name) not in by_ai:
            err.append(dict(id=i, clip=pics[i]["clip"], joint=n, name=name, state=his(name)["state"], by=his(name)["by"], how=his(name).get("how"), off=float(v)))
for c in [*CLIPS, "all"]:
    out = {}
    for st in ("seen", "hidden"):
        for n in ("knee", "ankle", "big_toe"):
            v = [e["off"] for e in err if c in ("all", e["clip"]) and e["state"] == st and e["joint"] == n]
            out[st + " " + n] = [round(float(np.median(v)), 1), len(v), sum(x > 10 for x in v)] if v else None
    for b in ("confirmed", "moved"):
        v = [e["off"] for e in err if c in ("all", e["clip"]) and e["state"] == "seen" and (e["how"] == "drag") == (b == "moved")]
        out["seen, " + ("dragged by him" if b == "moved" else "as the model had it")] = [round(float(np.median(v)), 1), len(v), sum(x > 10 for x in v)] if v else None
    res["positions"][c] = out
    print(c, out)
res["position_errors"] = sorted(err, key=lambda e: -e["off"])


def lean(q):
    d = (q[5] + q[6]) / 2 - (q[11] + q[12]) / 2
    return abs(float(np.degrees(np.arctan2(d[0], -d[1]))))


# how many pictures could be labelled
print("\nclip | views in motion, (view, frame) pairs, pass, of those >40, >90 | may be trained on: pass >40 >90 | training set now: n >40 >90 | why not")
B, tests = S["bar"], [(p["clip"], p["frame"]) for p in pics.values() if p["split"] == "test"]
for c in CLIPS:
    k, seen, ok, use, why = K[c], {}, [], [], {}
    for v in k.motion:
        for n, f in enumerate(v["frames"]):
            if f is not None and (v["shot"], f) not in seen:
                q = cam(*(lambda x: (x[:3], x[3:12], x[12], x[13]))(v["cameras"][n])).px(k.X[n])
                bad = [t for t, x in (("view miss", v["miss_pct"] > B["view_miss_pct_at_most"]), ("views at instant", k.seq["n_views"][n] < B["views_at_instant_at_least"]), ("joints", (~np.isnan(k.X[n, 5:17, 0])).sum() < B["body_joints_at_least"]), ("left is left", k.seq["checks"]["left is left"]["ok"] is False)) if x]
                seen[v["shot"], f] = lean(q)
                for t in bad:
                    why[t] = why.get(t, 0) + 1
                if not bad:
                    ok.append((v["shot"], f))
                    shot = next((s["id"] for s in J(ROOT / "training/labels/shots.json")["shots"] if s["clip"] == c and s["range"][0] <= f <= s["range"][1]), None)
                    if c != "yamal" and shot not in ("pulisic_front", "ronaldo_side_slow") and not any(a == c and abs(b - f) <= 2 for a, b in tests):
                        use.append((v["shot"], f))
    train = [lean(np.array([prop[i]["joints"][n]["xy"] for n in NAMES], float)) for i, p in pics.items() if p["clip"] == c and p["split"] == "train"]
    three = lambda L: [len(L), sum(x > 40 for x in L), sum(x > 90 for x in L)]
    res["bar"][c] = dict(views=len(k.motion), pairs=len(seen), pairs_lean=three(list(seen.values())), passed=three([seen[x] for x in ok]), trainable=three([seen[x] for x in use]), training_now=three(train), failed=why, view_miss={v["shot"]: v["miss_pct"] for v in k.motion}, leaned_unknown=int(sum(np.isnan(x) for x in seen.values())))
    print(c, *res["bar"][c].values())
res["pictures"] = {i: dict(how=r["how"], view=r["view"], flip=r["flip"], plain=r["plain"], one=r["one"], his={g: T[i].get(g) for g in PAIRS} if i in T else None) for i, r in got.items()}
res["missing_cameras"] = sorted(set(missing))
print("\nfeet", json.dumps(res["feet"], indent=0), "\nmissing cameras", res["missing_cameras"])
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
