"""Follow the joints through each shot, name the paths, compare with his answers. Reads only; writes results.json here.
    pipeline/workflow/.venv/bin/python -B training/labels/track_check/score.py        [folder of answers]   (settings.json was fixed before the first run)"""
import datetime, hashlib, json, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "pipeline/live"), str(ROOT / "pipeline/live/cam")]
from joints import NAMES
from sequence import GROUPS, Track

J = lambda p: json.loads(Path(p).read_text())
S = J(HERE / "settings.json")
CAP, LINK, VOTE, LEAST = S["main"]["cap"], S["clear"]["link_margin_per_pair"], S["clear"]["vote"], S["clear"]["least_pictures"]
PAIRS = {"legs": [(13, 14), (15, 16)], "hips": [(11, 12)], "arms": [(5, 6), (7, 8), (9, 10)]}
PARTS = {"legs": ["knee", "ankle", "big_toe", "heel"], "hips": ["hip"], "arms": ["shoulder", "elbow", "wrist"]}
CLIPS = ["yamal", "seriea", "yfb", "rnvd", "pfof", "pulisic", "ronaldo"]
pics = {p["id"]: p for p in J(ROOT / "training/labels/pictures.json")["pictures"]}
prop = {p["id"]: p for p in J(ROOT / "training/labels/proposals.json")["pictures"]}
dense = J(HERE / "dense.json")


# ---- his answers
def truth():
    T, unsure, notes = {}, [], []
    for f in sorted((Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "training/labels/corrections").glob("*.json")):
        c = J(f)
        side = (c.get("sides") or {}).get("status")
        if side == "dropped":
            unsure.append(c["id"])
            continue
        if not (c["status"] == "done" or c["status"] == "open" and side == "done"):
            notes.append("%s left out: status %s, sides %s" % (c["id"], c["status"], side))
            continue
        m, T[c["id"]] = prop[c["id"]]["joints"], {}
        for g, parts in PARTS.items():
            votes = {}
            for n in parts:
                l, r = "left_" + n, "right_" + n
                if not all(k in m and k in c["joints"] and m[k].get("xy") and c["joints"][k].get("xy") for k in (l, r)):
                    continue
                a, b, x, y = (np.array(q[k]["xy"], float) for q in (c["joints"], m) for k in (l, r))
                same, other = (np.linalg.norm(a - x) + np.linalg.norm(b - y)), (np.linalg.norm(a - y) + np.linalg.norm(b - x))
                if abs(same - other) > 1e-6:
                    votes[n] = bool(other < same)
            v = sum(votes.values())
            if len(set(votes.values())) > 1:
                notes.append("%s %s: split %s" % (c["id"], g, votes))
            if votes and 2 * v != len(votes):
                T[c["id"]][g] = 2 * v > len(votes)
    return T, unsure, notes


# ---- the paths
def rows(shot, kind):
    out = {}
    if kind == "dense":
        out = {int(f): (np.array(r["xy"], float), np.array(r["conf"], float)) for f, r in dense[shot]["rows"].items()}
    for i, p in pics.items():
        if p["shot"] == shot:
            j = prop[i]["joints"]
            out[p["frame"]] = np.array([j[n]["xy"] for n in NAMES], float), np.array([j[n]["conf"] for n in NAMES], float)
    ks = sorted(out)
    return ks, np.array([out[k][0] for k in ks]), np.array([out[k][1] for k in ks])


def main_path(ks, xy, conf, g):
    """-> exchanged per picture, its vote (0..1, how one-sided the model's names are along the path), clear per picture, link margins"""
    i, body = np.array(PAIRS[g]), xy[:, 5:]
    q = xy - body.mean(1, keepdims=True)
    tall = np.median(np.linalg.norm(np.ptp(body, axis=1), axis=1))
    both = [q[:, i], q[:, i[:, ::-1]]]
    move = lambda a, b, n: np.minimum(np.linalg.norm(both[b][n] - both[a][n - 1], axis=-1) / tall, CAP).sum()
    links = np.array([move(0, 1, n) - move(0, 0, n) for n in range(1, len(ks))])        # below 0: exchange here
    s = np.r_[False, np.cumsum(links < 0) % 2 == 1]         # with no lean and both states alike, the cheapest path takes the cheaper step each time
    w = np.minimum(conf[:, i[:, 0]], conf[:, i[:, 1]]).mean(1)
    vote = lambda m: float((w * m * np.where(s, -1, 1)).sum() / max((w * m).sum(), 1e-9))
    whole = vote(np.ones(len(ks)))
    piece = np.r_[0, np.cumsum(np.abs(links) < LINK * len(i))]
    clear = np.zeros(len(ks), bool)
    for p in set(piece):
        m = piece == p
        v = vote(m)
        clear[m] = m.sum() >= LEAST and abs(v) >= VOTE and v * whole > 0
    return s ^ (whole < 0), abs(whole), clear, links


def live_path(ks, xy, conf):
    t = SimpleNamespace(xy=xy.copy(), conf=conf.copy(), k=ks, c=np.array(ks, float), swapped={g: np.zeros(len(ks), bool) for g in GROUPS}, aim=lambda: None)
    t.swap = lambda g, which: Track.swap(t, g, which)
    Track.steady(t)
    return {"legs": t.swapped["legs"], "hips": t.swapped["legs"], "arms": t.swapped["arms"]}


T, unsure, notes = truth()
shots = sorted({pics[i]["shot"] for i in [*T, *unsure]})
said, info = {}, {}
for kind in ("sparse", "dense"):
    for shot in shots:
        if kind == "dense" and shot not in dense:
            continue
        ks, xy, conf = rows(shot, kind)
        live, ids = live_path(ks, xy, conf), {p["frame"]: i for i, p in pics.items() if p["shot"] == shot}
        for g in PAIRS:
            s, whole, clear, links = main_path(ks, xy, conf, g)
            info["%s %s %s" % (kind, shot, g)] = dict(vote=round(whole, 2), pictures=len(ks), exchanged=int(s.sum()), weak_links=int((np.abs(links) < LINK * len(PAIRS[g])).sum()),
                                                      states="".join("x" if v else "." for v in s) if kind == "sparse" else None)
            for n, k in enumerate(ks):
                if k in ids:
                    said.setdefault(ids[k], {})[kind, "main", g] = bool(s[n])
                    said[ids[k]][kind, "live", g] = bool(live[g][n])
                    said[ids[k]][kind, "clear", g] = bool(clear[n])

METHODS = [(k, m) for k in ("sparse", "dense") for m in ("main", "live")]
res = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), settings_sha256=hashlib.sha256((HERE / "settings.json").read_bytes()).hexdigest(), notes=notes,
           truth={i: v for i, v in T.items()}, cannot_tell=unsure, naming={}, carry={}, coverage={}, wrong={}, paths=info)
for g in PAIRS:
    print("\n==", g)
    base = {c: [i for i in T if g in T[i] and pics[i]["clip"] == c] for c in CLIPS}
    print("clip     truth he-swapped |", " | ".join("%s %s: caught, missed, wrongly swapped, right in all" % m for m in METHODS), "| nothing: right")
    for c in [*CLIPS, "all"]:
        L = base[c] if c != "all" else sum(base.values(), [])
        row = dict(truth=len(L), swapped=sum(T[i][g] for i in L))
        for m in METHODS:
            p = {i: said[i][(*m, g)] for i in L}
            row["%s %s" % m] = dict(caught=sum(T[i][g] and p[i] for i in L), missed=sum(T[i][g] and not p[i] for i in L), wrongly=sum(p[i] and not T[i][g] for i in L), right=sum(p[i] == T[i][g] for i in L))
        row["nothing right"] = sum(not T[i][g] for i in L)
        res["naming"].setdefault(g, {})[c] = row
        print("%-8s %3d %3d |" % (c, row["truth"], row["swapped"]), " | ".join("%d %d %d %d" % tuple(row["%s %s" % m].values()) for m in METHODS), "|", row["nothing right"])
    for m in METHODS:
        res["wrong"]["%s %s %s" % (*m, g)] = w = dict(missed=[i for i in T if g in T[i] and T[i][g] and not said[i][(*m, g)]], wrongly=[i for i in T if g in T[i] and not T[i][g] and said[i][(*m, g)]])
        print(m, "missed", w["missed"], "wrongly", w["wrongly"])
    # one answer carries
    print("carry: ordered pairs, right by", METHODS, "| names alone | his swap copied to all")
    by = defaultdict(list)
    for i in T:
        if g in T[i]:
            by[pics[i]["shot"]].append(i)
    for c in [*CLIPS, "all"]:
        n, ok, wrong = 0, defaultdict(int), defaultdict(list)
        used = [L for s, L in by.items() if len(L) > 1 and c in ("all", pics[L[0]]["clip"])]
        for L in used:
            for i in L:
                for j in L:
                    if i != j:
                        n += 1
                        for m in METHODS:
                            good = (T[i][g] ^ said[i][(*m, g)] ^ said[j][(*m, g)]) == T[j][g]
                            ok["%s %s" % m] += good
                            if not good:
                                wrong["%s %s" % m].append([i, j])
                        ok["names alone"] += not T[j][g]
                        ok["copied"] += T[i][g] == T[j][g]
        broken = {"%s %s" % m: [pics[L[0]]["shot"] for L in used if len({T[i][g] ^ said[i][(*m, g)] for i in L}) > 1] for m in METHODS}
        res["carry"].setdefault(g, {})[c] = dict(shots=len(used), pictures=sum(map(len, used)), pairs=n, right=dict(ok), shots_not_carried=broken)
        print("%-8s shots %d pictures %d pairs %d |" % (c, len(used), sum(map(len, used)), n), [ok["%s %s" % m] for m in METHODS], "|", ok["names alone"], "|", ok["copied"], "| shots broken", {k: v for k, v in broken.items() if v} if c != "all" else {k: len(v) for k, v in broken.items()})
    print("cannot tell: pictures | clear sparse, clear dense | of those exchanged sparse, dense || truth pictures clear and right / clear: sparse, dense")
    for c in [*CLIPS, "all"]:
        L = [i for i in unsure if c in ("all", pics[i]["clip"])]
        K = [i for i in T if g in T[i] and c in ("all", pics[i]["clip"])]
        r = dict(pictures=len(L))
        for k in ("sparse", "dense"):
            cl, kc = [i for i in L if said[i][k, "clear", g]], [i for i in K if said[i][k, "clear", g]]
            r[k] = dict(clear=len(cl), exchanged=[i for i in cl if said[i][k, "main", g]], truth_clear=len(kc), truth_clear_right=sum(said[i][k, "main", g] == T[i][g] for i in kc))
        res["coverage"].setdefault(g, {})[c] = r
        print("%-8s %d | %d %d | %d %d || %d/%d %d/%d" % (c, len(L), r["sparse"]["clear"], r["dense"]["clear"], len(r["sparse"]["exchanged"]), len(r["dense"]["exchanged"]),
              r["sparse"]["truth_clear_right"], r["sparse"]["truth_clear"], r["dense"]["truth_clear_right"], r["dense"]["truth_clear"]))
print("\ntruth pictures", len(T), "cannot tell", len(unsure), "\n" + "\n".join(notes))
def plain(o):
    return o.item() if hasattr(o, "item") else str(o)
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=plain) + "\n")
