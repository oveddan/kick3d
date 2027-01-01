"""Score the whole-body ViTPose foot points against the hand marks, next to SAM 3D Body and the 17-point ViTPose+ huge.
    pipeline/workflow/.venv/bin/python pipeline/vitpose_wholebody/score.py          (from the project folder) -> results.json, feet.jpg
Offline, stored predictions only. Same 36 pictures, height (H_px) and "over 10% of height = clear miss" as pipeline/vitpose/score.py.
Main numbers use the two left/right fixes to the hand marks that experiments/body/heels/measure.py uses; "as_marked" leaves them out.
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
for p in ("bodyfit/harness", "baseline/sam3d", "heels"):
    sys.path.insert(0, str(ROOT.parent / "experiments/body" / p))
import cv2
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
import measure as M  # noqa: E402  (experiments/body/heels/measure.py: its SAM 3D Body reading; importing runs nothing)

J = lambda p: json.loads((ROOT.parent / p).read_text())
V = J("pipeline/vitpose_wholebody/predictions.json")
B = J("pipeline/vitpose/predictions.json")
P = J("handmarks/score/predictions.json")["pictures"]
FR = {f["id"]: f for f in J("handmarks/frames.json")["frames"]}
SIDES, PTS = ["left", "right"], ["ankle", "big_toe", "small_toe", "heel"]
WB = {"left_ankle": 15, "right_ankle": 16, "left_big_toe": 17, "left_small_toe": 18, "left_heel": 19,
      "right_big_toe": 20, "right_small_toe": 21, "right_heel": 22}
other = lambda n: n.replace("right", "x").replace("left", "right").replace("x", "left")

marks = {}  # picture -> "side_ankle" / "side_toe" -> xy (the blind marks)
for i in P:
    d = J(f"handmarks/marks/{i}.json")["blind"]["marks"]
    marks[i] = {n: np.array([q["x"], q["y"]], float) for n, q in d.items() if n.split("_")[1] in ("ankle", "toe") and q["status"] == "placed"}
fixed = {i: ({other(n): v for n, v in m.items()} if i in M.HN.EXCHANGED else m) for i, m in marks.items()}

# ---------------------------------------------------------------- predictions: method -> picture -> name -> xy
PRED, CONF = {k: {} for k in ("sam3d", "sam3d_own_sides", "wb", "wb_turned", "wb_pickconf", "huge17", "huge17_turned", "huge17_pickconf")}, {"wb": {}, "wb_turned": {}, "wb_pickconf": {}}
for p in M.pulisic()["pics"].values():
    i = p["e"]["id"]
    if i not in P:
        continue
    PRED["sam3d"][i] = {f"{s}_{q}": p["k2"][a, b] for a, s in enumerate(SIDES) for b, q in enumerate(PTS)}
    own = p["k2"][::-1] if p["exchanged"] else p["k2"]
    PRED["sam3d_own_sides"][i] = {f"{s}_{q}": own[a, b] for a, s in enumerate(SIDES) for b, q in enumerate(PTS)}
for i in P:
    turn = "rotated180" if i in V["turned"] else "upright"
    # pickconf: turned or not, whichever has the higher mean confidence over the 17 body points (no marks used)
    sure = lambda D: max(D, key=lambda w: np.mean(D[w]["conf"][:17]))
    for m, w in (("wb", "upright"), ("wb_turned", turn), ("wb_pickconf", sure(V["pictures"][i]))):
        d = V["pictures"][i][w]
        PRED[m][i] = {n: np.array(d["xy"][k], float) for n, k in WB.items()}
        CONF[m][i] = {n: d["conf"][k] for n, k in WB.items()}
    for m, w in (("huge17", "upright"), ("huge17_turned", turn), ("huge17_pickconf", sure(B["models"]["huge"]["pictures"][i]))):
        d = B["models"]["huge"]["pictures"][i][w]
        PRED[m][i] = {"left_ankle": np.array(d["xy"][15], float), "right_ankle": np.array(d["xy"][16], float)}
assert all(len(PRED[m]) == len(P) == 36 for m in PRED)
# which of a model's points is compared with the hand "toe" (= tip of the boot)
TOE = {"big": ["big_toe"], "small": ["small_toe"], "between": ["mid_toe"], "nearer": ["big_toe", "small_toe"]}
for m in ("sam3d", "sam3d_own_sides", "wb", "wb_turned", "wb_pickconf"):
    for i in P:
        for s in SIDES:
            PRED[m][i][f"{s}_mid_toe"] = (PRED[m][i][f"{s}_big_toe"] + PRED[m][i][f"{s}_small_toe"]) / 2


def rows(method, kind, rule, mk):
    """one row per marked point. rule: a key of TOE, used for toes only. 'nearer' picks with the mark in hand, so it flatters."""
    out = []
    for i in P:
        H, pts = P[i]["H_px"], PRED[method][i]
        dist = lambda side, xy: min(float(np.linalg.norm(pts[f"{side}_{q}"] - xy) / H * 100) for q in (TOE[rule] if kind == "toe" else ["ankle"]))
        for s in SIDES:
            n, o = f"{s}_{kind}", other(f"{s}_{kind}")
            if n not in mk[i]:
                continue
            xy, side, oside = mk[i][n], s, other(s)
            r = dict(id=i, view=P[i]["view"], offset=P[i]["offset"], side=side, err=dist(side, xy), swap=None)
            r["best"] = r["err"]
            if o in mk[i]:
                xo = mk[i][o]
                r["swap"] = bool(dist(side, xo) < dist(side, xy))
                if dist(oside, xy) + dist(side, xo) < dist(side, xy) + dist(oside, xo):
                    r["best"] = dist(oside, xy)
            if method in CONF and kind == "ankle":
                r["conf"] = CONF[method][i][f"{s}_ankle"]
            elif method in CONF and rule in ("big", "small"):
                r["conf"] = CONF[method][i][f"{s}_{rule}_toe"]
            out.append(r)
    return out


def stats(R, key="err"):
    e = [r[key] for r in R]
    if not e:
        return dict(n=0)
    return dict(n=len(e), pictures=len({r["id"] for r in R}), median=round(float(np.median(e)), 2), p90=round(float(np.percentile(e, 90)), 2),
                over10=int(sum(x > 10 for x in e)))


def full(R):
    sw = [r for r in R if r["swap"] is not None]
    return dict(stats(R), swaps=sum(r["swap"] for r in sw), swaps_of=len(sw), best_side=stats(R, "best"))


TIMES = {"all": lambda r: True, "near": lambda r: abs(r["offset"]) <= 6, "rest": lambda r: abs(r["offset"]) > 6}
FEET = {"both": lambda r: True, "kicking": lambda r: r["side"] == "right", "standing": lambda r: r["side"] == "left"}
table = lambda R: {f"{f}/{t}": full([r for r in R if F(r) and T(r)]) for f, F in FEET.items() for t, T in TIMES.items()}
FEET_MODELS = ["sam3d", "sam3d_own_sides", "wb", "wb_turned", "wb_pickconf"]

res = dict(clip="Pulisic", units="% of his height (H_px of handmarks/score); near = within 6 video frames of contact; miss = over 10",
           heels="not scored: nobody marked a heel", left_right_fixed_in=list(M.HN.EXCHANGED), toe={}, ankle={}, as_marked={}, paired={}, confidence={})
for name, mk in (("main", fixed), ("as_marked", marks)):
    toe = {f"{m}/{k}": table(rows(m, "toe", k, mk)) for m in FEET_MODELS for k in TOE}
    ank = {m: table(rows(m, "ankle", None, mk)) for m in PRED}
    if name == "main":
        res["toe"], res["ankle"] = toe, ank
    else:
        res["as_marked"] = dict(toe=toe, ankle=ank)
assert res["toe"]["sam3d/big"]["both/all"]["median"] == round(J("experiments/body/heels/results.json")["Pulisic"]["C_truth"]["all/toe"]["hand_miss_pct"]["median"], 2)


def paired(a, b, keep, B_=4000):
    """a minus b on the same marks; 90% interval from resampling whole pictures."""
    by = {}
    for x, y in zip(a, b):
        assert (x["id"], x["side"]) == (y["id"], y["side"])
        if keep(x):
            by.setdefault(x["id"], []).append((x["err"], y["err"]))
    g = list(by.values())
    flat = np.array(sum(g, []))
    rng = np.random.default_rng(20261223)
    boot = []
    for _ in range(B_):
        s = np.array([p for k in rng.integers(len(g), size=len(g)) for p in g[k]])
        boot.append([np.median(s[:, 0]) - np.median(s[:, 1]), np.mean(s[:, 0] > 10) - np.mean(s[:, 1] > 10)])
    lo, hi = np.percentile(boot, [5, 95], axis=0)
    return dict(n=len(flat), pictures=len(g), median_a=round(float(np.median(flat[:, 0])), 2), median_b=round(float(np.median(flat[:, 1])), 2),
                median_diff_ci90=[round(float(lo[0]), 2), round(float(hi[0]), 2)], a_closer=int((flat[:, 0] < flat[:, 1]).sum()),
                a_misses=int((flat[:, 0] > 10).sum()), b_misses=int((flat[:, 1] > 10).sum()),
                miss_share_diff_ci90=[round(float(lo[1]), 3), round(float(hi[1]), 3)])


keeps = {f"{f}/{t}": (lambda r, F=F, T=T: F(r) and T(r)) for f, F in FEET.items() for t, T in TIMES.items()}
for k, keep in keeps.items():
    for wb in ("wb", "wb_turned", "wb_pickconf"):
        for sam in ("sam3d", "sam3d_own_sides"):
            for rule in ("big", "between", "nearer"):
                res["paired"][f"toe {rule}: {wb} minus {sam}/{k}"] = paired(rows(wb, "toe", rule, fixed), rows(sam, "toe", rule, fixed), keep)
    res["paired"][f"ankle: wb minus huge17/{k}"] = paired(rows("wb", "ankle", None, fixed), rows("huge17", "ankle", None, fixed), keep)
    res["paired"][f"ankle: wb minus sam3d/{k}"] = paired(rows("wb", "ankle", None, fixed), rows("sam3d", "ankle", None, fixed), keep)

for m in ("wb", "wb_turned", "wb_pickconf"):
    for nm, R in (("big_toe", rows(m, "toe", "big", fixed)), ("small_toe", rows(m, "toe", "small", fixed)), ("ankle", rows(m, "ankle", None, fixed))):
        c, e = np.array([r["conf"] for r in R]), np.array([r["err"] for r in R])
        miss, rho = e > 10, spearmanr(c, e)
        auc = mannwhitneyu(-c[miss], -c[~miss]).statistic / (miss.sum() * (~miss).sum())
        res["confidence"][f"{m}/{nm}"] = dict(n=len(R), misses=int(miss.sum()), spearman=round(float(rho.statistic), 2), p=float(f"{rho.pvalue:.2g}"),
                                              chance_a_miss_is_less_confident_than_a_hit=round(float(auc), 2),
                                              median_conf_hit=round(float(np.median(c[~miss])), 2), median_conf_miss=round(float(np.median(c[miss])), 2),
                                              below={str(t): dict(n=int((c < t).sum()), misses=int(miss[c < t].sum())) for t in (0.3, 0.5, 0.7)})
res["confidence"]["median_conf_by_foot_point"] = {n: round(float(np.median([CONF["wb"][i][n] for i in P])), 2) for n in WB}
res["heel_distance_between_models_pct"] = stats([dict(id=i, err=float(np.linalg.norm(PRED["wb"][i][f"{s}_heel"] - PRED["sam3d"][i][f"{s}_heel"]) / P[i]["H_px"] * 100))
                                                 for i in P for s in SIDES])
res["speed"] = dict(device=V["device"], median_s=V["seconds_per_picture_median"], p90_s=V["seconds_per_picture_p90"],
                    huge17_median_s=B["models"]["huge"]["seconds_per_picture_median"])

# ---------------------------------------------------------------- picture: six near-contact pictures, feet only
# rule fixed without looking at any error: per angle, the two pictures nearest contact that have both toes marked
SHOW = [i for v in ("live", "side", "front")
        for i in sorted([i for i in P if P[i]["view"] == v and {"left_toe", "right_toe"} <= set(fixed[i])], key=lambda i: (abs(P[i]["offset"]), i))[:2]]
res["turned_by_confidence"] = [i for i in V["turned"] if sure(V["pictures"][i]) == "rotated180"]
res["picture"] = dict(pictures=SHOW, chosen_by="per angle, the two nearest contact with both toes marked")
(HERE / "results.json").write_text(json.dumps(res, indent=1) + "\n")

GREEN, MAG, CYAN, WHITE, BLACK = (60, 230, 60), (255, 60, 255), (255, 220, 0), (255, 255, 255), (0, 0, 0)
SIDE, tiles = 560, []


def text(im, s, at, col, size=.62):
    w = 1 if size < .7 else 2
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1)):  # outline at the same weight, so the letters line up
        cv2.putText(im, s, (at[0] + dx, at[1] + dy), 0, size, BLACK, w, cv2.LINE_AA)
    cv2.putText(im, s, at, 0, size, col, w, cv2.LINE_AA)


for i in SHOW:
    f = FR[i]
    im = cv2.imread(str(ROOT.parent / "handmarks/crops" / f"{i}.png"))
    corner = np.array(f["crop"][:2], float)
    pts = list(fixed[i].values()) + [PRED[m][i][f"{s}_{q}"] for m in ("sam3d", "wb_pickconf") for s in SIDES for q in PTS]
    lo, hi = np.min(pts, 0), np.max(pts, 0)
    side = max(1.25 * max(hi - lo), .45 * P[i]["H_px"])
    g = SIDE / side
    c = (lo + hi) / 2 - corner
    A = np.array([[g, 0, SIDE / 2 - g * c[0]], [0, g, SIDE / 2 - g * c[1]]])
    im = cv2.warpAffine(im, A, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
    at = lambda q: tuple(int(v) for v in np.round((q - corner) * g + A[:, 2]))
    for m, col in (("sam3d", MAG), ("wb_pickconf", CYAN)):
        for s in SIDES:
            q = {k: at(PRED[m][i][f"{s}_{k}"]) for k in PTS}
            for u, v in (("ankle", "big_toe"), ("ankle", "heel"), ("heel", "big_toe")):
                cv2.line(im, q[u], q[v], col, 1, cv2.LINE_AA)
            for k, rad in (("big_toe", 7), ("small_toe", 4), ("ankle", 5)):
                cv2.circle(im, q[k], rad + 2, BLACK, -1, cv2.LINE_AA)
                cv2.circle(im, q[k], rad, col, -1, cv2.LINE_AA)
            x, y = q["heel"]
            cv2.rectangle(im, (x - 6, y - 6), (x + 6, y + 6), BLACK, -1)
            cv2.rectangle(im, (x - 4, y - 4), (x + 4, y + 4), col, -1)
            text(im, s[0].upper(), (q["big_toe"][0] + 8, q["big_toe"][1] + (18 if m == "wb_pickconf" else -6)), col)
    for n, xy in fixed[i].items():
        p = at(xy)
        rad = 11 if n.endswith("toe") else 8
        cv2.circle(im, p, rad, BLACK, 4, cv2.LINE_AA)
        cv2.circle(im, p, rad, GREEN, 2, cv2.LINE_AA)
        cv2.drawMarker(im, p, GREEN, cv2.MARKER_CROSS, 8, 1)
        text(im, n[0].upper(), (p[0] - 24, p[1] - 8), GREEN)
    bar = np.full((40, SIDE, 3), 24, np.uint8)
    text(bar, f"Pulisic, {f['view']} view, contact {f['offset']:+d} frames", (10, 27), WHITE)
    tiles.append(np.vstack([bar, im]))
grid = np.vstack([np.hstack(tiles[k:k + 2]) for k in (0, 2, 4)])
legend = np.full((76, grid.shape[1], 3), 24, np.uint8)
x = 12
for s, col in (("Hand marks: toe tip, ankle", GREEN), ("SAM 3D Body", MAG), ("ViTPose++ huge whole body (turned if surer)", CYAN)):
    cv2.circle(legend, (x + 9, 24), 9, col, -1, cv2.LINE_AA)
    text(legend, s, (x + 26, 31), WHITE, .7)
    x += 54 + cv2.getTextSize(s, 0, .7, 2)[0][0]
text(legend, "Models: big dot = big toe, small dot = small toe, square = heel. L/R = his left/right foot.", (12, 62), WHITE, .6)
cv2.imwrite(str(HERE / "feet.jpg"), np.vstack([legend, grid]), [cv2.IMWRITE_JPEG_QUALITY, 90])

# ---------------------------------------------------------------- print
line = lambda d: f"n{d['n']:3d} med {d['median']:5.2f} p90 {d['p90']:6.2f} >10 {d['over10']:2d} sw {d['swaps']}/{d['swaps_of']} best {d['best_side']['median']}/{d['best_side']['over10']}"
for block in ("toe", "ankle"):
    for k, t in res[block].items():
        if block == "toe" and k.split("/")[1] == "small" and k.startswith("sam3d_own"):
            continue
        for g in ("both/all", "both/near", "both/rest", "kicking/all", "kicking/near"):
            print(f"{block:5s} {k:24s} {g:13s} {line(t[g])}")
print("-- as marked")
for k in ("sam3d/big", "sam3d_own_sides/big", "wb/big", "wb/nearer", "wb_turned/big", "wb_pickconf/big"):
    print(k, line(res["as_marked"]["toe"][k]["both/all"]))
for m, t in res["as_marked"]["ankle"].items():
    print("ankle", m, line(t["both/all"]))
for k, v in res["paired"].items():
    if ("sam3d/" in k or "huge17" in k or k.startswith("ankle")) and ("both/all" in k or "both/near" in k or "kicking/all" in k):
        print(k, json.dumps(v))
for k, v in res["confidence"].items():
    print(k, json.dumps(v))
print(res["heel_distance_between_models_pct"], res["speed"], SHOW)
