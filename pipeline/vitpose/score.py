"""Score ViTPose, stock RF-DETR and SAM 3D Body against the hand marks. Offline, stored predictions only.
    pipeline/workflow/.venv/bin/python pipeline/vitpose/score.py          (from the project folder) -> results.json, compare.jpg
Same pictures, height (H_px) and "over 10% of height = clear miss" as handmarks/score. Ankles: the blind marks.
Knees and wrists: the step-2 marks, made with the fitted body in view (so they flatter anything close to that fit).
"""
import json, sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parent / "experiments/body/baseline/sam3d"))
import common as C, compare as K  # noqa: E402,E401

J = lambda p: json.loads((ROOT.parent / p).read_text())
CLIP = "Pulisic"
COCO = {f"{s}_{j}": i + (s == "right") for j, i in (("shoulder", 5), ("elbow", 7), ("wrist", 9), ("hip", 11), ("knee", 13), ("ankle", 15))
        for s in ("left", "right")}
KINDS = ["ankle", "knee", "wrist"]
SCORED = [f"{s}_{k}" for k in KINDS for s in ("right", "left")]
DRAWN = [f"{s}_{k}" for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("right", "left")]
other = lambda n: n.replace("right", "x").replace("left", "right").replace("x", "left")

V = json.loads((HERE / "predictions.json").read_text())
P = J("handmarks/score/predictions.json")["pictures"]
RF = J("handmarks/score/rfdetr.json")
FR = {f["id"]: f for f in J("handmarks/frames.json")["frames"]}
SAM = {e["id"]: e for e in J("experiments/body/baseline/sam3d/out_kick/index.json")["entries"]}

marks = {}  # picture -> joint -> (xy, origin)
for i in P:
    d = J(f"handmarks/marks/{i}.json")
    m = {n: q for n, q in d["marks"].items() if q["stage"] == 2 and n.split("_")[-1] in ("knee", "wrist")}
    m.update({n: q for n, q in d["blind"]["marks"].items() if n.endswith("ankle")})
    marks[i] = {n: (np.array([q["x"], q["y"]]), q["origin"]) for n, q in m.items() if q["status"] == "placed"}


def sam_points(i):
    e = SAM[i]
    m, why = K.read_person(J(f"experiments/body/baseline/sam3d/out_kick/raw/{i}.json"), np.array(e["sent"], float) / 2, FR[i]["offset"])
    assert m, why
    (k,), _ = C.map_model(m["names"], [m["kp2"]])
    k = K.to_frame(k, e)
    return {n: k[C.IDX[n]] for n in DRAWN}


def coco_points(kp):
    return {n: np.array(kp[COCO[n]], float) for n in DRAWN}


# method -> picture -> (points or None, confidence per joint or None)
METHODS = {}
for name in ("rf_upright", "rf_best"):
    METHODS[name] = {}
    for i in P:
        cand = [RF[i]["upright"]["pick"]] if name == "rf_upright" else [RF[i]["upright"]["pick"], RF[i]["turned"]["pick"]]
        best = max([c for c in cand if c], key=lambda c: c["score"], default=None)
        METHODS[name][i] = (coco_points(best["kp"]) if best else None, None)
METHODS["sam3d"] = {i: (sam_points(i), None) for i in P}
for i in P:  # same SAM 3D Body points as the earlier scoring
    for n in ("left_ankle", "right_ankle"):
        assert np.allclose(METHODS["sam3d"][i][0][n], P[i]["methods"]["sam2d"][n], atol=1e-6)


def vit(size, i, which):
    p = V["models"][size]["pictures"][i][which]
    return coco_points(p["xy"]), {n: p["conf"][COCO[n]] for n in SCORED}


for size in ("base", "huge"):
    METHODS[f"vit_{size}"] = {i: vit(size, i, "upright") for i in P}
    # pictures where he is tipped 45 degrees or more: turned 180 degrees first
    METHODS[f"vit_{size}_rot"] = {i: vit(size, i, "rotated180" if i in V["turned"] else "upright") for i in P}
    # turned or not, whichever answer has the higher mean confidence over all 17 joints (no marks used)
    conf = lambda i, w: np.mean(V["models"][size]["pictures"][i][w]["conf"])
    METHODS[f"vit_{size}_pickconf"] = {i: vit(size, i, max(V["models"][size]["pictures"][i], key=lambda w: conf(i, w))) for i in P}


def rows(method):
    out = []
    for i in P:
        pts, conf = METHODS[method][i]
        H = P[i]["H_px"]
        for n, (xy, origin) in marks[i].items():
            r = dict(id=i, view=P[i]["view"], offset=P[i]["offset"], joint=n, kind=n.split("_")[1], err=None, swap=None, best=None,
                     conf=conf and conf[n], origin=origin)
            if pts is not None:
                dist = lambda a, b: float(np.linalg.norm(pts[a] - b) / H * 100)
                r["err"] = r["best"] = dist(n, xy)
                o = other(n)
                if o in marks[i]:
                    xo = marks[i][o][0]
                    r["swap"] = bool(np.linalg.norm(pts[n] - xo) < np.linalg.norm(pts[n] - xy))
                    if dist(o, xy) + dist(n, xo) < dist(n, xy) + dist(o, xo):
                        r["best"] = dist(o, xy)
            out.append(r)
    return out


ROWS = {m: rows(m) for m in METHODS}


def stats(R, key="err"):
    e = [r[key] for r in R if r[key] is not None]
    out = dict(n=len(e), missed=len(R) - len(e), pictures=len({r["id"] for r in R if r[key] is not None}))
    if e:
        out.update(median=round(float(np.median(e)), 2), p90=round(float(np.percentile(e, 90)), 2), over10=int(sum(x > 10 for x in e)))
    return out


def full(R):
    sw = [r for r in R if r["swap"] is not None]
    return dict(stats(R), swaps=sum(r["swap"] for r in sw), swaps_of=len(sw), best_side=stats(R, "best"))


GROUPS = {"ankle": lambda r: r["kind"] == "ankle", "knee": lambda r: r["kind"] == "knee", "wrist": lambda r: r["kind"] == "wrist",
          "kicking_ankle": lambda r: r["joint"] == "right_ankle", "standing_ankle": lambda r: r["joint"] == "left_ankle"}
TIMES = {"all": lambda r: True, "near": lambda r: abs(r["offset"]) <= 6, "rest": lambda r: abs(r["offset"]) > 6}
found = {(r["id"], r["joint"]) for r in ROWS["rf_upright"] if r["err"] is not None}

res = dict(clip=CLIP, units="% of his height (H_px of handmarks/score); near = within 6 video frames of contact",
           note="Only one clip has human hand marks. Ronaldo's marks in this project were read by eye by the AI and are not used.",
           toes="not scored: the ViTPose COCO head has no toe or foot points and the usyd-community ports expose only 17",
           pictures=len(P), joints_dragged={k: sum(o == "dragged" for i in P for n, (_, o) in marks[i].items() if n.endswith(k)) for k in KINDS},
           main={}, per_view={}, common_with_rf_upright={}, paired={}, confidence={}, turned={}, upside_down={})
for m, R in ROWS.items():
    res["main"][m] = {f"{g}/{t}": full([r for r in R if G(r) and T(r)]) for g, G in GROUPS.items() for t, T in TIMES.items()}
    res["per_view"][m] = {f"ankle/{v}": full([r for r in R if r["kind"] == "ankle" and r["view"] == v]) for v in ("live", "side", "front")}
    res["common_with_rf_upright"][m] = {f"{g}/{t}": stats([r for r in R if GROUPS[g](r) and T(r) and (r["id"], r["joint"]) in found])
                                        for g in ("ankle", "kicking_ankle") for t, T in TIMES.items()}


def paired(a, b, keep, B=4000):
    """a minus b on the joints both answered; 90% interval from resampling whole pictures."""
    base = {(r["id"], r["joint"]): r for r in ROWS[b] if r["err"] is not None}
    by = {}
    for r in ROWS[a]:
        k = (r["id"], r["joint"])
        if keep(r) and r["err"] is not None and k in base:
            by.setdefault(r["id"], []).append((r["err"], base[k]["err"]))
    g = list(by.values())
    flat = np.array(sum(g, []))
    rng = np.random.default_rng(20261223)
    boot = []
    for _ in range(B):
        x = np.array([p for k in rng.integers(len(g), size=len(g)) for p in g[k]])
        boot.append([np.median(x[:, 0] - x[:, 1]), np.mean(x[:, 0] > 10) - np.mean(x[:, 1] > 10)])
    lo, hi = np.percentile(boot, [5, 95], axis=0)
    d = flat[:, 0] - flat[:, 1]
    return dict(n=len(d), pictures=len(g), median_diff=round(float(np.median(d)), 2), median_diff_ci90=[round(float(lo[0]), 2), round(float(hi[0]), 2)],
                a_closer=int((d < 0).sum()), a_misses=int((flat[:, 0] > 10).sum()), b_misses=int((flat[:, 1] > 10).sum()),
                miss_share_diff_ci90=[round(float(lo[1]), 3), round(float(hi[1]), 3)])


for a in ("vit_base", "vit_huge"):
    for b in ("rf_upright", "rf_best", "sam3d"):
        for g in ("ankle", "kicking_ankle", "knee", "wrist"):
            for t in ("all", "near"):
                res["paired"][f"{a} minus {b}/{g}/{t}"] = paired(a, b, lambda r, g=g, t=t: GROUPS[g](r) and TIMES[t](r))
for g in ("ankle", "kicking_ankle"):
    res["paired"][f"vit_huge minus vit_base/{g}/all"] = paired("vit_huge", "vit_base", GROUPS[g])

for size in ("base", "huge"):
    R = [r for r in ROWS[f"vit_{size}"] if r["err"] is not None]
    for nm, sub in (("ankle", [r for r in R if r["kind"] == "ankle"]), ("all_scored", R)):
        c, e = np.array([r["conf"] for r in sub]), np.array([r["err"] for r in sub])
        rho = spearmanr(c, e)
        lowc = c < 0.5
        res["confidence"][f"{size}/{nm}"] = dict(n=len(sub), spearman=round(float(rho.statistic), 2), p=float(f"{rho.pvalue:.2g}"),
                                                 below_05=dict(n=int(lowc.sum()), misses=int((e[lowc] > 10).sum())),
                                                 above_05=dict(n=int((~lowc).sum()), misses=int((e[~lowc] > 10).sum())))
    for part in ("turned", "upside_down"):  # tipped 45 degrees or more; and the head-below-hips ones alone
        for m in (f"vit_{size}", f"vit_{size}_rot", f"vit_{size}_pickconf", "rf_upright", "rf_best", "sam3d"):
            sub = [r for r in ROWS[m] if r["id"] in V[part]]
            res[part][m] = {g: full([r for r in sub if G(r)]) for g, G in GROUPS.items()}
            res[part][m]["kicking_ankle_near"] = full([r for r in sub if GROUPS["kicking_ankle"](r) and TIMES["near"](r)])
# handmarks/score already flags these two pictures as a likely left/right slip by the person marking
SLIPS = ["live_-012", "side_-014"]
res["without_2_likely_mark_slips"] = dict(pictures_left_out=SLIPS, **{
    m: {f"{g}/{t}": full([r for r in R if r["id"] not in SLIPS and GROUPS[g](r) and TIMES[t](r)]) for g in ("ankle", "kicking_ankle") for t in TIMES}
    for m, R in ROWS.items()})
res["turned_pictures"] = V["turned"]
res["upside_down_pictures"] = V["upside_down"]
res["kicking_ankle_by_picture"] = {
    i: {m: next((None if r["err"] is None else round(r["err"], 1) for r in ROWS[m] if r["id"] == i and r["joint"] == "right_ankle"), None)
        for m in ROWS} for i in P if "right_ankle" in marks[i]}
res["speed"] = {s: dict(device=V["device"], median_s=d["seconds_per_picture_median"], p90_s=d["seconds_per_picture_p90"]) for s, d in V["models"].items()}

# ---------------------------------------------------------------- picture: six hardest near-contact
FOUR = ["rf_best", "sam3d", "vit_base", "vit_huge"]


def mean_ankle(i):
    e = [r["err"] for m in FOUR for r in ROWS[m] if r["id"] == i and r["kind"] == "ankle" and r["err"] is not None]
    return float(np.mean(e)) if e else -1.0


hard = sorted([i for i in P if abs(P[i]["offset"]) <= 6], key=lambda i: -mean_ankle(i))[:6]
near = lambda m: res["main"][m]["ankle/near"]
best_vit = min(("vit_base", "vit_huge"), key=lambda m: (near(m)["over10"], near(m)["median"]))
res["compare"] = dict(pictures=hard, chosen_by="largest mean ankle error over RF-DETR best, SAM 3D Body, ViTPose base, huge", vitpose_drawn=best_vit)
(HERE / "results.json").write_text(json.dumps(res, indent=1))

BONES = [("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle")]
GREEN, RED, CYAN, WHITE, BLACK = (60, 230, 60), (60, 60, 255), (255, 220, 0), (255, 255, 255), (0, 0, 0)
SIDE, tiles = 620, []
for i in hard:
    f = FR[i]
    im = cv2.imread(str(ROOT.parent / "handmarks/crops" / f"{i}.png"))
    corner = np.array(f["crop"][:2], float)
    b = f["box"]
    side = 1.3 * max(b[2] - b[0], b[3] - b[1])
    g = SIDE / side
    centre = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - corner
    A = np.array([[g, 0, SIDE / 2 - g * centre[0]], [0, g, SIDE / 2 - g * centre[1]]])
    im = cv2.warpAffine(im, A, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
    at = lambda q: tuple(int(v) for v in np.round((q - corner) * g + A[:, 2]))
    for m, col in (("rf_best", RED), (best_vit, CYAN)):
        pts = METHODS[m][i][0]
        if pts is None:
            continue
        for s in ("left", "right"):
            for u, v in BONES:
                a, c = at(pts[f"{s}_{u}"]), at(pts[f"{s}_{v}"])
                cv2.line(im, a, c, BLACK, 7 if s == "right" else 5, cv2.LINE_AA)
                cv2.line(im, a, c, col, 4 if s == "right" else 2, cv2.LINE_AA)
            cv2.circle(im, at(pts[f"{s}_ankle"]), 8, BLACK, -1, cv2.LINE_AA)
            cv2.circle(im, at(pts[f"{s}_ankle"]), 6, col, -1, cv2.LINE_AA)
    for n, (xy, _) in marks[i].items():
        big = n.endswith("ankle")
        cv2.circle(im, at(xy), 11 if big else 7, BLACK, -1, cv2.LINE_AA)
        cv2.circle(im, at(xy), 9 if big else 5, GREEN, -1, cv2.LINE_AA)
        if big:
            cv2.putText(im, n[0].upper(), (at(xy)[0] + 12, at(xy)[1] - 8), 0, 0.7, BLACK, 4, cv2.LINE_AA)
            cv2.putText(im, n[0].upper(), (at(xy)[0] + 12, at(xy)[1] - 8), 0, 0.7, GREEN, 2, cv2.LINE_AA)
    bar = np.full((40, SIDE, 3), 24, np.uint8)
    cv2.putText(bar, f"{CLIP}, {f['view']} view, contact {f['offset']:+d} frames" + ("" if METHODS["rf_best"][i][0] else "  (RF-DETR: not found)"),
                (10, 27), 0, 0.65, WHITE, 1, cv2.LINE_AA)
    tiles.append(np.vstack([bar, im]))
grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
legend = np.full((64, grid.shape[1], 3), 24, np.uint8)
x = 14
for text, col in (("Hand marks (big dot = ankle, R = kicking leg)", GREEN), ("Stock RF-DETR (upright or turned 90)", RED),
                  (f"ViTPose+ {best_vit.split('_')[1]} (upright)", CYAN)):
    cv2.circle(legend, (x + 10, 32), 10, col, -1, cv2.LINE_AA)
    cv2.putText(legend, text, (x + 28, 40), 0, 0.75, WHITE, 2, cv2.LINE_AA)
    x += 60 + cv2.getTextSize(text, 0, 0.75, 2)[0][0]
cv2.putText(legend, "Thick line = right side.", (x, 40), 0, 0.65, WHITE, 1, cv2.LINE_AA)
cv2.imwrite(str(HERE / "compare.jpg"), np.vstack([legend, grid]), [cv2.IMWRITE_JPEG_QUALITY, 90])

# ---------------------------------------------------------------- print
for m in METHODS:
    print(m)
    for g in GROUPS:
        for t in TIMES:
            d = res["main"][m][f"{g}/{t}"]
            if d["n"]:
                print(f"  {g:14s} {t:4s} n{d['n']:3d} miss{d['missed']:2d} med {d['median']:6.2f} p90 {d['p90']:6.2f} >10 {d['over10']:2d} swaps {d['swaps']}/{d['swaps_of']} | best-side med {d['best_side']['median']} p90 {d['best_side']['p90']} >10 {d['best_side']['over10']}")
for k in ("paired", "confidence", "turned_pictures", "turned", "upside_down_pictures", "upside_down", "per_view", "common_with_rf_upright", "kicking_ankle_by_picture", "speed", "compare", "joints_dragged", "without_2_likely_mark_slips"):
    print("--", k)
    v = res[k]
    if k in ("upside_down", "turned"):
        for m, d in v.items():
            print(m, {g: (x.get("n"), x.get("median"), x.get("over10"), x.get("swaps")) for g, x in d.items()})
    elif isinstance(v, dict):
        for a, b in v.items():
            print(a, json.dumps(b))
    else:
        print(v)
