"""Score variants A-F against the by-eye boot marks and the hand-marked body; retriangulate. No network. Writes results.json, tables.md (pasted into summary.md), sheet.jpg.

  uv run -q --with numpy --with opencv-python-headless --with scipy --with matplotlib python experiments/body/baseline/sam3d/foot/analyse.py
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep import *  # noqa: F403
import triangulate_n as T
from look_masks import marks
ALL = "ABCDEF"; BAD = (-6, -4, -2); CTRL = (-8, 0, 2); I = C.IDX; FOOT = ["right_ankle", "right_toe"]
REST = [I[n] for n in C.OURS if n not in FOOT + ["right_knee"]]; ARMS = [I[n] for n in C.ARMS]; LF = [I["left_ankle"], I["left_toe"]]
MIN_INSIDE = 0.5      # F: share of the picked person's joints inside the outline below which he is not our player (found: at most 0.19 or at least 0.75)
OMITTED = [("live", -6), ("front", -6), ("front", -4), ("front", -2)]      # pictures whose boot marks lie well outside the original outline
COL = {"A": (255, 255, 255), "B": (80, 220, 80), "C": (255, 120, 40), "D": (0, 150, 255), "E": (255, 0, 255), "F": (255, 255, 0)}


def people2d(raw, e):
    res = raw.get("result") or {}; names = K.find_key(res, "keypoint_names"); out = []
    for p in K.find_key(res, "people") or []:
        k2 = K.arr(p, "keypoints_2d", k=2); nm = names if names and len(names) == len(k2) else C.MHR70
        (k,), _ = C.map_model(nm, [k2]); out.append(K.to_frame(k, e))
    return out


def load(v, es):
    d = SRC if v == "A" else HERE / v; by, _ = T.load_inputs(d, ref, views, href)
    by = {o: {w: x for w, x in r.items() if w in VIEWS} for o, r in by.items() if o in OFFS}; pick = {}
    if v == "F":      # choose the person by overlap with the SAM 3 outline, not by our body
        for e in json.loads((d / "index.json").read_text())["entries"]:
            f = d / "raw" / f"{e['id']}.json"
            if not f.exists(): continue
            ps = people2d(json.loads(f.read_text()), e)
            if not ps: pick[e["id"]] = {"n": 0}; continue
            a = [x for x in es if x["id"] == e["id"]][0]; m = dil(mask_of(a), 2)
            def ins(P):
                q = np.round(P - a["crop"][:2]).astype(int); ok = (q >= 0).all(1) & (q[:, 0] < m.shape[1]) & (q[:, 1] < m.shape[0])
                return float(np.mean([ok[i] and m[q[i, 1], q[i, 0]] for i in range(16)]))
            s = [ins(P) for P in ps]; b = int(np.argmax(s)); x = by[e["offset"]][e["view"]]
            pick[e["id"]] = {"n": len(ps), "inside_outline": [round(z, 2) for z in s], "wrong_person": max(s) < MIN_INSIDE, "same_as_centre_pick": bool(np.allclose(ps[b], x["kp"], equal_nan=True))}
            x["kp"] = ps[b]
    return by, pick


def main():
    _, es = entries(); R = {}; picks = {}; recs = {}; KP = {}
    for v in ALL:
        by, pk = load(v, es); picks[v] = pk; recs[v] = {o: T.process_moment(o, by[o], ref, []) for o in by}; KP[v] = by
        for e in es:
            x = by.get(e["offset"], {}).get(e["view"])
            if not x or "error" in x: assert v != "F", e["id"]; R.setdefault(e["id"], {})[v] = None; continue
            kp, r2 = x["kp"], x["ref2"]; M = np.array([marks[(e["view"], e["offset"], j)] for j in FOOT])
            d = lambda a, b: np.linalg.norm(a - b, axis=-1)
            rt, lt = kp[[I[j] for j in FOOT]], kp[LF]; dh = d(kp, r2)
            sw = d(T.swap_chain(kp, C.LEGS), r2)[[I[n] for n in C.LEGS]].sum() < dh[[I[n] for n in C.LEGS]].sum()
            R.setdefault(e["id"], {})[v] = {"ankle_px": float(d(rt, M)[0]), "toe_px": float(d(rt, M)[1]), "ankle_to_hand_px": float(dh[I["right_ankle"]]), "toe_to_hand_px": float(dh[I["right_toe"]]),
                "right_to_LEFT_hand_foot_px": float(d(rt, r2[LF]).mean()), "left_foot_to_hand_px": float(dh[LF].mean()), "left_to_mark_px": float(d(lt, M).mean()), "legs_swapped": bool(sw),
                "rest_median_px": float(np.median(dh[REST])), "arms_median_px": float(np.median(dh[ARMS])), "n_people": x["n_people"], "hpx": x["hpx"],
                "wrong_person": bool(pk.get(e["id"], {}).get("wrong_person", False))}
    good = lambda q: q is not None and not q["wrong_person"]; wrong = {v: [i for i, r in R.items() if r[v] and r[v]["wrong_person"]] for v in ALL}
    tri = {v: {} for v in ALL}
    for v in ALL:
        for o, r in recs[v].items():
            if "X" not in r: tri[v][o] = {"skip": r["skip"]}; continue
            assert not [w for w in r["views"] if f"{w}_{o:+04d}" in wrong[v]], (v, o)      # a wrong person must never enter the triangulation
            D = np.linalg.norm(r["X"] - r["J"], axis=1) * 100
            px = {w: [float(np.linalg.norm(C.project(r["cams"][w], r["X"][I[j]]) - marks[(w, o, j)])) for j in FOOT] for w in r["views"]}
            tri[v][o] = {"ankle_cm": D[I["right_ankle"]], "toe_cm": D[I["right_toe"]], "rest_median_cm": float(np.median(D[REST])), "arms_median_cm": float(np.median(D[ARMS])),
                         "tri_to_marks_px": px, "dropped": {n: q["view"] for n, q in r["dropped"].items()}, "flips": {c: [w for w, f in r["flips"][c].items() if f] for c in r["flips"]}, "flagged": r["flagged_views"]}
    L = []; P = lambda s="": L.append(s); hd = lambda c: (P("| " + c + " | " + " | ".join(ALL) + " |"), P("|---|" + "---|" * 6))
    P("### Model's right ankle / toe to the by-eye marks, px (* = legs labelled the wrong way round against the hand-marked body)\n"); hd("picture")
    for o in OFFS:
        for w in VIEWS:
            r = R[f"{w}_{o:+04d}"]; P(f"| {w} {o:+d} | " + " | ".join("-" if not r[v] else "wrong person" if r[v]["wrong_person"] else f"{r[v]['ankle_px']:.0f} / {r[v]['toe_px']:.0f}{'*' if r[v]['legs_swapped'] else ''}" for v in ALL) + " |")
    P("\n### Medians over ankle+toe, px to marks (pictures where the target player was not returned are left out and counted)\n"); hd("set"); med = {}
    def row(nm, ps):
        c = []; med[nm] = {}
        for v in ALL:
            z = [R[f"{u}_{o:+04d}"][v] for u, o in ps]; g = [q for q in z if good(q)]; y = [q[k] for q in g for k in ("ankle_px", "toe_px")]; bad = len(z) - len(g)
            med[nm][v] = {"median_px": float(np.median(y)) if y else None, "max_px": max(y) if y else None, "pictures": len(g), "wrong_person": bad}
            c.append((f"{np.median(y):.0f} (max {max(y):.0f})" if y else "-") + (f"; {bad} of {len(z)} wrong person" if bad else ""))
        P(f"| {nm} | " + " | ".join(c) + " |")
    for nm, S in (("-6,-4,-2", BAD), ("controls", CTRL)):
        for w in VIEWS + ["all"]: row(f"{nm} {w}", [(u, o) for o in S for u in VIEWS if w in (u, "all")])
        if wrong["F"]: row(f"{nm} all, only pictures where F returned him", [(u, o) for o in S for u in VIEWS if f"{u}_{o:+04d}" not in wrong["F"]])
    row("4 pictures whose boot the outline omits", OMITTED)
    P("\n### Triangulated right ankle / toe to the hand-marked body, cm\n"); hd("offset")
    for o in OFFS: P(f"| {o:+d} | " + " | ".join("skip" if "skip" in tri[v][o] else f"{tri[v][o]['ankle_cm']:.0f} / {tri[v][o]['toe_cm']:.0f}" for v in ALL) + " |")
    P("\n### Triangulated foot reprojected, px to marks (live, side, front; ankle/toe; - = view not used)\n"); hd("offset")
    for o in OFFS: P(f"| {o:+d} | " + " | ".join("skip" if "skip" in tri[v][o] else ", ".join("{:.0f}/{:.0f}".format(*tri[v][o]["tri_to_marks_px"][w]) if w in tri[v][o]["tri_to_marks_px"] else "-" for w in VIEWS) for v in ALL) + " |")
    P("\n### Side effects: 13 joints other than the right knee/ankle/toe\n"); hd("measure"); ok_ = lambda v: [r for r in R.values() if good(r[v])]
    for nm, k in (("median px to hand body, all 13", "rest_median_px"), ("arms px", "arms_median_px"), ("left ankle+toe px", "left_foot_to_hand_px")):
        P(f"| {nm} (median over 18, F over {len(ok_('F'))}; paired change from A) | " + " | ".join(f"{np.median([r[v][k] for r in ok_(v)]):.1f} ({np.median([r[v][k] - r['A'][k] for r in ok_(v)]):+.1f}, worst {max(r[v][k] - r['A'][k] for r in ok_(v)):+.0f})" for v in ALL) + " |")
    P("| 3D cm, 13 joints, median of 6 moments | " + " | ".join(f"{np.median([t['rest_median_cm'] for t in tri[v].values() if 'skip' not in t]):.1f}" for v in ALL) + " |")
    P("\nF, people returned and share of joints inside the outline: " + "; ".join(f"{k}: {p}" for k, p in picks["F"].items()))
    P("\nDropped views / flips at -6..-2: " + "; ".join(f"{v}{o:+d}: {tri[v][o].get('dropped')} {tri[v][o].get('flips')} {tri[v][o].get('flagged')}" for v in ALL for o in BAD))
    (HERE / "results.json").write_text(json.dumps({"pictures": R, "triangulated": tri, "medians": med, "F_person_pick": picks["F"], "wrong_person": wrong, "masks": json.loads((HERE / "masks.json").read_text())}, indent=1, default=float))
    (HERE / "tables.md").write_text("\n".join(L)); print("\n".join(L)); sheet(es, KP, R)


def sheet(es, KP, R):
    Z = 400; big = []
    for o in BAD:
        for w in VIEWS:
            e = [x for x in es if x["view"] == w and x["offset"] == o][0]; H = hpx(e); r2 = hand2d(e); off = np.array(e["crop"][:2], float)
            c = (r2.min(0) + r2.max(0)) / 2 - off; h = 0.68 * H; a = c - h; z = Z / (2 * h); T_ = np.array([[z, 0, -a[0] * z], [0, z, -a[1] * z]])
            base = cv2.warpAffine(cv2.imread(str(SRC / "crops" / f"{e['id']}.jpg")), T_, (Z, Z), flags=cv2.INTER_CUBIC); tiles = [base.copy()]
            cv2.putText(tiles[0], e["id"], (6, 22), 0, .65, (0, 255, 255), 2)
            for v in ALL:
                t = base.copy()
                for q, col, th in ((("A", (255, 255, 255), 2),) if v in "AF" else (("A", (255, 255, 255), 1), (v, COL[v], 2))):
                    m = cv2.warpAffine(mask_of(e, SRC if q == "A" else HERE / q).astype(np.uint8) * 255, T_, (Z, Z)) > 127
                    cv2.drawContours(t, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, col, th)
                kp = (KP[v][o][w]["kp"] - off - a) * z; pt = lambda j: tuple(int(x) for x in kp[I[j]])
                for s, col in (("left", (255, 160, 60)), ("right", (0, 0, 255))):
                    for p, q in zip(LEG, LEG[1:]): cv2.line(t, pt(f"{s}_{p}"), pt(f"{s}_{q}"), (0, 0, 0), 5, cv2.LINE_AA); cv2.line(t, pt(f"{s}_{p}"), pt(f"{s}_{q}"), col, 3, cv2.LINE_AA)
                for j in FOOT:
                    p = tuple(int(x) for x in (marks[(w, o, j)] - off - a) * z); cv2.drawMarker(t, p, (0, 0, 0), cv2.MARKER_CROSS, 20, 5); cv2.drawMarker(t, p, (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
                cv2.putText(t, v, (8, 28), 0, .9, (0, 0, 0), 5); cv2.putText(t, v + (": wrong person" if R[e["id"]][v]["wrong_person"] else ""), (8, 28), 0, .9, COL[v], 2); tiles.append(t)
            big.append(np.hstack(tiles))
    head = np.zeros((40, big[0].shape[1], 3), np.uint8)
    cv2.putText(head, "white = SAM 3 outline (A), colour = mask sent; model legs: RED right (kicking), BLUE left; yellow crosses = by-eye ankle + toe. B +5%  C +15%  D +hand-body leg tube  E +motion streak  F no mask", (8, 28), 0, .75, (255, 255, 255), 2)
    cv2.imwrite(str(HERE / "sheet.jpg"), np.vstack([head] + big), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__": main()
