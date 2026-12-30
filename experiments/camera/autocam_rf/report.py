"""Tables from the stored runs, side by side with pipeline/autocam/results.json -> results.json, figs/. No calls, no solving.
    uv run python experiments/camera/autocam_rf/report.py sel          # development shots only: choose version and threshold per project
    uv run python experiments/camera/autocam_rf/report.py"""
import json, sys
import cv2, numpy as np
import schema as S
from raw import FR, best, errors, seen, table
from rf import DEV, W, HERE, calls
from shots import CONTACT, frame, hand


def stats(g, n):
    m = [x["vs_hand"]["mean_px"] for x in g]; p = [x["vs_hand"]["max_px"] for x in g]
    return dict(frames=n, accepted=len(g), median_of_mean_px=round(float(np.median(m)), 2) if m else None, worst_mean_px=max(m, default=None), worst_point_px=max(p, default=None))


def same_places(a, thr, b, thr_b, below=32):
    """Median error of two models over the pitch places BOTH report on the same frame (ids under `below`)."""
    x, y = [], []
    for e in FR:
        cam = hand(e["clip"], e["shot"], e["off"])[0]; k = f"{e['clip']}_{e['frame']}"; d = []
        for ans, t in ((a, thr), (b, thr_b)):
            r, _, side = errors(ans.get(k), cam, t); P = S.points(7.32) if side == "near" else S.turn(S.points(7.32))
            d.append({tuple(np.round(P[i], 1)): (px, i) for i, _, px in r if px is not None})
        for place in d[0].keys() & d[1].keys():
            if d[0][place][1] < below: x.append(d[0][place][0]); y.append(d[1][place][0])
    return dict(points=len(x), median_px=round(float(np.median(x)), 1), pnlcalib_median_px=round(float(np.median(y)), 1))


def paired(rows, other, AU):
    """Cameras on the frames where both the hosted model and `other` are accepted."""
    g = [r for r in rows if r["accepted"] and AU[r["clip"], r["frame"]][other]["accepted"]]
    return dict(frames=len(g), median_px=round(float(np.median([r["vs_hand"]["mean_px"] for r in g])), 2), other_median_px=round(float(np.median([AU[r["clip"], r["frame"]][other]["vs_hand"]["mean_px"] for r in g])), 2))


def select():
    """Rule: most accepted development frames whose camera is within 10 px (mean) of the hand one; then lower median px; then higher threshold."""
    R = json.loads((W / "dev_solve.json").read_text()); T = []
    assert all((r["clip"], r["shot"]) in DEV for r in R)
    for mv in dict.fromkeys(r["model"] for r in R):
        for t in sorted({r["thr"] for r in R}):
            g = [r for r in R if r["model"] == mv and r["thr"] == t]; a = [r for r in g if r["accepted"]]; T.append(dict(model=mv, thr=t, enough_points=sum(r["n_points"] >= 4 for r in g), solved=sum(r["solved"] for r in g), accepted_within_10px=sum(r["vs_hand"]["mean_px"] <= 10 for r in a), **stats(a, len(g))))
    pick = {}
    for t in T:
        p = t["model"].split(":")[0]; key = (t["accepted_within_10px"], -(1e9 if t["median_of_mean_px"] is None else t["median_of_mean_px"]), t["thr"])
        if p not in pick or key > pick[p][0]: pick[p] = (key, f"{t['model']}:{t['thr']}")
    return T, {k: v[1] for k, v in pick.items()}


if __name__ == "__main__":
    T, pick = select()
    if sys.argv[1:] == ["sel"]: print(*T, pick, sep="\n"); sys.exit()
    R = json.loads((W / "final_solve.json").read_text()); auto = json.loads((S.ROOT / "pipeline/autocam/results.json").read_text()); AU = {(r["clip"], r["frame"]): r for r in auto["contact"] + auto["other_frames"]}
    assert len(R) == 70 * len(pick) and {f"{r['model']}:{r['thr']}" for r in R} == set(pick.values())
    cut = {}; raw = {}; shot = {}
    for kind, c in (("contact", True), ("other_frames", False)):
        for name, dv in (("dev_shots", True), ("other_shots", False)):
            rows = [e for e in FR if e["contact"] == c and ((e["clip"], e["shot"]) in DEV) == dv]; d = cut.setdefault(kind, {})[name] = {}
            for w in ("classical", "learned_MV", "combined"): d[w] = stats([AU[e["clip"], e["frame"]][w] for e in rows if AU[e["clip"], e["frame"]][w]["accepted"]], len(rows))
            for p, m in pick.items():
                g = [r for r in R if f"{r['model']}:{r['thr']}" == m and r["contact"] == c and r["dev_shot"] == dv]; d[p] = stats([r for r in g if r["accepted"]], len(g))
                mv = m.split(":"); raw.setdefault(p, {}).setdefault(kind, {})[name] = table(json.loads((W / f"{mv[0]}_{mv[1]}.json").read_text()), float(mv[2]), rows)
    PN = json.loads((S.ROOT / "pipeline/autocam/work/learned.json").read_text())["MV"]; from solve import PNL
    inv = {k: i for i, k in enumerate(PNL)}
    # the same measure for PnLCalib's network, on the 32 places both name, at its own middle threshold
    pn = {k: dict(predictions=[dict(confidence=1, keypoints=[dict(class_id=inv[int(i)], confidence=p, x=u, y=v) for i, (u, v, p) in r["kp"].items() if int(i) in inv])]) for k, r in PN.items()}
    for kind, c in (("contact", True), ("other_frames", False)):
        for name, dv in (("dev_shots", True), ("other_shots", False)): raw.setdefault("PnLCalib_MV_same_32_places", {}).setdefault(kind, {})[name] = table(pn, .3, [e for e in FR if e["contact"] == c and ((e["clip"], e["shot"]) in DEV) == dv], 7.32)
    for k in CONTACT:
        F = [e for e in FR if (e["clip"], e["shot"]) == k]; d = shot["/".join(k)] = dict(dev=k in DEV)
        for p, m in pick.items():
            mv = m.split(":"); g = [r for r in R if f"{r['model']}:{r['thr']}" == m and (r["clip"], r["shot"]) == k]; n = [r["n_points"] for r in g]
            d[p] = dict(raw=table(json.loads((W / f"{mv[0]}_{mv[1]}.json").read_text()), float(mv[2]), F), points_per_frame=[min(n), max(n)], frames_with_4_points=sum(x >= 4 for x in n), accepted_contact=sum(r["accepted"] for r in g if r["contact"]), accepted_other=sum(r["accepted"] for r in g if not r["contact"]),
                        contact=next(dict(n_points=r["n_points"], accepted=r["accepted"], vs_hand=r.get("vs_hand"), why=r["check"].get("why"), network_only=r["network_only"], network_plus_solver=r["network_plus_solver"]) for r in g if r["contact"]))
        d["PnLCalib_raw"] = table(pn, .3, F, 7.32)
        for w in ("classical", "learned_MV"): d[w] = dict(accepted_contact=sum(AU[e["clip"], e["frame"]][w]["accepted"] for e in F if e["contact"]), accepted_other=sum(AU[e["clip"], e["frame"]][w]["accepted"] for e in F if not e["contact"]))
    pr = json.loads((W / "probe.json").read_text())
    out = dict(note="Distances are to the hand cameras, which are not ground truth. Version and threshold were chosen on the four development shots only.", versions={m: dict(answered=sorted(int(k.split("/")[1]) for k, v in pr.items() if v["status"] == 200 and k.startswith(m + "/")), http_404=sorted(int(k.split("/")[1]) for k, v in pr.items() if v["status"] == 404 and k.startswith(m + "/"))) for m in pick},
               calls=calls(), chosen=pick, choice_table=T, split=cut, raw_keypoint_error=raw, per_shot=shot, frames=R)
    (HERE / "results.json").write_text(json.dumps(out, indent=1)); print(json.dumps(dict(chosen=pick, split=cut, raw=raw), indent=0)); 
    for k, d in shot.items(): print(k, json.dumps(d))
    allraw = {p: {str(t): table(json.loads((W / f"{m.split(':')[0]}_{m.split(':')[1]}.json").read_text()), t, FR) for t in (.05, .5, .9)} for p, m in pick.items()}; allraw["PnLCalib_MV_same_32_places"] = {str(t): table(pn, t, FR, 7.32) for t in (.05, .3, .5)}
    out["same_places_as_pnlcalib"], out["accepted_by_both"] = {}, {}
    for p, m in pick.items():
        mv = m.split(":"); a = json.loads((W / f"{mv[0]}_{mv[1]}.json").read_text())
        out["same_places_as_pnlcalib"][p] = dict(all_ids=same_places(a, float(mv[2]), pn, .3), near_end_ids=same_places(a, float(mv[2]), pn, .3, 13))
        out["accepted_by_both"][p] = {w: paired([r for r in R if f"{r['model']}:{r['thr']}" == m], w, AU) for w in ("learned_MV", "classical")}
    print("SAME", json.dumps(out["same_places_as_pnlcalib"]), "PAIRED", json.dumps(out["accepted_by_both"]))
    out["raw_all_70_frames_by_confidence"] = allraw; (HERE / "results.json").write_text(json.dumps(out, indent=1)); print("ALL70", json.dumps(allraw, indent=0))
