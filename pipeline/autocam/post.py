"""Collect the runs: combined choice, shared-position solve per shot, player-position swap test, comparison pictures -> results.json, figs/."""
import json
import cv2, numpy as np
from shots import CONTACT, HERE, ROOT, Camera, frame, hand
import assign as A, solver as S
import learned_solve as B
from common import cam_json, cam_of, T, feature_rms
from evaluate import compare
from draw import draw
from pitchcam.camera import triangulate
R = json.loads((HERE / "work/all.json").read_text()); R.sort(key=lambda r: (list(CONTACT).index((r["clip"], r["shot"])), not r["contact"], r["off"]))
SAM = {(r["clip"], r["shot"]): r["sam"] for r in json.loads((HERE / "work/sam.json").read_text())}
ways = ["classical", "learned_SV", "learned_MV"]
DEV_SHOTS = [("pulisic", "side"), ("pulisic", "front"), ("ronaldo", "live"), ("ronaldo", "side_slow")]
# runs made before the split stored the camera AFTER the solver as "network_only_*": rename it, and redo the PnP camera from the cached network answers (no search, no refinement)
for r in R:
    for W in ("SV", "MV"):
        if "network_only_" + W not in r or "network_plus_solver_" + W in r: continue
        st = B.starts(B.REC[W][f"{r['clip']}_{r['frame']}"]); h = hand(r["clip"], r["shot"], r["off"])[0]; old = r["network_only_" + W]
        new = compare(st[0][1], h) if st else None
        assert (new is None) == (not old["vs_hand"]) and (new is None or abs(new["mean_px"] - old["vs_hand"]["mean_px"]) < .05), ("start not reproduced", r["clip"], r["shot"], r["off"], W)
        r["network_plus_solver_" + W] = old; r["network_only_" + W] = dict(solved=bool(st), vs_hand=compare(st[0][3], h) if st else None)
for r in R:
    r["dev_shot"] = (r["clip"], r["shot"]) in DEV_SHOTS
    for w in ways:
        if w in r and r[w]["solved"]: r[w]["check"]["goal_checked"] = r[w]["score"]["goal"] is not None
    if r["contact"]: r["sam"] = SAM[r["clip"], r["shot"]]
    if r["contact"] and r["sam"]["solved"]: r["sam"]["check"]["goal_checked"] = r["sam"]["score"]["goal"] is not None
    # "combined": learned first; classical where learned gives nothing or scores worse (scores are stored to 3 decimals, and a tie goes to learned by name)
    c = [(r[w]["score"]["S"], w) for w in ("classical", "learned_MV") if r[w]["accepted"]]; r["combined"] = dict(accepted=bool(c), source=max(c)[1] if c else None, vs_hand=r[max(c)[1]]["vs_hand"] if c else None)
shared = {}
for k in CONTACT:
    f = [r for r in R if (r["clip"], r["shot"]) == k and r["combined"]["accepted"]]
    if len(f) < 3: shared["/".join(k)] = dict(done=False, why=f"only {len(f)} accepted frames"); continue
    F = [{n: np.array(p) for n, p in r[r["combined"]["source"]]["feats"].items()} for r in f]; C = [cam_of(r[r["combined"]["source"]]["camera"]) for r in f]
    cams, pos, kd = S.solve_shot(F, C, kd_bound=.05); P = np.array([c.position for c in C]); ev = [compare(c, hand(*k, r["off"])[0]) for c, r in zip(cams, f)]
    d = dict(done=True, frames=[r["off"] for r in f], position=pos.round(3).tolist(), kd=round(kd, 4), single_frame_position_spread_m=round(float(np.sqrt(((P - np.median(P, 0)) ** 2).sum(1).mean())), 2),
             hand_position_spread_m=round(float(np.std([hand(*k, r["off"])[0].position for r in f], axis=0).max()), 2),
             mean_px_vs_hand_single=round(float(np.mean([r["combined"]["vs_hand"]["mean_px"] for r in f])), 2), mean_px_vs_hand_shared=round(float(np.mean([e["mean_px"] for e in ev])), 2),
             position_m_single=round(float(np.mean([r["combined"]["vs_hand"]["position_m"] for r in f])), 2), position_m_shared=round(float(np.mean([e["position_m"] for e in ev])), 2),
             paint_rms_single=round(float(np.mean([np.mean(list(S.per_feature(c, x).values())) for c, x in zip(C, F)])), 2), paint_rms_shared=round(float(np.mean([np.mean(list(S.per_feature(c, x).values())) for c, x in zip(cams, F)])), 2),
             paint_rms_hand=round(float(np.mean([np.mean([min(v, 99) for v in S.per_feature(hand(*k, r["off"])[0], x).values()]) for r, x in zip(f, F)])), 2))
    for i, r in enumerate(f):
        if r["contact"]: d["contact_vs_hand"] = ev[i]; d["contact_camera"] = cam_json(cams[i])
    shared["/".join(k)] = d
# player: same pixels, hand cameras against automatic ones
auto = {(r["clip"], r["shot"]): cam_of(r[r["combined"]["source"]]["camera"]) for r in R if r["contact"] and r["combined"]["accepted"]}
M = json.loads((ROOT / "ronaldo/marks.json").read_text()); kick = json.loads((ROOT.parent / "scene/kick.json").read_text()); J0 = min(kick["frames"], key=lambda f: abs(f["offset"]))["joints"]
def swap(clip, shots, px):
    out = {}
    for name, u in px.items():
        H = {s: hand(clip, s)[0] for s in shots}; base, _ = triangulate([H[s] for s in shots], np.array([u[s] for s in shots])); e = {}
        for s in shots + ["all accepted"]:
            sw = {t: auto.get((clip, t), H[t]) if t == s or s == "all accepted" else H[t] for t in shots}
            if s != "all accepted" and (clip, s) not in auto: continue
            X, _ = triangulate([sw[t] for t in shots], np.array([u[t] for t in shots])); e[s] = dict(moves_cm=round(100 * float(np.linalg.norm(X - base)), 1), height_cm=round(100 * float(X[2] - base[2]), 1))
        out[name] = dict(hand_xyz=base.round(3).tolist(), **e)
    return out
rs = ["live", "high_wide", "behind", "side_slow", "pitch_level"]; ps = ["live", "side", "front", "low"]
hx = (np.array(J0["kick_hip"]["xyz"]) + np.array(J0["trail_hip"]["xyz"])) / 2; J3 = {"hip": hx, "head": np.array(J0["head"]["xyz"]), "kick_ankle": np.array(J0["kick_ank"]["xyz"])}
player = dict(ronaldo=swap("ronaldo", rs, {j: {s: M[s][j] for s in rs} for j in ("hip", "head", "kick_ankle", "other_ankle")}),
              pulisic=swap("pulisic", ps, {j: {s: hand("pulisic", s)[0].project(X)[0] for s in ps} for j, X in J3.items()}), note="ronaldo: by-eye pixel marks (ronaldo/marks.json). pulisic: pixels made by projecting the stored 3D joints with the hand cameras, so only the camera effect is tested. Rejected shots keep the hand camera.")
def stats(rows, w):
    """Counts and errors of the accepted cameras of method w over these frames."""
    g = [(r, r[r["combined"]["source"]] if w == "combined" and r["combined"]["accepted"] else r[w]) for r in rows if r[w]["accepted"]]
    m = [x["vs_hand"]["mean_px"] for _, x in g]; p = [x["vs_hand"]["max_px"] for _, x in g]; loo = [x["check"]["loo_worst_px"] for _, x in g]
    return dict(frames=len(rows), accepted=len(g), within_10px_mean=sum(v <= 10 for v in m), worst_point_over_10px=sum(v > 10 for v in p), accepted_but_mean_over_25px=sum(v > 25 for v in m),
                median_of_mean_px=round(float(np.median(m)), 2) if m else None, worst_mean_px=max(m, default=None), worst_point_px=max(p, default=None),
                worst_left_out_miss_px=max(loo, default=None), left_out_worst_over_6px=sum(v > 6 for v in loo), goal_not_checked=sum(not x["check"]["goal_checked"] for _, x in g))
split = {}
for kind, contact in (("contact", True), ("other_frames", False)):
    for name, dv in (("dev_shots", (True,)), ("non_dev_shots", (False,)), ("all", (True, False))):
        rows = [r for r in R if r["contact"] == contact and r["dev_shot"] in dv]
        split.setdefault(kind, {})[name] = {w: stats(rows, w) for w in ("classical", "learned_MV", "combined")}
both = [r for r in R if r["classical"]["accepted"] and r["learned_MV"]["accepted"]]
choice = dict(rule="learned first; classical where learned gives nothing or scores worse", both_accepted=len(both), exact_ties_given_to_learned=sum(r["classical"]["score"]["S"] == r["learned_MV"]["score"]["S"] for r in both),
              note="the accepted count is the union of the two methods; it cannot be shown that the rule was chosen before the results were seen")
errors = dict(recorded=[dict(clip=r["clip"], shot=r["shot"], off=r["off"], **{k: v for k, v in r.items() if k.endswith(("error", "errors")) and v}) for r in R if any(v for k, v in r.items() if k.endswith(("error", "errors")))],
              note="a run without per-frame 'errors' keys recorded only exceptions that escaped a whole method; ones caught inside the solver or paint search were not kept and need a re-solve to recover" if not all("errors" in r for r in R) else "all caught exceptions are recorded")
agg = {}
for k in CONTACT:
    f = [r for r in R if (r["clip"], r["shot"]) == k and not r["contact"]]; a = {}
    for w in ("classical", "learned_MV", "combined"):
        a[w] = stats(f, w)
    agg["/".join(k)] = a
for r in R:
    for w in ways + ["sam"]:
        if w in r: r[w].pop("feats", None)
out = dict(note="Pixel numbers are distances to the HAND cameras, which are not ground truth. dev=true: contact frame used while writing and setting limits; dev_shot: any frame of those four shots. Limits are meant to come from development frames only; no run history exists to verify it. mean_px is a per-frame mean over pitch points, max_px / worst_point_px the worst single point.", dev_shots=["/".join(k) for k in DEV_SHOTS], split=split, combined_choice=choice, errors=errors, contact=[r for r in R if r["contact"]], other_frames=[r for r in R if not r["contact"]], other_frames_summary=agg, shared_position=shared, player_swap=player)
(HERE / "results.json").write_text(json.dumps(out, indent=1))
for clip in ("pulisic", "ronaldo"):
    P = []
    for r in out["contact"]:
        if r["clip"] != clip: continue
        im = frame(clip, r["frame"]).copy(); w = r["combined"]["source"]; draw(im, hand(clip, r["shot"])[0], (60, 60, 255), 5)
        if w: draw(im, cam_of(r[w]["camera"]), (255, 255, 0), 2); t = f"{r['shot']}: {w}, mean {r['combined']['vs_hand']['mean_px']} px"
        else: t = f"{r['shot']}: rejected, no automatic camera"
        cv2.rectangle(im, (0, 990), (1920, 1080), (0, 0, 0), -1); cv2.putText(im, t, (20, 1055), 0, 1.7, (255, 255, 255), 4, cv2.LINE_AA); P.append(cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA))
    k = np.zeros((540, 960, 3), np.uint8); cv2.putText(k, clip, (40, 150), 0, 2, (255, 255, 255), 3); cv2.putText(k, "red: hand camera", (40, 260), 0, 1.4, (60, 60, 255), 3); cv2.putText(k, "cyan: automatic camera", (40, 340), 0, 1.4, (255, 255, 0), 3); P.append(k)
    cv2.imwrite(str(HERE / f"figs/{clip}_hand_vs_auto.jpg"), np.vstack([np.hstack(P[i:i + 2]) for i in range(0, 6, 2)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
for r in out["contact"]:
    print(r["clip"], r["shot"], "hand", r["hand_score"])
    for w in ways + ["sam"]: x = r[w]; print("   ", w, x["accepted"], x.get("vs_hand"), {k: v for k, v in x["check"].items() if k not in ("accepted", "loo")}, "paint auto/hand", *( [round(float(np.mean(list(x[q].values()))), 2) for q in ("on_paint_px", "hand_on_same_paint_px")] if x.get("on_paint_px") else []))
    for w in ("SV", "MV"): print("    network only", w, r["network_only_" + w]["vs_hand"], "\n    network + solver", w, r["network_plus_solver_" + w]["vs_hand"])
print(json.dumps(agg)); print(json.dumps(split, indent=1)); print(json.dumps(choice)); print(json.dumps(errors)); print(json.dumps(shared)); print(json.dumps(player))
